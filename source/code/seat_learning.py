"""Learn conservative seat dimension corrections from confirmed point-cloud reviews."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from review_learning import POINT_CLASSES, ROOT, _distance, _evidence, _exclusive, _publish, _sha
from seat_spec import dimensions


MODEL = ROOT / 'model' / 'review' / 'seats.json'
SCHEMA = 'confirmed_seat_dimensions_v1'
FIELDS = ('width_m', 'depth_m', 'seat_height_m', 'total_height_m')
MIN_SCANS = 2
MIN_POINTS = 40
CHAIR_INDEX = POINT_CLASSES.index('chair')
MAX_DESCRIPTOR_DISTANCE = .085
EPS = 1.e-6


def _load(path):
    if not path.is_file():
        return {'schema': SCHEMA, 'samples': []}
    model = json.loads(path.read_bytes())
    if model.get('schema') != SCHEMA or not isinstance(model.get('samples'), list):
        raise ValueError('无法识别椅凳尺寸反馈文件的版本。')
    return model


def _array(spec):
    return np.asarray([spec[key] for key in FIELDS], dtype=float)


def _bounds(parts):
    stacked = np.asarray([part['xb'] for part in parts], dtype=float).reshape(-1, 3, 2)
    return np.column_stack((stacked[:, :, 0].min(axis=0), stacked[:, :, 1].max(axis=0)))


def _baseline(report, group):
    """Recover the original grid approximation, in the seat's own width/depth axes."""
    parts = [report['geometry']['boxes'][i] for i in group['part_indices']]
    if not parts or any(part.get('user_added') for part in parts):
        raise ValueError('人工新增的椅凳没有原识别物体可供学习。')
    observed = [part for part in parts if str(part.get('role', '')).startswith('observed_')]
    seats = [part for part in observed if 'seat' in part['role']]
    backs = [part for part in observed if 'back' in part['role']]
    if not seats:
        raise ValueError('缺少从点云提取的原座面。')
    seat, whole = _bounds(seats), _bounds(parts)
    horizontal = np.diff(seat[:2], axis=1).ravel()
    seat_height = seat[2, 1] - whole[2, 0]
    if float(min(horizontal)) < .12 or seat_height < .15:
        raise ValueError('原座面或落地高度不足以计算尺寸差值。')
    if len(seats) != 1:
        raise ValueError('原识别有多个座面，需先确认实例归属。')
    template = 'chair' if backs else 'stool'
    oriented = False
    if backs:
        relative_back_depth = np.diff(_bounds(backs)[:2], axis=1).ravel() / horizontal
        depth_axis = int(relative_back_depth.argmin())
        oriented = bool(relative_back_depth[depth_axis] <= .55
                        and relative_back_depth[1 - depth_axis] - relative_back_depth[depth_axis] >= .20)
    else:
        # A backless seat has no preferred horizontal axis. Transfer its width
        # and depth only when the original footprint is approximately square.
        depth_axis = 1
        oriented = bool(max(horizontal) / min(horizontal) <= 1.15)
    return {'template': template, 'width_m': float(horizontal[1 - depth_axis]),
            'depth_m': float(horizontal[depth_axis]), 'seat_height_m': float(seat_height),
            'total_height_m': float(whole[2, 1] - whole[2, 0]), 'oriented': oriented,
            'center': seat[:2].mean(axis=1).tolist()}


def _is_supported(item):
    return (item['points'] >= MIN_POINTS
            and item['feature']['label_histogram'][CHAIR_INDEX] >= .55)


def _pose_dimensions(replacements):
    return {pose['replaces']: pose for pose in replacements if pose.get('replaces')}


def _identity(report):
    source, prediction = report['source'], report['prediction']
    return {'source_sha256': source['sha256'], 'prediction_sha256': prediction['prediction_labels_sha256'],
            'checkpoint_sha256': prediction['checkpoint_sha256']}


def update(report, groups, replacements, *, previous=(), model_path=None):
    """Upsert confirmed dimensions; repeated submissions and undo do not add votes."""
    path = Path(model_path) if model_path else MODEL
    current = _pose_dimensions(replacements)
    removed = _pose_dimensions(previous).keys() - current.keys()
    receipt = {'model_path': str(path), 'method': 'local seat dimension regression',
               'accepted': [], 'unchanged': [], 'skipped': {}, 'reverted': [],
               'sample_count': 0, 'distinct_training_clouds': 0,
               'model_updated': False, 'backbone_retrained': False}
    if not current and not (removed and path.is_file()):
        return receipt
    try:
        identity = _identity(report)
        prepared = {}
        by_id = {group['id']: group for group in groups if group['kind'] in {'chair', 'stool'}}
        for oid, correction in current.items():
            if oid not in by_id:
                receipt['skipped'][oid] = '仅学习已识别椅凳的尺寸更正。'
                continue
            try:
                if correction.get('reason') == 'scenario_addition':
                    removed.add(oid)
                    raise ValueError('模拟布置只修改当前场景，不作为实测尺寸样本。')
                before = _baseline(report, by_id[oid])
                target = dimensions(correction)
                floor_center = np.asarray([correction.get('x', before['center'][0]),
                                           correction.get('y', before['center'][1])], dtype=float)
                shift = np.linalg.norm(floor_center - before['center'])
                if not np.isfinite(shift) or shift > max(.40, .70 * max(before['width_m'], before['depth_m'])):
                    raise ValueError('位置已移离原物体，尺寸更改仅用于当前场景。')
                if target['template'] == before['template'] and np.allclose(_array(before), _array(target), atol=EPS, rtol=0.):
                    receipt['skipped'][oid] = '尺寸未变化，本次修改仅更新当前场景的摆放。'
                    removed.add(oid)
                    continue
                snapped = correction.get('actual', correction.get('actual_dimensions'))
                prepared[oid] = before, target, snapped
            except (KeyError, ValueError, TypeError) as exc:
                receipt['skipped'][oid] = str(exc)
        if prepared:
            evidence, skipped = _evidence(report, groups, prepared)
            receipt['skipped'].update(skipped)
        else:
            evidence = {}
        samples = {}
        for oid, item in evidence.items():
            if not _is_supported(item):
                receipt['skipped'][oid] = '该物体附近可归属的椅凳点不足。'
                continue
            before, target, snapped = prepared[oid]
            ratio = _array(target) / _array(before)
            square_stool = (target['template'] != 'stool' or
                            max(target['width_m'], target['depth_m']) / min(target['width_m'], target['depth_m']) <= 1.15)
            transferable = (target['template'] == before['template'] and before['oriented']
                            and square_stool and bool(np.all((ratio >= .55) & (ratio <= 1.80))))
            samples[oid] = {**identity, 'object_id': oid, 'original': before,
                            'dimensions': target, 'grid_dimensions': snapped,
                            'transferable': transferable, 'feature': item['feature'],
                            'points': item['points'], 'source_index_sha256': item['source_index_sha256'],
                            'source_index_sample': item['source_index_sample'][::16]}
        if not samples and not (removed and path.is_file()):
            return receipt

        with _exclusive(path):
            model = _load(path)
            kept = []
            now = datetime.now(timezone.utc).isoformat()
            for old in model['samples']:
                if (old['source_sha256'] == identity['source_sha256']
                        and old['checkpoint_sha256'] == identity['checkpoint_sha256']):
                    oid = old['object_id']
                    if oid in removed:
                        receipt['reverted'].append(oid)
                        continue
                    if oid in samples:
                        if all(old[key] == value for key, value in samples[oid].items()):
                            receipt['unchanged'].append(oid)
                            del samples[oid]
                        else:
                            continue
                kept.append(old)
            for oid, sample in samples.items():
                kept.append({**sample, 'confirmed_utc': now})
                receipt['accepted'].append({'id': oid, 'points': sample['points'],
                                            'dimensions': sample['dimensions'],
                                            'transferable': sample['transferable']})
            if receipt['accepted'] or receipt['reverted']:
                model.update(samples=kept, updated_utc=now)
                _publish(path, model)
                receipt['model_sha256'] = _sha(path)
                receipt['model_updated'] = True
            receipt['sample_count'] = len(kept)
            receipt['distinct_training_clouds'] = len({item['source_sha256'] for item in kept})
    except (OSError, KeyError, ValueError, IndexError, TypeError) as exc:
        receipt['error'] = str(exc)
    return receipt


def _predict(before, feature, samples):
    current = _array(before)
    matches = {}
    for sample in samples:
        if sample['original']['template'] != before['template']:
            continue
        reference = _array(sample['original'])
        if np.max(np.abs(np.log(reference / current))) > np.log(1.35):
            continue
        distance = _distance(feature, sample['feature'])
        if distance > MAX_DESCRIPTOR_DISTANCE:
            continue
        scan = sample['source_sha256']
        if scan not in matches or distance < matches[scan][0]:
            matches[scan] = distance, np.log(_array(sample['dimensions']) / reference)
    nearest = sorted(matches.values(), key=lambda pair: pair[0])[:3]
    if len(nearest) < MIN_SCANS:
        return None
    ratios = np.asarray([pair[1] for pair in nearest])
    medians = np.median(ratios, axis=0)
    # Transfer only consistent changes. Conflicting examples for one dimension
    # do not suppress useful agreement on another dimension.
    agree = ((np.ptp(ratios, axis=0) <= np.log(1.15))
             & ((ratios >= -.02).all(axis=0) | (ratios <= .02).all(axis=0)))
    prediction = current * np.exp(np.where(agree, medians, 0.))
    if np.max(np.abs(current - prediction)) < .02:
        return None
    try:
        target = dimensions({'template': before['template'],
                             **{key: round(float(value), 3) for key, value in zip(FIELDS, prediction)}})
    except ValueError:
        return None
    return target, len(nearest), round(float(np.mean([pair[0] for pair in nearest])), 6)


def suggest(report, groups, *, model_path=None, include_confirmed_source=False):
    """Apply matched size labels to freshly extracted seats, without loading scene edits."""
    path = Path(model_path) if model_path else MODEL
    receipt = {'model_path': str(path), 'suggestions': [], 'sample_count': 0,
               'minimum_independent_clouds': MIN_SCANS, 'backbone_retrained': False}
    if not path.is_file():
        return receipt
    try:
        identity = _identity(report)
        compatible = [sample for sample in _load(path)['samples']
                      if sample['checkpoint_sha256'] == identity['checkpoint_sha256']]
        samples = [s for s in compatible if s['transferable'] and s['source_sha256'] != identity['source_sha256']]
        exact = ({s['object_id']: s for s in compatible if s['source_sha256'] == identity['source_sha256']
                  and s['prediction_sha256'] == identity['prediction_sha256']} if include_confirmed_source else {})
        cross = len({sample['source_sha256'] for sample in samples}) >= MIN_SCANS
        receipt['sample_count'] = len(samples) + len(exact)
        if not (cross or exact):
            return receipt
        baseline = {}
        for group in groups:
            if group['kind'] not in {'chair', 'stool'}:
                continue
            try:
                before = _baseline(report, group)
                if group['id'] in exact or (cross and before['oriented']):
                    baseline[group['id']] = before
            except (KeyError, ValueError, IndexError):
                continue
        if not baseline:
            return receipt
        evidence, receipt['skipped'] = _evidence(report, groups, baseline)
        for oid, item in evidence.items():
            if not _is_supported(item):
                continue
            confirmed = exact.get(oid)
            if confirmed and confirmed['source_index_sha256'] == item['source_index_sha256']:
                receipt['suggestions'].append({'id': oid, 'dimensions': confirmed['dimensions'],
                                               'points': item['points'], 'method': 'confirmed_source_seat_fit',
                                               'training_source_seen': True})
                continue
            if not cross:
                continue
            match = _predict(baseline[oid], item['feature'], samples)
            if match is None:
                continue
            target, scans, distance = match
            receipt['suggestions'].append({'id': oid, 'dimensions': target, 'points': item['points'],
                                           'independent_training_clouds': scans,
                                           'descriptor_distance': distance,
                                           'method': 'learned_cross_source_seat_dimensions'})
    except (OSError, KeyError, ValueError, IndexError, TypeError) as exc:
        receipt['error'] = str(exc)
    return receipt

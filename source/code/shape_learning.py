"""Local, evidence-backed learning of reviewed Cartesian furniture geometry."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

import block_review
from review_learning import (POINT_CLASSES, ROOT, _descriptor, _distance, _exclusive, _normalize,
                             _publish, _sha, _surface_distance, _verified_points)


MODEL = ROOT / 'model' / 'review' / 'shapes.json'
SCHEMA = 'verified_furniture_shape_feedback_v1'
FURNITURE = {'table', 'chair', 'sofa', 'cabinet', 'bookcase', 'computer', 'board', 'support',
             'bed', 'equipment', 'clutter', 'object'}
MIN_POINTS = 35
MIN_SCANS = 2
BINS = 6
EPS = 1.e-7


def _load(path):
    if not path.is_file():
        return {'schema': SCHEMA, 'samples': []}
    data = json.loads(path.read_bytes())
    if data.get('schema') != SCHEMA or not isinstance(data.get('samples'), list):
        raise ValueError('无法读取家具形状学习文件。')
    return data


def _boxes(parts):
    return np.asarray([part['xb'] for part in parts], float).reshape(-1, 3, 2)


def _span(bounds):
    return np.column_stack((bounds[:, :, 0].min(axis=0), bounds[:, :, 1].max(axis=0)))


def _size(bounds):
    return np.ptp(bounds, axis=1)


def _occupancy(xyz, span):
    loc = np.floor((xyz - span[:, 0]) / _size(span) * BINS).astype(int)
    hit = np.zeros((BINS, BINS, BINS), bool)
    hit[tuple(np.clip(loc.T, 0, BINS - 1))] = True
    return hit


def _iou(a, b):
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def _context(report):
    points, index, labels, confidence = _verified_points(report)
    geometry = report['geometry']
    return points, index, labels, confidence, _boxes(geometry['boxes']), float(geometry['cell'])


def _instance(group, context):
    points, index, labels, confidence, boxes, cell = context
    indices = group['part_indices']
    bounds = boxes[indices]
    span = _span(bounds)
    tol = min(.18, max(.07, .9 * cell))
    mask = ((points >= span[:, 0] - tol) & (points <= span[:, 1] + tol)).all(axis=1)
    # Exclude floor features and points shared with another nearby solid.
    if _size(span)[2] > 2 * cell:
        mask &= points[:, 2] > span[2, 0] + min(.04, .3 * cell)
    rows = np.flatnonzero(mask)
    xyz = points[rows]
    distance = _surface_distance(xyz, bounds, tol)
    rivals = np.delete(boxes, indices, axis=0)
    if rivals.size:
        nearby = ((rivals[:, :, 1] >= span[:, 0] - 2 * tol)
                  & (rivals[:, :, 0] <= span[:, 1] + 2 * tol)).all(axis=1)
        competitor = _surface_distance(xyz, rivals[nearby], tol)
        belongs = (distance <= tol) & (competitor > distance + .015)
    else:
        belongs = distance <= tol
    rows = rows[belongs]
    if len(rows) < MIN_POINTS:
        return None
    xyz = points[rows]
    if np.count_nonzero(np.ptp(xyz, axis=0) >= max(.08, cell)) < 2:
        return None
    return {'xyz': xyz, 'bounds': bounds, 'span': span, 'tolerance': tol,
            'signature': _occupancy(xyz, span), 'descriptor': _descriptor(xyz, labels[rows], confidence[rows]),
            'points': len(rows), 'point_ids': hashlib.sha256(index[rows].astype('<i8').tobytes()).hexdigest()}


def _relative(bounds, base):
    return (bounds - base[None, :, :1]) / _size(base)[None, :, None]


def _rotate(bounds, turns):
    box = bounds.copy()
    for _ in range(turns):
        box[:, :2] = np.stack((1 - box[:, 1, ::-1], box[:, 0]), axis=1)
    return box


def _support(xyz, bounds, tolerance):
    if not bounds.size:
        return 0.
    return float(np.mean(_surface_distance(xyz, bounds, tolerance) <= tolerance))


def _present(group, original, revised):
    ownership = block_review.payload(original, (group,))
    aliases = {row['id'].rsplit('_', 1)[-1] for row in ownership if row['group_id'] == group['id']}
    return [box for box in revised['boxes'] if (
        box.get('block_group_id', box.get('review_group_id')) == group['id']
        or ('block_group_id' not in box and 'review_group_id' not in box
            and box.get('fds_id', '').rsplit('_', 1)[-1] in aliases))]


def _touched(groups, geometry, edits):
    by_block = {row['id']: row['group_id'] for row in block_review.payload(geometry, groups)}
    return {key for row in edits.get('block_edits', ()) if row.get('auto_fit') is not True
            for key in (by_block.get(row['id']), row.get('group_id'))
            if key is not None}


def _part_role(box):
    role = box.get('role', '')
    for name in ('tabletop', 'back', 'arm', 'seat', 'leg', 'support', 'shelf', 'panel', 'base', 'top'):
        if name in role:
            return name
    return role or box['kind']


def _part_offsets(group, geometry, revised, span):
    edited = {box.get('fds_id', '').rsplit('_', 1)[-1]: box for box in revised if not box.get('user_added')}
    result = []
    for key, i in zip(group['parts'], group['part_indices']):
        original = geometry['boxes'][i]
        target = edited.get(key.rsplit('_', 1)[-1])
        if target is None or target['kind'] != original['kind'] or target['xb'] == original['xb']:
            continue
        old, new = _relative(_boxes((original, target)), span).round(7)
        result.append({'role': _part_role(original), 'before': old.ravel().tolist(), 'after': new.ravel().tolist()})
    return result


def update(report, groups, geometry, edits, *, previous=None, model_path=None):
    """Fit corrections against the unmodified scan, with replace/undo semantics."""
    path = Path(model_path) if model_path is not None else MODEL
    before = report['geometry']
    current = _touched(groups, before, edits)
    removed = _touched(groups, before, previous or {}) - current
    receipt = {'model_path': str(path), 'method': 'geometry prototype regression',
               'accepted': [], 'reverted': [], 'skipped': {}, 'model_updated': False, 'backbone_retrained': False}
    if not current and not (removed and path.is_file()):
        return receipt
    source, prediction = report['source']['sha256'], report['prediction']
    samples = {}
    try:
        ctx = _context(report) if current else None
        for group in groups:
            id, kind = group['id'], _normalize(group['kind'])
            if id not in current or kind not in FURNITURE:
                continue
            revised = _present(group, before, geometry)
            evidence = _instance(group, ctx)
            if not evidence:
                receipt['skipped'][id] = '原始点云无法确定这件物体对应的测点。'
                removed.add(id)
                continue
            target = _boxes(revised)
            action = 'replace' if revised else 'remove'
            if action == 'remove':
                reasons = edits.get('issues', {}).get(id, {}).get('reasons', [])
                if not {'incorrect_detection', 'duplicate'}.intersection(reasons):
                    receipt['skipped'][id] = '删除整个物体需标明“重复识别”或“这里没有这个物体”后才能学习。'
                    removed.add(id)
                    continue
            elif len(target) > 40 or len(target) == len(evidence['bounds']) and np.array_equal(target, evidence['bounds']):
                receipt['skipped'][id] = '几何尺寸未改变或物块过多。'
                removed.add(id)
                continue
            score = _support(evidence['xyz'], target, evidence['tolerance'])
            ratios = _relative(target, evidence['span'])
            if action == 'replace':
                displacement = np.abs(_span(target).mean(axis=1) - evidence['span'].mean(axis=1))
                exceeded = (displacement > np.maximum(.20, .38 * _size(evidence['span']))).any()
                if exceeded or score < .68 or np.min(ratios) < -.6 or np.max(ratios) > 1.6:
                    receipt['skipped'][id] = '位置或尺寸已离开原物体对应范围，或测点支撑不足，仅保留本场景编辑。'
                    removed.add(id)
                    continue
            samples[id] = {'source': source, 'group': id, 'kind': kind,
                           'target_kind': edits.get('labels', {}).get(id, kind),
                           'baseline_sha256': prediction['prediction_labels_sha256'],
                           'checkpoint_sha256': prediction['checkpoint_sha256'], 'action': action,
                           'source_points': evidence['points'], 'source_index_sha256': evidence['point_ids'],
                           'observed_match': round(score, 6), 'size': _size(evidence['span']).round(6).tolist(),
                           'descriptor': evidence['descriptor'], 'signature': evidence['signature'].astype(int).ravel().tolist(),
                           'part_offsets': _part_offsets(group, before, revised, evidence['span']),
                           'parts': [{'kind': box['kind'], 'xb': bounds.ravel().round(7).tolist()}
                                     for box, bounds in zip(revised, ratios)]}
        if not samples and not (removed and path.is_file()):
            return receipt
        with _exclusive(path):
            model = _load(path)
            prior = {(row['source'], row['group'], row['baseline_sha256']): row for row in model['samples']}
            stamp = datetime.now(timezone.utc).isoformat()
            baseline_id = prediction['prediction_labels_sha256']
            for id in sorted(removed - samples.keys()):
                if prior.pop((source, id, baseline_id), None) is not None:
                    receipt['reverted'].append(id)
            for id, sample in samples.items():
                key = (source, id, baseline_id)
                if key in prior and all(prior[key].get(field) == value for field, value in sample.items()):
                    continue
                prior[key] = {**sample, 'confirmed_utc': stamp}
                receipt['accepted'].append({'id': id, 'points': sample['source_points'], 'action': sample['action'],
                                             'observed_match': sample['observed_match']})
            if receipt['accepted'] or receipt['reverted']:
                _publish(path, {**model, 'samples': [prior[key] for key in sorted(prior)], 'updated_utc': stamp})
                receipt.update(model_updated=True, model_sha256=_sha(path))
            receipt['distinct_training_clouds'] = len({row['source'] for row in prior.values()})
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        receipt['error'] = str(exc)
    return receipt


def _intersect(a, b):
    return ((np.minimum(a[..., 1], b[..., 1]) - np.maximum(a[..., 0], b[..., 0])) > EPS).all(axis=-1)


def _records(report, group, parts, *, method, keep=()):
    geometry = report['geometry']
    domain = np.asarray(geometry['domain'], float).reshape(3, 2)
    original = _boxes(geometry['boxes'])
    excluded = set(group['part_indices']) - set(keep)
    rivals = np.asarray([row for i, row in enumerate(original) if i not in excluded]).reshape(-1, 3, 2)
    # Deterministic and disjoint from the manually assigned low integer IDs.
    signature = f"{report['source']['sha256']}:{group['id']}:{method}".encode()
    first = int.from_bytes(hashlib.blake2s(signature, digest_size=4).digest(), 'big') + 5_000_000_000
    result = [{'id': key, 'delete': True} for key, i in zip(group['parts'], group['part_indices']) if i in excluded]
    snapped = []
    for i, part in enumerate(parts):
        if part['kind'] not in block_review.COLORS:
            return None
        try:
            xb = block_review._checked_xb(part['xb'], domain, float(geometry['cell']))
        except ValueError:
            return None
        bounds = np.asarray(xb, float).reshape(3, 2)
        if np.any(_intersect(bounds, rivals)) or any(_intersect(bounds, box) for box in snapped):
            return None
        snapped.append(bounds)
        result.append({'id': f'user_obst_{first + i}', 'kind': part['kind'], 'xb': xb, 'group_id': group['id']})
    return result, np.asarray(snapped).reshape(-1, 3, 2)


def _correction_signature(bounds):
    ticks = np.linspace(-.45, 1.45, 15)
    lattice = np.stack(np.meshgrid(ticks, ticks, ticks, indexing='ij'), axis=-1)
    return np.logical_or.reduce([((lattice >= box[:, 0]) & (lattice <= box[:, 1])).all(axis=-1) for box in bounds])


def _predict_parts(report, group, evidence, matches):
    geometry = report['geometry']
    originals = [geometry['boxes'][i] for i in group['part_indices']]
    normalized = _relative(evidence['bounds'], evidence['span'])
    updated = []
    for i, (part, bounds) in enumerate(zip(originals, normalized)):
        corrections = []
        for _, sample, turns in matches:
            candidates = []
            for change in sample.get('part_offsets', ()):
                if change['role'] != _part_role(part):
                    continue
                original, updated_part = _rotate(np.asarray([change['before'], change['after']]).reshape(2, 3, 2), turns)
                distance = float(np.linalg.norm(original.mean(axis=1) - bounds.mean(axis=1)))
                if distance <= .32:
                    candidates.append((distance, updated_part - original))
            if candidates:
                corrections.append(min(candidates, key=lambda match: match[0])[1])
        if len(corrections) < MIN_SCANS:
            continue
        proposals = np.asarray(corrections)
        agree = (np.ptp(proposals, axis=0) <= .16) & ((proposals >= -.015).all(axis=0) | (proposals <= .015).all(axis=0))
        delta = np.where(agree, np.median(proposals, axis=0), 0.)
        if np.max(np.abs(delta)) < .015:
            continue
        target = (bounds + delta) * _size(evidence['span'])[:, None] + evidence['span'][:, :1]
        if (np.diff(target, axis=1) <= EPS).any():
            continue
        updated.append((i, part['kind'], target.ravel().tolist()))
    if not updated:
        return None
    changed = {i for i, _, _ in updated}
    parts = [{'kind': kind, 'xb': xb} for _, kind, xb in updated]
    keep = [index for i, index in enumerate(group['part_indices']) if i not in changed]
    planned = _records(report, group, parts, method='learned_parts', keep=keep)
    if planned is None:
        return None
    edits, snapped = planned
    merged = evidence['bounds'].copy()
    records = []
    for (i, kind, _), actual, inserted in zip(updated, snapped, edits[len(changed):]):
        if np.allclose(merged[i], actual, atol=EPS, rtol=0.):
            continue
        merged[i] = actual
        records.append({**inserted, 'id': group['parts'][i], 'kind': kind})
    score = _support(evidence['xyz'], merged, evidence['tolerance'])
    return (records, score) if records and score >= .68 else None


def _predict(report, group, evidence, samples):
    nearest = {}
    for sample in samples:
        kind = _normalize(group['kind'])
        if sample['kind'] != kind or sample['target_kind'] != kind:
            continue
        descriptor_distance = _distance(evidence['descriptor'], sample['descriptor'])
        if descriptor_distance > .15:
            continue
        signature = np.asarray(sample['signature'], bool).reshape((BINS,) * 3)
        for turns in range(4):
            reference = np.asarray(sample['size'])[[1, 0, 2] if turns % 2 else [0, 1, 2]]
            ratio = np.max(np.abs(np.log(reference / _size(evidence['span']))))
            if ratio > np.log(1.45):
                continue
            similarity = _iou(evidence['signature'], np.rot90(signature, turns, axes=(0, 1)))
            if similarity < .23:
                continue
            distance = descriptor_distance + (1 - similarity) * .22 + ratio * .12
            cloud = sample['source']
            if cloud not in nearest or distance < nearest[cloud][0]:
                nearest[cloud] = distance, sample, turns
    matches = sorted(nearest.values(), key=lambda row: row[0])[:3]
    if len(matches) < MIN_SCANS or len({row[1]['action'] for row in matches}) != 1:
        return None
    action = matches[0][1]['action']
    metrics = {'independent_scans': len(matches), 'source_points': evidence['points'],
               'mean_descriptor_distance': round(float(np.mean([row[0] for row in matches])), 6)}
    if action == 'remove':
        edits, _ = _records(report, group, [], method='remove')
        return {'id': group['id'], 'kind': group['kind'], 'method': 'learned_excess_detection',
                'block_edits': edits, 'summary': '两份以上相近扫描的人工标注判为多检，建议核对后删除该物体。', 'metrics': metrics}
    part_result = _predict_parts(report, group, evidence, matches)
    if part_result is not None:
        edits, score = part_result
        metrics['observed_match'] = round(score, 4)
        return {'id': group['id'], 'kind': group['kind'], 'method': 'learned_furniture_shape', 'block_edits': edits,
                'summary': f'这次使用了 {len(matches)} 份独立扫描学习相似部件的尺寸修正。', 'metrics': metrics}
    matches = [(sample, _rotate(_boxes(sample['parts']), turns)) for _, sample, turns in matches]
    signatures = [_correction_signature(layout) for _, layout in matches]
    if any(_iou(signatures[0], sig) < .55 for sig in signatures[1:]):
        return None
    # Retain a consistently confirmed topology and regress its aggregate extent.
    sample, layout = matches[0]
    span = _span(layout)
    median = np.median([_span(layout) for _, layout in matches], axis=0)
    if np.max(np.abs(median - span)) > .25:
        return None
    adjusted = _relative(layout, span) * _size(median)[None, :, None] + median[None, :, :1]
    actual = adjusted * _size(evidence['span'])[None, :, None] + evidence['span'][None, :, :1]
    parts = [{'kind': part['kind'], 'xb': xb.ravel().tolist()} for part, xb in zip(sample['parts'], actual)]
    planned = _records(report, group, parts, method='learned')
    if planned is None:
        return None
    edits, boxes = planned
    same_boxes = len(boxes) == len(evidence['bounds']) and all(np.any(np.all(np.abs(evidence['bounds'] - box) < EPS, axis=(1, 2))) for box in boxes)
    score = _support(evidence['xyz'], boxes, evidence['tolerance'])
    if same_boxes or score < .68:
        return None
    metrics['observed_match'] = round(score, 4)
    return {'id': group['id'], 'kind': group['kind'], 'method': 'learned_furniture_shape', 'block_edits': edits,
            'summary': f'这次使用了 {len(matches)} 份已修正的独立扫描学习相似物体的尺寸和部件布局。', 'metrics': metrics}


def _tabletop(group, report, context):
    points, _, labels, confidence, _, cell = context
    geometry = report['geometry']
    solids = geometry['boxes']
    tops = [index for index in group['part_indices']
            if 'tabletop' in solids[index].get('role', '') and solids[index]['kind'] in ('table', 'platform')]
    if len(tops) != 1:
        return None
    index = tops[0]
    top = np.asarray(solids[index]['xb'], float).reshape(3, 2)
    shape = np.rint(_size(top)[:2] / cell).astype(int)
    if (shape < 5).any() or (shape > 50).any():
        return None
    local = ((points[:, :2] >= top[:2, 0]) & (points[:, :2] < top[:2, 1])).all(axis=1)
    local &= ((points[:, 2] >= top[2, 1] - max(.12, cell))
              & (points[:, 2] <= top[2, 1] + max(.04, .45 * cell)))
    table = local & (labels == POINT_CLASSES.index('table')) & (confidence >= .45)
    if int(np.count_nonzero(table)) < max(100, int(np.prod(shape))):
        return None
    grid = np.zeros(shape, dtype=int)
    selected = np.floor((points[table, :2] - top[:2, 0]) / cell).astype(int)
    np.add.at(grid, tuple(np.clip(selected.T, 0, shape[:, None] - 1)), 1)
    mask = grid >= 2
    full_support = float(mask.mean())
    if full_support < .43 or full_support > .9:
        return None
    measured = int(grid.sum())
    choices = []
    for x_side in (False, True):
        for y_side in (False, True):
            view = grid[::(-1 if x_side else 1), ::(-1 if y_side else 1)]
            hits = view >= 2
            for width in range(2, shape[0] - 2):
                for depth in range(2, shape[1] - 2):
                    removed = width * depth
                    area = removed / grid.size
                    if not .12 <= area <= .58:
                        continue
                    notch = hits[:width, :depth]
                    if notch.mean() > .10:
                        continue
                    # Both arms and the two inside notch edges need observed
                    # tabletop points. A sparse quadrant by itself is not a fit.
                    arms = (hits[width:, :depth], hits[:width, depth:])
                    edges = (hits[width:width + 2, :depth], hits[:width, depth:depth + 2])
                    if min(arms[0].mean(), arms[1].mean(), edges[0].mean(), edges[1].mean()) < .53:
                        continue
                    retained = 1 - view[:width, :depth].sum() / measured
                    fit = (hits.sum() - notch.sum()) / (grid.size - removed)
                    if retained < .96 or fit < max(.65, full_support + .10):
                        continue
                    choices.append((float(fit - 2.0 * (1 - retained)), x_side, y_side, width, depth, float(retained), float(fit)))
    if not choices:
        return None
    _, x_side, y_side, width, depth, retained, fit = max(choices)
    # Complement of the lower-left corner, reflected if necessary.
    rectangles = [np.array(((width, shape[0]), (0, shape[1]))),
                  np.array(((0, width), (depth, shape[1])))]
    for axis, reverse in enumerate((x_side, y_side)):
        if reverse:
            for rectangle in rectangles:
                rectangle[axis] = shape[axis] - rectangle[axis, ::-1]
    parts = []
    slabs = []
    for rectangle in rectangles:
        xy = rectangle * cell + top[:2, :1]
        box = np.vstack((xy, top[2]))
        slabs.append(box)
        parts.append({'kind': 'table', 'xb': box.ravel().tolist()})
    keep = [item for item in group['part_indices'] if item != index]
    for item in keep:
        rest = np.asarray(solids[item]['xb'], float).reshape(3, 2)
        if abs(rest[2, 1] - top[2, 0]) <= EPS and not any(_intersect(rest[:2], slab[:2]) for slab in slabs):
            return None
    planned = _records(report, group, parts, method='table_corner', keep=keep)
    if planned is None:
        return None
    return {'id': group['id'], 'kind': 'table', 'method': 'observed_l_tabletop',
            'summary': f'L 形桌面候选。两臂有实测桌面点，保留 {retained:.0%} 的原桌面候选点。',
            'metrics': {'table_points': measured, 'retained_fraction': round(retained, 5),
                        'original_occupied_fraction': round(full_support, 5), 'fitted_occupied_fraction': round(fit, 5),
                        'removed_m2': round(width * depth * cell**2, 4)},
            'block_edits': planned[0]}


def suggest(report, groups, *, model_path=None):
    """Propose cloud-supported tabletop fits and learned furniture corrections."""
    path = Path(model_path) if model_path is not None else MODEL
    result = {'model_path': str(path), 'suggestions': [], 'minimum_independent_clouds': MIN_SCANS,
              'sample_count': 0, 'backbone_retrained': False}
    try:
        samples = [row for row in _load(path)['samples']
                   if row['checkpoint_sha256'] == report['prediction']['checkpoint_sha256']
                   and row['source'] != report['source']['sha256']]
        result['sample_count'] = len(samples)
        sample_kinds = {row['kind'] for row in samples}
        has_samples = len({row['source'] for row in samples}) >= MIN_SCANS
        context = _context(report)
        for group in groups:
            kind = _normalize(group['kind'])
            if kind not in FURNITURE:
                continue
            candidate = _tabletop(group, report, context) if kind == 'table' else None
            if candidate is None and has_samples and kind in sample_kinds:
                evidence = _instance(group, context)
                if evidence:
                    candidate = _predict(report, group, evidence, samples)
            if candidate:
                result['suggestions'].append(candidate)
    except (OSError, KeyError, ValueError, IndexError, TypeError) as exc:
        result['error'] = str(exc)
    return result

"""Learn an object-level correction model from verified human review labels."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import uuid

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'model' / 'review' / 'feedback.json'
SCHEMA = 'human_object_feedback_v1'
POINT_CLASSES = ('ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door',
                 'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter')
MIN_POINTS = 24
MAX_DISTANCE = .15
MIN_MARGIN = .07
MIN_INDEPENDENT_SCANS = 2
MAX_EXAMPLES = 3
NON_EVIDENCE = ('assumed', 'completion', 'manual', 'user_added')
FURNITURE = {'table', 'station', 'platform', 'chair', 'sofa', 'cabinet', 'bookcase',
             'desk', 'computer', 'board', 'support', 'bed', 'equipment', 'clutter', 'object', 'other'}
KIND_ALIASES = {'platform': 'table', 'station': 'table', 'desk': 'table', 'storage': 'cabinet'}


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _native(path):
    from native_runtime import recorded_path

    return recorded_path(path)


def _normalize(kind):
    return KIND_ALIASES.get(kind, kind)


def _verified_points(report):
    source = report['source']
    prediction = report['prediction']
    source_hash = source['sha256']
    if not re.fullmatch(r'[0-9a-f]{64}', source_hash):
        raise ValueError('Missing source PLY identity')
    cloud_dir = ROOT / '.cache' / 'fit' / ('ready_' + source_hash[:12])
    cloud_path = cloud_dir / 'cloud.npz'
    cloud_receipt = json.loads((cloud_dir / 'cache.json').read_bytes())
    if (cloud_receipt['signature']['source_sha256'] != source_hash
            or cloud_receipt['cache_sha256'] != _sha(cloud_path)
            or cloud_receipt['original_point_count'] != source['raw_points']):
        raise ValueError('Geometry cloud cache does not match source PLY')
    labels_path = _native(prediction['labels_path'])
    if _sha(labels_path) != prediction['prediction_labels_sha256']:
        raise ValueError('PointNeXt label file differs from the geometry report')
    with np.load(cloud_path, allow_pickle=False) as cache:
        xyz = cache['xyz']
        index = cache['source_index']
    if (xyz.shape != (len(index), 3) or not np.isfinite(xyz).all() or len(index) == 0
            or (np.diff(index) <= 0).any() or index[0] < 0 or index[-1] >= source['raw_points']
            or hashlib.sha256(index.astype('<i8').tobytes()).hexdigest() != cloud_receipt['source_index_sha256']):
        raise ValueError('Geometry cloud original indices are invalid')
    with np.load(labels_path, allow_pickle=False) as data:
        original_index = data['source_index']
        if (original_index.shape != (source['raw_points'],) or not np.array_equal(original_index[index], index)
                or tuple(map(str, data['class_names'])) != POINT_CLASSES):
            raise ValueError('PointNeXt labels are not aligned to source vertices')
        labels = data['labels'][index]
        confidence = data['confidence'][index]
    if (labels.shape != index.shape or confidence.shape != index.shape
            or ((labels < 0) | (labels >= len(POINT_CLASSES))).any()
            or not np.isfinite(confidence).all() or ((confidence < 0) | (confidence > 1)).any()):
        raise ValueError('Invalid sampled PointNeXt labels or confidence')
    transform = report['geometry']['transform']
    rotation = np.asarray(transform['rotation_world_to_aligned'], dtype=float)
    origin = np.asarray(transform['origin_aligned'], dtype=float)
    if (rotation.shape != (3, 3) or origin.shape != (3,) or not np.isfinite(origin).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.e-6)):
        raise ValueError('Invalid world-to-FDS transform')
    return xyz @ rotation - origin, index, labels, confidence


def _parts(group, boxes):
    indices = group.get('part_indices', group.get('indices', group.get('box_indices', [])))
    for index in indices:
        if not isinstance(index, int) or not 0 <= index < len(boxes):
            raise ValueError(f'Invalid part index for {group["id"]}')
        part = boxes[index]
        role = str(part.get('role', '')).lower()
        source = str(part.get('source', '')).lower()
        if (group.get('user_added') or part.get('user_added')
                or any(token in role for token in NON_EVIDENCE)
                or source.startswith(('manual', 'user_'))):
            continue
        xb = np.asarray(part['xb'], dtype=float).reshape(3, 2)
        if not np.isfinite(xb).all() or (xb[:, 1] <= xb[:, 0]).any():
            raise ValueError(f'Invalid part bounds for {group["id"]}')
        yield xb


def _surface_distance(xyz, parts, tol):
    nearest = np.full(len(xyz), np.inf)
    for xb in parts:
        lo, hi = xb.T
        feasible = np.flatnonzero(((xyz >= lo - tol) & (xyz <= hi + tol)).all(axis=1))
        if not len(feasible):
            continue
        points = xyz[feasible]
        outside = np.maximum(np.maximum(lo - points, points - hi), 0.)
        distance = np.linalg.norm(outside, axis=1)
        inside = distance == 0.
        distance[inside] = np.minimum(points[inside] - lo, hi - points[inside]).min(axis=1)
        nearest[feasible] = np.minimum(nearest[feasible], distance)
    return nearest


def _descriptor(points, labels, confidence):
    centered = points - np.median(points, axis=0)
    # Horizontal PCA eliminates absolute room heading and translation.
    covariance = np.cov(centered[:, :2], rowvar=False)
    _, axes = np.linalg.eigh(covariance)
    rotated = np.column_stack((centered[:, :2] @ axes, centered[:, 2]))
    measures = np.diff(np.quantile(rotated, [.05, .95], axis=0), axis=0)[0]
    width_depth = sorted(measures[:2])
    dims = np.clip([*width_depth, measures[2]], .025, 12.)
    size = (np.log(dims) - np.log(.025)) / np.log(12. / .025)
    hist = np.bincount(labels, minlength=len(POINT_CLASSES)) / len(labels)
    # These are aggregate predictive descriptors. No training row is treated
    # as multiple independent examples and no source label is rewritten.
    return {'size': size.round(7).tolist(), 'label_histogram': hist.round(7).tolist(),
            'mean_point_confidence': round(float(confidence.mean()), 7)}


def _evidence(report, groups, wanted):
    boxes = report['geometry']['boxes']
    xyz, index, labels, confidence = _verified_points(report)
    raw = report['geometry'].get('cell', .1)
    cell = float(raw if isinstance(raw, (int, float)) else max(raw))
    tolerance = min(.15, max(.045, cell * .7))
    best = np.full(len(xyz), np.inf)
    second = np.full(len(xyz), np.inf)
    owner = np.full(len(xyz), -1, dtype=np.int32)
    candidate_counts = {}

    for group_idx, group in enumerate(groups):
        parts = list(_parts(group, boxes))
        if not parts:
            continue
        distance = _surface_distance(xyz, parts, tolerance)
        possible = distance <= tolerance
        if _normalize(group['kind']) in FURNITURE:
            possible &= xyz[:, 2] >= .04
        if group['id'] in wanted:
            candidate_counts[group['id']] = int(possible.sum())
        distance[~possible] = np.inf
        improves = distance < best
        second = np.where(improves, best, np.minimum(second, distance))
        best[improves] = distance[improves]
        owner[improves] = group_idx

    evidence, skipped = {}, {}
    for group_idx, group in enumerate(groups):
        identity = group['id']
        if identity not in wanted:
            continue
        rows = np.flatnonzero((owner == group_idx) & (second > best + .012))
        count = candidate_counts.get(identity, 0)
        if len(rows) < MIN_POINTS:
            skipped[identity] = '点云中可归属该物体的实测点不足'
            continue
        if len(rows) / count < .45:
            skipped[identity] = '附近点与其他物体的归属重叠，未用作分类样本'
            continue
        source_indices = index[rows].astype('<i8')
        index_hash = hashlib.sha256(source_indices.tobytes()).hexdigest()
        stored = source_indices[np.linspace(0, len(rows) - 1, min(4096, len(rows)), dtype=int)]
        evidence[identity] = {'feature': _descriptor(xyz[rows], labels[rows], confidence[rows]),
                              'points': len(rows), 'candidate_points': count,
                              'source_index_sha256': index_hash, 'source_index_sample': stored.tolist()}
    return evidence, skipped


def _load(path):
    if not path.exists():
        return {'schema': SCHEMA, 'samples': []}
    model = json.loads(path.read_bytes())
    if model.get('schema') != SCHEMA or not isinstance(model.get('samples'), list):
        raise ValueError('Unrecognized feedback classifier file')
    return model


@contextmanager
def _exclusive(path):
    """Release the advisory lock automatically even if the process stops."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _publish(path, model):
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.tmp')
    try:
        temporary.write_text(json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def update(report, groups, label_changes, *, model_path=None):
    """Fit the exemplar classifier to confirmed labels bound to source vertices."""
    path = Path(model_path) if model_path else MODEL
    by_id = {group['id']: group for group in groups}
    supplied = {identity: str(kind) for identity, kind in label_changes.items() if identity in by_id}
    changed = {identity: kind for identity, kind in supplied.items()
               if _normalize(by_id[identity]['kind']) != _normalize(kind)}
    reverted = set(supplied).difference(changed)
    receipt = {'model_path': str(path), 'classifier': 'CPU object-level exemplar classifier',
               'backbone_retrained': False, 'confirmed_changes': len(changed),
               'accepted': [], 'skipped': {}, 'reverted': [], 'model_updated': False}
    if not changed and not (reverted and path.is_file()):
        return receipt
    evidence = {}
    if changed:
        try:
            evidence, receipt['skipped'] = _evidence(report, groups, changed)
        except (OSError, KeyError, ValueError, IndexError) as exc:
            receipt['skipped'] = {identity: f'无法验证源点云样本：{exc}' for identity in changed}
    if not evidence and not (reverted and path.is_file()):
        return receipt
    now = datetime.now(timezone.utc).isoformat()
    with _exclusive(path):
        model = _load(path)
        source_hash = report['source']['sha256']
        pred_hash = report['prediction']['prediction_labels_sha256']
        checkpoint_hash = report['prediction']['checkpoint_sha256']
        for sample in model['samples']:
            if (sample['source_sha256'] == source_hash and sample['prediction_sha256'] == pred_hash
                    and sample['checkpoint_sha256'] == checkpoint_hash and sample['object_id'] in reverted
                    and _normalize(sample['old_kind']) == _normalize(supplied[sample['object_id']])):
                receipt['reverted'].append(sample['object_id'])
        model['samples'] = [sample for sample in model['samples']
                            if not (sample['source_sha256'] == source_hash and sample['prediction_sha256'] == pred_hash
                                    and sample['checkpoint_sha256'] == checkpoint_hash
                                    and sample['object_id'] in receipt['reverted'])]
        for identity, item in evidence.items():
            kind = changed[identity]
            original = by_id[identity]['kind']
            # Replace a previous confirmed label for the exact same observed
            # group. Repeated clicks never become independent exemplars.
            model['samples'] = [sample for sample in model['samples']
                                if (sample['source_sha256'], sample['source_index_sha256'])
                                != (source_hash, item['source_index_sha256'])]
            model['samples'].append({'source_sha256': source_hash, 'prediction_sha256': pred_hash,
                                     'checkpoint_sha256': checkpoint_hash, 'object_id': identity,
                                     'old_kind': original, 'kind': kind, 'confirmed_utc': now, **item})
            receipt['accepted'].append({'id': identity, 'old_kind': original, 'kind': kind,
                                        'points': item['points'], 'source_index_sha256': item['source_index_sha256']})
        if receipt['accepted'] or receipt['reverted']:
            model.update(updated_utc=now, method='nearest labelled exemplars; independent-source consensus')
            _publish(path, model)
            receipt['model_updated'] = True
            receipt['model_sha256'] = _sha(path)
        receipt['sample_count'] = len(model['samples'])
        receipt['distinct_training_clouds'] = len({sample['source_sha256'] for sample in model['samples']})
    return receipt


def _distance(a, b):
    dimensions = np.linalg.norm(np.subtract(a['size'], b['size'])) / np.sqrt(3)
    semantic = np.abs(np.subtract(a['label_histogram'], b['label_histogram'])).sum() / 2
    confidence = abs(a['mean_point_confidence'] - b['mean_point_confidence'])
    return float(.53 * dimensions + .42 * semantic + .05 * confidence)


def _classify(feature, examples):
    """Nearest distance per scene avoids inflating votes with one scan."""
    distances = {}
    for sample in examples:
        scene = sample['source_sha256']
        label = sample['kind']
        members = distances.setdefault(label, {})
        distance = _distance(feature, sample['feature'])
        members[scene] = min(distance, members.get(scene, float('inf')))
    ranked = sorted((np.mean(sorted(scenes.values())[:MAX_EXAMPLES]), kind, len(scenes))
                    for kind, scenes in distances.items())
    if not ranked:
        return None
    distance, kind, count = ranked[0]
    close = sum(d <= MAX_DISTANCE for d in distances[kind].values())
    if count < MIN_INDEPENDENT_SCANS or close < MIN_INDEPENDENT_SCANS or distance > MAX_DISTANCE:
        return None
    if len(ranked) > 1 and ranked[1][0] - distance < MIN_MARGIN:
        return None
    return kind, float(distance), close


def suggest(report, groups, *, model_path=None, exclude_source=False):
    """Replay exact labels and predict only for sufficiently similar later scans."""
    path = Path(model_path) if model_path else MODEL
    receipt = {'model_path': str(path), 'suggestions': [], 'sample_count': 0,
               'minimum_independent_clouds': MIN_INDEPENDENT_SCANS, 'backbone_retrained': False}
    try:
        model = _load(path)
        cloud_hash = report['source']['sha256']
        pred_hash = report['prediction']['prediction_labels_sha256']
        checkpoint_hash = report['prediction']['checkpoint_sha256']
        samples = [sample for sample in model['samples'] if sample['checkpoint_sha256'] == checkpoint_hash
                   and (not exclude_source or sample['source_sha256'] != cloud_hash)]
        receipt['sample_count'] = len(samples)
        original_kinds = {_normalize(sample['old_kind']) for sample in samples}
        wanted = [group['id'] for group in groups if _normalize(group['kind']) in original_kinds]
        if not wanted:
            return receipt
        evidence, receipt['skipped'] = _evidence(report, groups, wanted)
        for group in groups:
            identity, old_kind = group['id'], group['kind']
            if identity not in evidence:
                continue
            item = evidence[identity]
            matching_kind = [sample for sample in samples if _normalize(sample['old_kind']) == _normalize(old_kind)]
            exact = next((sample for sample in reversed(matching_kind)
                          if sample['source_sha256'] == cloud_hash and sample['prediction_sha256'] == pred_hash
                          and sample['source_index_sha256'] == item['source_index_sha256']), None)
            if exact:
                receipt['suggestions'].append({'id': identity, 'old_kind': old_kind, 'kind': exact['kind'],
                                               'method': 'confirmed_same_source_object', 'points': item['points']})
                continue
            if _normalize(old_kind) not in FURNITURE:
                continue
            answer = _classify(item['feature'], [sample for sample in matching_kind
                               if sample['source_sha256'] != cloud_hash and _normalize(sample['kind']) in FURNITURE])
            if answer:
                new_kind, distance, scenes = answer
                receipt['suggestions'].append({'id': identity, 'old_kind': old_kind, 'kind': new_kind,
                                               'method': 'learned_cross_source_object_classification',
                                               'descriptor_distance': distance, 'independent_training_clouds': scenes,
                                               'points': item['points']})
    except (OSError, KeyError, ValueError, IndexError) as exc:
        receipt['error'] = str(exc)
    return receipt


def _chair_planes(parts, *, require_back=True):
    surfaces = {}
    for part in parts:
        role = part.get('role')
        if role not in {'manual_seat', 'manual_back'}:
            continue
        bounds = np.asarray(part['xb'], dtype=float).reshape(3, 2)
        if not np.isfinite(bounds).all() or (np.diff(bounds, axis=1) <= 0).any():
            raise ValueError('椅子模板部件的坐标无效')
        surfaces[role] = bounds
    if 'manual_seat' not in surfaces or (require_back and 'manual_back' not in surfaces):
        raise ValueError('缺少用于核对的座面或靠背几何')
    return surfaces['manual_seat'], surfaces['manual_back'] if require_back else None


def _same_chair_seat(seat, groups, boxes, cell):
    """Compare seat footprints, not centers, so neighbouring chairs stay separate."""
    for group in groups:
        if _normalize(group['kind']) not in {'chair', 'stool'} or group.get('user_added'):
            continue
        for i in group.get('part_indices', []):
            part = boxes[i]
            if 'seat' not in str(part.get('role', '')).lower() or part.get('user_added'):
                continue
            other = np.asarray(part['xb'], dtype=float).reshape(3, 2)
            if abs(seat[2, 1] - other[2, 1]) > max(.13, cell):
                continue
            overlap = np.prod(np.maximum(0, np.minimum(seat[:2, 1], other[:2, 1])
                                            - np.maximum(seat[:2, 0], other[:2, 0])))
            seat_area = np.prod(seat[:2, 1] - seat[:2, 0])
            other_area = np.prod(other[:2, 1] - other[:2, 0])
            if overlap >= .45 * min(seat_area, other_area) and overlap >= .32 * max(seat_area, other_area):
                return group['id']
    return None


def _plane_support(points, bounds, axes, distance, tolerance):
    lo, hi = bounds[list(axes)].T
    # Avoid attributing neighbouring surfaces outside the fitted footprint.
    within = ((points[:, axes] >= lo) & (points[:, axes] <= hi)).all(1)
    return within & (distance <= tolerance)


def _plane_coverage(points, bounds, axes):
    if not len(points):
        return 0
    lo, hi = bounds[list(axes)].T
    bins = np.clip(np.floor(3 * (points[:, axes] - lo) / (hi - lo)), 0, 2).astype(int)
    return len(np.unique(bins, axis=0))


def _addition_evidence(points, source_index, labels, confidence, existing_parts, seat, back, cell):
    tolerance = min(.095, max(.055, cell * .65))
    region = seat if back is None else np.column_stack((np.minimum(seat[:, 0], back[:, 0]),
                                                        np.maximum(seat[:, 1], back[:, 1])))
    lower, upper = region[:, 0] - tolerance, region[:, 1] + tolerance
    local = np.flatnonzero(((points >= lower) & (points <= upper)).all(1))
    xyz = points[local]
    seat_distance = np.abs(xyz[:, 2] - seat[2, 1])
    near_seat = _plane_support(xyz, seat, (0, 1), seat_distance, tolerance)
    distance = np.where(near_seat, seat_distance, np.inf)
    near_back = np.zeros(len(xyz), dtype=bool)
    if back is not None:
        normal = int(np.argmin(back[:2, 1] - back[:2, 0]))
        back_axes = (1 - normal, 2)
        back_distance = np.min(np.abs(xyz[:, normal, None] - back[normal]), axis=1)
        near_back = (_plane_support(xyz, back, back_axes, back_distance, tolerance)
                     & (xyz[:, 2] >= seat[2, 1] + .07))
        distance = np.minimum(distance, np.where(near_back, back_distance, np.inf))
    near = near_seat | near_back
    existing_distance = _surface_distance(xyz, existing_parts, tolerance + .02)
    unclaimed = near & (existing_distance > distance + .015)
    chair_rows = unclaimed & (labels[local] == POINT_CLASSES.index('chair')) & (confidence[local] >= .45)
    count = int(chair_rows.sum())
    available = int(unclaimed.sum())
    fraction = count / available if available else 0.
    seat_rows = chair_rows & near_seat
    back_rows = chair_rows & near_back
    seat_bins = _plane_coverage(xyz[seat_rows], seat, (0, 1))
    back_bins = _plane_coverage(xyz[back_rows], back, back_axes) if back is not None else 0
    indices = source_index[local[chair_rows]].astype('<i8')
    sample = indices[np.linspace(0, count - 1, min(4096, count), dtype=int)]
    evidence = {'near_template_points': int(near.sum()),
                'near_existing_surfaces_points': int((near & ~unclaimed).sum()),
                'unclaimed_template_points': available,
                'unclaimed_chair_points': count, 'chair_label_fraction': round(fraction, 6),
                'seat_points': int(seat_rows.sum()), 'seat_coverage_cells': seat_bins,
                'back_points': int(back_rows.sum()), 'back_coverage_cells': back_bins,
                'source_index_sha256': hashlib.sha256(indices.tobytes()).hexdigest() if count else None,
                'source_index_sample': sample.tolist()}
    strong = (back is not None and count >= MIN_POINTS and fraction >= .55 and evidence['seat_points'] >= 12
              and evidence['back_points'] >= 6 and seat_bins >= 3 and back_bins >= 2)
    return evidence, strong


def audit_additions(report, groups, chairs, *, parts_by_id=None):
    """Audit missed-chair feedback against source vertices without learning from templates."""
    receipt = {'chair_audits': [], 'candidate_count': 0, 'training_model_updated': False}
    pending = []
    for chair in chairs:
        reason = chair.get('reason', 'scenario_addition')
        template = chair.get('template', 'chair')
        result = {'id': chair['id'], 'reason': reason, 'template': template, 'accepted_training_sample': False}
        receipt['chair_audits'].append(result)
        if reason == 'scenario_addition':
            result.update(status='scenario_addition', note='布置新增，只用于当前几何')
        elif reason not in {'missed_detection', 'count_low'}:
            result.update(status='insufficient_evidence', note='新增原因待确认，暂作为人工摆放')
        else:
            pending.append(result)
    if not pending:
        return receipt

    boxes = report['geometry']['boxes']
    raw_cell = report['geometry'].get('cell', .1)
    cell = float(raw_cell if isinstance(raw_cell, (int, float)) else max(raw_cell))
    unresolved = []
    for row in pending:
        try:
            seat, back = _chair_planes((parts_by_id or {}).get(row['id'], []), require_back=row['template'] != 'stool')
            existing = _same_chair_seat(seat, groups, boxes, cell)
        except (KeyError, ValueError, IndexError) as exc:
            row.update(status='insufficient_evidence', note=f'无法核对椅子部件：{exc}')
            continue
        if existing:
            row.update(status='existing_detection', existing_group_id=existing,
                       note='此处与已识别椅子的位置和座面重合，先核对是否重复')
        else:
            unresolved.append((row, seat, back))
    if not unresolved:
        return receipt

    try:
        points, source_index, labels, confidence = _verified_points(report)
        existing_parts = [part for group in groups for part in _parts(group, boxes)]
    except (OSError, KeyError, ValueError, IndexError) as exc:
        for row, _, _ in unresolved:
            row.update(status='insufficient_evidence', note=f'无法验证原始点云对应关系：{exc}')
        return receipt

    receipt['source_sha256'] = report['source']['sha256']
    receipt['prediction_sha256'] = report['prediction']['prediction_labels_sha256']
    receipt['checkpoint_sha256'] = report['prediction']['checkpoint_sha256']
    for row, seat, back in unresolved:
        evidence, strong = _addition_evidence(points, source_index, labels, confidence,
                                               existing_parts, seat, back, cell)
        row['evidence'] = evidence
        if strong:
            row.update(status='candidate_miss_for_review',
                       note='原始点云有尚未归到现有物体的椅子点，座面和靠背均有支持；人工核对点范围后可做漏检标注')
            receipt['candidate_count'] += 1
        elif back is None:
            row.update(status='insufficient_evidence',
                       note=f"无靠背凳座面范围内有 {evidence['seat_points']} 个尚未归属的座椅类别点；"
                            '仅凭水平座面无法区分凳子与邻近平台，需人工对照点云确认')
        else:
            row.update(status='insufficient_evidence',
                       note='座面或靠背的独立点云证据不足，可能被遮挡或模板位置不匹配，暂保留为人工摆放')
    return receipt

"""Learn missing-seat proposals from explicit, verified point-cloud annotations."""
from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from review_learning import (POINT_CLASSES, ROOT, _exclusive, _parts, _publish,
                             _same_chair_seat, _sha, _surface_distance, _verified_points)
from seat_spec import dimensions


MODEL = ROOT / 'model' / 'review' / 'misses.json'
SCHEMA = 'confirmed_missing_seat_v1'
CHAIR = POINT_CLASSES.index('chair')
STRUCTURAL = {POINT_CLASSES.index(x) for x in ('floor', 'ceiling', 'wall', 'beam', 'column')}
ACTIVE_REASONS = {'missed_detection', 'count_low'}
ADVISORY_DISTANCE = .32
AUTO_DISTANCE = .22


def _model(path):
    if not path.exists():
        return {'schema': SCHEMA, 'samples': []}
    saved = json.loads(path.read_bytes())
    if saved.get('schema') != SCHEMA or not isinstance(saved.get('samples'), list):
        raise ValueError('无法识别漏检学习文件的版本。')
    return saved


def _identity(report):
    return {'source_sha256': report['source']['sha256'],
            'prediction_sha256': report['prediction']['prediction_labels_sha256'],
            'checkpoint_sha256': report['prediction']['checkpoint_sha256']}


def _scene(report, groups):
    xyz, vertex, labels, confidence = _verified_points(report)
    boxes = report['geometry']['boxes']
    floors = [np.asarray(b['xb']).reshape(3, 2) for b in boxes if b['kind'] == 'floor']
    claimed = [p for group in groups for p in _parts(group, boxes)]
    return xyz, vertex, labels, confidence, boxes, floors, claimed, float(report['geometry']['cell'])


def _local_xy(xy, pose):
    d = xy - [pose['x'], pose['y']]
    turn = int(pose.get('yaw_deg', 0)) // 90
    if turn == 1:
        return np.column_stack((d[:, 1], -d[:, 0]))
    if turn == 2:
        return -d
    if turn == 3:
        return np.column_stack((-d[:, 1], d[:, 0]))
    return d


def _seat_box(pose, spec):
    size = np.array([spec['width_m'], spec['depth_m']])
    if int(pose.get('yaw_deg', 0)) % 180:
        size = size[::-1]
    xy = np.asarray([pose['x'], pose['y']])
    top = pose['z'] + spec['seat_height_m']
    return np.vstack((np.column_stack((xy - size / 2, xy + size / 2)), [top - .06, top]))


def _coverage(values, size):
    if not len(values):
        return 0
    bins = np.clip(np.floor(3 * (values / size + .5)), 0, 2).astype(int)
    return len(np.unique(bins, axis=0))


def _measure(scene, pose, spec, *, return_seat_indices=False):
    xyz, vertex, labels, certainty, _, _, claimed, cell = scene
    size = np.array([spec['width_m'], spec['depth_m']])
    top = spec['seat_height_m']
    height = spec['total_height_m']
    body = _seat_box(pose, spec)
    body[2] = [pose['z'], pose['z'] + height]
    tolerance = max(.05, min(.09, .65 * cell))
    mask = ((xyz >= body[:, 0] - tolerance) & (xyz <= body[:, 1] + tolerance)).all(axis=1)
    ids = np.flatnonzero(mask)
    if not len(ids):
        return None
    points = xyz[ids]
    xy = _local_xy(points[:, :2], pose)
    h = points[:, 2] - pose['z']
    # Exclude already explained surfaces, such as the worktop just behind a seat.
    free = _surface_distance(points, claimed, .065) > .04
    indoor = ~np.isin(labels[ids], tuple(STRUCTURAL))
    foot = (np.abs(xy) <= size / 2 + tolerance).all(axis=1)
    dis = np.abs(h - top)
    seat = free & indoor & foot & (dis <= tolerance)
    lower = free & indoor & foot & (h >= .07) & (h <= top - max(.09, tolerance))
    upper = (free & indoor & foot & (xy[:, 1] >= size[1] * .24)
             & (h >= top + .08) & (h <= height + tolerance))
    seat_count, leg_count, back_count = (int(m.sum()) for m in (seat, lower, upper))
    seat_bins, leg_bins = _coverage(xy[seat], size), _coverage(xy[lower], size)
    if seat_count < 24 or seat_bins < 3 or leg_count < 10:
        return None
    leg_span = float(np.ptp(h[lower]))
    if leg_span < max(.11, .28 * top):
        return None
    if spec['template'] == 'chair':
        if back_count < 9 or np.ptp(h[upper]) < .08 or np.ptp(xy[upper, 0]) < .16 * size[0]:
            return None
    semantic = (labels[ids] == CHAIR) & (certainty[ids] >= .30)
    semantic_fraction = float(semantic[seat].mean())
    core = seat | lower | (upper if spec['template'] == 'chair' else False)
    chosen = np.sort(vertex[ids[core]]).astype('<i8')
    stats = {'seat_points': seat_count, 'seat_cells': seat_bins, 'stand_points': leg_count,
             'stand_cells': leg_bins, 'stand_height_span_m': round(leg_span, 6),
             'back_points': back_count if spec['template'] == 'chair' else 0,
             'back_height_p98_m': (round(float(np.quantile(h[upper], .98)), 6)
                                   if spec['template'] == 'chair' else None),
             'seat_chair_fraction': round(semantic_fraction, 6),
             'source_index_sha256': hashlib.sha256(chosen.tobytes()).hexdigest(),
             'source_index_sample': chosen[np.linspace(0, len(chosen) - 1, min(192, len(chosen)), dtype=int)].tolist()}
    # Coverage and relative vertical support are less scan-density-dependent than raw counts.
    stats['descriptor'] = [round(v, 5) for v in (seat_bins / 9, leg_bins / 9, min(1., leg_span / top),
                                                 semantic_fraction, min(1., back_count / max(12, seat_count))
                                                 if spec['template'] == 'chair' else 0.)]
    if return_seat_indices:
        stats['seat_indices'] = vertex[ids[seat]]
    return stats


def _standing_on_floor(pose, floors, spec):
    body = _seat_box(pose, spec)
    same_level = [floor[:2] for floor in floors if abs(float(floor[2, 1]) - pose['z']) < 1e-5]
    inner = body[:2] + [.045, -.045]
    return all(any((floor[:, 0] <= corner).all() and (floor[:, 1] >= corner).all()
                   for floor in same_level)
               for corner in ([a, b] for a in inner[0] for b in inner[1]))


def _confirmed(p):
    return (p.get('confirmed_miss') is True and not p.get('replaces')
            and p.get('origin') not in {'learned', 'learned_miss'} and p.get('reason') in ACTIVE_REASONS)


def update(report, groups, placements, audit, *, previous=(), model_path=None):
    """Update explicitly confirmed examples and remove an undone label from this scan."""
    path = Path(model_path) if model_path else MODEL
    notes = {row['id']: row for row in audit.get('chair_audits', [])}
    receipt = {'model_path': str(path), 'accepted': [], 'skipped': {}, 'reverted': [], 'sample_count': 0,
               'model_updated': False, 'backbone_retrained': False}
    pending = [p for p in placements if _confirmed(p)]
    removed = {p['id'] for p in previous if _confirmed(p)} - {p['id'] for p in pending}
    if not pending and not (removed and path.is_file()):
        return receipt
    try:
        key = _identity(report)
        scene = _scene(report, groups) if pending else None
        rows = []
        for pose in pending:
            oid = pose['id']
            try:
                spec = dimensions(pose)
                if notes.get(oid, {}).get('status') == 'existing_detection' or _same_chair_seat(
                    _seat_box(pose, spec), groups, scene[4], scene[7]):
                    raise ValueError('与已建模的座椅重合。')
                if not _standing_on_floor(pose, scene[5], spec):
                    raise ValueError('点选位置没有与座椅尺寸匹配的地面。')
                observed = _measure(scene, pose, spec)
                if not observed:
                    raise ValueError('缺少未被其他物体解释的座面、下部支撑或靠背点。')
                rows.append({**key, 'id': oid, 'dimensions': spec, 'evidence': observed})
            except (ValueError, KeyError, TypeError) as error:
                receipt['skipped'][oid] = str(error)
        with _exclusive(path):
            model = _model(path)
            current_ids = {r['id'] for r in rows}
            point_sets = {r['evidence']['source_index_sha256'] for r in rows}
            affected = [r for r in model['samples'] if r['source_sha256'] == key['source_sha256']
                        and r['checkpoint_sha256'] == key['checkpoint_sha256']
                        and (r['id'] in current_ids | removed or r['evidence']['source_index_sha256'] in point_sets)]
            # Keep only one vote per sampled vertex set within the same scan.
            unique = {r['evidence']['source_index_sha256']: r for r in rows}
            rows = sorted(unique.values(), key=lambda r: r['id'])
            other = [r for r in model['samples'] if r not in affected]
            if rows != sorted(affected, key=lambda r: r['id']):
                model.update(samples=other + rows, updated_utc=datetime.now(timezone.utc).isoformat())
                _publish(path, model)
                receipt['model_updated'] = True
                receipt['model_sha256'] = _sha(path)
            receipt['accepted'] = [r['id'] for r in rows]
            receipt['reverted'] = [r['id'] for r in affected if r['id'] in removed]
            receipt['sample_count'] = len(other) + len(rows)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        receipt['error'] = str(error)
    return receipt


def _components(points, step):
    if not len(points):
        return
    keys, reverse, counts = np.unique(np.floor(points[:, :2] / step).astype(int), axis=0,
                                      return_inverse=True, return_counts=True)
    active = {tuple(key): i for i, key in enumerate(keys) if counts[i] >= 2}
    while active:
        start, index = active.popitem()
        queue, members = [start], [index]
        while queue:
            i, j = queue.pop()
            for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1),
                         (i - 1, j - 1), (i + 1, j - 1), (i - 1, j + 1), (i + 1, j + 1)):
                index = active.pop((a, b), None)
                if index is not None:
                    queue.append((a, b))
                    members.append(index)
        if len(members) >= 4 and sum(counts[members]) >= 24:
            yield points[np.isin(reverse, members)]


def _distance(observed, sample):
    delta = np.abs(np.subtract(observed['descriptor'], sample['descriptor']))
    return float(np.average(delta, weights=(.28, .12, .20, .28, .12)))


def _search(scene, groups, examples):
    xyz, _, labels, confidence, boxes, floors, _, cell = scene
    # Start from semantic seed points, then use raw non-structural points to verify geometry.
    mask = (labels == CHAIR) & (confidence >= .35)
    seeds = xyz[mask]
    if not len(seeds):
        return []
    available = np.ones(len(seeds), dtype=bool)
    for group in groups:
        if group['kind'] != 'chair':
            continue
        for i in group.get('part_indices', []):
            part = boxes[i]
            if 'seat' not in part.get('role', ''):
                continue
            xb = np.asarray(part['xb']).reshape(3, 2)
            margin = np.array([.035, .035, .10])
            available &= ~((seeds >= xb[:, 0] - margin) & (seeds <= xb[:, 1] + margin)).all(axis=1)
    seeds = seeds[available]
    levels = sorted({round(floor[2, 1], 6) for floor in floors})
    result = []
    types = sorted({e['dimensions']['template'] for e in examples})
    # Index only by physical height and seat type. Training-room coordinates are never used.
    for floor_z in levels:
        height = seeds[:, 2] - floor_z
        for template in types:
            pool = [e for e in examples if e['dimensions']['template'] == template]
            # Backless seats can have a height different from learned examples.
            # Check nearby real height bands against the actual standing points.
            offsets = (-2, -1, 0, 1, 2) if template == 'stool' else (0,)
            bands = sorted({round(e['dimensions']['seat_height_m'] / .05) + offset
                            for e in pool for offset in offsets})
            for band in bands:
                target = band * .05
                band_points = seeds[np.abs(height - target) <= max(.055, cell * .62)]
                for component in _components(band_points, max(.055, min(.08, cell * .7))):
                    low, high = np.quantile(component[:, :2], [.05, .95], axis=0)
                    raw_xy = high - low
                    if min(raw_xy) < .12 or max(raw_xy) > 1.32:
                        continue
                    core = pool if len(pool) < 15 else sorted(pool, key=lambda e: abs(
                        e['dimensions']['seat_height_m'] - target))[:15]
                    representative = {tuple(e['dimensions'].values()): e['dimensions'] for e in core}
                    best = None
                    for spec in representative.values():
                        if abs(spec['seat_height_m'] - target) > .12:
                            continue
                        real_seat = float(np.median(component[:, 2])) - floor_z
                        real_seat = max(.20, min(1.20, round(real_seat, 3)))
                        rise = spec['total_height_m'] - spec['seat_height_m']
                        expected_short, expected_long = sorted((spec['width_m'], spec['depth_m']))
                        measured_short, measured_long = sorted(raw_xy)
                        if not (.48 <= measured_short / expected_short <= 1.30
                                and .48 <= measured_long / expected_long <= 1.30):
                            continue
                        for turn in (0, 90, 180, 270):
                            pose = {'x': round(float((low[0] + high[0]) / 2), 5),
                                    'y': round(float((low[1] + high[1]) / 2), 5),
                                    'z': floor_z, 'yaw_deg': turn, 'template': template,
                                    'width_m': spec['width_m'], 'depth_m': spec['depth_m'],
                                    'seat_height_m': real_seat,
                                    'total_height_m': round(min(1.8, real_seat + rise), 3),
                                    'reason': 'missed_detection', 'origin': 'learned_miss'}
                            if not _standing_on_floor(pose, floors, pose) or _same_chair_seat(
                                    _seat_box(pose, pose), groups, boxes, cell):
                                continue
                            observed = _measure(scene, pose, pose)
                            if not observed or observed['seat_chair_fraction'] < .40:
                                continue
                            by_scan = {}
                            for e in pool:
                                prior = e['dimensions']
                                if any(abs(math.log(prior[name] / pose[name])) > math.log(1.35)
                                       for name in ('width_m', 'depth_m', 'seat_height_m')):
                                    continue
                                distance = _distance(observed, e['evidence'])
                                scan = e['source_sha256']
                                by_scan[scan] = min(by_scan.get(scan, 1.), distance)
                            close = sorted(d for d in by_scan.values() if d <= ADVISORY_DISTANCE)
                            if not close:
                                continue
                            strong = sum(d <= AUTO_DISTANCE for d in close)
                            auto = (strong >= 2 and observed['seat_cells'] >= 5
                                    and observed['seat_chair_fraction'] >= .55)
                            row = {'placement': pose, 'eligible_auto': auto, 'independent_training_clouds': len(close),
                                   'matched_distance': round(close[0], 6), 'evidence': observed}
                            score = (auto, strong, -close[0], observed['back_points'])
                            if best is None or score > best[0]:
                                best = score, row
                    if best:
                        chosen = best[1]
                        pose = chosen['placement']
                        back_height = chosen['evidence']['back_height_p98_m']
                        if back_height is not None and back_height >= pose['seat_height_m'] + .15:
                            height = round(min(pose['total_height_m'], back_height), 3)
                            if height < pose['total_height_m']:
                                chosen['donor_total_height_m'] = pose['total_height_m']
                                pose['total_height_m'] = height
                        result.append(chosen)
    kept = []
    for row in sorted(result, key=lambda r: (not r['eligible_auto'], r['matched_distance'])):
        pose = row['placement']
        if any(math.hypot(pose['x'] - q['placement']['x'], pose['y'] - q['placement']['y']) < .30
               and abs(pose['z'] - q['placement']['z']) < .20 for q in kept):
            continue
        kept.append(row)
        if len(kept) >= 16:
            break
    return kept


def suggest(report, groups, *, model_path=None):
    """Search another, distinct scan for measured and still-unmodelled seats."""
    path = Path(model_path) if model_path else MODEL
    receipt = {'model_path': str(path), 'suggestions': [], 'sample_count': 0,
               'minimum_independent_clouds': 2, 'backbone_retrained': False}
    if not path.is_file():
        return receipt
    try:
        key = _identity(report)
        examples = [row for row in _model(path)['samples'] if row['checkpoint_sha256'] == key['checkpoint_sha256']
                    and row['source_sha256'] != key['source_sha256']]
        receipt['sample_count'] = len(examples)
        if examples:
            receipt['suggestions'] = _search(_scene(report, groups), groups, examples)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        receipt['error'] = str(error)
    return receipt

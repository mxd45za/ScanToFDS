"""Reuse confirmed full-side openings between scenes with comparable scan evidence."""
from __future__ import annotations

import json
from math import dist, isfinite
from pathlib import Path

from review_learning import ROOT, _exclusive, _publish


MODEL = ROOT / 'model' / 'review' / 'open_boundaries.json'
SCHEMA = 'confirmed_open_boundary_v1'
MATCH_DISTANCE = .38
AUTO_DISTANCE = .25


def _load(path):
    if not path.exists():
        return []
    model = json.loads(path.read_bytes())
    if model.get('schema') != SCHEMA or not isinstance(model.get('samples'), list):
        raise ValueError('无法读取开敞边界反馈。')
    return model['samples']


def _features(wall):
    evidence = wall.get('evidence') or {}
    values = evidence.get('features')
    if not isinstance(values, (list, tuple)) or len(values) != 7:
        return None
    if not all(isinstance(value, (int, float)) and isfinite(value) and 0 <= value <= 1 for value in values):
        return None
    return values


def _same_wall(wall, row):
    return row['id'] == wall['id'] and all(abs(a - b) <= .03 for a, b in zip(row['xb'], wall['xb'], strict=True))


def suggest(scan, source_sha, path=None, *, exclude_source=False):
    samples = _load(Path(path) if path is not None else MODEL)
    suggestions = []
    for wall in scan['wall_ids']:
        local = None if exclude_source else next(
            (row for row in samples if row['source'] == source_sha and _same_wall(wall, row)), None)
        if local:
            if local['open']:
                suggestions.append({'id': wall['id'], 'action': 'remove', 'same_scan': True,
                                    'independent_scans': 0, 'message': '本点云已确认这里是开敞边界。'})
            continue
        evidence = wall.get('evidence') or {}
        features = _features(wall)
        if (features is None or not evidence.get('eligible') or evidence.get('solid_surface')
                or evidence.get('has_glass_or_door')):
            continue
        neighbors = {}
        for row in samples:
            if row['source'] == source_sha or row.get('features') is None:
                continue
            # Match the wall and its interior context. Beyond-plane evidence is specific to the new scan.
            distance = dist(features[:5], row['features'][:5])
            if distance <= MATCH_DISTANCE and distance < neighbors.get(row['source'], (float('inf'),))[0]:
                neighbors[row['source']] = (distance, row['open'])
        if not neighbors or any(not opened for _, opened in neighbors.values()):
            continue
        nearest = min(distance for distance, _ in neighbors.values())
        automatic = bool(evidence.get('strong_open')) and nearest <= AUTO_DISTANCE
        message = (f'与 {len(neighbors)} 个已确认开敞的其他扫描相似。' +
                   ('本扫描也有足够的两侧点云证据。' if automatic else '请结合点云确认这里是否整面开敞。'))
        suggestions.append({'id': wall['id'], 'action': 'remove' if automatic else 'confirm',
                            'same_scan': False, 'independent_scans': len(neighbors),
                            'nearest_distance': round(nearest, 4), 'message': message})
    return suggestions


def update(scan, source_sha, edits, previous, *, applied=(), path=None):
    receipt = {'accepted': [], 'restored': [], 'model_updated': False, 'backbone_retrained': False}
    if not scan:
        return receipt
    confirmed = set(edits.get('open_boundaries', ()))
    previous_confirmed = set(previous.get('open_boundaries', ()))
    restored = (set(previous.get('excluded_walls', ())) - set(edits.get('excluded_walls', ()))) & (
        previous_confirmed | set(applied))
    changed = {key: True for key in confirmed - previous_confirmed}
    changed.update((key, False) for key in restored)
    if not changed:
        return receipt
    walls = {row['id']: row for row in scan['wall_ids']}
    path = Path(path) if path is not None else MODEL
    with _exclusive(path):
        prior = _load(path)
        samples = list(prior)
        for key, opened in sorted(changed.items()):
            wall = walls.get(key)
            if wall is None:
                continue
            row = {'source': source_sha, 'id': key, 'xb': wall['xb'], 'features': _features(wall), 'open': opened}
            samples = [old for old in samples if old['source'] != source_sha or old['id'] != key]
            samples.append(row)
            receipt['accepted' if opened else 'restored'].append(key)
        samples.sort(key=lambda row: (row['source'], row['id']))
        if samples != prior:
            _publish(path, {'schema': SCHEMA, 'samples': samples})
            receipt['model_updated'] = True
    return receipt

"""Learn advisory opening decisions from reviewed, scan-backed candidates."""
from __future__ import annotations

import json
from math import dist, isfinite
from pathlib import Path

from review_learning import ROOT, _exclusive, _publish

MODEL = ROOT / 'model' / 'review' / 'apertures.json'
SCHEMA = 'human_aperture_feedback_v1'
MIN_SCANS = 2
MAX_NEIGHBOR_DISTANCE = .30
ELIGIBLE = {'evidence_candidate', 'glazing', 'surface_candidate', 'existing'}


def _load(path):
    if not path.exists():
        return {'schema': SCHEMA, 'samples': []}
    model = json.loads(path.read_bytes())
    if model.get('schema') != SCHEMA or not isinstance(model.get('samples'), list):
        raise ValueError('无法读取洞口复核模型。')
    return model


def _features(row, walls):
    wall = walls.get(row.get('wall_id'))
    if row.get('status') not in ELIGIBLE or wall is None:
        return None
    along = 1 - row['axis']
    b, span = row['xb'], wall['xb']
    if span[5] <= span[4]:
        return None
    # Typical size plus relative sill height, invariant to translation and XY orientation.
    return [b[2 * along + 1] - b[2 * along], b[5] - b[4], (b[4] - span[4]) / (span[5] - span[4])]


def _same_span(left, right):
    if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
        return False
    if len(left) != 6 or len(right) != 6:
        return False
    if any(not isinstance(value, (int, float)) or not isfinite(value) for value in (*left, *right)):
        return False
    # Match the actual region on this scan, including the wall-normal position.
    # Candidate and wall IDs can change when another wall or candidate is added.
    return all(abs(a - b) <= .101 for a, b in zip(left, right))


def _recognized_openings(scan):
    return [*scan['openings'], *scan.get('rejected_openings', ())]


def restore_confirmed_walls(scan, source_sha, saved, excluded_walls, path=None):
    """Replay an explicit solid-wall decision only at a matching place on its own scan."""
    path = Path(path) if path is not None else MODEL
    samples = [row for row in _load(path)['samples']
               if row['source'] == source_sha and row.get('confirmed_wall') is True]
    walls = {wall['id']: wall for wall in scan['wall_ids']}
    restored = []
    for candidate in _recognized_openings(scan):
        if candidate.get('solid_glazing') or candidate['wall_id'] in excluded_walls or candidate['wall_id'] not in walls:
            continue
        matches = [row for row in saved
                   if row['kind'] == candidate['kind'] and _same_span(row.get('xb'), candidate['xb'])]
        if matches:
            confirmed = all(row.get('confirmed_wall') is True for row in matches)
        else:
            confirmed = any(row['original_kind'] == candidate['kind']
                            and _same_span(row.get('xb'), candidate['xb']) for row in samples)
        if confirmed:
            restored.append({'id': candidate['id'], 'kind': candidate['kind'], 'wall_id': candidate['wall_id'],
                             'xb': candidate['xb'], 'enabled': False, 'confirmed_wall': True})
    return restored


def validate_confirmed_walls(scan, edits):
    accepted = {row['id']: row for row in _recognized_openings(scan)}
    openings = edits.get('openings', [])
    if not isinstance(openings, list):
        raise ValueError('门窗洞需要使用列表。')
    for row in openings:
        if not isinstance(row, dict) or row.get('confirmed_wall') is not True:
            continue
        candidate = accepted.get(row.get('id')) if isinstance(row.get('id'), str) else None
        if (not candidate or candidate.get('solid_glazing')
                or row.get('wall_id') != candidate['wall_id'] or row.get('kind') != candidate['kind']
                or not _same_span(row.get('xb'), candidate['xb'])):
            raise ValueError('只能把当前对应的门窗候选或已有开口确认为实墙。')


def suggest(scan, source_sha, path=None):
    path = Path(path) if path is not None else MODEL
    model = _load(path)
    walls = {wall['id']: wall for wall in scan['wall_ids']}
    suggestions = []
    for candidate in scan['openings']:
        feature = _features(candidate, walls)
        if feature is None:
            continue
        per_scan = {}
        for sample in model['samples']:
            if (sample['source'] == source_sha or sample['status'] != candidate['status']
                    or sample['original_kind'] != candidate['kind']):
                continue
            distance = dist(feature, sample['features'])
            if distance <= MAX_NEIGHBOR_DISTANCE and distance < per_scan.get(sample['source'], (float('inf'),))[0]:
                per_scan[sample['source']] = (distance, sample['kind'], sample['enabled'])
        votes = {vote[1:] for vote in per_scan.values()}
        if len(per_scan) < MIN_SCANS or len(votes) != 1:
            continue
        kind, enabled = votes.pop()
        name = '门洞' if kind == 'door' else '窗洞'
        recommendation = f' {len(per_scan)} 个已复核的其他扫描有相似候选，建议{("保留为" + name) if enabled else "保留实体"}。'
        candidate['detail'] += recommendation
        suggestions.append({'id': candidate['id'], 'kind': kind, 'enabled': enabled, 'independent_scans': len(per_scan)})
    return suggestions


def update(scan, source_sha, edits, previous, path=None, *, initial=False):
    receipt = {'accepted': [], 'skipped': [], 'model_updated': False, 'backbone_retrained': False}
    if not scan or not scan['points']['xyz']:
        return receipt
    records = {row['id']: row for row in edits.get('openings', [])}
    previous_by_id = {row['id']: row for row in previous.get('openings', [])}
    touched = set(records) if initial else {key for key in records.keys() | previous_by_id.keys()
                                           if records.get(key) != previous_by_id.get(key)}
    if not touched:
        return receipt
    walls = {wall['id']: wall for wall in scan['wall_ids']}
    recognized = {row['id']: row for row in _recognized_openings(scan)}
    accepted, revoked = {}, set()
    for key in sorted(touched):
        choice, candidate = records.get(key), recognized.get(key)
        if choice is None:
            revoked.add(key)
            continue
        if choice.get('force') is True:
            revoked.add(key)
            receipt['skipped'].append(key)
            continue
        features = _features(candidate, walls) if candidate else None
        if features is None or choice.get('wall_id') != candidate.get('wall_id') or choice['wall_id'] in edits.get('excluded_walls', []):
            receipt['skipped'].append(key)
            continue
        accepted[key] = {'source': source_sha, 'id': key, 'status': candidate['status'],
                         'original_kind': candidate['kind'], 'features': features,
                         'kind': choice['kind'], 'enabled': choice['enabled']}
        if choice.get('confirmed_wall') is True:
            accepted[key].update(confirmed_wall=True, xb=candidate['xb'])
    if not accepted and not revoked:
        return receipt
    path = Path(path) if path is not None else MODEL
    with _exclusive(path):
        model = _load(path)
        prior = model['samples']
        def replaces_sample(sample):
            if sample['source'] != source_sha:
                return False
            key = sample['id']
            if not sample.get('confirmed_wall'):
                return key in accepted or key in revoked
            if key in revoked:
                before = previous_by_id.get(key) or recognized.get(key) or {}
                if _same_span(sample.get('xb'), before.get('xb')):
                    return True
            return any(sample['original_kind'] == row['original_kind']
                       and _same_span(sample.get('xb'), recognized[identity]['xb'])
                       for identity, row in accepted.items())

        samples = [sample for sample in prior if not replaces_sample(sample)]
        samples.extend(accepted.values())
        samples.sort(key=lambda s: (s['source'], s['id']))
        if samples != prior:
            _publish(path, {**model, 'samples': samples})
            receipt['model_updated'] = True
    receipt['accepted'] = list(accepted)
    return receipt

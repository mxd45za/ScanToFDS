"""Apply portable seat proposals through the same geometry checks as review."""
from __future__ import annotations

from copy import deepcopy
from itertools import product
from math import ceil, hypot

import numpy as np

import miss_learning


SIZE_FIELDS = ('width_m', 'depth_m', 'seat_height_m', 'total_height_m')


def _repair_missed_fit(review, draft, pose, scene, error):
    """Suggest a nearby grid fit while keeping the original measured seat."""
    cell = review.cell
    steps = (0., -.5 * cell, .5 * cell, -cell, cell)
    max_shift = min(cell, .12)
    width, depth = pose['width_m'], pose['depth_m']
    minimum = (2 if pose['template'] == 'stool' else 3) * cell
    sizes = [(value, round(max(minimum, (round(value / cell) - 1) * cell), 6))
             for value in (width, depth)]
    offsets = [(dx, dy) for dx, dy in product(steps, repeat=2) if hypot(dx, dy) <= max_shift + 1e-8]
    yaw = pose['yaw_deg']
    orientations = (yaw, (yaw + 90) % 360, (yaw + 270) % 360, (yaw + 180) % 360)
    trials = sorted(product(offsets, *sizes, orientations), key=lambda item: (
        hypot(*item[0]) + .5 * (abs(item[1] - width) + abs(item[2] - depth))
        + .2 * cell * abs(round(item[1] / cell) - round(item[2] / cell)),
        orientations.index(item[3]),
    ))
    xyz, vertices, labels, confidence, *details = scene
    radius = max(width, depth, minimum) / 2 + max_shift + cell + .10
    lower = pose['z'] - .10
    upper = pose['z'] + pose['total_height_m'] + cell + .10
    nearby = ((abs(xyz[:, 0] - pose['x']) <= radius) & (abs(xyz[:, 1] - pose['y']) <= radius)
              & (xyz[:, 2] >= lower) & (xyz[:, 2] <= upper))
    local = xyz[nearby], vertices[nearby], labels[nearby], confidence[nearby], *details
    original = miss_learning._measure(local, pose, pose, return_seat_indices=True)
    if original is None:
        return None
    seen = set()
    for (dx, dy), proposed_width, proposed_depth, turn in trials:
        trial = {**pose, 'x': round(pose['x'] + dx, 6), 'y': round(pose['y'] + dy, 6),
                 'width_m': proposed_width, 'depth_m': proposed_depth, 'yaw_deg': turn}
        try:
            preview = review.preview(trial)
        except ValueError:
            continue
        actual = preview['actual']
        if max(actual['width_m'], actual['depth_m']) > 1.4 * min(actual['width_m'], actual['depth_m']) + 1e-8:
            continue
        signature = tuple(tuple(row['xb']) for row in preview['boxes'])
        if signature in seen:
            continue
        seen.add(signature)
        x0, x1, y0, y1, _, _ = signature[0]
        snapped = {**trial, **actual, 'x': (x0 + x1) / 2, 'y': (y0 + y1) / 2}
        observed = miss_learning._measure(local, snapped, snapped, return_seat_indices=True)
        if (observed is None or observed['seat_cells'] < max(6, ceil(.75 * original['seat_cells']))
                or observed['seat_chair_fraction'] < max(.55, original['seat_chair_fraction'] - .10)):
            continue
        retained = np.intersect1d(original['seat_indices'], observed['seat_indices'], assume_unique=True).size
        if retained < .90 * len(original['seat_indices']):
            continue
        try:
            review.validate({**draft, 'chairs': [*draft['chairs'], trial]})
        except ValueError:
            continue
        return trial, {'previous_pose': pose, 'previous_error': error, 'actual_dimensions': actual,
                       'retained_seat_points': int(retained), 'original_seat_points': original['seat_points'],
                       'seat_cells': observed['seat_cells'], 'seat_chair_fraction': observed['seat_chair_fraction']}
    return None


def prepare(review, initial, size_suggestions, missing_suggestions, policy):
    draft = deepcopy(initial)
    outcome = {'policy': policy, 'applied': [], 'blocked': [], 'advisory': []}
    pending = []
    if policy == 'off':
        return draft, outcome
    used = {pose['id'] for pose in draft['chairs']}
    existing = {pose.get('replaces') for pose in draft['chairs']}
    index = 0

    def new_id():
        nonlocal index
        index += 1
        identity = f'chair_new_{index}'
        while identity in used:
            index += 1
            identity = f'chair_new_{index}'
        used.add(identity)
        return identity

    ignored = set(initial.get('rejected_learned', []))
    for row in size_suggestions:
        target = row['id']
        if target in existing or target in ignored or target in initial['labels'] or target in initial['issues']:
            continue
        original = review.edit_pose(review.by_id[target])
        if not original:
            continue
        wish = row['dimensions']
        pose = {**original, **wish, 'id': new_id(), 'replaces': target,
                'origin': 'learned', 'reason': 'unsure'}
        pending.append((target, pose, True, original, row))

    for row in missing_suggestions:
        pose = {**row['placement'], 'id': new_id(), 'origin': 'learned_miss', 'reason': 'missed_detection'}
        # External suggestions must never carry manual approval.
        pose.pop('confirmed_miss', None)
        key = 'miss:' + ','.join(f"{pose[k]:.3f}" for k in ('x', 'y', 'z'))
        if key not in ignored:
            pending.append((key, pose, row.get('eligible_auto', False), None, row))

    miss_scene = None
    for key, pose, eligible, original, row in pending:
        evidence = {k: v for k, v in row.items() if k != 'placement'}
        item = {'key': key, 'pose': pose, 'evidence': evidence}
        try:
            if original is not None:
                actual = review.preview(pose)['actual']
                if all(abs(actual[k] - original[k]) < 1.e-6 for k in SIZE_FIELDS):
                    raise ValueError('这条尺寸建议在当前网格上没有变化。')
                if not row.get('training_source_seen') and any(
                        abs(actual[k] / original[k] - 1.) > .35 + 1.e-8 for k in SIZE_FIELDS):
                    raise ValueError('网格化后尺寸变化过大，需要人工调整。')
                item['actual_dimensions'] = actual
            checked = {**draft, 'chairs': [*draft['chairs'], pose]}
            review.validate(checked)
        except (ValueError, KeyError) as exc:
            reason = str(exc)
            repair = None
            if pose['origin'] == 'learned_miss' and '相交' in reason:
                try:
                    if miss_scene is None:
                        miss_scene = miss_learning._scene(review.report, review.groups)
                    repair = _repair_missed_fit(review, draft, pose, miss_scene, reason)
                except (OSError, ValueError, KeyError):
                    pass
            if repair is None:
                outcome['blocked'].append({**item, 'reason': reason})
            else:
                repaired_pose, details = repair
                outcome['advisory'].append({**item, 'pose': repaired_pose, 'repair': details})
            continue
        if policy == 'auto' and eligible:
            draft['chairs'].append(pose)
            outcome['applied'].append(item)
        else:
            outcome['advisory'].append(item)
    return draft, outcome

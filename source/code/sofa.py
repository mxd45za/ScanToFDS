"""Fit an identifiable Cartesian sofa to an existing semantic candidate."""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np


EPS = 1.e-7
VERSION = 'point_supported_grid_sofa_v2'
PALETTE = {
    'sofa_base': [129, 100, 76],
    'sofa_seat': [200, 171, 139],
    'sofa_back': [163, 130, 101],
    'sofa_back_upper': [173, 140, 110],
    'sofa_arm_left': [187, 156, 123],
    'sofa_arm_right': [187, 156, 123],
}


def _bounds(box):
    return np.asarray(box['xb'] if isinstance(box, dict) else box, dtype=float).reshape(3, 2)


def _inside(points, bounds, margin=0.):
    return ((points >= bounds[:, 0] - margin) & (points <= bounds[:, 1] + margin)).all(1)


def _load(geometry, prediction):
    path = Path(prediction)
    if path.is_dir():
        path /= 'pred.npz'
    with np.load(path, allow_pickle=False) as data:
        names = [str(name).lower() for name in data['class_names']]
        ids = [i for i, name in enumerate(names) if name in {'sofa', 'couch'}]
        mask = np.isin(data['label'], ids)
        points = np.asarray(data['xyz'][mask], float)
        normals = np.asarray(data['normal'][mask], float)
    transform = geometry['transform']
    rotation = np.asarray(transform['rotation_world_to_aligned'], float)
    points = points @ rotation - np.asarray(transform['origin_aligned'], float)
    normals = normals @ rotation
    magnitude = np.linalg.norm(normals, axis=1)
    normals = np.divide(normals, magnitude[:, None], out=np.zeros_like(normals), where=magnitude[:, None] > EPS)
    okay = np.isfinite(points).all(1) & np.isfinite(normals).all(1)
    points, normals = points[okay], normals[okay]
    if len(points):
        # A 3 cm cell gets one vote even where the scanner collected more returns.
        _, first = np.unique(np.floor(points / .03).astype(np.int64), axis=0, return_index=True)
        points, normals = points[first], normals[first]
    with path.open('rb') as file:
        digest = hashlib.file_digest(file, 'sha256').hexdigest()
    return points, normals, {'prediction_path': str(path), 'prediction_sha256': digest,
                             'sofa_labeled_voxels': len(points), 'voxel_m': .03}


def _seat_height(samples, normals, bounds, width_axis, cell):
    low = bounds[2, 0]
    width = bounds[width_axis, 1] - bounds[width_axis, 0]
    # Look for a horizontal patch inside the armrests at a usable seat height.
    height = samples[:, 2] - low
    central = ((samples[:, width_axis] >= bounds[width_axis, 0] + .15 * width)
               & (samples[:, width_axis] <= bounds[width_axis, 1] - .15 * width))
    candidates = samples[central & (np.abs(normals[:, 2]) >= .67) & (height >= .24)
                         & (height <= min(.65, bounds[2, 1] - low - .1))]
    if len(candidates) < 12:
        return low + .42, 'estimated_seat_height', 0
    depths = []
    for h in np.arange(.26, min(.66, bounds[2, 1] - low), .02):
        strip = candidates[np.abs(candidates[:, 2] - (low + h)) <= max(.025, .32 * cell)]
        if len(strip) < 12:
            continue
        span = np.diff(np.quantile(strip[:, :2], [.05, .95], axis=0), axis=0)[0]
        if span[width_axis] >= min(.25, .38 * width) and span[1 - width_axis] >= .15:
            depths.append((len(strip), float(np.median(strip[:, 2]))))
    if not depths:
        return low + .42, 'estimated_seat_height', 0
    count, chosen = max(depths, key=lambda item: (item[0], -item[1]))
    return chosen, 'observed_horizontal_seat_band', count


def _wall_hint(bounds, boxes, axis, cell):
    """A nearby parallel wall is a weak fallback for an occluded rear face."""
    other = 1 - axis
    width = bounds[other, 1] - bounds[other, 0]
    distances = [np.inf, np.inf]
    for box in boxes:
        if box.get('kind') != 'wall':
            continue
        wall = _bounds(box)
        overlap = min(wall[other, 1], bounds[other, 1]) - max(wall[other, 0], bounds[other, 0])
        if overlap < .50 * width:
            continue
        for side in (0, 1):
            sign = 1 if side else -1
            gap = sign * (wall[axis, 1 - side] - bounds[axis, side])
            if -EPS <= gap <= max(.15, 1.1 * cell):
                distances[side] = min(distances[side], gap)
    if np.isfinite(distances).sum() != 1:
        return None
    return int(np.argmin(distances))


def _back_parts(back, points, width_axis, grid, cell, has_orientation):
    """Keep the high back only over the supported width, where resolvable."""
    seat, top = back[2]
    rows = points[_inside(points, back, .35 * cell) & (points[:, 2] > seat + .05)]
    evidence = {'back_style': 'straight_back', 'back_top_observed_p95_m': None}
    if has_orientation and len(rows) >= 25:
        top_raw = float(np.quantile(rows[:, 2], .95))
        top = float(np.clip(grid[2] + cell * np.rint((top_raw - grid[2]) / cell), seat + cell, top))
        evidence['back_top_observed_p95_m'] = round(top_raw, 4)
    back = back.copy()
    back[2, 1] = top
    width = float(np.diff(back[width_axis])[0])
    full = [('sofa_back', back)]
    if not has_orientation or top - seat < 3 * cell - EPS:
        return full, evidence

    upper = rows[rows[:, 2] >= seat + .57 * (top - seat)]
    if len(upper) < 20:
        return full, evidence
    candidate = np.quantile(upper[:, width_axis], [.025, .975])
    interval = np.clip(grid[width_axis] + cell * np.rint((candidate - grid[width_axis]) / cell),
                       *back[width_axis])
    retained = ((upper[:, width_axis] >= interval[0] - .25 * cell)
                & (upper[:, width_axis] <= interval[1] + .25 * cell)).mean()
    if not (max(.55 * width, 2 * cell) - EPS <= np.diff(interval)[0] <= width - cell + EPS and retained >= .90):
        return full, evidence

    shoulders = rows[(rows[:, width_axis] < interval[0]) | (rows[:, width_axis] > interval[1])]
    if len(shoulders) < 12:
        return full, evidence
    shoulder_raw = float(np.quantile(shoulders[:, 2], .92))
    shoulder = float(grid[2] + cell * np.rint((shoulder_raw - grid[2]) / cell))
    if not seat + cell - EPS <= shoulder <= top - cell + EPS:
        return full, evidence
    lower, cap = back.copy(), back.copy()
    lower[2, 1], cap[2, 0] = shoulder, shoulder
    cap[width_axis] = interval
    evidence.update(back_style='raised_center', back_high_support_voxels=len(upper),
                    back_high_point_retention_fraction=round(float(retained), 4),
                    back_crest_width_m=round(float(np.diff(interval)[0]), 4),
                    back_shoulder_height_m=round(shoulder, 4),
                    back_shoulder_observed_p92_m=round(shoulder_raw, 4))
    return [('sofa_back', lower), ('sofa_back_upper', cap)], evidence


def _fit(bounds, samples, normals, fixed, grid, cell):
    length = np.diff(bounds, axis=1).ravel()
    width_axis = int(np.argmax(length[:2]))
    depth_axis = 1 - width_axis
    width, depth, height = length[[width_axis, depth_axis, 2]]
    if not (.52 <= width <= 4.5 and .38 <= depth <= 1.65 and .48 <= height <= 1.55):
        return None, {'reason': 'envelope_not_within_sofa_dimension_range'}
    if len(samples) < 35:
        return None, {'reason': 'insufficient_sofa_labeled_points'}

    # Fit nearest grid planes to the robust bounds when they retain the great
    # majority of observations. Otherwise try the conservative outward planes.
    observed = np.quantile(samples, [.025, .975], axis=0).T
    lo = np.floor((observed[:, 0] - grid) / cell + EPS)
    hi = np.ceil((observed[:, 1] - grid) / cell - EPS)
    nearest = np.rint((observed - grid[:, None]) / cell)
    fit_method = 'existing_safe_envelope_kept'
    for method, axes, minimum_strict in [('nearest_supported_grid_planes', nearest, .90),
                                         ('outward_supported_grid_planes', np.column_stack([lo, hi]), 0.)]:
        trimmed = bounds.copy()
        trimmed[:2, 0] = np.maximum(bounds[:2, 0], grid[:2] + cell * axes[:2, 0])
        trimmed[:2, 1] = np.minimum(bounds[:2, 1], grid[:2] + cell * axes[:2, 1])
        new_length = np.diff(trimmed, axis=1).ravel()
        if (new_length[width_axis] >= max(.52, .80 * width) - EPS
                and new_length[depth_axis] >= max(.38, .80 * depth) - EPS
                and _inside(samples, trimmed, .25 * cell).mean() >= .93
                and _inside(samples, trimmed, EPS).mean() >= minimum_strict):
            if not np.allclose(bounds, trimmed, atol=EPS, rtol=0.):
                fit_method = method
            bounds = trimmed
            width, depth = new_length[[width_axis, depth_axis]]
            break

    seat_raw, seat_source, seat_count = _seat_height(samples, normals, bounds, width_axis, cell)
    zmin, zmax = bounds[2]
    seat = np.clip(grid[2] + cell * np.rint((seat_raw - grid[2]) / cell), zmin + 2 * cell, zmax - cell)
    if seat - zmin < 2 * cell - EPS or zmax - seat < cell - EPS:
        return None, {'reason': 'grid_too_coarse_to_separate_base_seat_and_back'}
    depth_min, depth_max = bounds[depth_axis]
    upper = samples[(samples[:, 2] >= max(seat + .08, zmin + .67 * height)) & _inside(samples, bounds, .03)]
    rear = [upper[upper[:, depth_axis] <= depth_min + .43 * depth],
            upper[upper[:, depth_axis] >= depth_max - .43 * depth]]
    scores = []
    for points in rear:
        span = float(np.diff(np.quantile(points[:, width_axis], [.05, .95]))[0]) if len(points) >= 2 else 0.
        scores.append(len(points) * min(1., span / (.55 * width)))

    back_side = int(np.argmax(scores))
    strong_rear_evidence = scores[back_side] >= 12 and scores[back_side] >= 1.45 * (scores[1 - back_side] + 1.)
    if strong_rear_evidence:
        orientation_source = 'observed_upper_sofa_surface'
    else:
        hint = _wall_hint(bounds, fixed, depth_axis, cell)
        if hint is None:
            orientation_source = 'estimated_along_long_axis'
        else:
            back_side, orientation_source = hint, 'estimated_against_nearby_wall'
    rear_edge = bounds[depth_axis, back_side]
    if strong_rear_evidence:
        back_depth_raw = float(np.quantile(np.abs(rear[back_side][:, depth_axis] - rear_edge), .95))
    else:
        back_depth_raw = min(.26, .32 * depth)
    back_cells = max(1, min(int(np.floor(.5 * depth / cell + EPS)), int(np.ceil(back_depth_raw / cell - EPS))))
    back_depth = back_cells * cell
    back_inner = rear_edge + (back_depth if back_side == 0 else -back_depth)
    back = bounds.copy()
    back[depth_axis] = sorted((rear_edge, back_inner))
    back[2] = (seat, zmax)

    base = bounds.copy()
    cushion = bounds.copy()
    base[2, 1], cushion[2] = seat - cell, (seat - cell, seat)
    backs, back_fit = _back_parts(back, samples, width_axis, grid, cell, strong_rear_evidence)
    parts = [('sofa_base', base), ('sofa_seat', cushion), *backs]

    # The two sides are evaluated separately. A hidden or armless side is not
    # drawn by copying the opposite arm.
    front_bounds = bounds.copy()
    front_bounds[depth_axis, back_side] = back_inner
    arm_evidence = {}
    supported_arms = []
    side_band = min(.25 * width, max(.18, 1.55 * cell))
    for side, suffix in enumerate(('left', 'right')):
        near_side = np.abs(samples[:, width_axis] - bounds[width_axis, side]) <= side_band
        side_points = samples[near_side & (samples[:, 2] >= seat + .06)
                              & _inside(samples, front_bounds, .02)]
        arm_evidence[suffix] = {'points': len(side_points), 'exported': False}
        if len(side_points) < 12 or np.ptp(side_points[:, depth_axis]) < min(.20, .30 * depth):
            continue
        top = float(np.quantile(side_points[:, 2], .88))
        arm = front_bounds.copy()
        edge = bounds[width_axis, side]
        arm[width_axis] = sorted((edge, edge + (cell if side == 0 else -cell)))
        if np.diff(arm[depth_axis])[0] >= cell - EPS and width >= 3 * cell - EPS:
            supported_arms.append((suffix, arm, top))
            arm_evidence[suffix]['observed_p88_top_m'] = round(top, 4)
    common_top = min((item[2] for item in supported_arms), default=None)
    for suffix, arm, _ in supported_arms:
        top = float(np.clip(grid[2] + cell * np.rint((common_top - grid[2]) / cell), seat + cell, zmax))
        arm[2] = (seat, top)
        parts.append(('sofa_arm_' + suffix, arm))
        arm_evidence[suffix].update(exported=True, export_top_m=round(top, 4))
    count = len(supported_arms)
    style = ('armless', 'one_arm', 'two_arms')[count]
    present_sides = [name for name, _, _ in supported_arms]
    styles = [{'style': style, 'sides': present_sides,
               'basis': 'observed_supported_arms' if count else 'no_arm_with_sufficient_evidence'}]
    if count == 2:
        ranked_sides = sorted(present_sides, key=lambda side: -arm_evidence[side]['points'])
        styles.extend({'style': 'one_arm', 'sides': [side], 'basis': 'simplified_alternative'} for side in ranked_sides)
    if count:
        styles.append({'style': 'armless', 'sides': [], 'basis': 'simplified_alternative'})
    final_top = max(float(part[2, 1]) for _, part in parts)
    bounds = bounds.copy()
    bounds[2, 1] = final_top
    height = final_top - zmin
    return parts, {'observed_bounds_m': observed.round(5).ravel().tolist(),
                   'export_bounds_m': bounds.round(8).ravel().tolist(),
                   'export_dimensions_m': [round(float(v), 4) for v in (width, depth, height)],
                   'footprint_source': fit_method,
                   'local_labeled_voxels_retained_exact_fraction': round(float(_inside(samples, bounds, EPS).mean()), 4),
                   'local_labeled_voxels_retained_with_quarter_cell_margin_fraction': round(float(_inside(samples, bounds, .25 * cell).mean()), 4),
                   'width_axis': 'XY'[width_axis], 'back_axis': 'XY'[depth_axis],
                   'back_side': 'min' if back_side == 0 else 'max',
                   'orientation_source': orientation_source,
                   'upper_surface_side_scores': [round(float(score), 2) for score in scores],
                   'seat_height_m': round(float(seat - zmin), 4),
                   'seat_height_source': seat_source, 'seat_observation_voxels': seat_count,
                   'back_depth_m': round(back_depth, 4), 'arms': arm_evidence, **back_fit,
                   'style': style, 'available_styles': styles, 'arm_height_aligned': count == 2,
                   'palette_source': 'warm_upholstery_display_preset',
                   'review_reasons': ([orientation_source] if not strong_rear_evidence else [])
                   + ([seat_source] if seat_source.startswith('estimated') else [])}


def refine(geometry, prediction, cell=.1):
    """Replace eligible single-piece sofa envelopes with nonintersecting parts."""
    g = copy.deepcopy(geometry)
    if abs(float(g['cell']) - cell) > EPS:
        raise ValueError('sofa cell must match the existing Cartesian MESH')
    boxes = g['boxes']
    objects = [obj for obj in g.get('template_objects', []) if obj.get('kind') == 'sofa']
    audit = {'policy': VERSION, 'input_objects': len(objects), 'accepted': [], 'unresolved': [],
             'training_performed': False, 'ground_truth_read': False}
    if not objects:
        return g, {**audit, 'refined_objects': 0, 'added_obsts': 0}
    points, normals, provenance = _load(g, prediction)
    audit['provenance'] = provenance
    grid = _bounds(g['domain'])[:, 0]
    original_count = len(boxes)
    for obj in objects:
        indices = obj.get('box_indices', [])
        oid = obj['object_id']
        if len(indices) != 1 or boxes[indices[0]].get('role') != 'observed_semantic_envelope':
            audit['unresolved'].append({'object_id': oid, 'reason': 'clipped_or_existing_multipart_sofa_preserved'})
            continue
        index = indices[0]
        old = boxes[index]
        bounds = _bounds(old)
        local = _inside(points, bounds, .35 * cell)
        fixed = [box for i, box in enumerate(boxes) if i != index]
        parts, evidence = _fit(bounds, points[local], normals[local], fixed, grid, cell)
        entry = {'object_id': oid, 'nearby_labeled_voxels': int(local.sum()), **evidence}
        if not parts:
            audit['unresolved'].append(entry)
            obj['needs_review'] = True
            obj['review_reasons'] = [*obj.get('review_reasons', []), evidence['reason']]
            continue
        sofa_fit = {**entry, 'initial_export_bounds_m': old['xb'], 'engineering_approximation': True}
        made = [{**old, 'xb': bound.round(8).ravel().tolist(), 'role': role, 'rgb': PALETTE[role],
                 'source': VERSION, 'engineering_template': True, 'evidence': sofa_fit}
                for role, bound in parts]
        # Every part is a disjoint subset of the previously accepted box. The
        # original index remains the base, so HOLE/other instance indices hold.
        boxes[index] = made[0]
        obj['box_indices'] = [index, *range(len(boxes), len(boxes) + len(made) - 1)]
        boxes.extend(made[1:])
        obj['parts'] = len(made)
        obj['selected_parts'] = copy.deepcopy(made)
        obj['fitted_bounds'] = evidence['export_bounds_m']
        obj['sofa_fit'] = sofa_fit
        if evidence['review_reasons']:
            obj['needs_review'] = True
            obj['review_reasons'] = [*obj.get('review_reasons', []), *evidence['review_reasons']]
        audit['accepted'].append({**sofa_fit, 'parts': [p['role'] for p in made]})
    audit.update(refined_objects=len(audit['accepted']), added_obsts=len(boxes) - original_count)
    if audit['accepted']:
        g.setdefault('assumptions', []).append(
            'Sofas retain the existing aligned position and use a measured-point-supported grid template for seat, '
            'back and observed arms. The full interior and actual furniture specification are unknown.')
    return g, audit

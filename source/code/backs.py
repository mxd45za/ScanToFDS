"""Fit chair backs and complete partially visible ones from similar measured chairs.

refine(inner_geometry, prediction_bridge, cell=.1) -> (geometry, report).
Only predicted chair-class observations are used. Existing backrests, measured
seats, desks, cabinets and structure stay fixed. A rectangular back is an
explicit grid approximation of a supported outer vertical chair surface, not
a recovered CAD identity. No GT, scene names, expected counts or hand ROI.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-7
POLICY = {
    'version': 'observed_and_completed_chair_back_v5',
    'seat_above_start_m': .025,
    'maximum_back_above_seat_m': .85,
    'seat_xy_context_margin_m': .10,
    'outer_edge_plane_distance_m': .15,
    'vertical_abs_nz_max': .65,
    'axis_normal_magnitude_min': .55,
    'dominant_axis_normal_min': .70,
    'dominant_direction_min_points': 20,
    'dominant_direction_min_ratio': 1.25,
    'minimum_vertical_points': 20,
    'minimum_observed_width_m': .20,
    'minimum_seat_width_coverage': .50,
    'minimum_support_on_each_side': .14,
    'minimum_back_to_seat_width': .66,
    'minimum_observed_vertical_span_m': .10,
    'minimum_top_above_seat_m': .15,
    'surface_coverage_5cm_min': .30,
    'upper_points_width_min_m': .15,
    'maximum_lower_attachment_gap_m': .16,
    'completion_minimum_patch_width_m': .15,
    'completion_minimum_patch_width_ratio': .25,
    'completion_minimum_vertical_span_m': .085,
    'completion_minimum_dominant_normal_ratio': .65,
    'completion_minimum_patch_retained_fraction': .65,
    'completion_high_point_minimum_above_seat_m': .16,
    'completion_high_point_minimum_count': 20,
    'completion_high_point_side_consensus': .72,
    'completion_minimum_back_to_seat_width': .70,
    'completion_donor_minimum_count': 2,
    'completion_donor_seat_size_tolerance_m': .15,
    'completion_donor_back_height_tolerance_m': .14,
    'table_maximum_seat_edge_gap_m': .42,
    'table_maximum_known_diagonal_gap_m': .35,
    'table_minimum_tangent_overlap_fraction': .20,
    'table_seat_to_top_m': [.19, .48],
    'table_back_maximum_extension_m': .20,
    'ownership': 'nearest existing seat center in XY; no ownership from scene identity',
    'maximum_new_back_per_seat': 1,
    'unobserved_back_policy': 'complete_only_from_local_support_and_compatible_measured_backs',
    'training_performed': False,
    'ground_truth_read': False,
}


def _b(item):
    return np.asarray(item['xb'] if isinstance(item, dict) else item,
                      float).reshape(3, 2)


def _intersection(a, b):
    a, b = _b(a), _b(b)
    return bool(np.all(np.minimum(a[:, 1], b[:, 1]) - np.maximum(a[:, 0], b[:, 0]) > EPS))


def _observed_seat_height(seat, cell):
    top = _b(seat)[2, 1]
    measured = float(seat.get('evidence', {}).get('height', top))
    return measured if abs(measured - top) <= cell + EPS else top


def table_back_height(seat, axis, side, tabletops, cell):
    """Pair a chair with a measured tabletop in front, then add one grid cell."""
    if cell > .10 + EPS:
        return None, None
    b = _b(seat)
    center = b[:2].mean(1)
    tangent = 1 - axis
    sign = 1 if side == 0 else -1
    evidence = seat.get('evidence', {}) if isinstance(seat, dict) else {}
    nearby_table = evidence.get('table_height_relation', {}).get('table_object_id')
    candidates = []
    for item in tabletops:
        if (item.get('role') not in {'observed_tabletop', 'tabletop'}
                or item.get('kind') not in {'table', 'platform'} or item.get('support_is_assumed', False)):
            continue
        t = _b(item)
        height = t[2, 1] - b[2, 1]
        if not POLICY['table_seat_to_top_m'][0] <= height <= POLICY['table_seat_to_top_m'][1]:
            continue
        delta = t[:2].mean(1) - center
        front_offset = delta[axis] * sign
        if front_offset < max(.12, .30 * np.ptp(b[axis])) - EPS or t[2, 0] <= b[2, 1] + EPS:
            continue
        separation = np.maximum(b[:2, 0], t[:2, 0]) - np.minimum(b[:2, 1], t[:2, 1])
        gap = float(np.linalg.norm(np.maximum(separation, 0)))
        if gap > POLICY['table_maximum_seat_edge_gap_m'] + EPS:
            continue
        table_width = np.ptp(t[tangent])
        tangent_overlap = -separation[tangent] / np.ptp(b[tangent])
        lateral_support = (separation[tangent] <= .08 + EPS and (
            tangent_overlap >= POLICY['table_minimum_tangent_overlap_fraction']
            or abs(delta[tangent]) <= max(.20, table_width / 2 + .08)))
        prior_pair = nearby_table is not None and item.get('object_id') == nearby_table
        diagonal_support = prior_pair and gap <= POLICY['table_maximum_known_diagonal_gap_m'] + EPS
        if not (lateral_support or diagonal_support):
            continue
        relation = {'table_object_id': item.get('object_id'), 'table_top_m': float(t[2, 1]),
                    'table_gap_m': gap, 'table_forward_offset_m': float(front_offset),
                    'table_lateral_overlap_fraction': float(max(0., tangent_overlap)),
                    'pairing': 'forward_and_laterally_aligned' if lateral_support else 'previously_paired_diagonal',
                    'table_back_top_clearance_m': float(cell)}
        candidates.append((gap, not prior_pair, float(np.linalg.norm(delta)),
                           tuple(t.ravel()), relation))
    if not candidates:
        return None, None
    _, _, _, _, relation = min(candidates, key=lambda item: item[:4])
    return round(relation['table_top_m'] + cell, 8), relation


def _centered_width(seat_edge, desired, cell, minimum_ratio):
    seat_width = seat_edge[1] - seat_edge[0]
    seat_cells = round(seat_width / cell)
    minimum_cells = min(seat_cells, max(2, int(np.ceil(minimum_ratio * seat_cells - EPS))))
    centered_cells = range(seat_cells, minimum_cells - 1, -2)
    back_cells = min(centered_cells, key=lambda size: (abs(size * cell - desired), size))
    return seat_edge.mean() + np.array([-1., 1.]) * back_cells * cell / 2


def _back_box(seat, axis, side, tangent, height, cell):
    back = _b(seat).copy()
    back[axis] = ([back[axis, 0], back[axis, 0] + cell] if side == 0
                  else [back[axis, 1] - cell, back[axis, 1]])
    back[1 - axis] = tangent
    back[2] = [back[2, 1], height]
    return back


def _direction_strength(patch):
    return patch['axis_dominant_normal_points'] + 1.5 * patch['upper_axis_dominant_normal_points']


def _load(geometry, prediction, *, include_stools=False):
    path = Path(prediction)
    path = path / 'pred.npz' if path.is_dir() else path
    with np.load(path, allow_pickle=False) as d:
        xyz = np.asarray(d['xyz'], float)
        n = np.asarray(d['normal'], float)
        labels = d['label']; names = [str(name).strip().lower() for name in d['class_names']]
    r = np.asarray(geometry['transform']['rotation_world_to_aligned'])
    p = xyz @ r - np.asarray(geometry['transform']['origin_aligned'])
    n = n @ r
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-10)
    stools = {'stool', 'bar stool', 'barstool'}
    chair_names = {'chair', 'office chair', 'armchair', 'seat', 'sofa chair'} | stools
    ids = [i for i, s in enumerate(names) if s in chair_names]
    mask = np.isin(labels, ids) & np.isfinite(p).all(1) & np.isfinite(n).all(1)
    selected = np.flatnonzero(mask)
    if len(selected):
        _, first = np.unique(np.floor(p[selected] / .03).astype(np.int64), axis=0, return_index=True)
        selected = selected[np.sort(first)]
    provenance = {'prediction_path': str(path),
        'prediction_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'predicted_chair_points': int(mask.sum()), 'equal_3cm_chair_points': len(selected),
        'distinct_stool_class_available': bool(stools.intersection(names))}
    result = (p[selected], n[selected], selected, provenance)
    if include_stools:
        stool_ids = [i for i, name in enumerate(names) if name in stools]
        return (*result, np.isin(labels[selected], stool_ids))
    return result


def _candidates(seat, q, normal, rows, cell):
    b = _b(seat)
    measured_seat = _observed_seat_height(seat, cell)
    if not len(q): return [], []
    relative = q[:, 2] - measured_seat
    base = ((relative >= POLICY['seat_above_start_m'])
            & (relative <= POLICY['maximum_back_above_seat_m'])
            & (abs(normal[:, 2]) <= POLICY['vertical_abs_nz_max']))
    proposed = []; diagnostics = []
    for axis in (0, 1):
        other = 1 - axis
        for side in (0, 1):
            center = b[axis].mean(); sign = 1 if side else -1
            keep = (base & (abs(normal[:, axis]) >= POLICY['axis_normal_magnitude_min'])
                    & (abs(q[:, axis] - b[axis, side]) <= POLICY['outer_edge_plane_distance_m'])
                    & ((q[:, axis] - center) * sign >= (b[axis, 1] - b[axis, 0]) * .15))
            points = q[keep]
            diag = {'axis': axis, 'side': side, 'points': len(points)}
            if len(points) < POLICY['minimum_vertical_points']:
                diagnostics.append({**diag, 'reason': 'insufficient_outer_vertical_support'}); continue
            low, high = np.quantile(points, [.05, .95], axis=0)
            width = float(high[other] - low[other]); height = float(high[2] - low[2])
            upper = points[points[:, 2] >= low[2] + .50 * height]
            upper_width = float(np.ptp(upper[:, other])) if len(upper) else 0.
            occupied_cells = len(np.unique(np.floor(points[:, [other, 2]] / .05).astype(int), axis=0))
            coverage = min(1., occupied_cells * .05 ** 2 / max(width * height, .0025))
            axis_normal = abs(normal[keep, axis])
            matching_normal = ((axis_normal >= POLICY['dominant_axis_normal_min'])
                               & (axis_normal > abs(normal[keep, other])))
            strong = int(np.count_nonzero(matching_normal))
            upper_strong = int(np.count_nonzero(matching_normal & (relative[keep] >= .18)))
            seat_edge = b[other]
            seat_width = np.ptp(seat_edge)
            midpoint = seat_edge.mean()
            observed_lo = max(seat_edge[0], low[other]); observed_hi = min(seat_edge[1], high[other])
            fraction = max(0., observed_hi - observed_lo) / seat_width
            left_support = (midpoint - observed_lo) / seat_width
            right_support = (observed_hi - midpoint) / seat_width
            diag.update(observed_width_m=width, observed_vertical_span_m=height,
                        top_above_seat_m=float(high[2] - measured_seat), upper_half_width_m=upper_width,
                        surface_coverage=coverage, lower_attachment_gap_m=float(max(0., low[2] - measured_seat)),
                        axis_dominant_normal_points=strong, upper_axis_dominant_normal_points=upper_strong,
                        seat_width_m=float(seat_width),
                        observed_seat_width_fraction=float(fraction),
                        observed_fraction_each_side=[float(left_support), float(right_support)],
                        observed_patch_tangent_bounds_m=[float(observed_lo), float(observed_hi)],
                        observed_top_m=float(high[2]), measured_seat_surface_m=float(measured_seat),
                        source_rows_sha256=hashlib.sha256(rows[keep].tobytes()).hexdigest())
            if (width < POLICY['minimum_observed_width_m']
                    or height < POLICY['minimum_observed_vertical_span_m']
                    or diag['top_above_seat_m'] < POLICY['minimum_top_above_seat_m']
                    or upper_width < POLICY['upper_points_width_min_m']
                    or coverage < POLICY['surface_coverage_5cm_min']
                    or diag['lower_attachment_gap_m'] > POLICY['maximum_lower_attachment_gap_m']):
                diagnostics.append({**diag, 'reason': 'vertical_patch_lacks_back_dimensions_or_attachment'}); continue
            if (fraction < POLICY['minimum_seat_width_coverage'] - EPS
                    or min(left_support, right_support) < POLICY['minimum_support_on_each_side'] - EPS):
                diagnostics.append({**diag, 'reason': 'partial_or_one_sided_strip'}); continue

            tangent = _centered_width(seat_edge, observed_hi - observed_lo, cell,
                                      POLICY['minimum_back_to_seat_width'])
            if np.max(abs(tangent - [observed_lo, observed_hi])) > max(cell, .075) + EPS:
                diagnostics.append({**diag, 'reason': 'centered_grid_would_exceed_observed_patch'}); continue
            back = _back_box(seat, axis, side, seat_edge, np.ceil(high[2] / cell - EPS) * cell, cell)
            if min(back[:, 1] - back[:, 0]) < cell - EPS:
                diagnostics.append({**diag, 'reason': 'grid_back_degenerate'}); continue
            evidence = {**diag, 'back_width_m': float(seat_width),
                        'point_supported_centered_width_m': float(np.ptp(tangent)),
                        'centered_on_seat': True, 'full_seat_width_template': True,
                        'class_source': 'predicted_chair', 'grid_attachment_is_approximation': True,
                        'source_points_moved': False, 'training_or_neural_completion': False,
                        'upper_vertical_patch_is_not_verified_CAD_back_identity': True}
            proposed.append((_direction_strength(diag), occupied_cells, back, evidence))
            diagnostics.append({**diag, 'reason': 'supported_candidate'})

    directional = sorted((row for row in diagnostics if row['reason'] in {'supported_candidate',
                          'partial_or_one_sided_strip', 'centered_grid_would_exceed_observed_patch'}),
                         key=lambda row: -_direction_strength(row))
    if len(directional) > 1:
        best, alternate = directional[:2]
        if (best['axis_dominant_normal_points'] >= POLICY['dominant_direction_min_points']
                and _direction_strength(best) >= _direction_strength(alternate) * POLICY['dominant_direction_min_ratio']):
            # A better-fitting rectangle on a weaker side cannot replace the measured side.
            proposed = [row for row in proposed if (row[3]['axis'], row[3]['side']) == (best['axis'], best['side'])]
            if best['reason'] != 'supported_candidate':
                best['weaker_directions_suppressed'] = True
    ranked = sorted(proposed, key=lambda row: (-row[0], -row[1], tuple(row[2].ravel())))
    return [(score, box, evidence) for _, score, box, evidence in ranked], diagnostics


def _upper_patch(seat, q, normal, rows, cell):
    b = _b(seat)
    measured = _observed_seat_height(seat, cell)
    relative = q[:, 2] - measured
    keep = ((relative >= POLICY['completion_high_point_minimum_above_seat_m']) & (relative <= .55)
            & (abs(normal[:, 2]) < .70))
    points = q[keep]
    if len(points) < POLICY['completion_high_point_minimum_count']:
        return None
    offset = points[:, :2] - b[:2].mean(1)
    median_offset = np.median(offset, axis=0)
    axis = int(abs(median_offset).argmax()); tangent = 1 - axis
    side = int(median_offset[axis] > 0); sign = 1 if side else -1
    depth = np.ptp(b[axis])
    edge_points = offset[:, axis] * sign >= max(.10, .28 * depth)
    if (abs(median_offset[axis]) < max(.15, abs(median_offset[tangent]) * 1.6)
            or edge_points.mean() < POLICY['completion_high_point_side_consensus']
            or abs(np.median(points[:, axis]) - b[axis, side]) > .16):
        return None
    local = points[edge_points]
    axis_normal = abs(normal[keep][edge_points, axis])
    tangent_normal = abs(normal[keep][edge_points, tangent])
    if np.median(axis_normal) < .65 or np.mean(axis_normal > tangent_normal) < .62:
        return None
    low, high = np.quantile(local, [.05, .95], axis=0)
    observed_lo = max(low[tangent], b[tangent, 0]); observed_hi = min(high[tangent], b[tangent, 1])
    if observed_hi - observed_lo < max(.12, np.ptp(b[tangent]) * .24) or high[2] < measured + .19:
        return None
    return {'axis': axis, 'side': side, 'points': len(local),
            'observed_patch_tangent_bounds_m': [float(observed_lo), float(observed_hi)],
            'observed_top_m': float(high[2]), 'measured_seat_surface_m': float(measured),
            'top_above_seat_m': float(high[2] - measured), 'source_rows_sha256': hashlib.sha256(
                rows[keep][edge_points].tobytes()).hexdigest(),
            'high_point_axis_votes': float(np.mean(axis_normal > tangent_normal)),
            'high_point_side_consensus': float(edge_points.mean()),
            'reason': 'upper_chair_points_cluster_toward_observed_back_edge'}


def _completion(seat, diagnostics, donors, cell, upper_patch=None):
    plausible = [row for row in diagnostics if (
        row.get('axis_dominant_normal_points', 0) >= POLICY['dominant_direction_min_points']
        and row['axis_dominant_normal_points'] >= POLICY['completion_minimum_dominant_normal_ratio'] * row['points']
        and row['observed_width_m'] >= POLICY['completion_minimum_patch_width_m']
        and row['observed_seat_width_fraction'] >= POLICY['completion_minimum_patch_width_ratio']
        and row['observed_vertical_span_m'] >= POLICY['completion_minimum_vertical_span_m']
        and row['upper_half_width_m'] >= POLICY['completion_minimum_patch_width_m'] - .02
        and row['top_above_seat_m'] >= POLICY['minimum_top_above_seat_m']
        and row['lower_attachment_gap_m'] <= POLICY['maximum_lower_attachment_gap_m']
        and row['surface_coverage'] >= POLICY['surface_coverage_5cm_min'])]
    plausible.sort(key=lambda row: -_direction_strength(row))
    if upper_patch is not None:
        same_direction = [row for row in plausible if (row['axis'], row['side']) ==
                          (upper_patch['axis'], upper_patch['side'])]
        patch = same_direction[0] if same_direction else upper_patch
    elif not plausible:
        return None, 'insufficient_visible_back_points'
    else:
        patch = plausible[0]
        if len(plausible) > 1 and (_direction_strength(patch) <
                POLICY['dominant_direction_min_ratio'] * _direction_strength(plausible[1])):
            return None, 'competing_back_directions'
    axis, side = patch['axis'], patch['side']
    measured_seat = patch['measured_seat_surface_m']
    dims = np.ptp(_b(seat)[:2], axis=1)[[axis, 1 - axis]]
    comparable = []
    for donor_id, donor_seat, donor in donors:
        donor_axis = donor['axis']
        donor_dims = np.ptp(_b(donor_seat)[:2], axis=1)[[donor_axis, 1 - donor_axis]]
        delta = abs(np.r_[dims - donor_dims, measured_seat - donor['measured_seat_surface_m']])
        if (np.max(delta) <= POLICY['completion_donor_seat_size_tolerance_m'] + EPS
                and abs(donor['top_above_seat_m'] - patch['top_above_seat_m'])
                <= POLICY['completion_donor_back_height_tolerance_m']):
            measured_width = donor.get('point_supported_centered_width_m', donor['back_width_m'])
            comparable.append((float(delta.sum()), donor_id,
                               measured_width / donor_dims[1], donor['top_above_seat_m']))
    nearest = sorted(comparable)[:5]
    use_donors = len(nearest) >= POLICY['completion_donor_minimum_count']
    if use_donors:
        relative_width, relative_height = np.median([row[2:] for row in nearest], axis=0)
    elif (upper_patch is not None and patch.get('axis_dominant_normal_points', 0) >= 30
          and patch['axis_dominant_normal_points'] >= .72 * patch['points']
          and patch['observed_seat_width_fraction'] >= .55
          and min(patch['observed_fraction_each_side']) >= .12):
        # A wide patch corroborated by its upper points can be centered on its own seat.
        relative_width = patch['observed_seat_width_fraction']
        relative_height = patch['top_above_seat_m']
    else:
        return None, 'too_few_observed_chairs_of_similar_size'
    tangent = _centered_width(_b(seat)[1-axis], dims[1] * relative_width, cell,
                              POLICY['completion_minimum_back_to_seat_width'])
    patch_lo, patch_hi = patch['observed_patch_tangent_bounds_m']
    retained = max(0., min(tangent[1], patch_hi) - max(tangent[0], patch_lo)) / (patch_hi - patch_lo)
    if retained < (POLICY['completion_minimum_patch_retained_fraction'] if use_donors else .82):
        return None, 'centered_back_would_leave_visible_patch_outside'
    if not use_donors and max(abs(tangent - [patch_lo, patch_hi])) > .15 + EPS:
        return None, 'independent_centering_would_extend_too_far'
    height = max(patch['observed_top_m'], measured_seat + relative_height,
                 upper_patch['observed_top_m'] if upper_patch is not None else -np.inf)
    seat_edge = _b(seat)[1-axis]
    back = _back_box(seat, axis, side, seat_edge, np.ceil(height / cell - EPS) * cell, cell)
    if back[2, 1] <= back[2, 0] + EPS:
        return None, 'grid_back_degenerate'
    evidence = {**patch, 'back_width_m': float(np.ptp(seat_edge)), 'centered_on_seat': True,
                'point_supported_centered_width_m': float(np.ptp(tangent)), 'full_seat_width_template': True,
                'visible_patch_span_retained_fraction': float(retained),
                'completion_source': ('compatible_observed_chairs_in_same_scene' if use_donors
                                      else 'broad_local_patch_and_corroborating_upper_points'),
                'completion_is_assumption': True, 'source_points_moved': False,
                'training_or_neural_completion': False, 'upper_patch_corroboration': upper_patch}
    if use_donors:
        evidence.update(donor_ids=[row[1] for row in nearest],
                        donor_median_back_width_ratio=float(relative_width),
                        donor_median_back_above_seat_m=float(relative_height))
    return (back, evidence), 'eligible'


def _add_back(boxes, obj, seat, back, evidence, entry, *, completed):
    conflicts = [i for i, old in enumerate(boxes) if _intersection(back, old)]
    if conflicts:
        entry['rejected_collisions'].append({'xb': back.ravel().tolist(),
            'kinds': sorted({boxes[i].get('kind', '') for i in conflicts}), 'box_indices': conflicts})
        return False
    part = {'xb': np.round(back.ravel(), 8).tolist(), 'kind': 'chair',
            'role': 'completed_chair_back_template_slab' if completed else 'observed_low_back_direction_template_slab',
            'object_id': obj['object_id'], 'rgb': seat.get('rgb', [80, 111, 139]), 'opacity': 1.,
            'semantic_identity_verified': False, 'verified': False, 'source': POLICY['version'],
            'support_is_assumed': completed, 'engineering_template': True, 'evidence': evidence}
    obj['box_indices'].append(len(boxes)); boxes.append(part)
    obj['parts'] = len(obj['box_indices'])
    obj['selected_parts'] = [copy.deepcopy(boxes[i]) for i in obj['box_indices']]
    action = ('completed_from_partial_back_and_observed_chairs' if 'donor_ids' in evidence
              else 'completed_from_broad_local_patch' if completed else 'added_supported_grid_back')
    obj.update(backrest_observed=not completed, backrest_exported=True,
               backrest_status='completed' if completed else 'observed_fit',
               backrest_fit_is_engineering_approximation=True)
    entry.update(action=action, selected_xb=part['xb'], evidence=evidence)
    return True


def _add_with_table_height(boxes, obj, seat, back, evidence, entry, cell, *, completed):
    target, relation = table_back_height(seat, evidence['axis'], evidence['side'], boxes, cell)
    if target is not None:
        upper = evidence.get('upper_patch_corroboration') or evidence
        observed = max(evidence['observed_top_m'], upper['observed_top_m'])
        minimum_top = np.ceil(observed / cell - EPS) * cell
        candidate = back.copy()
        candidate[2, 1] = max(target, minimum_top)
        style = {**relation, 'requested_back_top_m': target,
                 'observed_back_minimum_top_m': float(minimum_top)}
        if (candidate[2, 1] - minimum_top > POLICY['table_back_maximum_extension_m'] + EPS
                or candidate[2, 1] < candidate[2, 0] + cell - EPS):
            entry['table_back_height'] = {**style, 'action': 'retain_point_cloud_height'}
        else:
            fitted = candidate[2, 1] <= target + EPS
            if _add_back(boxes, obj, seat, candidate, {**evidence, 'table_back_height': style},
                         entry, completed=completed):
                entry['table_back_height'] = {**style, 'action': 'one_cell_above_tabletop' if fitted
                                              else 'observed_points_above_table_target'}
                return True
            entry['table_back_height'] = {**style, 'action': 'taller_candidate_conflicts'}
            if abs(candidate[2, 1] - back[2, 1]) <= EPS:
                return False
    return _add_back(boxes, obj, seat, back, evidence, entry, completed=completed)


def refine(geometry, prediction, cell=.1):
    g = copy.deepcopy(geometry)
    if abs(float(g['cell']) - float(cell)) > EPS:
        raise ValueError('cell must equal the supplied Cartesian geometry grid')
    boxes = g['boxes']; objects = g.get('template_objects', [])
    seats = []
    for oi, obj in enumerate(objects):
        if obj.get('kind') != 'chair': continue
        parts = [boxes[i] for i in obj.get('box_indices', [])]
        seat = [b for b in parts if b.get('role') == 'observed_seat_template_slab']
        if len(seat) == 1:
            seats.append((oi, seat[0], any('back' in b.get('role', '') for b in parts)))
    p, n, rows, provenance, stool_prediction = _load(g, prediction, include_stools=True)
    centers = np.array([_b(b)[:2].mean(1) for _, b, _ in seats])
    ownership = cKDTree(centers).query(p[:, :2], k=1)[1] if len(seats) and len(p) else np.zeros(len(p), int)
    report = {'policy': dict(POLICY), 'provenance': provenance, 'input_chairs': len(seats),
              'existing_backs': 0, 'added_backs': 0, 'fitted_observed_backs': 0, 'completed_backs': 0,
              'unresolved': [], 'stool_class_candidates': [], 'chairs': [], 'assumptions': [
                  'Back rectangles approximate a supported outer chair vertical surface; exact CAD or hidden upholstery is not recovered.',
                  'Short gaps from measured lower surface to seat top are explicit grid attachment assumptions.',
                  'The exported back spans the full seat width. Compatible forward tabletops constrain '
                  'preferred back height, subject to the original point support and solid collisions.',
                  'A partially visible back may use dimensions from other observed chairs with compatible local geometry.',
                  'Nearest-seat ownership and solid collision vetoes reduce neighbour/table contamination; ambiguous patches remain unresolved.']}
    donors = []; pending = []
    for si, (oi, seat, existing) in enumerate(seats):
        obj = objects[oi]
        if existing:
            report['existing_backs'] += 1
            report['chairs'].append({'object_id': obj['object_id'], 'action': 'existing_back_preserved'}); continue
        b = _b(seat)
        offsets = abs(p[:, :2] - b[:2].mean(1))
        half_width = np.diff(b[:2], axis=1).ravel() / 2
        mask = ((ownership == si) & (offsets <= half_width + POLICY['seat_xy_context_margin_m']).all(1))
        proposed, diagnostics = _candidates(seat, p[mask], n[mask], rows[mask], cell)
        upper_mask = ((ownership == si) & (offsets <= half_width + .15).all(1))
        upper_patch = _upper_patch(seat, p[upper_mask], n[upper_mask], rows[upper_mask], cell)
        if upper_patch is not None:
            proposed = [row for row in proposed if (row[2]['axis'], row[2]['side']) ==
                        (upper_patch['axis'], upper_patch['side'])]
        entry = {'object_id': obj['object_id'], 'nearby_owned_chair_points': int(mask.sum()),
                 'candidates': diagnostics, 'upper_patch': upper_patch, 'rejected_collisions': []}
        if provenance['distinct_stool_class_available'] and not proposed:
            seated = (mask & (offsets <= half_width).all(1)
                      & (abs(p[:, 2] - _observed_seat_height(seat, cell)) <= .05))
            if seated.sum() >= 16 and stool_prediction[seated].mean() >= .80:
                entry['action'] = 'explicit_stool_class_without_observed_back'
                obj['backrest_status'] = 'explicit_stool_class'
                report['stool_class_candidates'].append(obj['object_id'])
                report['chairs'].append(entry)
                continue
        for _, back, evidence in proposed:
            if _add_with_table_height(boxes, obj, seat, back, evidence, entry, cell, completed=False):
                donors.append((obj['object_id'], seat, evidence))
                report['fitted_observed_backs'] += 1
                break
        else:
            pending.append((obj, seat, entry))
        report['chairs'].append(entry)
    for obj, seat, entry in pending:
        completion, reason = _completion(seat, entry['candidates'], donors, cell, entry['upper_patch'])
        if completion:
            back, evidence = completion
            if _add_with_table_height(boxes, obj, seat, back, evidence, entry, cell, completed=True):
                report['completed_backs'] += 1
                continue
            upper = evidence.get('upper_patch_corroboration') or evidence
            observed_top = max(evidence['observed_top_m'], upper['observed_top_m'])
            measured_top = np.ceil(observed_top / cell - EPS) * cell
            if back[2, 0] + .18 - EPS <= measured_top < back[2, 1] - EPS:
                abbreviated = back.copy()
                abbreviated[2, 1] = measured_top
                fitted = {**evidence, 'collision_concession': 'omit_only_unobserved_height_above_point_patch',
                          'original_completion_top_m': float(back[2, 1]),
                          'observed_top_rounded_up_m': float(measured_top)}
                if _add_back(boxes, obj, seat, abbreviated, fitted, entry, completed=True):
                    report['completed_backs'] += 1
                    continue
            reason = 'completed_back_would_intersect_other_geometry'
        elif entry['rejected_collisions']:
            reason = 'observed_back_would_intersect_other_geometry'
        entry.update(action='unresolved_backrest', completion_decision=reason)
        obj['backrest_status'] = 'unresolved'
        report['unresolved'].append(obj['object_id'])
    report['added_backs'] = report['fitted_observed_backs'] + report['completed_backs']
    report['output_backs'] = report['existing_backs'] + report['added_backs']
    report['all_original_boxes_preserved'] = boxes[:len(geometry['boxes'])] == geometry['boxes']
    report['new_positive_volume_conflicts'] = sum(_intersection(boxes[i], boxes[j])
        for i in range(len(geometry['boxes']), len(boxes)) for j in range(i))
    g.setdefault('metrics', {})['back_refinement'] = report
    g.setdefault('assumptions', []).extend(report['assumptions'])
    return g, report


def fixtures():
    seat = {'xb': [0., .5, 0., .5, .4, .5]}
    q = np.array([[.025, y, z] for y in np.arange(.025, .50, .03) for z in np.arange(.53, .75, .03)])
    n = np.tile([1., 0., 0.], (len(q), 1)); rows = np.arange(len(q))
    cand, _ = _candidates(seat, q, n, rows, .1)
    assert cand and cand[0][1][2, 0] == .5
    assert np.allclose(cand[0][1][0], [0., .1])
    assert np.isclose(cand[0][1][1].mean(), .25)
    assert not _intersection(cand[0][1], seat)
    horizontal = np.tile([0., 0., 1.], (len(q), 1))
    assert not _candidates(seat, q, horizontal, rows, .1)[0]
    narrow = q[q[:, 1] < .12]
    assert not _candidates(seat, narrow, n[:len(narrow)], rows[:len(narrow)], .1)[0]
    one_sided = q[q[:, 1] < .26]
    assert not _candidates(seat, one_sided, n[:len(one_sided)], rows[:len(one_sided)], .1)[0]
    offset = q[(q[:, 1] >= .07) & (q[:, 1] < .43)]
    aligned, _ = _candidates(seat, offset, n[:len(offset)], rows[:len(offset)], .1)
    assert aligned and np.allclose(aligned[0][1][1], [0., .5])
    weak_side = np.array([[x, .475, z] for x in np.arange(.035, .48, .025)
                         for z in np.arange(.53, .75, .025)])
    weak_normals = np.tile([.49, .62, .61], (len(weak_side), 1))
    weak_only, _ = _candidates(seat, weak_side, weak_normals, np.arange(len(weak_side)), .1)
    assert weak_only and weak_only[0][2]['axis'] == 1
    competing = np.vstack([q, weak_side])
    preferred, _ = _candidates(seat, competing, np.vstack([n, weak_normals]), np.arange(len(competing)), .1)
    assert preferred and preferred[0][2]['axis'] == 0
    competing = np.vstack([one_sided, weak_side])
    rejected, diag = _candidates(seat, competing, np.vstack([n[:len(one_sided)], weak_normals]),
                                 np.arange(len(competing)), .1)
    assert not rejected and any(row.get('weaker_directions_suppressed') for row in diag)
    high = q + np.array([0., 0., .35])
    assert not _candidates(seat, high, n, rows, .1)[0]
    donors = [(identity, seat, cand[0][2]) for identity in ('measured_1', 'measured_2')]
    upper_patch = _upper_patch(seat, q, n, rows, .1)
    assert upper_patch and (upper_patch['axis'], upper_patch['side']) == (0, 0)
    _, partial_diagnostics = _candidates(seat, one_sided, n[:len(one_sided)], rows[:len(one_sided)], .1)
    proposal, reason = _completion(seat, partial_diagnostics, donors, .1)
    assert proposal is not None and reason == 'eligible'
    completed, evidence = proposal
    assert np.allclose(completed[1], [0., .5]) and np.isclose(completed[2, 0], .5)
    assert evidence['completion_is_assumption'] and len(evidence['donor_ids']) == 2
    assert _completion(seat, partial_diagnostics, donors[:1], .1)[0] is None
    assert _completion(seat, [], donors, .1)[0] is None
    table = {'kind': 'platform', 'role': 'observed_tabletop', 'object_id': 'table',
             'xb': [.55, 1.05, 0., .50, .75, .80]}
    assert table_back_height(seat, 0, 0, [table], .05)[0] == .85
    assert table_back_height(seat, 0, 1, [table], .05)[0] is None
    blocker = {'kind': 'wall', 'xb': [0., .10, 0., .5, .80, .95]}
    boxes = [seat, table, blocker]; obj = {'box_indices': [0], 'object_id': 'fixture'}
    entry = {'rejected_collisions': []}
    _, back, evidence = cand[0]
    assert _add_with_table_height(boxes, obj, seat, back, evidence, entry, .1, completed=False)
    assert entry['table_back_height']['action'] == 'taller_candidate_conflicts'
    assert np.allclose(_b(boxes[-1]), back)
    return {'status': 'passed', 'fixtures': ['low_supported_back_is_retained',
        'horizontal_table_edge_is_not_back', 'narrow_vertical_fragment_is_not_back',
        'one_sided_strip_is_not_back', 'supported_back_is_centered_on_seat_grid',
        'armrest_does_not_replace_better_supported_back_direction',
        'upper_points_anchor_the_observed_back_direction',
        'partial_back_completed_from_two_compatible_observed_chairs',
        'forward_table_sets_target_and_far_side_does_not',
        'conflicting_target_keeps_collision_free_measured_height',
        'missing_evidence_or_donors_leaves_back_unresolved',
        'floating_vertical_patch_is_not_attached_back']}


if __name__ == '__main__':
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--prediction', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(fixtures()))
    else:
        doc = json.loads(args.geometry.read_text(encoding='utf-8-sig'))
        g = doc.get('geometry', doc.get('result', {}).get('geometry', doc))
        g, report = refine(g, args.prediction, float(g['cell']))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'geometry.json').write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({k: report[k] for k in ('input_chairs', 'existing_backs', 'added_backs', 'unresolved', 'new_positive_volume_conflicts')}))

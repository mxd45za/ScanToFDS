"""Predicted chair seats -> separated, evidence-supported Cartesian furniture.

``refine(inner_geometry, bridge_directory, cell=.1) -> (geometry, report)``.
Only a prediction bridge's pred.npz is read. No annotation, scene name, expected
count, hand ROI, new neural weights, or furniture placement is consumed. Parts
are engineering templates; an occluded chair with no measured seat stays
unresolved. Measured tops and structure stay fixed. Assumed table posts are
re-laid out after seats so they cannot punch through a chair body.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy import ndimage
from seat_spec import leg_corner_cells

_GEOM = Path(__file__).resolve().parent / 'geom'
if str(_GEOM) not in sys.path:
    sys.path.insert(0, str(_GEOM))
_f = importlib.import_module('furniture')
_ci = importlib.import_module('chair_instances')
_cf = importlib.import_module('chair_fit')
_ts = importlib.import_module('table_supports')

EPS = 1e-7
POLICY = {
    'version': 'measured_chair_distance_peaks_v3',
    'chair_height_m': [.27, .72],
    'horizontal_abs_nz_min': .55,
    'plane_window_half_m': .055,
    'height_step_m': .04,
    'seat_min_points': 24,
    'seat_min_short_side_m': .25,
    'seat_max_long_side_m': 1.05,
    'seat_max_area_m2': .75,
    'seat_coverage_min': .30,
    'seat_predicted_chair_fraction_min': .40,
    'split_raster_m': .03,
    'split_parent_long_side_min_m': .75,
    'split_parent_area_min_m2': .36,
    'split_peak_clearance_min_m': .10,
    'split_peak_separation_min_m': .28,
    'split_saddle_peak_ratio_max': .80,
    'split_child_long_side_max_m': .75,
    'split_child_short_side_min_m': .20,
    'split_child_area_max_m2': .35,
    'split_child_coverage_min': .35,
    'split_only_if_every_child_supported': True,
    'collision_template_area_removed_fraction_max': .25,
    'collision_template_measured_seat_points_retained_min': .80,
    'ground_truth_read': False,
    'manual_roi_read': False,
    'training_performed': False,
    'semantic_score_policy': 'hard predicted class; bridge confidence is never treated as accuracy',
    'support_completion': 'explicit engineering template after measured-support search; not detected legs',
    'support_completion_raw_chair_veto': True,
    'support_completion_width_cells': [2, 1],
    'count_target': None,
}


def _bounds(value):
    return np.asarray(value['xb'] if isinstance(value, dict) else value,
                      dtype=float).reshape(3, 2)


def _chair_legs(seat, room, cell, object_id):
    width, depth = np.rint((seat[:2, 1] - seat[:2, 0]) / cell).astype(int)
    positions = leg_corner_cells(width, depth)
    for col, row in positions:
        x, y = seat[:2, 0] + cell * np.array([col, row])
        leg = [[x, x + cell], [y, y + cell], [room[2, 0], seat[2, 0]]]
        part = _f._part(leg, 'chair', 'assumed_corner_leg', object_id, cell, room,
                       {'layout': 'outer_seat_corners' if len(positions) == 4 else 'coarse_grid_single_post'}, True)
        if part:
            yield part


def _split_peaks(xy, indices):
    """Split broad joined seats only at separated measured thick cores.

    Raster closing is a one-cell diagnostic to bridge sampling gaps; all child
    support and emitted extents use the original observed rows. A broad seat
    with one thick core stays one object. A weak/single/ambiguous child vetoes
    the whole split. Voronoi assignment partitions evidence, not empty space.
    """
    q = xy[indices]
    m = _ci._measure(q, .03)
    audit = {'input_points': len(q), 'input_measure': m, 'action': 'unsplit'}
    if (m['long_side_m'] < POLICY['split_parent_long_side_min_m']
            and m['area_m2'] < POLICY['split_parent_area_min_m2']):
        audit['reason'] = 'already_compact_single_seat'; return [indices], audit
    step = POLICY['split_raster_m']
    grid = np.floor(q / step).astype(np.int64)
    origin = grid.min(0) - 2
    raster = grid - origin
    shape = tuple(raster.max(0) + 3)
    if np.prod(shape, dtype=np.int64) > 2_000_000:
        audit['reason'] = 'raster_memory_guard'; return [indices], audit
    image = np.zeros(shape, bool)
    image[tuple(raster.T)] = True
    image = ndimage.binary_closing(image, structure=np.ones((3, 3), bool))
    image[tuple(raster.T)] = True
    image = ndimage.binary_fill_holes(image)
    distance = ndimage.distance_transform_edt(image) * step
    maxima = ((distance == ndimage.maximum_filter(distance, size=7))
              & (distance >= POLICY['split_peak_clearance_min_m']))
    labels, count = ndimage.label(maxima, structure=np.ones((3, 3), bool))
    peaks = []
    for i in range(1, count + 1):
        pix = np.argwhere(labels == i)
        values = distance[tuple(pix.T)]
        center = pix[values >= values.max() - EPS].mean(0)
        peaks.append({'pixel': center, 'clearance': float(values.max())})
    selected = []
    for peak in sorted(peaks, key=lambda v: (-v['clearance'], tuple(v['pixel']))):
        if any(np.linalg.norm(peak['pixel'] - old['pixel']) * step
               < POLICY['split_peak_separation_min_m'] for old in selected):
            continue
        # A saddle is required between each pair: multiple maxima on a broad
        # continuous rectangle are not evidence for multiple chair instances.
        good = True
        for old in selected:
            line = np.linspace(peak['pixel'], old['pixel'],
                               max(3, int(np.linalg.norm(peak['pixel'] - old['pixel']) * 2)))
            pix = np.rint(line).astype(int)
            saddle = float(distance[tuple(pix.T)].min())
            if saddle > POLICY['split_saddle_peak_ratio_max'] * min(peak['clearance'], old['clearance']):
                good = False; break
        if good:
            selected.append(peak)
    audit['peaks'] = [{'xy_m': ((v['pixel'] + origin) * step).tolist(),
                       'clearance_m': v['clearance']} for v in selected]
    if len(selected) < 2:
        audit['reason'] = 'no_separated_thick_cores_with_low_saddle'; return [indices], audit
    centers = np.asarray([(v['pixel'] + origin) * step for v in selected])
    assign = np.argmin(np.sum((q[:, None] - centers[None]) ** 2, axis=2), axis=1)
    output = [indices[assign == i] for i in range(len(centers))]
    measures = [_ci._measure(xy[g], .03) for g in output]
    audit['child_measures'] = measures
    valid = all(v['points'] >= POLICY['seat_min_points']
                and v['short_side_m'] >= POLICY['split_child_short_side_min_m']
                and v['long_side_m'] <= POLICY['split_child_long_side_max_m']
                and v['area_m2'] <= POLICY['split_child_area_max_m2']
                and v['coverage'] >= POLICY['split_child_coverage_min'] for v in measures)
    if not valid:
        audit['reason'] = 'one_or_more_children_lack_compact_measured_support'; return [indices], audit
    audit.update(action='split', reason='multiple_thick_cores_and_low_saddle', children=len(output))
    return output, audit


def split_seats(xy, step=.06, minimum=24):
    groups, report = _ci.split_seat_components(xy, step=step, minimum=minimum)
    output, refinements = [], []
    for group in groups:
        children, audit = _split_peaks(np.asarray(xy), group)
        output.extend(children); refinements.append(audit)
    report['distance_peak_refinements'] = refinements
    report['distance_peak_added_groups'] = len(output) - len(groups)
    report['output_groups'] = len(output)
    return output, report


def _proposals(p, n, label, weights, names, cell, room, tables):
    chair_ids = [i for i, s in enumerate(names) if s in _ts.CHAIR_NAMES]
    predicted = np.isin(label, chair_ids)
    selected = np.flatnonzero(predicted & (p[:, 2] >= room[2, 0] + .27)
                             & (p[:, 2] <= room[2, 0] + .72)
                             & (abs(n[:, 2]) >= .55))
    output = []; rejected = Counter(); splits = []; candidates = []
    if not len(selected):
        return [], {'seed_points': 0, 'rejected': {}, 'split_diagnostics': []}
    levels, counts = np.unique(np.floor(p[selected, 2] / .04).astype(int), return_counts=True)
    tested = []
    for level in sorted(range(len(levels)), key=lambda i: (-int(counts[i]), int(levels[i]))):
        z = (levels[level] + .5) * .04
        # The same plane can appear in overlapping windows; suppression only
        # saves work. Footprint/height dedup below decides final identities.
        if any(abs(z - old) < .07 for old in tested):
            continue
        tested.append(z)
        chosen = selected[abs(p[selected, 2] - z) <= .055]
        groups, diag = split_seats(p[chosen, :2], step=.06, minimum=24)
        splits.append({'height_m': z, **diag})
        for group in groups:
            rows = chosen[group]; q = p[rows]
            lo, hi = np.quantile(q, [.02, .98], axis=0)
            ext = hi[:2] - lo[:2]
            if min(ext) < .25 or max(ext) > 1.05 or np.prod(ext) > .75:
                rejected['seat_dimensions'] += 1; continue
            h = float(np.median(q[:, 2]))
            residual = float(np.quantile(abs(q[:, 2] - h), .9))
            around = (((p[:, :2] >= lo[:2] - .025) & (p[:, :2] <= hi[:2] + .025)).all(1)
                      & (abs(p[:, 2] - h) <= .07))
            purity = float((around & predicted).sum() / max(1, around.sum()))
            b = np.column_stack([lo, hi]); coverage = _f._plane_coverage(q, b)
            if purity < .40 or coverage < .30 or residual > .055:
                rejected['seat_semantics_or_planarity'] += 1; continue
            lower, relation = _f._chair_table_relation(b, h, tables, cell)
            if not lower:
                rejected['seat_too_high_for_nearby_table'] += 1; continue
            candidates.append({'bounds': b, 'height': h, 'rows': rows,
                'score': len(rows) * coverage, 'plane_points': len(rows),
                'semantic_purity': purity, 'coverage': coverage,
                'residual_p90_m': residual, 'table_height_relation': relation})
    kept = []
    for candidate in sorted(candidates, key=lambda v: (-v['score'], tuple(v['bounds'].ravel()))):
        b = candidate['bounds']; duplicate = False
        for old in kept:
            a = old['bounds']
            intersection = np.prod(np.maximum(0, np.minimum(a[:2, 1], b[:2, 1])
                                               - np.maximum(a[:2, 0], b[:2, 0])))
            if intersection / min(np.prod(a[:2, 1] - a[:2, 0]), np.prod(b[:2, 1] - b[:2, 0])) > .35:
                duplicate = True; break
        if duplicate:
            rejected['duplicate_seat_height_or_footprint'] += 1
        else:
            kept.append(candidate)
    for prop in kept:
        b = prop['bounds'].copy(); h = prop['height']
        floor = room[2, 0]
        top_index = max(2, int(np.floor((h - floor) / cell + .5 + EPS)))
        b[2] = floor + cell * np.array([top_index - 1, top_index])
        measured = p[prop['rows']]
        robust = b.copy()
        robust[:2] = np.quantile(measured[:, :2], [.05, .95], axis=0).T
        nearest = robust.copy()
        nearest[:2] = np.rint(nearest[:2] / cell) * cell
        seat_row_fraction = None
        for candidate in (nearest, robust, b):
            snapped = _f._snap(candidate, cell, room)
            if snapped is None:
                continue
            retained = ((measured[:, :2] >= snapped[:2, 0] - EPS)
                        & (measured[:, :2] <= snapped[:2, 1] + EPS)).all(1).mean()
            if min(np.ptp(snapped[:2], axis=1)) >= 3 * cell - EPS and retained >= .80:
                b, seat_row_fraction = snapped, float(retained)
                break
        else:
            b = _f._snap(b, cell, room)
        if b is None:
            rejected['outside_room_after_grid_snap'] += 1; continue
        oid = f'seat_{len(output) + 1:03d}'
        evidence = {k: v for k, v in prop.items() if k not in {'bounds', 'score', 'rows'}}
        evidence.update(source_rows_sha256=hashlib.sha256(prop['rows'].tobytes()).hexdigest(),
                        source_family='predicted_chair', prediction_score_used_as_accuracy=False,
                        modeled_seat_top_m=float(b[2, 1]),
                        seat_top_absolute_snap_error_m=float(abs(b[2, 1] - h)),
                        robust_footprint_support_fraction=seat_row_fraction,
                        neural_completion_performed=False)
        parts = [_f._part(b, 'chair', 'observed_seat_template_slab', oid, cell, room, evidence)]
        parts.extend(_chair_legs(b, room, cell, oid))
        # Fit the back after all seat rectangles and neighboring furniture are finalized.
        output.append({'object_id': oid, 'kind': 'chair', 'semantic_family': 'chair',
                       'engineering_template': True, 'verified': False, 'evidence': evidence,
                       'backrest_observed': False, 'parts': parts,
                       '_seat_points': p[prop['rows']]})
    return output, {'seed_points': len(selected), 'plane_proposals': len(candidates),
                    'deduplicated_candidates': len(output), 'rejected': dict(rejected),
                    'split_diagnostics': splits}


def _clear_template(parts, frozen, measured, cell, room):
    """Bound a rectangle approximation error without shifting observations.

    Axis-aligned outward rounding can overlap a neighbouring rotated seat at
    an otherwise empty corner. Pick a contained clear rectangle only when it
    retains >=80% of the observed seat rows and >=75% of original slab area.
    This is a declared reduced template, never evidence for absent material.
    """
    seat = parts[0]; original = _bounds(seat)
    cuts = [b for b in frozen if _cf.intersection(seat, b) is not None]
    if not cuts:
        return parts, {'action': 'unchanged_no_seat_intersection'}
    proposals = [original]
    for cut in cuts:
        proposals = [piece for p in proposals for piece in _cf.subtract_box(p, cut)]
        if len(proposals) > 64:
            return parts, {'action': 'unchanged_ambiguous_rectangle_partition'}
    total = len(measured); options = []
    for candidate in proposals:
        extent = candidate[:, 1] - candidate[:, 0]
        fraction = float(np.prod(extent[:2]) / np.prod(original[:2, 1] - original[:2, 0]))
        inside = ((measured[:, :2] >= candidate[:2, 0] - EPS)
                  & (measured[:, :2] <= candidate[:2, 1] + EPS)).all(1)
        retained = float(inside.mean()) if total else 0.
        if (min(extent[:2]) >= .25 - EPS
                and fraction >= 1 - POLICY['collision_template_area_removed_fraction_max'] - EPS
                and retained >= POLICY['collision_template_measured_seat_points_retained_min'] - EPS):
            options.append((int(inside.sum()), fraction, candidate))
    if not options:
        return parts, {'action': 'unchanged_no_small_error_clear_rectangle',
                       'conflicting_kinds': sorted({b.get('kind', '') for b in cuts})}
    _, fraction, b = max(options, key=lambda v: (v[0], v[1], tuple(-v[2].ravel())))
    keep = ((measured[:, :2] >= b[:2, 0] - EPS)
            & (measured[:, :2] <= b[:2, 1] + EPS)).all(1)
    audit = {'action': 'contained_clear_grid_template_rectangle', 'source_xb': seat['xb'],
             'selected_xb': np.round(b.ravel(), 8).tolist(), 'area_retained_fraction': fraction,
             'measured_seat_rows': total, 'retained_measured_seat_rows': int(keep.sum()),
             'measured_seat_rows_retained_fraction': float(keep.mean()),
             'source_points_moved': False, 'reduced_template_is_declared_approximation': True,
             'omitted_edge_material_is_uncertain_not_proven_absent': True}
    new_seat = copy.deepcopy(seat); new_seat['xb'] = audit['selected_xb']
    new_seat['evidence'] = {**new_seat['evidence'], 'grid_template_fit': audit}
    return [new_seat, *_chair_legs(b, room, cell, seat['object_id'])], audit


def _merge_rectangles(parts):
    parts = [np.round(np.asarray(p), 8) for p in parts]
    while True:
        found = False
        for i, a in enumerate(parts):
            for j, b in enumerate(parts[:i]):
                for axis in range(3):
                    other = [k for k in range(3) if k != axis]
                    if (np.max(abs(a[other] - b[other])) < EPS
                            and (abs(a[axis, 0] - b[axis, 1]) < EPS
                                 or abs(b[axis, 0] - a[axis, 1]) < EPS)):
                        c = a.copy(); c[axis] = [min(a[axis, 0], b[axis, 0]), max(a[axis, 1], b[axis, 1])]
                        parts[j] = c; parts.pop(i); found = True; break
                if found: break
            if found: break
        if not found: return parts


def _restore_tabletops(g, p, n, labels, names, cell):
    """Undo an old column cut only using its recorded, supported source top.

    Current cabinets and actual structure still win via exact subtraction. The
    source rectangle is never extrapolated beyond before_column_clip_xb. No
    neural/manual object mask or unobserved table position is invented.
    """
    boxes = g['boxes']; objects = g.get('template_objects', [])
    table_ids = [i for i, name in enumerate(names) if name in _ts.TABLE_NAMES]
    grouped = {}
    for i, b in enumerate(boxes):
        if b.get('role') == 'observed_tabletop' and b.get('before_column_clip_xb'):
            grouped.setdefault(str(b.get('source_surface_id', b.get('object_id'))), []).append(i)
    replacements = {}; audit = []
    for sid, indices in grouped.items():
        record = boxes[indices[0]]
        candidates = {tuple(boxes[i]['before_column_clip_xb']) for i in indices}
        if len(candidates) != 1:
            audit.append({'source_surface_id': sid, 'action': 'retain', 'reason': 'conflicting_source_extents'}); continue
        original = _bounds(next(iter(candidates)))
        height = float(np.mean(original[2]))
        source = (((p[:, :2] >= original[:2, 0] - .03) & (p[:, :2] <= original[:2, 1] + .03)).all(1)
                  & (abs(p[:, 2] - height) <= .08) & (abs(n[:, 2]) >= .55))
        count = int(source.sum()); table_count = int((source & np.isin(labels, table_ids)).sum())
        fraction = table_count / max(1, count)
        info = {'source_surface_id': sid, 'source_xb': original.ravel().tolist(),
                'horizontal_source_points': count, 'predicted_table_points': table_count,
                'predicted_table_fraction': fraction}
        if table_count < 60 or fraction < .50:
            audit.append({**info, 'action': 'retain', 'reason': 'source_top_lacks_current_table_semantics'}); continue
        blockers = [b for i, b in enumerate(boxes) if i not in indices
                    and b.get('kind') != 'chair' and not _ts.eligible_assumed_support(b)]
        pieces = [original]
        for blocker in blockers:
            pieces = [part for part0 in pieces for part in _cf.subtract_box(part0, blocker)]
            if len(pieces) > 64: break
        pieces = _merge_rectangles(pieces)
        if not pieces or len(pieces) > 12:
            audit.append({**info, 'action': 'retain', 'reason': 'current_solids_block_supported_restoration'}); continue
        old_volume = sum(_cf.volume(boxes[i]) for i in indices)
        new_volume = sum(_cf.volume(b) for b in pieces)
        if new_volume < old_volume - EPS:
            audit.append({**info, 'action': 'retain', 'reason': 'restoration_would_remove_existing_supported_surface'}); continue
        if (len(indices) == len(pieces)
                and sorted(tuple(boxes[i]['xb']) for i in indices) == sorted(tuple(b.ravel()) for b in pieces)):
            audit.append({**info, 'action': 'unchanged', 'reason': 'already_at_current_obstacle_limited_extent'}); continue
        output = []
        for j, part in enumerate(pieces):
            value = copy.deepcopy(record); value['xb'] = part.ravel().tolist()
            value['top_restoration'] = {'source': 'recorded_before_column_clip_xb_with_current_table_semantics',
                'original_extent_preserved': True, 'current_cabinets_and_structure_subtracted': True,
                'part_number': j, 'observed_points_moved': False}
            output.append(value)
        replacements[indices[0]] = output
        for i in indices[1:]: replacements[i] = []
        audit.append({**info, 'action': 'restored_supported_source_extent_then_subtracted_current_solids',
            'before_parts': len(indices), 'after_parts': len(pieces),
            'restored_volume_m3': new_volume - old_volume,
            'current_solid_limited_xb': [b.ravel().tolist() for b in pieces]})
    if replacements:
        g['boxes'], mapping = _cf.apply_frozen_replacements(boxes, replacements)
        for obj in objects:
            obj['box_indices'] = [j for i in obj.get('box_indices', []) for j in mapping[i]]
            obj['parts'] = len(obj['box_indices'])
            obj['selected_parts'] = [copy.deepcopy(g['boxes'][i]) for i in obj['box_indices']]
    return g, audit


def restore_tabletops(geometry, prediction, cell=.1):
    """Optional pre-cabinet stage to recover old column-clipped measured tops.

    Call after structural false-column removal and before storage envelopes.
    Cabinet fitting can then avoid the recovered measured top rather than let
    an inferred cabinet fill the old false-column void first. The same guarded
    restoration is repeated idempotently by refine after all solids exist.
    """
    g = copy.deepcopy(geometry)
    if abs(float(g['cell']) - float(cell)) > EPS:
        raise ValueError('Requested cell must match the geometry Cartesian grid')
    path = Path(prediction)
    path = path / 'pred.npz' if path.is_dir() else path
    with np.load(path, allow_pickle=False) as d:
        r = np.asarray(g['transform']['rotation_world_to_aligned'])
        p = d['xyz'] @ r - np.asarray(g['transform']['origin_aligned'])
        n = _f._unit_normals(d['normal'] @ r)
        label = d['label']; names = list(map(str, d['class_names']))
    rows = _f._sample(p, .03)
    g, report = _restore_tabletops(g, p[rows], n[rows], label[rows], names, cell)
    return g, {'policy': 'recorded_measured_tabletop_restoration_v1', 'actions': report,
               'training_performed': False, 'ground_truth_read': False,
               'prediction_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def _completion_supports(g, p, labels, names, cell):
    """Add collision-free continuous posts as explicit missing-shape templates.

    This fallback ignores absence of observed vertical table material, which is
    the point of a declared completion. Actual solids, full fitted chair body
    envelopes and predicted chair points remain hard vetoes. It is a connection
    guarantee in the Cartesian model, not structural engineering validation.
    """
    ground = float(np.asarray(g['transform']['crop_bounds']).reshape(3, 2)[2, 0])
    boxes = g['boxes']; objects = g.get('template_objects', [])
    chair_ids = [i for i, name in enumerate(names) if name in _ts.CHAIR_NAMES]
    chair_points = p[np.isin(labels, chair_ids)]
    bodies = _ts._chair_bodies(boxes, objects, ground, cell)
    body_boxes = [body['inflated_exclusion_xb'] for body in bodies]
    def connected_parts(parts):
        reached = {i for i, b in enumerate(parts) if _bounds(b)[2, 0] <= ground + EPS}
        pending = list(reached)
        while pending:
            i = pending.pop()
            for j, b in enumerate(parts):
                if j not in reached and _ts._touch_face(parts[i], b):
                    reached.add(j); pending.append(j)
        return [i in reached for i in range(len(parts))]
    groups = []
    for oi, owner in enumerate(objects):
        tops = [i for i in owner.get('box_indices', []) if boxes[i].get('role') == 'observed_tabletop']
        if not tops: continue
        pending = set(tops)
        while pending:
            component = {min(pending)}; pending -= component
            changed = True
            while changed:
                changed = False
                for i in sorted(pending):
                    if any(_ts._touch_face(boxes[i], boxes[j]) for j in component):
                        component.add(i); pending.remove(i); changed = True
            groups.append((oi, sorted(component)))
    audit = []; failure = []
    for oi, top_indices in groups:
        owner = objects[oi]
        parts = [boxes[i] for i in owner.get('box_indices', [])]
        connected = connected_parts(parts)
        if all(connected[owner['box_indices'].index(i)] for i in top_indices):
            audit.append({'object_id': owner['object_id'], 'top_indices': top_indices,
                          'action': 'already_floor_connected'}); continue
        tops = [_bounds(boxes[i]) for i in top_indices]
        source = boxes[top_indices[0]]
        choices = []
        for width in (2, 1):
            generated = {}
            for top in tops:
                for candidate in _ts._grid_columns(top, ground, cell, width):
                    generated[tuple(np.round(candidate.ravel(), 8))] = candidate
            for key, candidate in generated.items():
                if any(_cf.intersection(candidate, b) is not None for b in boxes): continue
                if any(_cf.intersection(candidate, b) is not None for b in body_boxes): continue
                inside = ((chair_points > candidate[:, 0] + EPS)
                          & (chair_points < candidate[:, 1] - EPS)).all(1)
                if inside.any(): continue
                choices.append((width, candidate))
        union_lo = np.min([top[:, 0] for top in tops], axis=0)
        union_hi = np.max([top[:, 1] for top in tops], axis=0)
        center = (union_lo[:2] + union_hi[:2]) / 2
        chosen = []; method = None
        # Long worktops prefer four complete legs if a spread layout is legal.
        if max(union_hi[:2] - union_lo[:2]) > 1.5 and choices:
            wide = [b for w, b in choices if w == 1]
            selected, _ = _ts._four_posts(np.column_stack([union_lo, union_hi]), wide)
            if selected is not None:
                chosen = selected; method = 'four_explicit_completion_posts'
        if not chosen and choices:
            width, post = min(choices, key=lambda v: (-v[0], float(np.linalg.norm(v[1][:2].mean(1) - center)),
                                                     tuple(v[1].ravel())))
            chosen = [post]; method = 'central_explicit_completion_post'
        if not chosen:
            item = {'object_id': owner['object_id'], 'top_indices': top_indices,
                    'reason': 'no_floor_to_tabletop_collision_free_post_in_measured_footprint'}
            audit.append({**item, 'action': 'quality_fail_support_unresolved'}); failure.append(item); continue
        new_indices = []
        for number, post in enumerate(chosen):
            b = {'xb': np.round(post.ravel(), 8).tolist(), 'kind': 'support',
                'role': 'assumed_corner_leg' if len(chosen) == 4 else 'assumed_central_support',
                'object_id': owner['object_id'], 'source_surface_id': source.get('source_surface_id', source.get('object_id')),
                'rgb': source.get('rgb', [140, 90, 45]), 'opacity': 1., 'support_is_assumed': True,
                'source': 'explicit_engineering_missing_support_completion',
                'semantic_identity_verified': False, 'verified': False,
                'evidence': {'method': method, 'recognized_physical_leg': False,
                    'measured_vertical_support_required': False, 'neural_completion_performed': False,
                    'template_completion_authorized': True, 'continuous_floor_to_tabletop': True,
                    'fitted_chair_bodies_and_predicted_chair_points_avoided': True,
                    'physical_load_capacity_validated': False, 'post_number': number}}
            new_indices.append(len(boxes)); boxes.append(b)
        owner['box_indices'].extend(new_indices)
        owner['support_is_assumed'] = True
        owner['support_missing'] = False
        owner['simplified_template_complete'] = True
        owner['complete_physical_object'] = False
        owner['engineering_support_completion'] = True
        owner['assumed_corner_legs'] = sum(boxes[i].get('role') == 'assumed_corner_leg'
                                           and boxes[i].get('support_is_assumed', False)
                                           for i in owner['box_indices'])
        owner['assumed_central_supports'] = sum(boxes[i].get('role') == 'assumed_central_support'
                                               and boxes[i].get('support_is_assumed', False)
                                               for i in owner['box_indices'])
        owner['parts'] = len(owner['box_indices'])
        owner['selected_parts'] = [copy.deepcopy(boxes[i]) for i in owner['box_indices']]
        connected = connected_parts(owner['selected_parts'])
        owner['floor_connected_parts'] = int(sum(connected))
        owner['floor_connected_fraction'] = float(np.mean(connected))
        audit.append({'object_id': owner['object_id'], 'top_indices': top_indices, 'action': method,
                      'added_post_indices': new_indices, 'xb': [boxes[i]['xb'] for i in new_indices],
                      'recognized_physical_legs': False, 'observed_surfaces_and_chairs_moved': False})
    # A second independent connection pass decides success, not a post count.
    unconnected = []
    for owner in objects:
        parts = [boxes[i] for i in owner.get('box_indices', [])]
        if not parts: continue
        connected = connected_parts(parts)
        for j, part in enumerate(parts):
            if part.get('role') == 'observed_tabletop' and not connected[j]:
                unconnected.append({'object_id': owner['object_id'], 'top_xb': part['xb']})
        if any(part.get('role') == 'observed_tabletop' for part in parts):
            owner['support_missing'] = any(part.get('role') == 'observed_tabletop' and not connected[j]
                                          for j, part in enumerate(parts))
            owner['simplified_template_complete'] = not owner['support_missing']
    return g, {'policy': 'declared_engineering_completion_after_measured_support_search_v1',
               'tables': audit, 'quality_pass': not bool(unconnected),
               'unconnected_tabletops': unconnected, 'failures': failure,
               'added_posts': sum(len(v.get('added_post_indices', [])) for v in audit),
               'training_performed': False, 'physical_load_capacity_validated': False}


def refine(geometry, prediction, cell=.1):
    """Return copied inner geometry and a serializable measured-support audit."""
    g = copy.deepcopy(geometry)
    if abs(float(g['cell']) - float(cell)) > EPS:
        raise ValueError('Requested cell must match the geometry Cartesian grid')
    path = Path(prediction)
    path = path / 'pred.npz' if path.is_dir() else path
    with np.load(path, allow_pickle=False) as d:
        xyz = d['xyz']; n = d['normal']; label = d['label']; names = list(map(str, d['class_names']))
        weights = d['confidence']
    rotation = np.asarray(g['transform']['rotation_world_to_aligned'])
    p = xyz @ rotation - np.asarray(g['transform']['origin_aligned'])
    n = _f._unit_normals(n @ rotation)
    room = np.asarray(g['transform']['crop_bounds'], float).reshape(3, 2)
    valid = (np.isfinite(p).all(1) & np.isfinite(n).all(1)
             & (p >= room[:, 0]).all(1) & (p <= room[:, 1]).all(1))
    rows = np.flatnonzero(valid)
    rows = rows[_f._sample(p[rows], .03)]
    p, n, label, weights = p[rows], n[rows], label[rows], weights[rows]
    g, top_restoration = _restore_tabletops(g, p, n, label, names, cell)
    old_boxes = g['boxes']; old_objects = g.get('template_objects', [])
    retained = [i for i, b in enumerate(old_boxes)
                if b.get('kind') != 'chair' and not _ts.eligible_assumed_support(b)]
    mapping = {old: new for new, old in enumerate(retained)}
    boxes = [old_boxes[i] for i in retained]
    objects = [copy.deepcopy(o) for o in old_objects if o.get('kind') != 'chair']
    for o in objects:
        previous = list(o.get('box_indices', []))
        o['box_indices'] = [mapping[i] for i in previous if i in mapping]
        if any(i not in mapping for i in previous):
            o['support_layout_pending'] = True
        o['parts'] = len(o['box_indices'])
        o['selected_parts'] = [copy.deepcopy(boxes[i]) for i in o['box_indices']]
    tables = [b for b in boxes if b.get('role') == 'observed_tabletop'
              and b.get('kind') in {'platform', 'table'} and not b.get('support_is_assumed', False)]
    proposals, fit = _proposals(p, n, label, weights, names, cell, room, tables)
    rejected = []; conflicts = []; accepted = []
    chair_ids = [i for i, s in enumerate(names) if s in _ts.CHAIR_NAMES]
    chair_points = p[np.isin(label, chair_ids)]
    for obj in proposals:
        parts = obj.pop('parts')
        measured = obj.pop('_seat_points')
        parts, fit_audit = _clear_template(parts, boxes, measured, cell, room)
        obj['grid_template_fit'] = fit_audit
        resolved = _cf.resolve_chair(parts, boxes, cell, chair_points=chair_points)
        if not resolved['accepted']:
            rejected.append({'object_id': obj['object_id'], 'reason': resolved['audit']['reason'],
                             'bounds': parts[0]['xb'], 'evidence': obj['evidence'],
                             'collision_audit': resolved['audit']})
            continue
        if resolved['frozen_replacements']:
            raise AssertionError('Deferred assumed table supports unexpectedly left in frozen geometry')
        parts = resolved['parts']
        for part in parts:
            part['rgb'] = [80, 111, 139]
        obj.update(box_indices=list(range(len(boxes), len(boxes) + len(parts))),
                   parts=len(parts), selected_parts=copy.deepcopy(parts), formal_export=True,
                   semantic_identity_verified=False, collision_resolution=resolved['audit'],
                   assumed_corner_legs_requested=sum(p['role'] == 'assumed_corner_leg' for p in parts),
                   backrest_exported=False)
        if resolved['audit']['actions'] or fit_audit['action'] == 'contained_clear_grid_template_rectangle':
            conflicts.append({'object_id': obj['object_id'], 'resolved': True,
                              'template_fit': fit_audit, 'actions': resolved['audit']['actions']})
        boxes.extend(parts); objects.append(obj); accepted.append(obj['object_id'])
    g['boxes'] = boxes; g['template_objects'] = objects
    g, supports = _ts.reconcile(g, evidence={'p': p, 'n': n, 'label': label,
                                            'confidence': weights, 'names': names})
    g, support_completion = _completion_supports(g, p, label, names, cell)
    assumptions = [
        'Seat extents require predicted chair class and observed horizontal support; unseen chairs are not fabricated.',
        'Separated children require distinct thick measured cores, a low connecting saddle, and compact two-dimensional support in every child.',
        'Four chair legs and grid-aligned seat/back slabs are declared geometric templates, not recognized CAD or learned completion.',
        'Assumed table supports yield to chairs and source occupancy; unresolved supports are recorded rather than passed through chairs.',
        'Structure, cabinet solids, and measured table surfaces are frozen; conflicting chairs remain unresolved.',
        'A contained clear seat rectangle may omit at most 25% of the outward-snapped template area while retaining at least 80% of observed seat rows. Omitted edge material is uncertain; source points never move.',
        'If measured-support search leaves a tabletop floating, explicit continuous engineering posts may be completed inside the supported tabletop footprint while avoiding all existing solids and chairs. These posts are assumptions, not detected legs or load-bearing calculations.',
    ]
    report = {'policy': dict(POLICY), 'prediction_path': str(path),
        'prediction_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'sampled_geometry_points': len(p), 'previous_chair_objects': sum(o.get('kind') == 'chair' for o in old_objects),
        'accepted_chairs': len(accepted), 'accepted_object_ids': accepted,
        'proposal_fitting': fit, 'rejected': rejected, 'conflicts': conflicts,
        'assumptions': assumptions, 'table_supports': supports,
        'top_restoration': top_restoration, 'support_completion': support_completion,
        'quality_pass': support_completion['quality_pass'],
        'rejected_count': len(rejected), 'all_rejections_recorded': True,
        'ground_truth_read': False, 'manual_roi_read': False, 'training_performed': False,
        'structural_and_observed_table_parts_unchanged': all(b in g['boxes'] for b in boxes if b.get('kind') != 'chair'),
    }
    g.setdefault('metrics', {})['seat_refinement'] = report
    g.setdefault('assumptions', []).extend(assumptions)
    return g, report


def _fixtures():
    """Algorithmic evidence fixtures, independent of any measured room."""
    a = np.array([[x, y] for x in np.arange(.015, .45, .03) for y in np.arange(.015, .45, .03)])
    b = a + np.array([.58, 0.])
    bridge = np.array([[x, .22] for x in np.arange(.43, .61, .03)])
    xy = np.concatenate([a, b, bridge])
    split, _ = _split_peaks(xy, np.arange(len(xy)))
    assert len(split) == 2 and sum(map(len, split)) == len(xy)
    rectangle = np.array([[x, y] for x in np.arange(.015, .85, .03) for y in np.arange(.015, .45, .03)])
    single, _ = _split_peaks(rectangle, np.arange(len(rectangle)))
    assert len(single) == 1
    noisy = np.concatenate([a, a[:10] + [.65, 0.]])
    remain, _ = _split_peaks(noisy, np.arange(len(noisy)))
    assert len(remain) == 1
    room = np.array([[0., 2.], [0., 2.], [0., 3.]])
    seat = {'xb': [0., .5, 0., .5, .4, .5], 'kind': 'chair',
            'role': 'observed_seat_template_slab', 'object_id': 'fixture',
            'evidence': {}, 'support_is_assumed': False}
    # Empty rounded edge may be removed; the measured core stays fixed.
    core = np.array([[x, y, .44] for x in np.arange(.12, .49, .03)
                    for y in np.arange(.02, .49, .03)])
    before = core.copy()
    clear, audit = _clear_template([seat], [{'xb': [0., .1, 0., .5, 0., 3.], 'kind': 'wall'}], core, .1, room)
    assert audit['action'] == 'contained_clear_grid_template_rectangle'
    assert clear[0]['xb'] == [.1, .5, 0., .5, .4, .5] and np.array_equal(core, before)
    assert all(_cf.intersection(p, [0., .1, 0., .5, 0., 3.]) is None for p in clear)
    # Large or unsupported clipping is refused, not silently counted a seat.
    unchanged, audit = _clear_template([seat], [{'xb': [0., .3, 0., .5, 0., 3.], 'kind': 'wall'}], core, .1, room)
    assert unchanged[0]['xb'] == seat['xb']
    assert audit['action'] == 'unchanged_no_small_error_clear_rectangle'
    floating = {'cell': .1, 'transform': {'crop_bounds': [0., 2., 0., 2., 0., 3.]},
                'boxes': [{'xb': [.0, 1., .0, 1., .7, .8], 'kind': 'platform',
                           'role': 'observed_tabletop', 'object_id': 'top',
                           'source_surface_id': 'top', 'support_is_assumed': False}],
                'template_objects': [{'object_id': 'unit', 'kind': 'station', 'box_indices': [0]}]}
    completed, connection = _completion_supports(copy.deepcopy(floating), np.zeros((0, 3)),
                                                np.zeros(0, int), ['chair'], .1)
    assert connection['quality_pass'] and connection['added_posts'] == 1
    post = completed['boxes'][-1]
    assert post['support_is_assumed'] and not post['evidence']['recognized_physical_leg']
    assert post['xb'][4:] == [0., .7]
    obstructed = copy.deepcopy(floating)
    obstructed['boxes'].append({'xb': [0., 1., 0., 1., 0., .7], 'kind': 'cabinet'})
    _, failed = _completion_supports(obstructed, np.zeros((0, 3)), np.zeros(0, int), ['chair'], .1)
    assert not failed['quality_pass'] and failed['unconnected_tabletops']
    clipped = copy.deepcopy(floating)
    clipped['boxes'][0]['xb'] = [0., .8, 0., 1., .7, .8]
    clipped['boxes'][0]['before_column_clip_xb'] = [0., 1., 0., 1., .7, .8]
    points = np.array([[x, y, .75] for x in np.arange(.02, 1., .03) for y in np.arange(.02, 1., .03)])
    normal = np.tile([0., 0., 1.], (len(points), 1))
    restored, restoration = _restore_tabletops(clipped, points, normal, np.zeros(len(points), int), ['table'], .1)
    assert restored['boxes'][0]['xb'] == [0., 1., 0., 1., .7, .8]
    assert restoration[0]['restored_volume_m3'] > 0
    return {'status': 'passed', 'fixtures': ['joined_seats_split_with_full_measured_row_partition',
        'wide_single_rectangle_not_split', 'unsupported_child_vetoes_split',
        'bounded_empty_edge_template_fit_preserves_source_coordinates',
        'large_collision_vetoes_template_fit', 'unobserved_support_declared_and_connected',
        'blocked_support_fails_quality_explicitly', 'old_clipped_top_restored_only_with_semantics']}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--prediction', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(_fixtures()))
    else:
        if not args.geometry or not args.prediction or not args.out:
            parser.error('--geometry, --prediction, --out are required')
        doc = json.loads(args.geometry.read_text(encoding='utf-8-sig'))
        g = doc.get('result', {}).get('geometry', doc.get('geometry', doc))
        g, report = refine(g, args.prediction, cell=float(g['cell']))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'geometry.json').write_text(json.dumps(g, ensure_ascii=False, indent=2), encoding='utf-8')
        (args.out / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'accepted_chairs': report['accepted_chairs'], 'rejected_count': report['rejected_count'],
                          'support_layout': report['table_supports'].get('support_layout_counts')}))

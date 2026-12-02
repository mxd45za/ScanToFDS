"""Evidence-gated structural repair, independent of scene names and annotations.

``refine(geometry, prediction, cell=.1)`` returns a deep-copied geometry and a
JSON-serializable receipt. ``prediction`` is a bridge directory containing
pred.npz, or a mapping with xyz/normal/label/class_names (for controlled tests).
All observations are transformed with geometry['transform']; no GT is read.
Structural merging is exact. Measured exterior planes may replace or trim
an unsupported dilated footprint when observations pass the evidence gates.
"""
from __future__ import annotations

from collections import Counter
import copy
from pathlib import Path

import numpy as np

POLICY = {
    'version': 'structural_evidence_measured_planes_and_exact_union_v4',
    'column_semantic_fraction_min': .30,
    'column_support_points_min': 30,
    'column_observed_height_fraction_min': .65,
    'column_height_bin_m': .20,
    'column_height_coverage_min': .55,
    'column_perpendicular_face_fraction_min': .08,
    'column_perpendicular_face_points_min': 12,
    'column_furniture_counterevidence_max': .45,
    'normal_direction_min': .75,
    'balanced_evidence_voxel_m': .05,
    'wall_plane_support_points_min': 30,
    'wall_plane_residual_m': .075,
    'wall_plane_height_fraction_min': .50,
    'maximum_dense_grid_cells': 12_000_000,
    'rectangular_floor_capture_min': .95,
    'rectangular_wall_span_fraction_min': .55,
    'rectangular_plane_height_fraction_min': .65,
    'rectangular_inferred_slab_change_fraction_max': .20,
    'rectangular_removed_slab_observed_floor_fraction_max': .05,
    'rectangular_min_observed_floor_area_fraction': .30,
    'slab_auto_hole_area_max_m2': .80,
    'slab_auto_hole_span_max_m': 1.50,
    'slab_auto_observed_cell_fraction_min': .25,
    'slab_auto_plane_residual_m': .10,
    'scene_specific_parameters': False,
    'manual_regions_or_ground_truth_read': False,
    'learned_completion': False,
}


def _bounds(value):
    a = np.asarray(value, dtype=float).reshape(3, 2)
    if not np.isfinite(a).all() or (a[:, 1] <= a[:, 0]).any():
        raise ValueError('Bounds must have finite positive dimensions')
    return a


def _load(prediction, g):
    if isinstance(prediction, dict):
        d = prediction
    else:
        p = Path(prediction)
        with np.load(p / 'pred.npz' if p.is_dir() else p, allow_pickle=False) as z:
            d = {k: z[k].copy() for k in z.files}
    xyz = np.asarray(d['xyz'], float)
    n = np.asarray(d['normal'], float)
    labels = np.asarray(d.get('label', d.get('labels')))
    names = tuple(map(str, d['class_names']))
    if xyz.shape != n.shape or xyz.ndim != 2 or xyz.shape[1] != 3 or labels.shape != (len(xyz),):
        raise ValueError('Prediction XYZ, normals and labels must have identical point order')
    if not np.isfinite(xyz).all() or not np.isfinite(n).all():
        raise ValueError('Nonfinite prediction coordinates/normals')
    transform = g['transform']
    r = np.asarray(transform['rotation_world_to_aligned'], float)
    p = xyz @ r - np.asarray(transform['origin_aligned'], float)
    n = n @ r
    length = np.linalg.norm(n, axis=1)
    n /= np.maximum(length[:, None], 1e-12)
    # Equal spatial weighting prevents a scan-density gradient from deciding identity.
    keys = np.floor(p / POLICY['balanced_evidence_voxel_m']).astype(np.int64)
    _, take = np.unique(keys, axis=0, return_index=True)
    take.sort()
    return p[take], n[take], labels[take], names


def _inside(points, bounds, margin=0.):
    b = np.asarray(bounds, float).reshape(3, 2)
    return ((points >= b[:, 0]-margin) & (points <= b[:, 1]+margin)).all(axis=1)


def _slice(xb, domain, cell, shape):
    b = np.asarray(xb, float).reshape(3, 2)
    raw = (b-domain[:, 0, None])/cell
    if not np.allclose(raw, np.rint(raw), atol=1e-5, rtol=0):
        raise ValueError('Structural refinement requires cell-aligned input bounds')
    ij = np.rint(raw).astype(int)
    if (ij[:, 0] < 0).any() or (ij[:, 1] > shape).any():
        raise ValueError('Box outside geometry domain')
    return tuple(slice(int(a), int(b)) for a, b in ij)


def _cover2d(mask):
    def cover(m):
        live, done = {}, []
        for rowid, row in enumerate(m):
            edges = np.diff(np.r_[False, row, False].astype(np.int8))
            runs = zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
            current = {}
            for a, b in runs:
                key = (int(a), int(b)); old = live.pop(key, None)
                current[key] = (old[0] if old else rowid, rowid+1, int(a), int(b))
            done.extend(live.values()); live = current
        return done + list(live.values())
    a = cover(mask)
    b = [(c, d, a, b) for a, b, c, d in cover(mask.T)]
    return min((a, b), key=len)


def _cuboids(mask):
    """Exact disjoint box union, trying all three extrusion axes."""
    candidates = []
    for axis in range(3):
        order = [i for i in range(3) if i != axis] + [axis]
        m = mask.transpose(order)
        live, done = {}, []
        for z in range(m.shape[2]):
            current = {}
            for a, b, c, d in _cover2d(m[:, :, z]):
                key = (a, b, c, d); old = live.pop(key, None)
                current[key] = [a, b, c, d, old[4] if old else z, z+1]
            done.extend(live.values()); live = current
        done.extend(live.values())
        inverse = np.argsort(order)
        candidates.append([np.asarray(row).reshape(3, 2)[inverse] for row in done])
    return min(candidates, key=len)


def _column_test(box, p, n, labels, names, height, floor, cell, segments):
    b = _bounds(box['xb'])
    selected = _inside(p, b, min(.05, cell/2))
    q, normal, l = p[selected], n[selected], labels[selected]
    vertical = np.abs(normal[:, 2]) < .5
    q, normal, l = q[vertical], normal[vertical], l[vertical]
    count = len(q)
    classes = Counter(names[int(k)] for k in l)
    fraction = classes.get('column', 0)/max(count, 1)
    furniture = sum(classes.get(k, 0) for k in ('bookcase', 'table', 'chair', 'sofa'))/max(count, 1)
    wall = classes.get('wall', 0)/max(count, 1)
    observed = np.quantile(q[:, 2], [.02, .98]) if count else np.array([floor, floor])
    span = float(observed[1]-observed[0])
    occupied = np.unique(np.floor((q[:, 2]-floor)/.2).astype(int)) if count else []
    coverage = len(occupied)/max(1, int(np.ceil(height/.2)))
    faces = []
    for axis in (0, 1):
        ids = np.abs(normal[:, axis]) >= .75
        f = q[ids]
        bins = np.unique(np.floor((f[:, 2]-floor)/.2).astype(int)) if len(f) else []
        faces.append({'axis': axis, 'points': len(f), 'height_bin_count': len(bins),
                      'height_coverage': len(bins)/max(1, int(np.ceil(height/.2)))})
    touched_axes = set()
    for segment in segments:
        axis = int(segment['axis']); u = 1-axis
        pos = float(segment.get('snapped_plane_m', segment['plane_m']))
        along = segment.get('snapped_along_bounds_m', segment['along_bounds_m'])
        if b[axis, 0]-cell <= pos <= b[axis, 1]+cell and min(b[u, 1], along[1]) > max(b[u, 0], along[0]):
            touched_axes.add(axis)
    reasons = []
    if count < POLICY['column_support_points_min']: reasons.append('insufficient_observed_vertical_surface')
    if fraction < .30: reasons.append('insufficient_neural_column_semantics')
    if span < .65*height: reasons.append('observed_column_height_too_short')
    if coverage < .55: reasons.append('vertical_height_support_not_continuous_enough')
    for face in faces:
        if face['points'] < max(12, .08*count) or face['height_coverage'] < .40:
            reasons.append('missing_perpendicular_vertical_face_'+str(face['axis']))
    if furniture > .45 and fraction < .60: reasons.append('furniture_semantics_counterevidence')
    if wall > .60 and fraction < .50: reasons.append('wall_semantics_counterevidence')
    if len(touched_axes) == 2 and fraction < .60: reasons.append('wall_corner_without_independent_column_evidence')
    if abs(b[2, 0]-floor) > cell+1e-6 or abs(b[2, 1]-(floor+height)) > cell+1e-6:
        reasons.append('candidate_does_not_connect_existing_floor_and_ceiling')
    return {'object_id': box.get('object_id'), 'xb': box['xb'], 'accepted': not reasons,
            'rejection_reasons': reasons, 'balanced_vertical_surface_points': count,
            'class_counts': dict(classes), 'column_fraction': fraction,
            'furniture_fraction': furniture, 'wall_fraction': wall,
            'observed_z_quantiles_m': observed.tolist(), 'observed_height_fraction': span/max(height, 1e-12),
            'height_coverage': coverage, 'perpendicular_faces': faces,
            'touching_supported_wall_axes': sorted(touched_axes), 'human_verified': False}


def _wall_support(xb, p, n, labels, names, segments, height, cell):
    b = np.asarray(xb, float).reshape(3, 2)
    options = []
    structural = np.isin(labels, [names.index(k) for k in ('wall', 'door', 'window', 'board') if k in names])
    for segment in segments:
        axis = int(segment['axis']); u = 1-axis
        pos = float(segment['plane_m'])
        sb = segment.get('solid_normal_bounds_m')
        along = segment.get('snapped_along_bounds_m', segment['along_bounds_m'])
        if sb is None or min(b[axis, 1], sb[1]) <= max(b[axis, 0], sb[0]): continue
        if min(b[u, 1], along[1]) <= max(b[u, 0], along[0]): continue
        ids = structural & (np.abs(p[:, axis]-pos) <= .075) & (np.abs(n[:, axis]) >= .75)
        ids &= (p[:, u] >= along[0]-cell) & (p[:, u] <= along[1]+cell)
        q = p[ids]
        span = float(np.ptp(q[:, 2])) if len(q) else 0.
        if len(q) >= 30 and span >= .50*height:
            options.append({'segment_id': segment.get('segment_id'), 'axis': axis,
                            'measured_plane_m': pos, 'support_points': len(q),
                            'observed_height_m': span, 'original_wall_bounds': xb})
    return options


def _plane_candidates(p, n, labels, names, floor, height, cell):
    """Propose measured walls despite furniture hiding their lower surfaces.

    This independent audit relaxes only the lower-wall visibility requirement:
    the top, total height, broad along-wall span and class evidence remain
    mandatory. A window recess alone is not an independent room wall.
    """
    candidates, rejected = [], []
    wall_id = names.index('wall') if 'wall' in names else -100
    structural = np.isin(labels, [names.index(k) for k in ('wall', 'door', 'window') if k in names])
    for axis in (0, 1):
        vertical = (np.abs(n[:, axis]) >= .75) & (p[:, 2] >= floor+.1) & (p[:, 2] <= floor+height-.05)
        seed = p[vertical & structural]
        if len(seed) < 30: continue
        bins, counts = np.unique(np.rint(seed[:, axis]/.05).astype(int), return_counts=True)
        used = []
        for key, count in sorted(zip(bins, counts), key=lambda v: -v[1]):
            center = key*.05
            if count < 8 or any(abs(center-old) < max(.15, 1.5*cell)-1e-7 for old in used): continue
            near = vertical & (np.abs(p[:, axis]-center) <= .075)
            q = p[near]; labs = labels[near]
            if len(q) < 30: continue
            pos = float(np.median(q[:, axis])); used.append(pos)
            q = q[np.abs(q[:, axis]-pos) <= .075]
            labs = labs[np.abs(p[near, axis]-pos) <= .075]
            za, zb = np.quantile(q[:, 2], [.03, .97])
            ua, ub = np.quantile(q[:, 1-axis], [.03, .97])
            c = Counter(names[int(v)] for v in labs)
            wall_fraction = float((labs == wall_id).mean())
            semantic_fraction = sum(c.get(k, 0) for k in ('wall', 'door', 'window'))/len(q)
            residual = float(np.quantile(np.abs(q[:, axis]-np.median(q[:, axis])), .90))
            row = {'axis': axis, 'plane_m': float(np.median(q[:, axis])), 'support_points': len(q),
                   'along_bounds_m': [float(ua), float(ub)], 'observed_z_m': [float(za), float(zb)],
                   'height_fraction': float((zb-za)/height), 'wall_fraction': wall_fraction,
                   'structural_semantic_fraction': semantic_fraction, 'class_counts': dict(c),
                   'plane_residual_p90_m': residual, 'rejection_reasons': []}
            reasons = row['rejection_reasons']
            if semantic_fraction < .60 or wall_fraction < .40: reasons.append('not_a_wall_identity_plane')
            if zb-za < .65*height: reasons.append('insufficient_observed_wall_height')
            if za > floor+.35*height or zb < floor+.85*height: reasons.append('wall_does_not_reach_upper_boundary')
            if ub-ua < 1.: reasons.append('short_along_wall_plane')
            if residual > .05: reasons.append('wall_plane_residual_too_large')
            (rejected if reasons else candidates).append(row)
    return candidates, rejected


def _near_rectangle(g, p, n, labels, names, domain, shape, cell, retained, wall_mask, floor, height):
    """Conservative four-independent-plane mode; otherwise keep old footprint."""
    from scipy.ndimage import distance_transform_cdt
    candidates, rejected = _plane_candidates(p, n, labels, names, floor, height, cell)
    receipt = {'mode': 'four_independent_measured_wall_planes', 'accepted': False,
               'candidate_planes': candidates, 'rejected_plane_proposals': rejected,
               'selected_planes': [], 'rejection_reasons': [],
               'maximum_inferred_slab_change_fraction': POLICY['rectangular_inferred_slab_change_fraction_max'],
               'independent_offset_planes_preserved': True}
    floor_ids = (labels == names.index('floor')) & (np.abs(p[:, 2]-floor) <= .10) & (np.abs(n[:, 2]) >= .70) if 'floor' in names else np.zeros(len(p), bool)
    fp = p[floor_ids]
    if len(fp) < 100:
        receipt['rejection_reasons'].append('insufficient_independent_observed_floor'); return None, receipt
    edge = np.quantile(fp[:, :2], [.02, .98], axis=0).T
    selected = []
    for axis in (0, 1):
        options = [row for row in candidates if row['axis'] == axis]
        pair = []
        for end in (0, 1):
            close = [row for row in options if abs(row['plane_m']-edge[axis, end]) <= max(.60, .10*np.ptp(fp[:, axis]))]
            if close: pair.append(min(close, key=lambda row: abs(row['plane_m']-edge[axis, end])))
        if len(pair) != 2 or pair[0] is pair[1] or pair[0]['plane_m'] >= pair[1]['plane_m']:
            receipt['rejection_reasons'].append('missing_independently_supported_opposite_wall_pair_axis_'+str(axis))
        else: selected.extend(pair)
    if len(selected) != 4: return None, receipt
    bounds = np.array([[selected[0]['plane_m'], selected[1]['plane_m']],
                       [selected[2]['plane_m'], selected[3]['plane_m']]])
    bounds = np.rint(bounds/cell)*cell
    receipt['selected_planes'] = selected
    receipt['proposed_inner_bounds_xy_m'] = bounds.ravel().tolist()
    captured = ((fp[:, :2] >= bounds[:, 0]) & (fp[:, :2] <= bounds[:, 1])).all(1)
    receipt['observed_floor_capture_fraction'] = float(captured.mean())
    if captured.mean() < .95: receipt['rejection_reasons'].append('four_wall_rectangle_does_not_capture_observed_floor')
    for row in selected:
        u = 1-row['axis']; a, b = row['along_bounds_m']
        fraction = max(0., min(b, bounds[u, 1])-max(a, bounds[u, 0]))/np.ptp(bounds[u])
        row['proposed_boundary_along_support_fraction'] = fraction
        if fraction < .55: receipt['rejection_reasons'].append('proposed_boundary_has_short_observed_support')
    for row in candidates:
        if any(row is q for q in selected): continue
        axis = row['axis']; u = 1-axis
        if bounds[axis, 0]+.15 < row['plane_m'] < bounds[axis, 1]-.15:
            a, b = row['along_bounds_m']
            fraction = max(0., min(b, bounds[u, 1])-max(a, bounds[u, 0]))/np.ptp(bounds[u])
            if fraction >= .25:
                receipt['rejection_reasons'].append('independent_measured_interior_or_offset_wall_plane')
                receipt.setdefault('protected_offset_planes', []).append(row)
    cells = np.unique(np.floor(fp[captured, :2]/cell).astype(int), axis=0)
    observed_area_fraction = len(cells)*cell**2/float(np.prod(np.ptp(bounds, axis=1)))
    receipt['observed_floor_area_fraction'] = observed_area_fraction
    if observed_area_fraction < .30: receipt['rejection_reasons'].append('observed_floor_too_sparse_for_rectangular_mode')
    thickness = 2*cell
    outer = bounds+np.array([[-thickness, thickness], [-thickness, thickness]])
    xb = np.array([outer[0], outer[1], [floor-2*cell, floor]]).ravel()
    try: target_slice = _slice(xb, domain, cell, shape)
    except ValueError:
        receipt['rejection_reasons'].append('proposed_rectangle_outside_original_domain'); return None, receipt
    old_floor = np.zeros(tuple(shape[:2]), bool)
    for b in retained:
        if b['kind'] == 'floor': old_floor[_slice(b['xb'], domain, cell, shape)[:2]] = True
    target_floor = np.zeros_like(old_floor); target_floor[target_slice[:2]] = True
    if not old_floor.any():
        receipt['rejection_reasons'].append('missing_original_floor_occupancy'); return None, receipt
    to_target = distance_transform_cdt(~target_floor, metric='chessboard')
    to_old = distance_transform_cdt(~old_floor, metric='chessboard')
    displacement = max(int(to_target[old_floor].max()), int(to_old[target_floor].max()))*cell
    receipt.update(maximum_boundary_cell_correction_m=displacement,
                   removed_old_slab_area_m2=int((old_floor & ~target_floor).sum())*cell**2,
                   added_slab_area_m2=int((target_floor & ~old_floor).sum())*cell**2)
    changed_fraction = float((old_floor ^ target_floor).sum()/max(1, old_floor.sum()))
    receipt['inferred_slab_changed_area_fraction'] = changed_fraction
    if changed_fraction > .20+1e-7: receipt['rejection_reasons'].append('inferred_slab_correction_exceeds_twenty_percent')
    # Old dilation cells have no privileged status: they may be removed when
    # observations support four walls. Actual floor observations remain a veto.
    fp_ij = np.floor((fp[:, :2]-domain[:2, 0])/cell).astype(int)
    valid = ((fp_ij >= 0) & (fp_ij < shape[:2])).all(1)
    covered = np.zeros(len(fp), bool)
    covered[valid] = target_floor[tuple(fp_ij[valid].T)]
    removed_observed_fraction = float((~covered).mean())
    receipt['observed_floor_points_outside_proposed_outer_slab_fraction'] = removed_observed_fraction
    if removed_observed_fraction > .05:
        receipt['rejection_reasons'].append('removed_inferred_slab_contains_substantial_observed_floor')
    new_walls = np.zeros(tuple(shape), bool)
    inner = np.rint((bounds-domain[:2, 0, None])/cell).astype(int)
    outer_ij = np.rint((outer-domain[:2, 0, None])/cell).astype(int)
    zi = np.rint((np.array([floor, floor+height])-domain[2, 0])/cell).astype(int)
    new_walls[outer_ij[0,0]:outer_ij[0,1], outer_ij[1,0]:outer_ij[1,1], zi[0]:zi[1]] = True
    new_walls[inner[0,0]:inner[0,1], inner[1,0]:inner[1,1], zi[0]:zi[1]] = False
    # Openings/panels remain their own semantic geometry. Never swallow furniture.
    panel_kinds = {'window', 'door', 'board', 'column'}
    for b in retained:
        if b['kind'] in {'floor', 'wall', 'ceiling'}: continue
        sl = _slice(b['xb'], domain, cell, shape)
        if b['kind'] in panel_kinds: new_walls[sl] = False
        elif new_walls[sl].any():
            receipt['rejection_reasons'].append('proposed_wall_intersects_existing_furniture_'+str(b.get('object_id', b['kind'])))
    for hole in g.get('holes', []): new_walls[_slice(hole['xb'], domain, cell, shape)] = False
    receipt['wall_added_volume_m3'] = int((new_walls & ~wall_mask).sum())*cell**3
    receipt['wall_removed_volume_m3'] = int((wall_mask & ~new_walls).sum())*cell**3
    if receipt['rejection_reasons']:
        receipt['needs_review'] = True; return None, receipt
    floor_mask = np.zeros(tuple(shape), bool); floor_mask[target_slice] = True
    ceiling_mask = np.zeros(tuple(shape), bool)
    top = [*outer[0], *outer[1], floor+height, floor+height+2*cell]
    ceiling_mask[_slice(top, domain, cell, shape)] = True
    receipt.update(accepted=True, needs_review=False, wall_positions_from_observations=True,
                   slab_completion_and_two_cell_wall_thickness_are_assumptions=True,
                   corrected_wall_plane_coordinates_m=[float(row['plane_m']) for row in selected])
    return {'wall': new_walls, 'floor': floor_mask, 'ceiling': ceiling_mask}, receipt


def _reindex(g):
    by_id = {}
    for i, b in enumerate(g['boxes']):
        if b.get('object_id'): by_id.setdefault(b['object_id'], []).append(i)
    objects = []
    for obj in g.get('template_objects', []):
        ids = {obj.get('object_id')}
        ids.update(b.get('object_id') for b in obj.get('selected_parts', []) if b.get('object_id'))
        inds = sorted({i for oid in ids for i in by_id.get(oid, [])})
        if not inds: continue
        obj['box_indices'] = inds
        obj['selected_parts'] = [copy.deepcopy(g['boxes'][i]) for i in inds]
        obj['parts'] = len(inds)
        objects.append(obj)
    g['template_objects'] = objects
    # Old wall_indices described the pre-merge wall list. Retain those as
    # history, and expose actual current neighbours instead of stale indices.
    for item in g.get('holes', []) + g.get('element_objects', []):
        if 'wall_indices' not in item or 'xb' not in item: continue
        item.setdefault('pre_structural_repair_wall_indices', item['wall_indices'][:])
        bound = np.asarray(item['xb'], float).reshape(3, 2)
        touching = []
        for index, box in enumerate(g['boxes']):
            if box['kind'] != 'wall': continue
            other = np.asarray(box['xb'], float).reshape(3, 2)
            extent = np.minimum(bound[:, 1], other[:, 1])-np.maximum(bound[:, 0], other[:, 0])
            if (extent >= -1e-7).all() and (extent > 1e-7).sum() >= 2: touching.append(index)
        item['wall_indices'] = touching
        item['wall_indices_definition'] = 'current effective wall boxes touching this element after structural union; historical inference indices retained separately'


def _coplanar_cells(observation, kind, elevation, domain, shape, cell):
    result = np.zeros(tuple(shape[:2]), dtype=bool)
    if observation is None:
        return result
    p, n, labels, names = observation
    if kind in names:
        measured = ((labels == names.index(kind)) & (np.abs(n[:, 2]) >= .70) &
                    (np.abs(p[:, 2] - elevation) <= POLICY['slab_auto_plane_residual_m']))
        xy = np.floor((p[measured, :2] - domain[:2, 0]) / cell + 1.e-7).astype(int)
        xy = xy[((xy >= 0) & (xy < shape[:2])).all(axis=1)]
        result[tuple(xy.T)] = True
    return result


def _complete_slabs(g, domain, shape, cell, observation=None, *, confirmed=False):
    """Fill candidate voids after exterior clipping, never create a new perimeter."""
    from scipy import ndimage

    receipt = {'mode': 'human_confirmed_continuous_slab' if confirmed else 'observed_coplanar_structure',
               'cell_m': cell, 'slabs': {}, 'filled_components': [],
               'exterior_connected_voids_preserved': True, 'explicit_apertures_preserved': True}
    for kind in ('floor', 'ceiling'):
        boxes = [b for b in g['boxes'] if b['kind'] == kind]
        if not boxes:
            continue
        signature = [{k: v for k, v in b.items() if k != 'xb'} for b in boxes]
        row = {'before_obst': len(boxes), 'after_obst': len(boxes), 'added_cells': 0, 'added_area_m2': 0.}
        receipt['slabs'][kind] = row
        if any(b.get('object_id') or b.get('id') or b['xb'][4:] != boxes[0]['xb'][4:]
               for b in boxes) or any(s != signature[0] for s in signature):
            row['skipped_reason'] = 'multiple_levels_or_distinct_slab_properties_or_identities'
            continue
        z0, z1 = boxes[0]['xb'][4:]
        mask = np.zeros(tuple(shape[:2]), dtype=bool)
        for box in boxes:
            mask[_slice(box['xb'], domain, cell, shape)[:2]] = True
        connectivity = np.ones((3, 3), dtype=bool)
        enclosed = ndimage.binary_fill_holes(mask, structure=connectivity) & ~mask
        components, count = ndimage.label(enclosed, structure=connectivity)
        row.update(before_enclosed_components=count, after_enclosed_components=count)
        if not count:
            continue
        protected = np.zeros_like(mask)
        for feature in g.get('holes', []):
            if feature['xb'][4] <= z1 + 1.e-7 and feature['xb'][5] >= z0 - 1.e-7:
                protected[_slice(feature['xb'], domain, cell, shape)[:2]] = True
        for other in g['boxes']:
            if other['kind'] != kind and other['xb'][4] < z1 - 1.e-7 and other['xb'][5] > z0 + 1.e-7:
                protected[_slice(other['xb'], domain, cell, shape)[:2]] = True
        measured = _coplanar_cells(observation, kind, z1 if kind == 'floor' else z0, domain, shape, cell)
        reasons = Counter()

        def xb(coords):
            return np.round([coords[0]*cell + domain[0, 0], coords[1]*cell + domain[0, 0],
                             coords[2]*cell + domain[1, 0], coords[3]*cell + domain[1, 0], z0, z1], 8).tolist()

        for index, sl in enumerate(ndimage.find_objects(components), 1):
            region = components[sl] == index
            cells = int(np.count_nonzero(region))
            area = cells*cell**2
            coverage = int(np.count_nonzero(region & measured[sl]))
            if np.any(region & protected[sl]):
                reasons['explicit_aperture_or_other_solid'] += 1
                continue
            axes = [sl[0].start, sl[0].stop, sl[1].start, sl[1].stop]
            if not confirmed:
                if area > POLICY['slab_auto_hole_area_max_m2'] + 1.e-7 or max(region.shape)*cell > POLICY['slab_auto_hole_span_max_m'] + 1.e-7:
                    reasons['too_large_for_automatic_completion'] += 1
                    continue
                if coverage < max(min(2, cells), POLICY['slab_auto_observed_cell_fraction_min'] * cells):
                    reasons['insufficient_measured_coplanar_cells'] += 1
                    continue
            mask[sl] |= region
            row['added_cells'] += cells
            row['after_enclosed_components'] -= 1
            receipt['filled_components'].append({
                'kind': kind, 'xb': xb(axes), 'cells': cells, 'area_m2': round(area, 8),
                'measured_coplanar_cells': coverage if observation is not None else None,
                'basis': receipt['mode'],
                'added_rectangles_xb': [xb((a+axes[0], b+axes[0], c+axes[2], d+axes[2]))
                                        for a, b, c, d in _cover2d(region)],
            })
        row['skipped_components_by_reason'] = dict(reasons)
        if row['added_cells']:
            source = 'slab_retile_with_' + receipt['mode'] + '_completion'
            replacements = [dict(signature[0], xb=xb(coords), source=source) for coords in _cover2d(mask)]
            first = next(i for i, b in enumerate(g['boxes']) if b['kind'] == kind)
            g['boxes'] = g['boxes'][:first] + replacements + [b for b in g['boxes'][first:] if b['kind'] != kind]
            row.update(after_obst=len(replacements), added_area_m2=round(row['added_cells']*cell**2, 8))
    if receipt['filled_components']:
        _reindex(g)
    return receipt


def complete_confirmed_slabs(geometry):
    """Apply an explicit confirmation that both horizontal slabs are continuous.

    A caller should bind this decision to the reviewed scan. An enclosed hole
    may be genuine in an unreviewed case, especially when both slabs lack data.
    """
    g = copy.deepcopy(geometry)
    cell = float(g['cell'])
    domain = _bounds(g['domain'])
    shape = np.rint(np.diff(domain, axis=1).ravel()/cell).astype(int)
    if np.prod(shape, dtype=np.int64) > POLICY['maximum_dense_grid_cells']:
        raise ValueError('Structural refinement grid too large; use a documented room subdivision')
    receipt = _complete_slabs(g, domain, shape, cell, confirmed=True)
    metrics = g.setdefault('metrics', {})
    metrics['confirmed_slab_completion'] = receipt
    if receipt['filled_components']:
        metrics.update(box_count=len(g['boxes']), counts_by_kind=dict(Counter(b['kind'] for b in g['boxes'])))
        lengths = np.asarray([b['xb'] for b in g['boxes']], float).reshape(-1, 3, 2)
        _set_volume_metrics(metrics, lengths, cell)
        g.setdefault('assumptions', []).append('Enclosed slab gaps were filled after confirmation of continuous floor and ceiling. Filled cells are recorded separately from point-cloud observations.')
    return g, receipt


def _set_volume_metrics(metrics, bounds, cell):
    volume = (bounds[:, :, 1]-bounds[:, :, 0]).prod(axis=1)
    tiny = volume <= 8*cell**3 + 1.e-9
    metrics.update(summed_box_volume_m3=float(volume.sum()), tiny_boxes=int(tiny.sum()),
                   tiny_fraction=float(tiny.mean()) if len(volume) else 0.,
                   one_cell_boxes=int(np.isclose(volume, cell**3, rtol=0, atol=1.e-9).sum()))


def refine(geometry, prediction, cell=.1):
    """Reject unsupported columns, restore their clipped walls, merge exact unions.

    Supported parallel offsets and nonconvex turns are retained. Measured outer
    planes can trim the inferred shell without converting a diagonal into a rectangle.
    Door/window apertures and other solids are protected.
    """
    g = copy.deepcopy(geometry)
    cell = float(cell)
    if abs(float(g.get('cell', cell))-cell) > 1e-8 or cell <= 0: raise ValueError('Cell differs from geometry')
    domain = _bounds(g['domain'])
    shape = np.rint(np.diff(domain, axis=1).ravel()/cell).astype(int)
    if np.prod(shape, dtype=np.int64) > POLICY['maximum_dense_grid_cells']:
        raise ValueError('Structural refinement grid too large; use a documented room subdivision')
    original = copy.deepcopy(g['boxes'])
    for index, box in enumerate(original):
        if box['kind'] == 'column' and not box.get('object_id'):
            box['object_id'] = f'structure_column_{index:05d}'
    for box in original: _slice(box['xb'], domain, cell, shape)
    p, n, labels, names = _load(prediction, g)
    floor_boxes = [b for b in original if b['kind'] == 'floor']
    top_boxes = [b for b in original if b['kind'] == 'ceiling']
    floor = float(np.median([b['xb'][5] for b in floor_boxes])) if floor_boxes else 0.
    top = float(np.median([b['xb'][4] for b in top_boxes])) if top_boxes else float(g['transform']['crop_bounds'][5])
    height = top-floor
    if height <= 0: raise ValueError('Invalid room height')
    segments = g.get('wall_segments', [])
    columns = [_column_test(b, p, n, labels, names, height, floor, cell, segments)
               for b in original if b['kind'] == 'column']
    removed = {r['object_id'] for r in columns if not r['accepted']}
    retained = [b for b in original if not (b['kind'] == 'column' and b.get('object_id') in removed)]
    keep_mask = np.zeros(tuple(shape), bool)
    for b in retained:
        if b['kind'] != 'wall': keep_mask[_slice(b['xb'], domain, cell, shape)] = True
    for hole in g.get('holes', []): keep_mask[_slice(hole['xb'], domain, cell, shape)] = True
    wall_mask = np.zeros(tuple(shape), bool)
    for b in retained:
        if b['kind'] == 'wall': wall_mask[_slice(b['xb'], domain, cell, shape)] = True
    removed_mask = np.zeros(tuple(shape), bool)
    for b in original:
        if b['kind'] == 'column' and b.get('object_id') in removed:
            removed_mask[_slice(b['xb'], domain, cell, shape)] = True
    restored = []
    clipped = g.get('metrics', {}).get('columns', {}).get('wall_clipping', [])
    for row in clipped:
        xb = row['before_xb']
        sl = _slice(xb, domain, cell, shape)
        candidate = removed_mask[sl] & ~wall_mask[sl] & ~keep_mask[sl]
        if not candidate.any(): continue
        support = _wall_support(xb, p, n, labels, names, segments, height, cell)
        record = {'before_xb': xb, 'candidate_volume_m3': int(candidate.sum())*cell**3,
                  'supported_wall_planes': support, 'restored': bool(support)}
        if support:
            wall_mask[sl] |= candidate
            record['restored_volume_m3'] = int(candidate.sum())*cell**3
        else:
            record['reason'] = 'no_independently_supported_original_wall_plane; gap retained for review'
        restored.append(record)
    rectangular_masks, rectangle_receipt = _near_rectangle(g, p, n, labels, names, domain, shape,
                                                           cell, retained, wall_mask, floor, height)
    trim_masks = None
    trim_receipt = {'accepted': False, 'reason': 'rectangular_mode_already_accepted'}
    if rectangular_masks is None:
        import outline_trim

        trim_masks, trim_receipt = outline_trim.refine(g, p, n, labels, names, domain, shape,
                                                      cell, retained, wall_mask, floor, height)
    refined_masks = rectangular_masks if rectangular_masks is not None else trim_masks
    if rectangular_masks is not None:
        wall_mask = rectangular_masks['wall']
        inner = rectangle_receipt['proposed_inner_bounds_xy_m']
        g['transform']['crop_bounds'] = [*inner, floor, floor+height]
        g['metrics']['room_inner_dimensions_m'] = {
            'width': inner[1]-inner[0], 'length': inner[3]-inner[2], 'height': height}
        g['metrics'].setdefault('shell', {}).update(
            boundary_policy='four_independently_measured_wall_planes_with_protected_elements',
            wall_shape='evidence_supported_rectangular',
            whole_wall_completion_assumption=True,
            explicit_open_cut=False)
        if 'outline' in g['metrics']:
            g['metrics'].setdefault('pre_structural_repair_outline', copy.deepcopy(g['metrics']['outline']))
            g['metrics']['outline'].update(
                post_structural_repair_policy='independent_measured_wall_planes',
                old_grid_rectangles_are_historical=True,
                interior_area_m2=(inner[1]-inner[0])*(inner[3]-inner[2]),
                bounding_rectangle_area_m2=(inner[1]-inner[0])*(inner[3]-inner[2]),
                nonrectangular_area_fraction=0.,
                supported_wall_plane_segments=4)
    elif trim_masks is not None:
        inner = trim_receipt['inner_bounds_xy_m']
        width, length = inner[1]-inner[0], inner[3]-inner[2]
        g['transform']['crop_bounds'] = [*inner, floor, floor+height]
        g['metrics']['room_inner_dimensions_m'] = {'width': width, 'length': length, 'height': height}
        if 'outline' in g['metrics']:
            g['metrics'].setdefault('pre_structural_repair_outline', copy.deepcopy(g['metrics']['outline']))
            g['metrics']['outline'].update(
                post_structural_repair_policy='measured_oblique_exterior_planes',
                old_grid_rectangles_are_historical=True,
                interior_area_m2=trim_receipt['interior_area_m2'],
                bounding_rectangle_area_m2=width*length,
                nonrectangular_area_fraction=1-trim_receipt['interior_area_m2']/(width*length))
    merged, merge_receipts = [], []
    for kind in ('floor', 'wall', 'ceiling'):
        old = [b for b in retained if b['kind'] == kind]
        if not old: continue
        mask = refined_masks[kind].copy() if refined_masks is not None else (wall_mask.copy() if kind == 'wall' else np.zeros(tuple(shape), bool))
        if kind != 'wall' and refined_masks is None:
            for b in old: mask[_slice(b['xb'], domain, cell, shape)] = True
        covers = _cuboids(mask)
        actual = np.zeros_like(mask)
        made = []
        for index, ij in enumerate(covers, 1):
            xb = domain[:, 0, None] + ij*cell
            b = {k: copy.deepcopy(v) for k, v in old[0].items()
                 if k not in {'before_column_clip_xb', 'structural_column_priority_clipping',
                              'piecewise_wall_column_union_preserved', 'object_id'}}
            b.update(kind=kind, xb=np.round(xb.ravel(), 8).tolist(),
                     role='merged_exact_'+kind+'_union',
                     source=('independent_measured_wall_planes_and_bounded_inferred_slab_regularization' if rectangular_masks is not None
                             else 'measured_oblique_exterior_planes' if trim_masks is not None
                             else 'same_kind_exact_occupied_cell_union; original_nonconvex_footprint_retained'))
            sl = tuple(slice(int(a), int(b)) for a, b in ij)
            if actual[sl].any(): raise AssertionError('Cuboid cover is not disjoint')
            actual[sl] = True; made.append(b)
        if not np.array_equal(actual, mask): raise AssertionError('Structural merging changed occupied volume')
        merged.extend(made)
        before_mask = np.zeros(tuple(shape), bool)
        for b in old: before_mask[_slice(b['xb'], domain, cell, shape)] = True
        merge_receipts.append({'kind': kind, 'before_boxes': len(old), 'after_boxes': len(made),
                               'occupied_cells': int(mask.sum()), 'selected_mask_union_preserved': True,
                               'original_kind_union_preserved': bool(np.array_equal(before_mask, mask)),
                               'original_volume_m3': int(before_mask.sum())*cell**3,
                               'final_volume_m3': int(mask.sum())*cell**3})
    g['boxes'] = merged + [b for b in retained if b['kind'] not in {'floor', 'wall', 'ceiling'}]
    _reindex(g)
    slab_completion = _complete_slabs(g, domain, shape, cell, (p, n, labels, names))
    if trim_masks is not None:
        extents = np.asarray([b['xb'] for b in g['boxes'] + g.get('holes', [])], float).reshape(-1, 3, 2)
        shell_domain = np.column_stack((extents[:, :, 0].min(0), extents[:, :, 1].max(0)))
        g['domain'] = np.round(shell_domain.ravel(), 8).tolist()
        g['mesh_ijk'] = np.rint(np.ptp(shell_domain, axis=1)/cell).astype(int).tolist()
    receipt = {'policy': copy.deepcopy(POLICY), 'balanced_observation_points': len(p),
               'column_decisions': columns, 'removed_column_ids': sorted(x for x in removed if x is not None),
               'wall_restoration': restored, 'structural_merge': merge_receipts,
               'rectangular_mode': rectangle_receipt, 'nonrectangular_trim': trim_receipt,
               'slab_completion': slab_completion,
               'positive_volume_added_only_from_recorded_old_wall_clipping': refined_masks is None and not slab_completion['filled_components'],
               'wall_offsets_moved': refined_masks is not None, 'existing_apertures_preserved': True,
               'training_performed': False, 'ground_truth_read': False,
               'scope': 'Evidence-gated structural repair, measured-plane regularization and exact union after any bounded coplanar slab completion; no learned reconstruction'}
    g.setdefault('metrics', {})['structural_repair'] = receipt
    g['metrics'].update(box_count=len(g['boxes']), counts_by_kind=dict(Counter(b['kind'] for b in g['boxes'])))
    if 'columns' in g['metrics']:
        cm = g['metrics']['columns']
        cm.setdefault('pre_structural_repair_accepted', cm.get('accepted'))
        cm['accepted'] = sum(b['kind'] == 'column' for b in g['boxes'])
        cm['removed_by_structural_evidence_gate'] = len(removed)
    bounds = np.asarray([b['xb'] for b in g['boxes']], float).reshape(-1, 3, 2)
    _set_volume_metrics(g['metrics'], bounds, cell)
    g.setdefault('assumptions', []).extend([
        'Columns require independent neural column identity plus observed perpendicular vertical faces and substantial observed height; incomplete genuine members may be conservatively rejected.',
        'Four independently measured walls can regularize a rectangular shell. An independently measured oblique exterior plane can trim a nonrectangular footprint when floor/ceiling support and protected objects permit it.',
        'An enclosed slab gap can be completed when enough coplanar structural points lie in a compact gap. Explicit apertures, exterior-connected voids and other solids are protected.',
        'A rejected old column can expose a previously subtracted wall; only recorded original wall volume with independently supported plane evidence is restored.'])
    return g, receipt

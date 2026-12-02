"""Recover evidence-backed regular building elements from neural point labels.

This module does not train or change a segmentor.  It accepts the exact same
XYZ/normal/top-1 label/confidence arrays as the existing room stage.  No human
annotation folders, per-room coordinates, camera-language model, or case-name
rules are read.  The geometry is Cartesian MESH + grid-aligned OBST/HOLE only.

``augment(result, prediction_dir)`` returns a deep copy.  Window and observed
door leaves replace solid wall cells; they are not made into OPEN vents.
Empty rectangular door frames may cut wall cells under the explicit
``evidence`` modelling policy.  Scan holes do not prove free space: the door
state and the connection to neighbouring/exterior air remain unknown.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'elements_v2_dual_heads_exact_semantics_and_wall_voids_20261027'
POLICY = {
    'working_sample_m': .025, 'semantic_confidence_min': .50,
    'mean_semantic_confidence_min': .60,
    'wall_match_max_distance_m': .15, 'wall_measurement_band_m': .12,
    'wall_plane_bin_m': .025, 'wall_grid_m': .05,
    'minimum_semantic_component_points': 24,
    'door_width_m': [.55, 2.5], 'door_height_m': [1.65, 2.7],
    'door_void_rectangle_fill_min': .85,
    'door_void_body_occupancy_max': .12,
    'door_leaf_body_occupancy_min': .62,
    'minimum_door_frame_cells': 18, 'minimum_door_header_cells': 5,
    'minimum_floor_cells': 6, 'max_fragments_per_element': 12,
}
SYNONYMS = {
    'wall': {'wall'}, 'floor': {'floor'}, 'ceiling': {'ceiling'},
    'door': {'door', 'doorframe', 'door frame'},
    'window': {'window'},
    'board': {'board', 'whiteboard', 'blackboard', 'bulletin board'},
    'picture': {'picture', 'poster'}, 'mirror': {'mirror'},
    'beam': {'beam'},
}
COLORS = {'beam': [150, 150, 150], 'door': [190, 140, 90],
          'window': [90, 200, 220], 'board': [75, 145, 105],
          'picture': [185, 150, 115], 'mirror': [135, 190, 210],
          'bed': [140, 165, 200], 'toilet': [230, 230, 225],
          'sink': [210, 220, 225], 'bathtub': [215, 225, 230],
          'refrigerator': [190, 200, 205], 'washing_machine': [195, 205, 210],
          'dishwasher': [190, 200, 205], 'oven': [90, 95, 105],
          'microwave': [95, 100, 110], 'printer': [100, 105, 115],
          'trash_bin': [95, 135, 135], 'tv': [25, 25, 30],
          'radiator': [180, 180, 175], 'water_cooler': [145, 180, 205],
          'speaker': [50, 55, 60], 'piano': [90, 70, 55]}
# Exact neural class-name evidence, never catch-all clutter/furniture/object.
# Bounds are deliberately broad per-category plausibility limits in metres,
# independent of room/source/case names. A zero count remains a valid result.
ENVELOPES = {
    'bed': ({'bed', 'mattress'}, (.45, 4.0, .12, 1.7, 1.0)),
    'toilet': ({'toilet'}, (.18, 1.5, .25, 1.6, .65)),
    'sink': ({'sink'}, (.15, 2.8, .08, 1.5, 1.8)),
    'bathtub': ({'bathtub'}, (.30, 3.5, .20, 1.6, .8)),
    'refrigerator': ({'refrigerator', 'mini fridge'}, (.20, 2.4, .25, 3.0, .8)),
    'washing_machine': ({'washing machine', 'clothes dryer'}, (.20, 2.2, .25, 2.5, .8)),
    'dishwasher': ({'dishwasher'}, (.20, 1.8, .25, 1.7, .8)),
    'oven': ({'oven', 'stove'}, (.20, 2.4, .15, 2.1, 1.1)),
    'microwave': ({'microwave', 'toaster oven'}, (.12, 1.4, .12, 1.1, 2.1)),
    'printer': ({'printer', 'copier'}, (.15, 1.8, .12, 1.8, 1.8)),
    'trash_bin': ({'trash can', 'trash bin', 'recycling bin', 'bin',
                   'laundry hamper', 'laundry basket'}, (.12, 1.5, .15, 1.7, .8)),
    'tv': ({'tv'}, (.12, 3.5, .20, 2.1, 2.8)),
    'radiator': ({'radiator'}, (.10, 3.0, .20, 1.8, 1.8)),
    'water_cooler': ({'water cooler'}, (.15, 1.5, .30, 2.3, .8)),
    'speaker': ({'speaker'}, (.12, 1.8, .12, 2.0, 2.6)),
    'piano': ({'piano', 'keyboard piano'}, (.25, 3.0, .20, 1.8, 1.2)),
}
EPS = 1e-7


def _sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding='utf-8')


def _b(box):
    return np.asarray(box['xb'], float).reshape(3, 2)


def _vol(box):
    return float(np.prod(np.maximum(0., box[:, 1]-box[:, 0])))


def _intersection(a, b):
    return np.column_stack([np.maximum(a[:, 0], b[:, 0]),
                            np.minimum(a[:, 1], b[:, 1])])


def subtract_box(a, cut):
    """Exact cuboid difference, at most six disjoint cuboids, no voxel soup."""
    a, cut = np.asarray(a, float).reshape(3, 2), np.asarray(cut, float).reshape(3, 2)
    hit = _intersection(a, cut)
    if np.any(hit[:, 1]-hit[:, 0] <= EPS):
        return [a.copy()]
    parts = []
    core = a.copy()
    for axis in range(3):
        if hit[axis, 0] > core[axis, 0]+EPS:
            part = core.copy(); part[axis, 1] = hit[axis, 0]; parts.append(part)
            core[axis, 0] = hit[axis, 0]
        if hit[axis, 1] < core[axis, 1]-EPS:
            part = core.copy(); part[axis, 0] = hit[axis, 1]; parts.append(part)
            core[axis, 1] = hit[axis, 1]
    return parts


def _snap(bound, g, inward=False):
    bound = np.asarray(bound, float).reshape(3, 2)
    cell = float(g['cell']); domain = np.asarray(g['domain']).reshape(3, 2)
    origin = domain[:, 0]
    if inward:
        lo = origin+np.ceil((bound[:, 0]-origin)/cell-EPS)*cell
        hi = origin+np.floor((bound[:, 1]-origin)/cell+EPS)*cell
    else:
        lo = origin+np.floor((bound[:, 0]-origin)/cell+EPS)*cell
        hi = origin+np.ceil((bound[:, 1]-origin)/cell-EPS)*cell
        hi = np.maximum(hi, lo+cell)
    bound = np.column_stack([np.maximum(lo, domain[:, 0]),
                             np.minimum(hi, domain[:, 1])])
    return np.round(bound, 8) if np.all(np.diff(bound, axis=1) >= cell-EPS) else None


def _unit(n):
    length = np.linalg.norm(n, axis=1)
    good = np.isfinite(n).all(1) & (length > 1e-8)
    out = np.zeros_like(n, dtype=float); out[good] = n[good]/length[good, None]
    return out


def _sample(p, step):
    if not len(p): return np.zeros(0, dtype=int)
    return np.unique(np.floor(p/step).astype(np.int64), axis=0, return_index=True)[1]


def _groups(points, step=.08, minimum=24):
    if len(points) < minimum: return []
    grid = np.floor(points/step).astype(np.int64)
    grid -= grid.min(0); shape = grid.max(0)+1
    if np.prod(shape, dtype=np.int64) > 24_000_000: return []
    image = np.zeros(shape, bool); image[tuple(grid.T)] = True
    # One empty cell may be caused by sampling; this is component grouping,
    # never a reason to fill a physical wall opening.
    # Thin semantic panels can occupy just one grid layer.  Closing with an
    # unpadded 3-D image would erode that entire layer at the array boundary.
    # Neighbouring occupied cells already provide the desired gap tolerance.
    lab, _ = ndimage.label(image, np.ones((3,)*points.shape[1], bool))
    ids = lab[tuple(grid.T)]
    return [np.flatnonzero(ids == i) for i in np.unique(ids)
            if i and np.count_nonzero(ids == i) >= minimum]


def _cells(p, axes, step=.05):
    if not len(p): return 0
    return len(np.unique(np.floor(p[:, axes]/step).astype(np.int64), axis=0))


def _mask(l, names, kind):
    return np.isin(l, [i for i, name in enumerate(names)
                      if name.lower().strip() in SYNONYMS[kind]])


def _inside(p, bound, margin=0.):
    return ((p >= bound[:, 0]-margin) & (p <= bound[:, 1]+margin)).all(1)


def _wall_planes(g, p, n, l, c, names):
    """Associate current wall segments to measured planes, never relocate walls.

    Coplanar segments are grouped only when their normal-coordinate thickness
    overlaps.  Real wall jogs remain separate, even a single mesh cell apart.
    The long-axis span may bridge a candidate door gap; the wall-cell list
    retains exactly which solids will be cut.
    """
    walls = []
    for i, box in enumerate(g['boxes']):
        if box.get('kind') != 'wall': continue
        b = _b(box); axis = int(np.argmin(np.diff(b[:2], axis=1)[:, 0])); u = 1-axis
        if b[u, 1]-b[u, 0] < .30 or b[2, 1]-b[2, 0] < 1.5: continue
        existing = next((v for v in walls if v['axis'] == axis and
            np.max(np.abs(np.asarray(v['normal_bounds'])-b[axis])) < .45*float(g['cell']) and
            abs(v['z_bounds'][0]-b[2, 0]) < EPS and abs(v['z_bounds'][1]-b[2, 1]) < EPS), None)
        if existing:
            existing['wall_indices'].append(i)
            existing['along_bounds'][0] = min(existing['along_bounds'][0], float(b[u, 0]))
            existing['along_bounds'][1] = max(existing['along_bounds'][1], float(b[u, 1]))
        else:
            walls.append({'axis': axis, 'along_axis': u, 'normal_bounds': b[axis].tolist(),
                'along_bounds': b[u].tolist(), 'z_bounds': b[2].tolist(), 'wall_indices': [i]})
    wm = _mask(l, names, 'wall') & (c >= .5)
    accepted, rejected = [], []
    for wall in walls:
        axis, u = wall['axis'], wall['along_axis']; a, b = wall['normal_bounds']
        support = wm & (np.abs(n[:, axis]) >= .75)
        support &= (p[:, u] >= wall['along_bounds'][0]-.1)&(p[:, u] <= wall['along_bounds'][1]+.1)
        support &= (p[:, 2] >= wall['z_bounds'][0]+.1)&(p[:, 2] <= wall['z_bounds'][1]-.1)
        match = POLICY['wall_match_max_distance_m']
        support &= (p[:, axis] >= a-match)&(p[:, axis] <= b+match)
        ids = np.flatnonzero(support)
        if len(ids) < 35:
            rejected.append(dict(wall, reason='no_measured_semantic_wall_near_current_segment')); continue
        bin_m = POLICY['wall_plane_bin_m']; bins = np.floor(p[ids, axis]/bin_m).astype(int)
        values, count = np.unique(bins, return_counts=True)
        peak = float((values[np.argmax(count)]+.5)*bin_m)
        ids = ids[np.abs(p[ids, axis]-peak) <= .06]
        coord = float(np.median(p[ids, axis]))
        if min(abs(coord-a), abs(coord-b)) > match:
            rejected.append(dict(wall, reason='wall_geometry_does_not_match_observed_plane')); continue
        accepted.append(dict(wall, measured_coordinate=coord, measured_wall_points=len(ids),
            measured_plane_residual_p90_m=float(np.quantile(abs(p[ids, axis]-coord), .9))))
    return accepted, rejected


def _occupancy(p, axis, u, coord, bounds, step=.05, band=.12):
    """Whole measured surface occupancy, not semantic-door occupancy."""
    bounds = np.asarray(bounds).reshape(2, 2); shape = np.maximum(1, np.ceil(np.diff(bounds, axis=1)[:, 0]/step).astype(int))
    if np.prod(shape, dtype=np.int64) > 3_000_000:
        raise ValueError('Wall is too large for the fixed occupancy budget')
    near = (abs(p[:, axis]-coord) <= band)
    near &= ((p[:, [u, 2]] >= bounds[:, 0])&(p[:, [u, 2]] < bounds[:, 1])).all(1)
    ids = np.flatnonzero(near)
    ij = np.floor((p[ids][:, [u, 2]]-bounds[:, 0])/step).astype(int)
    ij = np.clip(ij, 0, shape-1)
    hits = np.zeros(shape, np.uint32)
    np.add.at(hits, tuple(ij.T), 1)
    return hits, ids


def _rect_occupancy(p, axis, u, coord, ub, zb, band=.12):
    # Drop a frame band so returns on jambs/header do not act like a door leaf.
    if ub[1]-ub[0] <= .16 or zb[1]-zb[0] <= .16: return 0.
    b = np.asarray([[ub[0]+.08, ub[1]-.08], [zb[0]+.08, zb[1]-.08]])
    hits, _ = _occupancy(p, axis, u, coord, b, step=.10, band=band)
    return float(np.count_nonzero(hits)/hits.size)


def _door_voids(g, walls, p, n, l, c, names, policy):
    proposals = []; door = _mask(l, names, 'door') & (c >= .4)
    floor_label = _mask(l, names, 'floor')
    for wi, wall in enumerate(walls):
        axis, u, coord = wall['axis'], wall['along_axis'], wall['measured_coordinate']
        a, b = wall['along_bounds']; floor, ceiling = wall['z_bounds']
        step = POLICY['wall_grid_m']; z0 = floor+.10; z1 = min(ceiling-.10, floor+3.05)
        if z1-z0 < 1.7: continue
        bounds = np.asarray([[a, b], [z0, z1]])
        hits, _ = _occupancy(p, axis, u, coord, bounds, step=step)
        occupied = ndimage.binary_closing(hits > 0, structure=np.ones((3, 3)), border_value=1)
        labels, _ = ndimage.label(~occupied, np.ones((3, 3)))
        for component in range(1, int(labels.max())+1):
            ij = np.column_stack(np.where(labels == component))
            if not len(ij): continue
            low, high = ij.min(0), ij.max(0)+1; dims = (high-low)*step
            # Blank scan ends/full-height gaps never become regular doors.
            if (low[1] > 2 or low[0] <= 1 or high[0] >= hits.shape[0]-1 or
                not .55 <= dims[0] <= 2.5 or not 1.65 <= dims[1] <= 2.7 or
                z0+high[1]*step >= ceiling-.15): continue
            ub = np.array([a+low[0]*step, a+high[0]*step]); zb = np.array([floor, z0+high[1]*step])
            rectangular = len(ij)/np.prod(high-low)
            visible = (abs(p[:, axis]-coord) <= .45)
            jamb = visible & ((abs(p[:, u]-ub[0]) < .13)|(abs(p[:, u]-ub[1]) < .13))
            jamb &= (p[:, 2] > floor+.12)&(p[:, 2] < zb[1]+.1)
            header = visible & (p[:, u] > ub[0]-.1)&(p[:, u] < ub[1]+.1)&(abs(p[:, 2]-zb[1]) < .13)
            floor_mask = (abs(p[:, axis]-coord) <= .4)&(p[:, u] > ub[0])&(p[:, u] < ub[1])
            floor_mask &= (abs(p[:, 2]-floor) < .12)&floor_label&(abs(n[:, 2]) >= .65)
            frame_cells = _cells(p[jamb&door], [u, 2])
            header_cells = _cells(p[header&door], [u, 2])
            floor_cells = _cells(p[floor_mask], [u, axis])
            body = _rect_occupancy(p, axis, u, coord, ub, zb)
            evidence = {'rectangular_void_fill_fraction': float(rectangular),
                'door_frame_5cm_cells': frame_cells, 'door_header_5cm_cells': header_cells,
                'floor_5cm_cells': floor_cells, 'interior_body_10cm_occupancy': body,
                'wall_plane': copy.deepcopy(wall), 'observed_aperture_u_z': [*ub, *zb],
                'observed_free_space_rays_available': False, 'ground_truth_read': False}
            reasons = []
            if rectangular < POLICY['door_void_rectangle_fill_min']: reasons.append('irregular_scan_gap')
            if frame_cells < POLICY['minimum_door_frame_cells']: reasons.append('insufficient_neural_door_jambs')
            if header_cells < POLICY['minimum_door_header_cells']: reasons.append('insufficient_neural_door_header')
            if floor_cells < POLICY['minimum_floor_cells']: reasons.append('missing_observed_floor_at_aperture')
            if body > POLICY['door_void_body_occupancy_max']: reasons.append('interior_contains_observed_surface')
            bound = np.zeros((3, 2)); bound[axis] = wall['normal_bounds']; bound[u] = ub; bound[2] = zb
            # Only along-height edges are shrunk inwards.  Normal extent must
            # cover the complete wall thickness, already aligned to the mesh.
            cut = _snap(bound, g, inward=True)
            if cut is None: reasons.append('no_grid_representable_aperture')
            if cut is not None:
                target_volume = sum(_vol(_intersection(cut, _b(g['boxes'][i]))) for i in wall['wall_indices'])
                evidence['current_wall_volume_fraction_in_aperture'] = target_volume/max(EPS, _vol(cut))
                # The grouped wall span can contain a large gap between two
                # unrelated end fragments. Do not borrow a distant measured
                # door frame and emit a HOLE in that already-empty middle.
                if target_volume/max(EPS, _vol(cut)) < .75:
                    reasons.append('insufficient_current_wall_cells_at_aperture')
                for old in g['boxes']:
                    if old.get('kind') != 'wall' and _vol(_intersection(cut, _b(old))) > EPS:
                        reasons.append('aperture_intersects_existing_non_wall_solid'); break
            proposals.append({'kind': 'door_opening', 'role': 'measured_frame_rectangular_aperture',
                'xb': None if cut is None else cut.ravel().tolist(),
                'accepted': not reasons and policy == 'evidence', 'rejection_reasons': reasons,
                'proposal_only': policy == 'proposals', 'door_open_closed_state': 'unknown',
                'passability_proven': False, 'creates_OPEN_boundary': False,
                'engineering_policy': 'preserve_high_evidence_empty_door_frame_geometry',
                'wall_indices': wall['wall_indices'], 'evidence': evidence})
    # Coplanar source segments can duplicate an aperture.  Keep the strongest
    # first; no per-case target count is requested or enforced.
    output = []
    for q in sorted(proposals, key=lambda v: v['evidence']['door_frame_5cm_cells'], reverse=True):
        if q['xb'] is not None and any(o['xb'] is not None and
                _vol(_intersection(_b(q), _b(o)))/max(EPS, min(_vol(_b(q)), _vol(_b(o)))) > .50 for o in output):
            q['accepted'] = False; q['rejection_reasons'].append('duplicate_coplanar_aperture')
        output.append(q)
    return output


def _semantic_panels(g, walls, p, n, l, c, names):
    proposals = []
    for kind in ('door', 'window', 'board', 'picture', 'mirror'):
        selected = np.flatnonzero(_mask(l, names, kind)&(c >= .5)&(abs(n[:, 2]) < .5))
        for group in _groups(p[selected], .10, POLICY['minimum_semantic_component_points']):
            ids = selected[group]; q = p[ids]
            lo, hi = np.quantile(q, [.01, .99], axis=0)
            axis = int(np.argmin((hi-lo)[:2])); u = 1-axis
            coord = float(np.median(q[:, axis])); width, height = hi[u]-lo[u], hi[2]-lo[2]
            if width < .30 or height < .25 or width > 6.0 or height > 3.2: continue
            residual = float(np.quantile(abs(q[:, axis]-coord), .90))
            if residual > .14 or float(c[ids].mean()) < .60: continue
            compatible = [w for w in walls if w['axis'] == axis and
                abs(w['measured_coordinate']-coord) <= .35 and
                min(hi[u], w['along_bounds'][1])-max(lo[u], w['along_bounds'][0]) >= .7*width and
                lo[2] >= w['z_bounds'][0]-.15 and hi[2] <= w['z_bounds'][1]+.15]
            if not compatible:
                proposals.append({'kind': kind, 'accepted': False, 'rejection_reasons': ['no_matching_current_wall_segment'],
                    'observed_bounds': np.column_stack([lo, hi]).ravel().tolist(), 'semantic_points': len(ids)}); continue
            wall = min(compatible, key=lambda w: abs(w['measured_coordinate']-coord))
            projected_coverage = min(1., _cells(q, [u, 2], .10)*.01/max(.01, width*height))
            frame = {'semantic_class_names': sorted({names[int(i)] for i in l[ids]}),
                'semantic_points': len(ids), 'mean_neural_confidence': float(c[ids].mean()),
                'plane_normal_axis': axis, 'observed_plane_coordinate_m': coord,
                'plane_residual_p90_m': residual, 'projected_10cm_cell_coverage': projected_coverage,
                'observed_bounds': np.column_stack([lo, hi]).ravel().tolist(),
                'wall_plane': copy.deepcopy(wall), 'ground_truth_read': False}
            reasons = []
            if projected_coverage < .22: reasons.append('sparse_or_frame_only_semantic_panel')
            bottom = wall['z_bounds'][0]
            if kind == 'door':
                if not .55 <= width <= 2.5 or not 1.65 <= height <= 2.7 or lo[2]-bottom > .35:
                    reasons.append('door_leaf_dimensions_or_bottom')
                occupancy = _rect_occupancy(p, axis, u, coord, [lo[u], hi[u]], [max(lo[2], bottom), hi[2]], band=.08)
                frame['observed_leaf_body_10cm_occupancy'] = occupancy
                if occupancy < POLICY['door_leaf_body_occupancy_min']: reasons.append('frame_is_not_observed_solid_leaf')
                lo[2] = bottom
            # Cover the actual wall thickness with a solid identity patch.
            # This colours the semantic region without treating glass as air.
            bound = np.column_stack([lo, hi]); bound[axis] = wall['normal_bounds']
            bound[u, 0] = max(bound[u, 0], wall['along_bounds'][0]); bound[u, 1] = min(bound[u, 1], wall['along_bounds'][1])
            bound[2, 0] = max(bound[2, 0], bottom); bound[2, 1] = min(bound[2, 1], wall['z_bounds'][1])
            bound = _snap(bound, g)
            if bound is None: reasons.append('no_grid_representable_panel')
            if bound is not None:
                wall_volume = sum(_vol(_intersection(bound, _b(g['boxes'][i]))) for i in wall['wall_indices'])
                frame['current_wall_volume_fraction_at_panel'] = wall_volume/max(EPS, _vol(bound))
                if wall_volume/max(EPS, _vol(bound)) < .70:
                    reasons.append('insufficient_current_wall_cells_at_panel')
            proposals.append({'kind': kind, 'role': {'door': 'observed_solid_door_leaf',
                'window': 'solid_glazing_region_thermal_properties_unknown', 'board': 'wall_mounted_board_region',
                'picture': 'wall_mounted_picture_region', 'mirror': 'solid_wall_mirror_region'}[kind],
                'xb': None if bound is None else bound.ravel().tolist(), 'accepted': not reasons,
                'wall_indices': wall['wall_indices'], 'rejection_reasons': reasons,
                'rgb': COLORS[kind], 'opacity': .55 if kind == 'window' else 1.,
                'state': 'observed_leaf_solid' if kind == 'door' else 'solid_identity_patch',
                'envelope_fills_unobserved_interior': True, 'creates_OPEN_boundary': False,
                'verified': False, 'evidence': frame})
    return proposals


def _object_envelopes(g, p, n, l, c, names):
    """Additional explicit ScanNet200 categories with observed bounds.

    The bounding solid is an engineering obstruction approximation, not a CAD
    reconstruction: toilet/sink cavities and porous internals are not resolved.
    These classes are kept separate from computers and existing furniture.
    """
    output = []; room = np.asarray(g['transform']['crop_bounds']).reshape(3, 2)
    for kind, (classes, limits) in ENVELOPES.items():
        ids = [i for i, name in enumerate(names) if name.lower().strip() in classes]
        selected = np.flatnonzero(np.isin(l, ids)&(c >= .50))
        for group in _groups(p[selected], .10, minimum=30):
            index = selected[group]; q = p[index]; lo, hi = np.quantile(q, [.01, .99], axis=0)
            ext = hi-lo; hmin, hmax, zmin, zmax, bottom_max = limits
            reasons = []
            if max(ext[:2]) < hmin or max(ext[:2]) > hmax or ext[2] < zmin or ext[2] > zmax:
                reasons.append('category_dimension_limits')
            if lo[2] < room[2, 0]-.10 or lo[2] > room[2, 0]+bottom_max or hi[2] > room[2, 1]+.05:
                reasons.append('category_vertical_position_limits')
            if float(c[index].mean()) < .60: reasons.append('insufficient_mean_neural_confidence')
            inside = _inside(p, np.column_stack([lo, hi]), margin=.025)
            same = np.isin(l[inside], ids)
            purity = float(same.mean()) if len(same) else 0.
            if purity < .45: reasons.append('mixed_semantics_in_observed_envelope')
            if kind == 'tv':
                eigen, basis = np.linalg.eigh(np.cov(q.T)); normal = basis[:, 0]
                residual = float(np.quantile(abs((q-np.median(q, axis=0))@normal), .90))
                if abs(normal[2]) > .7 or residual > .15: reasons.append('no_thin_upright_tv_geometry')
            else: residual = None
            bound = _snap(np.column_stack([lo, hi]), g)
            if bound is None: reasons.append('no_grid_representable_observed_envelope')
            output.append({'kind': kind, 'role': 'additional_exact_neural_class_observed_solid_envelope',
                'xb': None if bound is None else bound.ravel().tolist(), 'accepted': not reasons,
                'rejection_reasons': reasons, 'rgb': COLORS[kind], 'opacity': 1.,
                'independent_envelope': True, 'envelope_fills_unobserved_interior': True,
                'cavities_or_porous_structure_not_resolved': kind in {'sink', 'toilet', 'bathtub', 'trash_bin'},
                'verified': False, 'support_is_not_extended_to_floor': True,
                'evidence': {'source_class_names': sorted({names[int(v)] for v in l[index]}),
                    'semantic_points': len(index), 'mean_neural_confidence': float(c[index].mean()),
                    'semantic_point_fraction_inside_envelope': purity,
                    'observed_bounds': np.column_stack([lo, hi]).ravel().tolist(),
                    'thin_panel_residual_p90_m': residual, 'ground_truth_read': False}})
    return output


def _beams(g, p, n, l, c, names):
    selected = np.flatnonzero(_mask(l, names, 'beam')&(c >= .55))
    proposals = []; room = np.asarray(g['transform']['crop_bounds']).reshape(3, 2)
    for group in _groups(p[selected], .12, minimum=45):
        ids = selected[group]; q = p[ids]; lo, hi = np.quantile(q, [.01, .99], axis=0); ext = hi-lo
        length, width = max(ext[:2]), min(ext[:2]); axis = int(np.argmax(ext[:2])); reasons = []
        if lo[2] < room[2, 0]+1.70 or length < .70 or width < .08 or width > 1.4 or ext[2] < .08 or ext[2] > 1.25:
            reasons.append('not_a_plausible_high_horizontal_beam')
        if length < 2.5*max(width, .1): reasons.append('not_an_elongated_horizontal_member')
        if c[ids].mean() < .60: reasons.append('insufficient_neural_confidence')
        bins = np.unique(np.floor((q[:, axis]-lo[axis])/.20).astype(int))
        persistent = len(bins)/max(1, int(np.ceil(length/.20)))
        if persistent < .65: reasons.append('beam_not_persistent_along_length')
        bound = _snap(np.column_stack([lo, hi]), g)
        if bound is None: reasons.append('no_grid_representable_beam')
        proposals.append({'kind': 'beam', 'role': 'observed_neural_horizontal_member_envelope',
            'xb': None if bound is None else bound.ravel().tolist(), 'accepted': not reasons,
            'rejection_reasons': reasons, 'rgb': COLORS['beam'], 'opacity': 1.,
            'envelope_fills_unobserved_interior': True, 'verified': False,
            'evidence': {'semantic_points': len(ids), 'mean_neural_confidence': float(c[ids].mean()),
                'horizontal_axis': axis, 'length_20cm_bin_coverage': float(persistent),
                'observed_bounds': np.column_stack([lo, hi]).ravel().tolist(), 'ground_truth_read': False}})
    return proposals


def _remap_objects(g, old_to_new):
    def visit(obj):
        if isinstance(obj, list):
            for value in obj: visit(value)
        elif isinstance(obj, dict):
            if 'box_indices' in obj:
                obj['box_indices'] = [j for i in obj['box_indices'] for j in old_to_new.get(i, [])]
                if 'selected_parts' in obj: obj['selected_parts'] = [copy.deepcopy(g['boxes'][j]) for j in obj['box_indices']]
                if isinstance(obj.get('parts'), int): obj['parts'] = len(obj['box_indices'])
            for key, value in obj.items():
                if key not in ('boxes', 'selected_parts', 'box_indices', 'metrics', 'diagnostic_objects'):
                    visit(value)
    visit(g)


def apply_proposals(g, proposals):
    """Apply disjoint wall patches/openings and clip independent beam envelopes.

    HOLE records live in empty effective wall cells after box subtraction.
    Appending the corresponding FDS &HOLE therefore cannot alter other
    solids, and Smokeview's grid OBST coordinates can still be compared with
    the effective JSON boxes by the existing validator.
    """
    g = copy.deepcopy(g); original = copy.deepcopy(g['boxes'])
    provenance = [[i] for i in range(len(original))]; applied = []
    g.setdefault('holes', [])
    for proposed in proposals:
        q = copy.deepcopy(proposed)
        if not q.get('accepted') or q.get('xb') is None: continue
        cut = _b(q); targets = set(q.get('wall_indices', [])); is_hole = q['kind'] == 'door_opening'
        if any(_vol(_intersection(cut, _b(hole))) > EPS for hole in g['holes']):
            proposed['accepted'] = False; proposed['rejection_reasons'].append('conflict_with_preferred_aperture'); continue
        if q['kind'] != 'beam' and not q.get('independent_envelope'):
            conflicts = [i for i, box in enumerate(g['boxes']) if box.get('kind') != 'wall' and
                         _vol(_intersection(_b(box), cut)) > EPS]
            if conflicts:
                proposed['accepted'] = False; proposed['rejection_reasons'].append('conflict_with_non_wall_geometry'); continue
            boxes, sources = [], []
            for box, source in zip(g['boxes'], provenance):
                if box.get('kind') == 'wall' and targets.intersection(source):
                    parts = subtract_box(_b(box), cut)
                    for part in parts:
                        new = copy.deepcopy(box); new['xb'] = np.round(part.ravel(), 8).tolist()
                        new['element_wall_subtraction'] = True; boxes.append(new); sources.append(source)
                else:
                    boxes.append(box); sources.append(source)
            if len(boxes)-len(g['boxes']) > POLICY['max_fragments_per_element']:
                proposed['accepted'] = False; proposed['rejection_reasons'].append('excessive_wall_fragmentation'); continue
            g['boxes'], provenance = boxes, sources
            q['object_id'] = f"element_{q['kind']}_{len(applied)+1:03d}"
            if is_hole:
                q['effective_wall_cells_already_subtracted'] = True
                q['adjacent_air_region_or_external_boundary_resolved'] = False
                g['holes'].append(q)
            else:
                q['source'] = VERSION; g['boxes'].append(q); provenance.append([])
        else:
            parts = [cut]
            for old in g['boxes']:
                parts = [part for candidate in parts for part in subtract_box(candidate, _b(old))]
                if len(parts) > 12: break
            volume = sum(_vol(v) for v in parts)
            if not parts or len(parts) > 4 or volume/max(EPS, _vol(cut)) < .65:
                proposed['accepted'] = False; proposed['rejection_reasons'].append(q['kind']+'_conflicts_with_preferred_geometry'); continue
            q['object_id'] = f"element_{q['kind']}_{len(applied)+1:03d}"
            q['retained_volume_fraction_after_conflicts'] = float(volume/_vol(cut))
            for j, part in enumerate(parts):
                box = copy.deepcopy(q); box['xb'] = np.round(part.ravel(), 8).tolist()
                box['part_id'] = q['object_id']+f'_{j+1}'
                g['boxes'].append(box); provenance.append([])
        applied.append(q)
    old_to_new = {i: [j for j, source in enumerate(provenance) if i in source] for i in range(len(original))}
    _remap_objects(g, old_to_new)
    g['element_objects'] = applied
    return g


def _source_evidence(prediction_dir, report, names, role):
    return {'role': role, 'prediction_dir': str(Path(prediction_dir).resolve()),
        'prediction_sha256': _sha(Path(prediction_dir)/'pred.npz'),
        'prediction_report_sha256': _sha(Path(prediction_dir)/'report.json'),
        'input_sha256': report.get('input_sha256'),
        'checkpoint_sha256': report.get('checkpoint_sha256'),
        'vocabulary_size': len(names), 'class_names': names,
        'per_head_confidences_are_not_cross_model_accuracy': True}


def _attach_source(proposals, evidence):
    for q in proposals:
        q.setdefault('evidence', {})['neural_source'] = copy.deepcopy(evidence)


def _deduplicate(proposals):
    """Stable primary-first deduplication, no comparison of head softmaxes."""
    retained = []
    for i, q in enumerate(proposals):
        q['proposal_id'] = f"element_proposal_{i+1:04d}"
        if not q.get('accepted') or q.get('xb') is None: continue
        for old in retained:
            if old['kind'] != q['kind']: continue
            intersection = _vol(_intersection(_b(q), _b(old)))
            if intersection/max(EPS, min(_vol(_b(q)), _vol(_b(old)))) >= .55:
                q['accepted'] = False; q['rejection_reasons'].append('duplicate_same_category_primary_evidence_preferred')
                q['duplicate_of_proposal_id'] = old['proposal_id']
                q['duplicate_rule_uses_cross_head_confidence'] = False
                break
        if q.get('accepted'): retained.append(q)


def augment(result, prediction_dir, out=None, opening_policy='evidence', extra_prediction_dir=None):
    """Uniform reusable augmentation, zero detections are valid.

    Policies: ``evidence`` preserves a high-evidence empty door-frame region
    as an aperture engineering approximation; ``proposals`` records candidate
    apertures but leaves all wall cells solid; ``none`` skips aperture search.
    No policy infers an OPEN MESH face or a real door-open state.

    ``extra_prediction_dir`` optionally supplies an independently pretrained
    200-class head for the exact same original source.  Its XYZ order must
    match the primary source.  Source/checkpoint/vocabulary/confidences remain
    separate in every proposal; no softmax is compared across heads.  Primary
    candidates have stable deduplication priority, not higher claimed accuracy.
    """
    if opening_policy not in ('evidence', 'proposals', 'none'):
        raise ValueError('opening_policy must be evidence, proposals or none')
    started = time.perf_counter(); result = copy.deepcopy(result); g = result['geometry']
    prediction_dir = Path(prediction_dir)
    report = json.loads((prediction_dir/'report.json').read_text(encoding='utf-8-sig'))
    if report.get('input_sha256') != result.get('input_sha256'):
        raise ValueError('Element prediction and room geometry refer to different original clouds')
    with np.load(prediction_dir/'pred.npz', allow_pickle=False) as d:
        xyz, n, l, c = d['xyz'], d['normal'], d['label'], d['confidence']
        names = list(map(str, d['class_names']))
    primary_xyz = xyz
    primary_source = _source_evidence(prediction_dir, report, names, 'primary')
    rotation = np.asarray(g['transform']['rotation_world_to_aligned']); origin = np.asarray(g['transform']['origin_aligned'])
    p = xyz@rotation-origin; n = _unit(n@rotation)
    room = np.asarray(g['transform']['crop_bounds']).reshape(3, 2)
    valid = np.isfinite(p).all(1)&np.isfinite(c)&_inside(p, room, margin=.45)
    ids = np.flatnonzero(valid); ids = ids[_sample(p[ids], POLICY['working_sample_m'])]
    p, n, l, c = p[ids], n[ids], l[ids], c[ids]
    walls, rejected_walls = _wall_planes(g, p, n, l, c, names)
    openings = [] if opening_policy == 'none' else _door_voids(g, walls, p, n, l, c, names, opening_policy)
    panels = _semantic_panels(g, walls, p, n, l, c, names)
    beams = _beams(g, p, n, l, c, names)
    envelopes = _object_envelopes(g, p, n, l, c, names)
    # Empty openings have priority over a frame-only semantic door component.
    proposals = openings+panels+beams+envelopes
    _attach_source(proposals, primary_source)
    sources = [primary_source]
    if extra_prediction_dir is not None:
        extra_prediction_dir = Path(extra_prediction_dir)
        if extra_prediction_dir.resolve() == prediction_dir.resolve():
            raise ValueError('The auxiliary prediction must be a distinct independently recorded head')
        extra_report = json.loads((extra_prediction_dir/'report.json').read_text(encoding='utf-8-sig'))
        if extra_report.get('input_sha256') != result.get('input_sha256'):
            raise ValueError('Auxiliary prediction belongs to a different original point cloud')
        with np.load(extra_prediction_dir/'pred.npz', allow_pickle=False) as d:
            extra_xyz, extra_n, extra_l, extra_c = d['xyz'], d['normal'], d['label'], d['confidence']
            extra_names = list(map(str, d['class_names']))
        if len(extra_names) != 200:
            raise ValueError('The auxiliary head must retain all 200 original semantic class names')
        from infer200 import config_values, MODEL
        paired_config = MODEL/'config.py'
        if not paired_config.is_file():
            raise FileNotFoundError('Auxiliary ScanNet200 needs its paired official config')
        if extra_names != list(config_values(paired_config)['CLASS_LABELS_200']):
            raise ValueError('Auxiliary semantic names differ from the paired official ScanNet200 class order')
        if extra_xyz.shape != primary_xyz.shape or not np.array_equal(extra_xyz, primary_xyz):
            raise ValueError('Auxiliary prediction XYZ order differs from the same-source primary cloud')
        extra_source = _source_evidence(extra_prediction_dir, extra_report, extra_names, 'auxiliary_200')
        sources.append(extra_source)
        ep = extra_xyz@rotation-origin; en = _unit(extra_n@rotation)
        ev = np.isfinite(ep).all(1)&np.isfinite(extra_c)&_inside(ep, room, margin=.45)
        ei = np.flatnonzero(ev); ei = ei[_sample(ep[ei], POLICY['working_sample_m'])]
        ep, en, el, ec = ep[ei], en[ei], extra_l[ei], extra_c[ei]
        # Existing primary walls define the geometry.  The auxiliary model
        # supplies independent identities, never another room outline.
        extra_panels = _semantic_panels(g, walls, ep, en, el, ec, extra_names)
        extra_envelopes = _object_envelopes(g, ep, en, el, ec, extra_names)
        extra_proposals = extra_panels+extra_envelopes
        _attach_source(extra_proposals, extra_source); proposals.extend(extra_proposals)
        # No auxiliary HOLE is introduced from a domain-shifted 200 head.  The
        # doorway geometry needs the fixed primary structural evidence policy.
    _deduplicate(proposals)
    output_geometry = apply_proposals(g, proposals)
    from table_complete import _validate_geometry
    validation = _validate_geometry(output_geometry)
    metric = {'version': VERSION, 'policy': POLICY, 'opening_policy': opening_policy,
        'source_prediction_sha256': primary_source['prediction_sha256'],
        'evidence_sources': sources, 'auxiliary_prediction_used': extra_prediction_dir is not None,
        'cross_head_softmax_compared': False,
        'deduplication_priority': 'primary_then_auxiliary_exact_category_volume_overlap_not_cross_head_softmax',
        'normal_vectors_normalized': True, 'input_points': len(xyz), 'working_occupied_25mm_cells': len(p),
        'matched_wall_plane_groups': len(walls), 'unmatched_wall_segments': rejected_walls,
        'proposed_by_kind': dict(Counter(q['kind'] for q in proposals)),
        'accepted_by_kind': dict(Counter(q['kind'] for q in output_geometry['element_objects'])),
        'rejected_by_reason': dict(Counter(reason for q in proposals for reason in q.get('rejection_reasons', []))),
        'ground_truth_or_manual_ROI_read': False, 'training_performed': False,
        'zero_detections_not_proof_of_absence': True, 'creates_OPEN_boundary': False,
        'validation': validation, 'elapsed_s': time.perf_counter()-started}
    output_geometry.setdefault('metrics', {})['elements'] = metric
    output_geometry.setdefault('assumptions', []).extend([
        'Door openings require predicted door jamb/header plus an observed floor and a rectangular near-wall surface void; missing returns are not proof of free space or an open door.',
        'The evidence policy preserves those aperture cells geometrically but never creates an OPEN boundary. Adjacent air region and exterior connection remain unresolved.',
        'Door leaves, window regions and wall boards are semantic solid patches; window regions remain solid, without inferred glazing thermal properties or broken/open-window state.',
        'Building element envelopes are snapped to the Cartesian grid. Wall cuts use exact cuboid differences, rather than many per-voxel OBST fragments.',
        'Fixed geometry rules do not modify neural weights, add point labels, or turn model candidates into human ground truth.'])
    result['geometry'] = output_geometry; result['element_metrics'] = metric
    result['element_proposals'] = proposals
    result['after_regularization_counts'] = dict(Counter(b['kind'] for b in output_geometry['boxes']))
    result['schema'] = 'room_with_evidence_regular_elements_v1'
    if out is not None:
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        _save(out/'geometry.json', result); _save(out/'elements.json', {'metrics': metric, 'proposals': proposals})
    return result


def append_holes(path, g):
    """Append declared already-subtracted apertures to a shell FDS deck.

    Existing matching HOLEs are not duplicated.  The same HOLE may not touch
    any effective solid, ensuring it cannot silently remove furniture and the
    existing per-OBST FDS initialization validator remains meaningful.
    """
    path = Path(path); text = path.read_text(encoding='ascii')
    holes = g.get('holes', [])
    if not holes: return {'hole_count': 0, 'sha256': _sha(path)}
    if re.search(r'&HOLE\b', text, re.I):
        raise ValueError('The deck already contains HOLE records; append only once')
    lines = []
    for i, hole in enumerate(holes, 1):
        if not hole.get('effective_wall_cells_already_subtracted'):
            raise ValueError('HOLE needs matching effective wall subtraction')
        bound = _b(hole)
        if any(_vol(_intersection(bound, _b(box))) > EPS for box in g['boxes']):
            raise ValueError('HOLE would intersect an effective nonempty solid')
        lines += [f'! Aperture {i}: door state, adjacent space and ventilation connection unknown.',
                  f"&HOLE ID='aperture_{i:03d}', XB="+','.join(f'{v:.6f}' for v in bound.ravel())+' /']
    text = re.sub(r'&TAIL\s*/', '\n'.join(lines)+'\n&TAIL /', text, count=1, flags=re.I)
    path.write_text(text, encoding='ascii')
    return {'hole_count': len(holes), 'sha256': _sha(path),
            'effective_solids_already_match_hole_subtraction': True,
            'OPEN_boundary_added': False}


def build(input_json, prediction_dir, out, check=True, chid=None, opening_policy='evidence', extra_prediction_dir=None):
    from shell import _write_shell_fds
    from fds_io import validate_fds
    result = input_json if isinstance(input_json, dict) else json.loads(Path(input_json).read_text(encoding='utf-8-sig'))
    out = Path(out).resolve()
    if any(out.is_relative_to((ROOT/name).resolve()) for name in ('origin_cloud', 'model', 'env')):
        raise ValueError('Choose a separate output directory')
    out.mkdir(parents=True, exist_ok=True)
    result = augment(result, prediction_dir, opening_policy=opening_policy, extra_prediction_dir=extra_prediction_dir)
    g = result['geometry']; model = out/'model.fds'
    result['export'] = _write_shell_fds(model, g, chid or 'room_elements')
    result['export'].update(append_holes(model, g))
    result['validation'] = validate_fds(model, out/'check') if check else {'success': None, 'status': 'not_run'}
    result['fds_file'] = str(model)
    _save(out/'geometry.json', result)
    _save(out/'elements.json', {'metrics': result['element_metrics'], 'proposals': result['element_proposals']})
    if check and not result['validation'].get('success'):
        raise RuntimeError('FDS element initialization failed; inspect '+str(out/'geometry.json'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('geometry', type=Path); parser.add_argument('--pred', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True); parser.add_argument('--chid')
    parser.add_argument('--extra-pred', type=Path)
    parser.add_argument('--opening-policy', choices=('evidence', 'proposals', 'none'), default='evidence')
    parser.add_argument('--no-check', action='store_true'); args = parser.parse_args()
    result = build(args.geometry, args.pred, args.out, not args.no_check, args.chid, args.opening_policy, args.extra_pred)
    print(json.dumps(result['element_metrics'], ensure_ascii=False, indent=2))


if __name__ == '__main__': main()

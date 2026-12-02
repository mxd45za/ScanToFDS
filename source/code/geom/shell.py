"""Observed floor-supported Cartesian FDS room shells.

Default walls follow separate measured planes and a regularized non-convex
floor/ceiling footprint. Missing boundaries are explicit engineering assumptions,
not neural shape completion. Original scans and predictions stay read-only.
Explicit ``open-cut`` preserves the earlier three-wall tail approximation.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import time
import argparse

import numpy as np
from scipy import ndimage

from geometry import _yaw_from_normals, _level, _wall_boxes, _box_metrics

ROOT = Path(__file__).resolve().parents[2]


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _planes(boxes, cell):
    groups = []
    for box in boxes:
        if box.get("kind") != "wall":
            continue
        bound = np.asarray(box["xb"], float).reshape(3, 2)
        axis = "xy".find(box.get("axis", ""))
        if axis not in (0, 1):
            axis = int(np.argmin(np.diff(bound[:2], axis=1)[:, 0]))
        position = float(bound[axis].mean())
        area = float(np.diff(bound[1-axis])[0]*np.diff(bound[2])[0])
        found = next((item for item in groups if item["axis"] == axis and abs(item["position"]-position) < 1.5*cell), None)
        if found is None:
            groups.append({"axis": axis, "position": position, "prior_patch_area_m2": area, "patches": 1})
        else:
            old = found["prior_patch_area_m2"]
            found["position"] = (found["position"]*old + position*area)/(old+area)
            found["prior_patch_area_m2"] += area
            found["patches"] += 1
    return groups


def _initial_frame(xyz, labels, confidence, normals, reference, cell):
    stride = max(1, int(np.ceil(len(xyz)/600000)))
    ids = np.arange(0, len(xyz), stride)
    x, lab, conf = xyz[ids].astype(float), labels[ids], confidence[ids]
    norm = None if normals is None else np.asarray(normals)[ids].astype(float)
    if norm is not None:
        length = np.linalg.norm(norm, axis=1)
        valid = np.isfinite(norm).all(1) & (length > 1e-8)
        norm[valid] /= length[valid, None]
        norm[~valid] = 0
    reference = reference.get("geometry", reference) if reference is not None else None
    if reference is not None:
        rotation = np.asarray(reference["transform"]["rotation_world_to_aligned"], float)
        yaw = copy.deepcopy(reference["transform"].get("yaw_evidence", {"source": "matched prior geometry orientation"}))
    else:
        angle, yaw = _yaw_from_normals(lab, norm, conf)
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    aligned = x @ rotation
    norm = None if norm is None else norm @ rotation
    floor, floor_info = _level(aligned[:, 2], lab, conf, norm, "floor", cell)
    ceiling, ceiling_info = _level(aligned[:, 2], lab, conf, norm, "ceiling", cell)
    if norm is not None and reference is None:
        from levels import refine
        floor,floor_info=refine(aligned,norm,'floor',floor,floor_info,cell)
        ceiling,ceiling_info=refine(aligned,norm,'ceiling',ceiling,ceiling_info,cell)
    height = ceiling-floor
    if not 1.8 <= height <= 15:
        raise ValueError("No plausible observed floor/ceiling separation; refusing an arbitrary shell height")
    origin = np.r_[np.floor(np.quantile(aligned[:, :2], .002, axis=0)/cell)*cell, floor]
    if reference is not None:
        origin[:2] = np.asarray(reference["transform"]["origin_aligned"], float)[:2]
        boxes = reference["boxes"]
    else:
        local = aligned-origin
        boxes, _ = _wall_boxes(local, lab, conf, norm, height, cell)
    transform = {"rotation_world_to_aligned": rotation.tolist(), "origin_aligned": origin.tolist(),
                 "origin_world": (origin @ rotation.T).tolist(),
                 "equation": "local = world @ rotation_world_to_aligned - origin_aligned",
                 "yaw_evidence": yaw, "yaw_degrees": float(np.rad2deg(np.arctan2(rotation[1, 0], rotation[0, 0])))}
    return transform, _planes(boxes, cell), height, floor_info, ceiling_info


def _choose_sides(floor_points, planes, cell):
    # Occupied XY cells give equal spatial weight, rather than letting a dense
    # scanner station determine the room boundary.
    occupied = np.unique(np.floor(floor_points[:, :2]/.25).astype(np.int32), axis=0)*.25+.125
    lower, upper = np.quantile(occupied, [.005, .995], axis=0)
    span = np.maximum(upper-lower, cell)
    candidates = []
    for axis in (0, 1):
        aligned = [plane for plane in planes if plane["axis"] == axis]
        maximum_area = max((p["prior_patch_area_m2"] for p in aligned), default=1)
        for left in aligned:
            for right in aligned:
                width = right["position"]-left["position"]
                if width < max(1., .55*span[axis]):
                    continue
                inside = (occupied[:, axis] >= left["position"]-.2) & (occupied[:, axis] <= right["position"]+.2)
                capture = float(inside.mean())
                if capture < .72:
                    continue
                strength = min(left["prior_patch_area_m2"], right["prior_patch_area_m2"])/maximum_area
                orientation = np.clip(span[1-axis]/max(width, cell), .25, 4.)
                score = capture + .08*strength + .07*orientation - .1*abs(width-span[axis])/span[axis]
                candidates.append((score, axis, left, right, capture))
    if candidates:
        score, axis, left, right, capture = max(candidates, key=lambda row: row[0])
        return axis, left["position"], right["position"], {
            "source": "supported parallel semantic wall planes enclosing the observed floor footprint",
            "left_plane": copy.deepcopy(left), "right_plane": copy.deepcopy(right),
            "floor_occupied_cells_between_planes_fraction": capture, "pair_score": float(score),
            "floor_xy_occupied_cells": len(occupied), "floor_xy_quantile_bounds": [lower.tolist(), upper.tolist()]}
    axis = int(np.argmin(span))
    return axis, float(lower[axis]), float(upper[axis]), {
        "source": "fallback: observed floor footprint rectangle; parallel wall boundaries are engineering assumptions",
        "floor_occupied_cells_between_planes_fraction": None,
        "floor_xy_occupied_cells": len(occupied), "floor_xy_quantile_bounds": [lower.tolist(), upper.tolist()]}


def _longitudinal_profile(points, floor_mask, lateral, left, right, height):
    long_axis = 1-lateral
    within = (points[:, lateral] >= left) & (points[:, lateral] <= right)
    near_room = within & (points[:, 2] >= -.2) & (points[:, 2] <= height+.3)
    if near_room.sum() < 100:
        raise ValueError("Insufficient points between the selected main walls")
    low, high = np.quantile(points[near_room, long_axis], [.002, .998])
    strip, pitch = .5, .25
    start = np.floor(low/strip)*strip
    stop = np.ceil(high/strip)*strip
    nstrip = max(2, int(round((stop-start)/strip)))
    nx = max(1, int(np.ceil((right-left)/pitch)))
    rows = nstrip*2
    def occupancy(mask):
        ids = np.flatnonzero(mask & within)
        u = np.floor((points[ids, long_axis]-start)/pitch).astype(int)
        v = np.floor((points[ids, lateral]-left)/pitch).astype(int)
        good = (u >= 0) & (u < rows) & (v >= 0) & (v < nx)
        count = np.bincount(u[good]*nx+v[good], minlength=rows*nx).reshape(rows, nx)
        covered = (count >= 3).reshape(nstrip, 2, nx).mean(axis=(1, 2))
        total = count.reshape(nstrip, 2, nx).sum(axis=(1, 2))
        return covered, total
    floor_coverage, floor_counts = occupancy(floor_mask)
    upper_coverage, upper_counts = occupancy((points[:, 2] >= 1.8) & (points[:, 2] <= height+.3))
    return {"long_axis": "xy"[long_axis], "long_axis_index": long_axis,
            "strip_width_m": strip, "xy_evidence_grid_m": pitch, "minimum_raw_points_per_xy_cell": 3,
            "strip_edges_m": (start+np.arange(nstrip+1)*strip).tolist(),
            "floor_coverage": floor_coverage.tolist(), "floor_point_count": floor_counts.tolist(),
            "upper_xy_coverage": upper_coverage.tolist(), "upper_point_count": upper_counts.tolist(),
            "upper_height_min_above_floor_m": 1.8, "width_used_m": [float(left), float(right)]}


def _tail_cut(profile):
    floor = np.asarray(profile["floor_coverage"])
    upper = np.asarray(profile["upper_xy_coverage"])
    edges = np.asarray(profile["strip_edges_m"])
    minimum = max(3, int(np.ceil(2./profile["strip_width_m"])))
    choices = []
    for reverse in (False, True):
        f, h = (floor[::-1], upper[::-1]) if reverse else (floor, upper)
        for i in range(minimum, len(f)-minimum+1):
            if not np.all(f[i:i+minimum] < .05):
                continue
            if np.quantile(f[i:], .95) >= .05 or float(h[i:].mean()) < .15:
                continue
            stable_before = np.convolve((f[:i] >= .12).astype(int), np.ones(minimum, int), mode="valid")
            if not len(stable_before) or stable_before.max() < minimum:
                continue
            reliable = np.flatnonzero(f[:i] >= .10)
            if not len(reliable):
                continue
            end = int(reliable[-1]+1)
            coordinate = float(edges[len(f)-end] if reverse else edges[end])
            collapse = float(edges[len(f)-i] if reverse else edges[i])
            choices.append({"opening_side": "min" if reverse else "max", "cut_coordinate_m": coordinate,
                            "collapse_starts_m": collapse, "truncated_strips": len(f)-end,
                            "terminal_upper_mean_coverage": float(h[i:].mean()),
                            "reason": "terminal floor coverage <5% for >=2m with upper observations and no floor recovery; retreat to last strip >=10% floor coverage"})
            break
    if choices:
        chosen = max(choices, key=lambda row: row["truncated_strips"])
    else:
        reliable = np.flatnonzero(floor >= .10)
        if len(reliable) < minimum:
            raise ValueError("No sustained observed floor footprint; refusing arbitrary longitudinal bounds")
        # If no ceiling-only tail is detected, retain the observed footprint and
        # use the high end as the explicit shell opening convention.
        chosen = {"opening_side": "max", "cut_coordinate_m": float(edges[reliable[-1]+1]),
                  "collapse_starts_m": None, "truncated_strips": int(len(floor)-reliable[-1]-1),
                  "reason": "no persistent ceiling-only tail found; open the high end of the reliable floor footprint by shell convention"}
    chosen["thresholds"] = {"terminal_floor_coverage_below": .05, "last_reliable_floor_coverage_at_least": .10,
                            "terminal_upper_mean_at_least": .15, "minimum_terminal_length_m": 2.,
                            "prior_continuous_floor_coverage_at_least": .12, "prior_continuous_length_m": 2.}
    chosen["sensitivity_last_reliable_cut_m"] = {}
    for threshold in (.08, .10, .12):
        edges = np.asarray(profile["strip_edges_m"])
        if chosen["opening_side"] == "max":
            valid = np.flatnonzero((floor >= threshold) & (edges[1:] <= chosen["collapse_starts_m"])) if chosen["collapse_starts_m"] is not None else np.flatnonzero(floor >= threshold)
            value = float(edges[valid[-1]+1]) if len(valid) else None
        else:
            valid = np.flatnonzero((floor >= threshold) & (edges[:-1] >= chosen["collapse_starts_m"])) if chosen["collapse_starts_m"] is not None else np.flatnonzero(floor >= threshold)
            value = float(edges[valid[0]]) if len(valid) else None
        chosen["sensitivity_last_reliable_cut_m"][str(threshold)] = value
    return chosen


def _closed_bounds(floor_points, planes, cell):
    """Select both ends of both axes without using a scene name or tail cut.

    Only wall planes near the outer observed floor footprint can act as room
    boundaries. Interior partitions cannot win merely by having more points.
    Missing ends are explicitly assumed from the floor occupancy footprint;
    such ends are not reported as detected walls or detected doors.
    """
    pitch = .25
    occupied = np.unique(np.floor(floor_points[:, :2]/pitch).astype(np.int32), axis=0)*pitch+pitch/2
    lower, upper = np.quantile(occupied, [.005, .995], axis=0)
    bounds = np.zeros((2, 2), float)
    evidence = {}
    for axis in (0, 1):
        span = float(max(upper[axis]-lower[axis], cell))
        tolerance = max(.5, .06*span, 2*cell)
        aligned = [p for p in planes if p['axis'] == axis]
        ends = []
        for side, edge in ((0, lower[axis]), (1, upper[axis])):
            candidates = [p for p in aligned if abs(p['position']-edge) <= tolerance]
            if candidates:
                # Boundary proximity dominates plane area, which can be large
                # on an interior cupboard or partition misclassified as wall.
                plane = min(candidates, key=lambda p: abs(p['position']-edge)/tolerance
                            -.05*np.log1p(p['prior_patch_area_m2']))
                value = float(plane['position'])
                source = 'supported semantic wall plane near the observed floor-footprint end'
            else:
                plane = None
                value = float(edge+(-pitch/2 if side == 0 else pitch/2))
                source = 'fallback: occupied floor-footprint end; wall position is an engineering assumption'
            ends.append({'coordinate_m': value, 'source': source, 'plane': copy.deepcopy(plane),
                         'observed_wall_plane': plane is not None,
                         'distance_to_floor_occupancy_quantile_m': abs(value-float(edge))})
        lo, hi = (row['coordinate_m'] for row in ends)
        inside = (occupied[:, axis] >= lo-.2) & (occupied[:, axis] <= hi+.2)
        capture = float(inside.mean())
        if hi-lo < max(1., .55*span) or capture < .90:
            # Never replace a poorly explained floor footprint by two strong
            # but interior semantic planes.
            for side, edge in ((0, lower[axis]), (1, upper[axis])):
                value = float(edge+(-pitch/2 if side == 0 else pitch/2))
                ends[side] = {'coordinate_m': value,
                              'source': 'fallback: wall pair did not enclose at least 90% of the floor footprint',
                              'plane': None, 'observed_wall_plane': False,
                              'distance_to_floor_occupancy_quantile_m': pitch/2}
            lo, hi = (row['coordinate_m'] for row in ends)
            capture = float(((occupied[:, axis] >= lo-.2) & (occupied[:, axis] <= hi+.2)).mean())
        bounds[axis] = [lo, hi]
        evidence['xy'[axis]] = {'source': 'independently supported outer wall ends with explicit floor fallback',
                                'ends': ends, 'floor_occupied_cells_between_planes_fraction': capture,
                                'candidate_wall_plane_count': len(aligned),
                                'maximum_wall_to_floor_end_distance_m': tolerance,
                                'floor_occupancy_quantile_bounds_m': [float(lower[axis]), float(upper[axis])],
                                'floor_xy_occupied_cells': int(len(occupied))}
    return bounds, evidence


def _closed_shell(points, floor_mask, frame, planes, observed_height,
                  floor_fit, ceiling_fit, reference_geometry, cell):
    bounds, boundary_evidence = _closed_bounds(points[floor_mask], planes, cell)
    snap = lambda value: float(np.round(round(float(value)/cell)*cell, 8))
    bounds = np.array([[snap(v) for v in row] for row in bounds])
    height, thickness = snap(observed_height), 2*cell
    if np.min(np.diff(bounds, axis=1)) < 1. or height < 1.8:
        raise ValueError('Closed shell requires a supported footprint at least 1m along both axes')
    lateral = int(np.argmin(np.diff(bounds, axis=1)[:, 0]))
    long_axis = 1-lateral
    left, right = bounds[lateral]
    low, high = bounds[long_axis]
    profile = _longitudinal_profile(points, floor_mask, lateral, left, right, observed_height)
    def box(kind, lo_lat, hi_lat, lo_long, hi_long, lo_z, hi_z, role):
        bound = np.zeros((3, 2))
        bound[lateral], bound[long_axis], bound[2] = [lo_lat, hi_lat], [lo_long, hi_long], [lo_z, hi_z]
        return {'kind': kind, 'xb': np.round(bound.reshape(-1), 8).tolist(), 'role': role,
                'source': 'rectangular_closed_room_shell_completion', 'rgb': [170, 170, 170], 'opacity': .4}
    # Side walls terminate against the two full-width end-wall inner faces.
    # Slabs lie below/above every vertical wall: all joints have zero volume.
    boxes = [box('floor', left-thickness, right+thickness, low-thickness, high+thickness,
                 -thickness, 0., 'flat_floor'),
             box('wall', left-thickness, left, low, high, 0., height, 'side_left'),
             box('wall', right, right+thickness, low, high, 0., height, 'side_right'),
             box('wall', left-thickness, right+thickness, low-thickness, low, 0., height, 'front_wall'),
             box('wall', left-thickness, right+thickness, high, high+thickness, 0., height, 'back_wall'),
             box('ceiling', left-thickness, right+thickness, low-thickness, high+thickness,
                 height, height+thickness, 'flat_ceiling')]
    domain = np.zeros((3, 2))
    domain[lateral], domain[long_axis], domain[2] = [left-thickness, right+thickness], [low-thickness, high+thickness], [-thickness, height+thickness]
    overlaps = []
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes[:i]):
            aa, bb = np.array(a['xb']).reshape(3, 2), np.array(b['xb']).reshape(3, 2)
            overlap = np.minimum(aa[:, 1], bb[:, 1])-np.maximum(aa[:, 0], bb[:, 0])
            if (overlap > 1e-8).all():
                overlaps.append([i, j])
    if overlaps:
        raise AssertionError('Closed room shell contains positive-volume OBST overlaps')
    retained_bounds = np.vstack((bounds, [-.1, height+.1]))
    retained = ((points >= retained_bounds[:, 0]) & (points <= retained_bounds[:, 1])).all(axis=1)
    metrics = _box_metrics(boxes, cell)
    metrics.update(input_points=len(points), retained_room_points=int(retained.sum()),
                   retained_point_count_bounds=np.round(retained_bounds.reshape(-1), 8).tolist(),
                   retained_point_count_vertical_tolerance_m=.1,
                   retained_point_count_definition='Observed points between all four inferred room boundaries and within 0.10m of floor/ceiling; not strict interior free-air points',
                   omitted_points_outside_shell_extent=int((~retained).sum()),
                   room_inner_dimensions_m={'width': snap(right-left), 'length': snap(high-low), 'height': height},
                   floor_fit=floor_fit, ceiling_fit=ceiling_fit, ceiling_created=True,
                   shell={'room_mode': 'closed', 'boundary_policy': 'four_closed_rectangular_walls_no_detected_doors_or_windows',
                          'explicit_open_cut': False, 'whole_wall_completion_assumption': True,
                          'reference_geometry_explicitly_supplied': reference_geometry is not None,
                          'boundary_selection': boundary_evidence,
                          'main_side_wall_selection': boundary_evidence['xy'[lateral]],
                          'front_wall_selection': copy.deepcopy(boundary_evidence['xy'[long_axis]]['ends'][0]),
                          'back_wall_selection': copy.deepcopy(boundary_evidence['xy'[long_axis]]['ends'][1]),
                          'long_axis': 'xy'[long_axis], 'long_axis_index': long_axis,
                          'lateral_axis': 'xy'[lateral], 'lateral_axis_index': lateral,
                          'floor_profile': profile,
                          'tail_cut': {'applied': False, 'reason': 'closed mode does not run the tail-cut algorithm'},
                          'opening_axis': None, 'opening_side': None, 'cut_coordinate_m': None,
                          'front_coordinate_m': float(low), 'back_coordinate_m': float(high),
                          'side_inner_planes_m': [float(left), float(right)],
                          'opening_xb': None, 'opening_area_m2': 0.,
                          'positive_volume_overlap_pairs': overlaps,
                          'wall_thickness_m': thickness,
                          'wall_corner_rule': 'end walls and side-wall end faces touch; slabs touch wall bottom/top; no positive-volume overlap',
                          'floor_detection': 'raw horizontal normals |nz|>=0.7, within 0.10m of dominant fitted floor; class labels only seed global levels/planes',
                          'furniture_created': False, 'is_neural_shape_completion': False})
    frame['crop_bounds'] = np.vstack((bounds, [0., height])).reshape(-1).tolist()
    return {'schema': 'closed_observed_floor_room_shell_v1', 'cell': float(cell), 'boxes': boxes,
            'transform': frame, 'domain': np.round(domain.reshape(-1), 8).tolist(),
            'mesh_ijk': np.rint(np.diff(domain, axis=1)[:, 0]/cell).astype(int).tolist(),
            'template_objects': [], 'metrics': metrics,
            'assumptions': [
                'Default closed-shell approximation: four rectangular walls, a flat floor and a flat ceiling. No tail truncation or OPEN vent is inferred.',
                'Door/window locations and their open/closed states are unknown. All missing areas are filled as solid engineering assumptions, not detected physical closures.',
                'Each wall position uses a supported outer semantic wall plane when available; missing ends use the observed floor footprint and are explicitly marked as assumptions in boundary_selection.',
                'This is a single-room, near-orthogonal, Z-up, metre-coordinate prototype. It does not reconstruct multiple connected rooms, tilted scans or unknown scale.',
                'A flat ceiling is placed at the fitted height; an unsupported ceiling fit remains an explicit completion assumption. Two-cell wall/slab thickness is assumed.',
                'This is geometric regularization, not neural shape completion, measured CAD, verified building boundaries, or a fire-physics model.',
                'Four walls and both slabs meet only on faces; no furniture, beams, columns, fire, measured materials, STL, GEOM or cut cells are supplied.']}


def build_shell(xyz, rgb, labels13, confidence, normals, reference_geometry=None, cell=.1, room_mode='closed'):
    """Return a closed shell by default; ``open-cut`` explicitly opts into C shape."""
    xyz = np.asarray(xyz)
    labels, confidence = np.asarray(labels13).reshape(-1), np.asarray(confidence).reshape(-1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(labels) != len(xyz) or len(confidence) != len(xyz):
        raise ValueError("XYZ/labels/confidence lengths differ")
    if not .02 <= cell <= .5 or not np.isfinite(xyz).all() or not np.isfinite(confidence).all():
        raise ValueError("Finite coordinates/confidence and cell in [0.02,0.5]m required")
    if room_mode not in ('closed', 'open-cut'):
        raise ValueError("room_mode must be 'closed' or 'open-cut'")
    frame, planes, observed_height, floor_fit, ceiling_fit = _initial_frame(xyz, labels, confidence, normals, reference_geometry, cell)
    rotation, origin = np.asarray(frame["rotation_world_to_aligned"]), np.asarray(frame["origin_aligned"])
    points = xyz @ rotation-origin
    nz = np.ones(len(xyz)) if normals is None else np.abs(np.asarray(normals)[:, 2])/np.maximum(np.linalg.norm(normals, axis=1), 1e-9)
    floor_mask = (np.abs(points[:, 2]) <= .10) & (nz >= .7)
    if floor_mask.sum() < 100:
        raise ValueError("Fewer than 100 observed horizontal near-floor points; shell extent is unsupported")
    if room_mode == 'closed':
        from outline import build as observed_outline
        base = _closed_shell(points, floor_mask, frame, planes, observed_height,
                             floor_fit, ceiling_fit, reference_geometry, cell)
        aligned_normals = np.zeros_like(points) if normals is None else np.asarray(normals) @ rotation
        return observed_outline(base, points, floor_mask, labels, confidence, aligned_normals, cell)
    lateral, left, right, pair_info = _choose_sides(points[floor_mask], planes, cell)
    long_axis = 1-lateral
    profile = _longitudinal_profile(points, floor_mask, lateral, left, right, observed_height)
    cut = _tail_cut(profile)
    edges, cover = np.asarray(profile["strip_edges_m"]), np.asarray(profile["floor_coverage"])
    occupied = np.flatnonzero(cover >= .025)
    if not len(occupied):
        raise ValueError("No usable longitudinal floor support")
    opening_high = cut["opening_side"] == "max"
    opposite_floor_end = float(edges[occupied[0]] if opening_high else edges[occupied[-1]+1])
    front_candidates = [p for p in planes if p["axis"] == long_axis and abs(p["position"]-opposite_floor_end) <= 1.25]
    if front_candidates:
        front = min(front_candidates, key=lambda p: abs(p["position"]-opposite_floor_end)-.01*np.log1p(p["prior_patch_area_m2"]))
        front_coordinate, front_source = front["position"], "supported cross-wall near the floor-supported retained end"
    else:
        front = None
        front_coordinate, front_source = opposite_floor_end, "fallback floor-footprint end; cross-wall position is an engineering assumption"
    snap = lambda value: float(np.round(round(float(value)/cell)*cell, 8))
    left, right, front_coordinate, cut_coordinate = map(snap, (left, right, front_coordinate, cut["cut_coordinate_m"]))
    if right-left < 1. or abs(cut_coordinate-front_coordinate) < 2.:
        raise ValueError("Selected room shell is too small or contradictory")
    if (opening_high and cut_coordinate <= front_coordinate) or (not opening_high and cut_coordinate >= front_coordinate):
        raise ValueError("Open cut must lie opposite the retained cross-wall")
    height, thickness = snap(observed_height), 2*cell
    low, high = sorted((front_coordinate, cut_coordinate))
    outer_low = front_coordinate-thickness if opening_high else cut_coordinate
    outer_high = cut_coordinate if opening_high else front_coordinate+thickness
    def box(kind, lo_lat, hi_lat, lo_long, hi_long, lo_z, hi_z, role):
        bound = np.zeros((3, 2))
        bound[lateral], bound[long_axis], bound[2] = [lo_lat, hi_lat], [lo_long, hi_long], [lo_z, hi_z]
        return {"kind": kind, "xb": np.round(bound.reshape(-1), 8).tolist(), "role": role,
                "source": "authorized_rectangular_room_shell_completion", "rgb": [170, 170, 170], "opacity": .4}
    boxes = [box("floor", left-thickness, right+thickness, outer_low, outer_high, -thickness, 0., "flat_floor"),
             box("wall", left-thickness, left, low, high, 0., height, "side_left"),
             box("wall", right, right+thickness, low, high, 0., height, "side_right")]
    front_low, front_high = (front_coordinate-thickness, front_coordinate) if opening_high else (front_coordinate, front_coordinate+thickness)
    boxes.append(box("wall", left-thickness, right+thickness, front_low, front_high, 0., height, "front_wall"))
    ceiling_supported = bool(ceiling_fit.get("supported"))
    if ceiling_supported:
        boxes.append(box("ceiling", left-thickness, right+thickness, outer_low, outer_high, height, height+thickness, "flat_ceiling"))
    domain = np.zeros((3, 2))
    domain[lateral], domain[long_axis], domain[2] = [left-thickness, right+thickness], [outer_low, outer_high], [-thickness, height+thickness]
    opening = np.zeros((3, 2))
    opening[lateral], opening[long_axis], opening[2] = [left, right], [cut_coordinate, cut_coordinate], [0., height]
    volume_overlap = []
    for i, a in enumerate(boxes):
        for j, b in enumerate(boxes[:i]):
            aa, bb = np.array(a["xb"]).reshape(3, 2), np.array(b["xb"]).reshape(3, 2)
            overlap = np.minimum(aa[:, 1], bb[:, 1])-np.maximum(aa[:, 0], bb[:, 0])
            if (overlap > 1e-8).all():
                volume_overlap.append([i, j])
    if volume_overlap:
        raise AssertionError("Room shell contains positive-volume OBST overlaps")
    retained_points = (points[:, lateral] >= left) & (points[:, lateral] <= right) & (points[:, long_axis] >= low) & (points[:, long_axis] <= high) & (points[:, 2] >= -.1) & (points[:, 2] <= height+.1)
    metrics = _box_metrics(boxes, cell)
    retained_bounds = np.zeros((3, 2))
    retained_bounds[lateral], retained_bounds[long_axis], retained_bounds[2] = [left, right], [low, high], [-.1, height+.1]
    metrics.update(input_points=len(xyz), retained_room_points=int(retained_points.sum()),
                   retained_point_count_bounds=np.round(retained_bounds.reshape(-1), 8).tolist(),
                   retained_point_count_vertical_tolerance_m=.1,
                   retained_point_count_definition="Observed points between side planes/front/cut and within 0.10m below floor or above ceiling; not strict interior free-air points",
                   omitted_points_outside_shell_extent=int((~retained_points).sum()),
                   room_inner_dimensions_m={"width": snap(right-left), "length": snap(high-low), "height": height},
                   floor_fit=floor_fit, ceiling_fit=ceiling_fit, ceiling_created=ceiling_supported,
                   shell={"room_mode": "open-cut", "boundary_policy": "explicit_three_wall_floor_supported_cut_with_one_OPEN",
                          "explicit_open_cut": True, "whole_wall_completion_assumption": True,
                          "reference_geometry_explicitly_supplied": reference_geometry is not None,
                          "main_side_wall_selection": pair_info, "front_wall_selection": {"source": front_source, "plane": front},
                          "long_axis": "xy"[long_axis], "long_axis_index": long_axis,
                          "lateral_axis": "xy"[lateral], "lateral_axis_index": lateral,
                          "floor_profile": profile, "tail_cut": cut,
                          "opening_axis": "xy"[long_axis], "opening_side": cut["opening_side"],
                          "cut_coordinate_m": cut_coordinate,
                          "front_coordinate_m": front_coordinate, "side_inner_planes_m": [left, right],
                          "opening_xb": np.round(opening.reshape(-1), 8).tolist(),
                          "opening_area_m2": float((right-left)*height),
                          "positive_volume_overlap_pairs": volume_overlap,
                          "wall_thickness_m": thickness, "wall_corner_rule": "front-wall and side-wall end faces touch; no positive-volume overlap",
                          "floor_detection": "raw horizontal normals |nz|>=0.7, within 0.10m of dominant fitted floor; class labels only seed global levels/planes",
                          "furniture_created": False,
                          "is_neural_shape_completion": False})
    frame["crop_bounds"] = [left, right, low, high, 0., height] if lateral == 0 else [low, high, left, right, 0., height]
    return {"schema": "three_wall_observed_floor_room_shell_v1", "cell": float(cell),
            "boxes": boxes, "transform": frame, "domain": np.round(domain.reshape(-1), 8).tolist(),
            "mesh_ijk": np.rint(np.diff(domain, axis=1)[:, 0]/cell).astype(int).tolist(),
            "template_objects": [], "metrics": metrics,
            "assumptions": [
                "User-authorized shell-only stage: selected coplanar main walls are completed as whole rectangles; unsampled wall regions and any openings on those three walls are filled by engineering assumption.",
                "This is not trained AI shape completion, a measured CAD reconstruction, or a verified room boundary.",
                "Only the last reliably floor-supported longitudinal extent is retained; the ceiling-only/sparsely supported tail is excluded from this model, not deleted from original data.",
                "The cut end is an explicitly open computational boundary; it is not a detected physical door.",
                "Floor and supported ceiling are flat rectangles; 2-cell wall/slab thickness is assumed. Z-up and coordinate units in metres remain provisional.",
                "Three walls meet floor/ceiling and one another only on end faces. No furniture, beams, columns, fire, measured materials, STL, GEOM or cut cells are supplied."]}


def _write_shell_fds(path, geometry, case):
    from fds_io import write_fds
    opening = geometry["metrics"]["shell"].get("opening_xb")
    piecewise = geometry.get('metrics', {}).get('shell', {}).get('wall_shape') == 'piecewise_observed'
    title = "Three-wall floor-supported room shell with open cut" if opening is not None else ("Observed non-convex piecewise room shell" if piecewise else "Closed four-wall rectangular room shell")
    exported = write_fds(path, geometry, title=title, case=case)
    lines = [line for line in Path(path).read_text(encoding="ascii").splitlines() if not line.startswith("&VENT")]
    if opening is not None:
        vent = "&VENT ID='CUT_OPEN', XB="+",".join(f"{v:.6f}" for v in opening)+", SURF_ID='OPEN' /"
        index = next(i for i, line in enumerate(lines) if line.startswith("&TIME"))+1
        lines.insert(index, vent)
        comments = ["! SHELL: only the explicit cut cross-section is OPEN; remaining outer faces are solid.",
                    "! Main-wall completion and tail truncation are engineering assumptions authorized for this shell stage."]
    else:
        comments = ["! SHELL: observed piecewise walls preserve supported offsets; no exterior OPEN vents." if piecewise else "! SHELL: four closed rectangular walls with floor and ceiling; no OPEN vents.",
                    "! Unknown doors/windows are filled by a shell completion assumption, not identified as physically closed."]
    lines = comments+lines
    # Remove the generic exporter's obsolete all-face-OPEN description.
    lines = [line for line in lines if "Exterior OPEN boundaries describe the computational buffer" not in line]
    Path(path).write_text("\n".join(lines)+"\n", encoding="ascii")
    exported.update(sha256=_sha(path), opening_xb=opening, opening_only=opening is not None,
                    open_vent_count=int(opening is not None), room_mode=geometry['metrics']['shell'].get('room_mode'))
    return exported


def build(prediction_dir, out, cell=.1, source_backend="s3dis13", check=True, chid=None, reference_geometry=None, room_mode='closed'):
    from build200 import semantic_mapping, _host_path
    from fds_io import validate_fds
    prediction_dir, out = Path(prediction_dir).resolve(), Path(out).resolve()
    if out == prediction_dir or any(out.is_relative_to((ROOT/name).resolve()) for name in ("origin_cloud", "model", "env")):
        raise ValueError("Choose a separate output directory; originals, weights, and runtime are protected")
    started = time.perf_counter()
    report_file, npz_file = prediction_dir/"report.json", prediction_dir/"pred.npz"
    report = json.loads(report_file.read_text(encoding="utf-8-sig"))
    revoked = ROOT/"model/fit/revoked.json"
    if revoked.is_file() and report.get("checkpoint_sha256") in {row["sha256"] for row in json.loads(revoked.read_text(encoding="utf-8"))["checkpoints"]}:
        raise ValueError("Prediction uses a withdrawn checkpoint")
    with np.load(npz_file, allow_pickle=False) as data:
        xyz, rgb, labels, conf = data["xyz"], data["rgb"], data["label"], data["confidence"]
        normal = data["normal"] if "normal" in data else None
        names = data["class_names"].tolist()
    canonical, mapping = semantic_mapping(names, labels, source_backend)
    source = _host_path(report.get("input", ""))
    source_sha = _sha(source) if source.is_file() else None
    if source_sha is not None and source_sha != report.get("input_sha256"):
        raise ValueError("Original PLY hash differs from cached prediction")
    geometry = build_shell(xyz, rgb, canonical, conf, normal, reference_geometry, cell, room_mode)
    geometry["source_backend"] = source_backend
    out.mkdir(parents=True, exist_ok=True)
    exported = _write_shell_fds(out/"model.fds", geometry, str(chid or out.name))
    validation = validate_fds(out/"model.fds", ROOT/"log/fds/shell"/exported["chid"]) if check else {"success": None, "status": "not_run", "geometry_only": True}
    if source_sha is not None and _sha(source) != source_sha:
        raise RuntimeError("Original point cloud changed during shell construction")
    result = {"schema": "floor_supported_shell_to_fds_v1", "source_backend": source_backend,
              "prediction_dir": str(prediction_dir), "prediction_report_sha256": _sha(report_file),
              "source": str(source), "input_sha256": report.get("input_sha256"), "point_count": len(xyz),
              "model_checkpoint_sha256": report.get("checkpoint_sha256"), "semantic_mapping_13": mapping,
              "geometry": geometry, "export": exported, "validation": validation,
              "after_regularization_counts": dict(Counter(box["kind"] for box in geometry["boxes"])),
              "original_unchanged": True if source_sha else None,
              "ground_truth_or_review_ROIs_used_for_geometry": False,
              "elapsed_s": time.perf_counter()-started,
              "scope": "User-authorized engineering room-shell completion and automatic floor-supported crop, not learned completion or fire-physics validation"}
    _write_json(out/"geometry.json", result)
    shell = geometry["metrics"]["shell"]
    dimensions = geometry["metrics"]["room_inner_dimensions_m"]
    lines = ["本轮只做房间外壳：暂不放家具、梁、柱或电脑。",
             f"内部候选尺寸：宽{dimensions['width']:.2f} m，长{dimensions['length']:.2f} m，高{dimensions['height']:.2f} m；坐标单位尚未用实测尺寸校准。",
             f"OBST={len(geometry['boxes'])}；MESH={geometry['mesh_ijk']}，单元尺寸={cell:g} m。",
             f"边界模式={room_mode}；长轴={shell['long_axis'].upper()}；OPEN数量={exported['open_vent_count']}。",
             "墙面缺测区补齐为整块，这是工程假设，不是神经网络训练出了补全；门窗位置与开闭状态尚未恢复。",
             "原始PLY及全部点未改动。",
             f"FDS初始化：{validation.get('success')}；仅检查解析和几何导入，未验证材料、火源或火灾物理。",
             "完整墙平面依据、纵向覆盖序列、阈值和坐标关系见geometry.json。"]
    if room_mode == 'open-cut':
        lines[4:4] = [f"显式C形近似：3面整墙，截口={shell['opening_side']}端，局部坐标{shell['cut_coordinate_m']:.2f} m；唯一OPEN是人为截口，不代表真实门。",
                      f"截断判断：{shell['tail_cut']['reason']}",
                      f"8%/10%/12%可靠覆盖阈值的截断敏感性：{shell['tail_cut']['sensitivity_last_reliable_cut_m']}。"]
    else:
        lines[4:4] = ["默认按实测地面/顶面轮廓及分段墙平面生成外壳：同平面拉直，平行错台保留；不自动设置OPEN。",
                      f"保留的墙平面段={shell.get('observed_wall_segment_count', 0)}；平面轮廓不强制为矩形，缺测边界仍含规则补齐假设。",
                      "外壳阶段的门窗位置及开闭状态未知；后续elements阶段再独立检查门洞和实体面板。"]
    (out/"summary.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    if check and not validation.get("success"):
        raise RuntimeError("FDS shell initialization failed; inspect geometry.json validation")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, default=ROOT/"test/lab_fit/lab")
    parser.add_argument("--out", type=Path, default=ROOT/"out/shell/lab")
    parser.add_argument("--cell", type=float, default=.1)
    parser.add_argument("--source-backend", choices=("s3dis13", "scannet200"), default="s3dis13")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--room-mode", choices=('closed', 'open-cut'), default='closed')
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("--chid")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else None
    result = build(args.prediction_dir, args.out, args.cell, args.source_backend, not args.no_check, args.chid, reference, args.room_mode)
    print(json.dumps({"out": str(args.out), "counts": result["after_regularization_counts"],
                      "dimensions": result["geometry"]["metrics"]["room_inner_dimensions_m"],
                      "cut": result["geometry"]["metrics"]["shell"]["cut_coordinate_m"],
                      "validation": result["validation"].get("success")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

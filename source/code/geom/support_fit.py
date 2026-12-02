"""Fit observed support primitives below measured horizontal surfaces.

The classifier, when supplied, is a shape prior only. Every emitted primitive
must independently pass raw-point coverage checks. No corner-leg template,
scene identity, RGB rule, review ROI or generated FDS geometry is used as data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-7


def _box(value):
    return np.asarray(value, dtype=float).reshape(3, 2)


def _overlap(a, b):
    return np.minimum(a[:, 1], b[:, 1]) - np.maximum(a[:, 0], b[:, 0])


def _tops(tabletops):
    result = []
    for index, item in enumerate(tabletops):
        if isinstance(item, dict):
            xb = item.get("top_xb", item.get("xb"))
            if xb is None:
                top = next((p for p in item.get("selected_parts", [])
                            if p.get("role") in {"observed_tabletop", "tabletop"}), None)
                if top is None:
                    continue
                xb = top["xb"]
            oid = item.get("object_id", f"surface_{index + 1:03d}")
        else:
            xb, oid = item, f"surface_{index + 1:03d}"
        b = _box(xb)
        if np.isfinite(b).all() and (b[:, 1] > b[:, 0]).all():
            result.append({"object_id": str(oid), "top_xb": b.ravel().tolist()})
    return result


def _runs(values, max_gap=1):
    values = np.sort(np.unique(values))
    if not len(values):
        return []
    return np.split(values, np.flatnonzero(np.diff(values) > max_gap + 1) + 1)


def _snap_observed(bounds, top, cell):
    """Quantization only; unsupported gaps larger than one cell stay open."""
    b = bounds.copy()
    original = b.copy()
    b[:, 0] = np.floor((b[:, 0] + EPS) / cell) * cell
    b[:, 1] = np.ceil((b[:, 1] - EPS) / cell) * cell
    b[:, 1] = np.maximum(b[:, 1], b[:, 0] + cell)
    floor_gap = float(original[2, 0])
    top_gap = float(top[2, 0] - original[2, 1])
    if 0 <= floor_gap <= cell + EPS:
        b[2, 0] = 0.
    if -cell <= top_gap <= cell + EPS:
        b[2, 1] = top[2, 0]
    b[:2, 0] = np.maximum(b[:2, 0], top[:2, 0] - cell)
    b[:2, 1] = np.minimum(b[:2, 1], top[:2, 1] + cell)
    b[2, 0] = max(0., b[2, 0])
    b[2, 1] = min(top[2, 0], b[2, 1])
    return b, {"raw_bounds": original.ravel().tolist(),
               "raw_floor_gap_m": round(floor_gap, 5),
               "raw_gap_to_top_m": round(top_gap, 5),
               "floor_gap_closed": 0 < floor_gap <= cell + EPS,
               "top_gap_closed": 0 < top_gap <= cell + EPS,
               "maximum_permitted_gap_closure_m": cell}


def _evidence(points, indices, bounds, cell, method, **extra):
    p = points[indices]
    bins = np.unique(np.floor(p[:, 2] / cell).astype(int))
    span = int(bins[-1] - bins[0] + 1) if len(bins) else 1
    xy = np.unique(np.floor(p[:, :2] / cell).astype(int), axis=0)
    return {"fit_method": method, "raw_support_points": int(len(indices)),
            "raw_point_index_sha256": hashlib.sha256(np.sort(indices).astype("<i8").tobytes()).hexdigest(),
            "raw_point_index_sample": indices[np.linspace(0, len(indices) - 1, min(12, len(indices)), dtype=int)].tolist(),
            "occupied_z_bins": int(len(bins)), "z_bin_span": span,
            "vertical_coverage": round(len(bins) / span, 5),
            "occupied_xy_cells": int(len(xy)), "measured_bounds": bounds.ravel().tolist(),
            "classification_is_not_measurement": True, **extra}


def _vertical_planes(p, n, ids, top, cell):
    """Find large observed vertical panels; thin legs are fitted separately."""
    result = []
    for axis in (0, 1):
        other = 1 - axis
        mask = (np.abs(n[:, axis]) >= .72) & (np.abs(n[:, 2]) <= .55)
        if mask.sum() < 35:
            continue
        sub = p[mask]
        subids = ids[mask]
        # Half-cell normal bands retain thin panels whose points straddle a
        # cell boundary; adjacent candidate bands are deduplicated later.
        normal_bins = np.floor(sub[:, axis] / (cell / 2)).astype(int)
        values, counts = np.unique(normal_bins, return_counts=True)
        peaks = values[np.argsort(-counts, kind="stable")]
        used = []
        for value in peaks:
            if any(abs(int(value) - old) <= 1 for old in used):
                continue
            band = np.abs(normal_bins - value) <= 1
            q, qids = sub[band], subids[band]
            if len(q) < 35:
                continue
            grid = np.floor(q[:, [other, 2]] / cell).astype(int)
            minimum = grid.min(0)
            grid -= minimum
            count = np.zeros(tuple(grid.max(0) + 1), int)
            np.add.at(count, tuple(grid.T), 1)
            occupied = count >= 2
            # Fill one isolated missing cell only when real data exists on
            # both sides along a single axis. Never bridge long blind gaps.
            filled = occupied.copy()
            for dim in (0, 1):
                if occupied.shape[dim] < 3:
                    continue
                a, b, c = [slice(None)] * 2, [slice(None)] * 2, [slice(None)] * 2
                a[dim], b[dim], c[dim] = slice(1, -1), slice(None, -2), slice(2, None)
                filled[tuple(a)] |= occupied[tuple(b)] & occupied[tuple(c)]
            components, number = ndimage.label(filled, structure=ndimage.generate_binary_structure(2, 1))
            accepted = False
            for component in range(1, number + 1):
                hit = components[tuple(grid.T)] == component
                if hit.sum() < 35:
                    continue
                # A vertical post plus a horizontal lip is an L, not a broad
                # rectangular cabinet panel. Retain only horizontal stations
                # that have measured vertical coverage through most of the
                # component height before taking a planar bounding rectangle.
                observed_cells = np.unique(grid[hit], axis=0)
                zspan = int(np.ptp(observed_cells[:, 1]) + 1)
                stations, station_count = np.unique(observed_cells[:, 0], return_counts=True)
                supported = stations[station_count >= max(3, int(np.ceil(.55 * zspan)))]
                runs = _runs(supported, max_gap=0)
                if not runs:
                    continue
                # Keep the largest well observed panel strip; a second panel
                # can still be discovered in a separate normal-band peak.
                strip = max(runs, key=len)
                hit &= np.isin(grid[:, 0], strip)
                if hit.sum() < 35:
                    continue
                cp = q[hit]
                lo, hi = np.quantile(cp, [.01, .99], axis=0)
                width, height = hi[other] - lo[other], hi[2] - lo[2]
                if width < max(.22, 2 * cell) or height < max(.25, 2.5 * cell):
                    continue
                bins = np.floor(cp[:, [other, 2]] / cell).astype(int)
                occupied_area = len(np.unique(bins, axis=0))
                cells = np.prod(np.max(bins, 0) - np.min(bins, 0) + 1)
                coverage = float(occupied_area / max(1, cells))
                if coverage < .40:
                    continue
                # This is a panel below a surface, not arbitrary equipment:
                # its top must be measured within one grid cell of that top.
                if top[2, 0] - hi[2] > cell + .025:
                    continue
                observed_bounds = np.column_stack([lo.copy(), hi.copy()])
                center = float(np.median(cp[:, axis]))
                lo[axis], hi[axis] = center - .01, center + .01
                measured = np.column_stack([lo, hi])
                bounds, snap = _snap_observed(measured, top, cell)
                snap["fitted_plane_bounds_before_grid_snap"] = snap.pop("raw_bounds")
                snap["raw_bounds"] = observed_bounds.ravel().tolist()
                snap["normal_axis_thickness_is_grid_approximation"] = True
                if ((bounds[:, 1] - bounds[:, 0]) < cell - EPS).any():
                    continue
                result.append({"xb": bounds.ravel().tolist(), "role": "observed_vertical_panel",
                    "evidence": _evidence(p, np.flatnonzero(mask)[band][hit], observed_bounds, cell,
                        "normal_consistent_vertical_panel", plane_axis=axis,
                        plane_coverage=round(coverage, 5), **snap),
                    "_ids": qids[hit]})
                accepted = True
            if accepted:
                used.append(int(value))
            if len(used) >= 6:
                break
    return result


def _vertical_columns(p, n, ids, top, cell):
    # Circular or angled support surfaces need not have exactly X/Y normals.
    mask = np.abs(n[:, 2]) <= .65
    if mask.sum() < 20:
        return []
    q, qids = p[mask], ids[mask]
    grid = np.floor(q / cell).astype(int)
    xy, inverse = np.unique(grid[:, :2], axis=0, return_inverse=True)
    strong = []
    for index, value in enumerate(xy):
        use = inverse == index
        zvalues, zcounts = np.unique(grid[use, 2], return_counts=True)
        zvalues = zvalues[zcounts >= 2]
        for run in _runs(zvalues):
            if len(run) < 3 or len(run) / (run[-1] - run[0] + 1) < .65:
                continue
            eligible = use & (grid[:, 2] >= run[0]) & (grid[:, 2] <= run[-1])
            if eligible.sum() < 20 or top[2, 0] - np.quantile(q[eligible, 2], .98) > cell + .025:
                continue
            strong.append((value, eligible))
    if not strong:
        return []
    cells = np.asarray([value for value, use in strong])
    minimum = cells.min(0)
    image = np.zeros(tuple(cells.max(0) - minimum + 1), bool)
    image[tuple((cells - minimum).T)] = True
    components, number = ndimage.label(image, structure=ndimage.generate_binary_structure(2, 1))
    result = []
    for component in range(1, number + 1):
        use = np.zeros(len(q), bool)
        for value, eligible in strong:
            if components[tuple(value - minimum)] == component:
                use |= eligible
        cp, cpids = q[use], qids[use]
        if len(cp) < 20:
            continue
        lo, hi = np.quantile(cp, [.01, .99], axis=0)
        dims = hi[:2] - lo[:2]
        # Large cabinet interiors are not converted to a solid bounding box.
        # Panels already have their own observed plane fits.
        if min(dims) > .36 or max(dims) > .65 or hi[2] - lo[2] < .25:
            continue
        measured = np.column_stack([lo, hi])
        bounds, snap = _snap_observed(measured, top, cell)
        if ((bounds[:, 1] - bounds[:, 0]) < cell - EPS).any():
            continue
        zvalues = np.unique(np.floor(cp[:, 2] / cell).astype(int))
        result.append({"xb": bounds.ravel().tolist(), "role": "observed_vertical_support",
            "evidence": _evidence(q, np.flatnonzero(use), measured, cell,
                "raw_continuous_vertical_xy_columns", **snap), "_ids": cpids})
    return result


def _raw_part_evidence(points, ids, box, cell, role):
    p = points[ids]
    if not len(p):
        return None
    lo, hi = np.quantile(p, [.01, .99], axis=0)
    evidence = _evidence(points, ids, np.column_stack([lo, hi]), cell, role)
    evidence["part_bounds"] = box.ravel().tolist()
    return evidence


def _deduplicate(parts):
    # Prefer measured panels over enveloping a panel in a thick support box.
    result = []
    for part in sorted(parts, key=lambda x: (x["role"] != "observed_vertical_panel",
                                           -x["evidence"]["raw_support_points"])):
        b = _box(part["xb"])
        duplicate = False
        for old in result:
            a = _box(old["xb"])
            volume = np.prod(np.maximum(0., _overlap(a, b)))
            small = min(np.prod(np.diff(a)), np.prod(np.diff(b)))
            raw_shared = len(np.intersect1d(part["_ids"], old["_ids"], assume_unique=False))
            if volume / max(small, EPS) >= .70 or raw_shared / max(1, min(len(part["_ids"]), len(old["_ids"]))) >= .65:
                old["evidence"].setdefault("duplicate_fit_methods_suppressed", []).append(part["evidence"]["fit_method"])
                duplicate = True
                break
        if not duplicate:
            result.append(part)
    return result


def _render_review(shell, xyz, rgb, result, destination):
    """Raw RGB plus fit outlines; no generated points or support templates."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    r = np.asarray(shell["transform"]["rotation_world_to_aligned"])
    o = np.asarray(shell["transform"]["origin_aligned"])
    p = xyz @ r - o
    fig = plt.figure(figsize=(18, 18), facecolor="white")
    for index, obj in enumerate(result["objects"]):
        ax = fig.add_subplot(4, 4, index + 1, projection="3d")
        b = _box(obj["top_xb"])
        lo, hi = b[:, 0] - [.18, .18, 0.], b[:, 1] + [.18, .18, .10]
        lo[2] = 0.
        ids = np.flatnonzero(((p >= lo) & (p <= hi)).all(1))
        ids = ids[np.linspace(0, len(ids) - 1, min(12000, len(ids)), dtype=int)]
        ax.scatter(*p[ids].T, c=rgb[ids] / 255., s=.4, linewidths=0, depthshade=False)
        boxes = [(b, "#2585c5")]
        boxes += [(_box(result["parts"][i]["xb"]), "#e25b20") for i in obj["support_part_indices"]]
        for box, color in boxes:
            vertices = np.array([[box[0, i], box[1, j], box[2, k]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            edges = [[vertices[i], vertices[j]] for i in range(8) for j in range(i)
                     if bin(i ^ j).count("1") == 1]
            ax.add_collection3d(Line3DCollection(edges, colors=color, linewidths=.8))
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
        ax.set_box_aspect(hi - lo)
        ax.set_proj_type("ortho")
        ax.view_init(elev=22, azim=-110)
        ax.set_axis_off()
        ax.set_title(obj["object_id"] + f" | observed supports: {len(obj['support_part_indices'])}", fontsize=10)
    fig.suptitle("Original RGB point observations + top (blue) / observed support envelopes (orange)\nNo four-corner leg template; missing supports remain missing", fontsize=16)
    fig.subplots_adjust(left=.015, right=.99, bottom=.015, top=.94, wspace=.03, hspace=.08)
    fig.savefig(destination, dpi=150, facecolor="white")
    plt.close(fig)


def _fixtures():
    """Small counterexamples exercise the important missing-data decisions."""
    shell = {"cell": .1, "transform": {"rotation_world_to_aligned": np.eye(3).tolist(),
        "origin_aligned": [0., 0., 0.], "crop_bounds": [-2., 4., -2., 4., 0., 3.]}, "boxes": []}
    top = {"object_id": "surface", "top_xb": [0., 1., 0., 1., .8, .9]}
    def plane(axis, value, a, b, normal_sign=1.):
        other = [i for i in range(3) if i != axis]
        grid = np.stack(np.meshgrid(np.arange(*a), np.arange(*b), indexing="ij"), -1).reshape(-1, 2)
        p = np.zeros((len(grid), 3))
        p[:, axis], p[:, other] = value, grid
        n = np.zeros_like(p)
        n[:, axis] = normal_sign
        return p, n
    def join(items):
        return np.concatenate([a for a, b in items]), np.concatenate([b for a, b in items])
    floor = plane(2, 0., (-.5, 1.6, .025), (-.5, 1.6, .025))
    tabletop = plane(2, .8, (0., 1.01, .025), (0., 1.01, .025))
    p, n = join([floor, tabletop])
    empty = fit_supports(shell, p, n, [top])
    checks = {"floor_and_top_do_not_invent_legs": empty["metrics"]["support_parts"] == 0,
              "top_is_retained_without_support": len(empty["objects"]) == 1}
    post = plane(1, .45, (.1, .25, .015), (.08, .77, .015))
    lip = plane(1, .45, (.1, .9, .015), (.68, .77, .015))
    p, n = join([floor, tabletop, post, lip])
    lshape = fit_supports(shell, p, n, [top])
    checks["L_post_lip_not_filled_as_broad_wall"] = bool(lshape["parts"]) and all(
        p["xb"][1] - p["xb"][0] <= .4 + EPS for p in lshape["parts"])
    paired = [{"object_id": "left", "top_xb": [0., 1., 0., .6, .8, .9]},
              {"object_id": "right", "top_xb": [0., 1., .6, 1.2, .8, .9]}]
    shared = plane(0, .25, (0., 1.21, .015), (.08, .77, .015))
    p, n = join([floor, shared])
    grouped = fit_supports(shell, p, n, paired)
    checks["shared_raw_panel_can_group_two_surfaces"] = any(len(g["child_ids"]) == 2 for g in grouped["groups"])
    p, n = join([floor, tabletop])
    isolated = fit_supports(shell, p, n, paired)
    checks["same_height_and_floor_do_not_group_surfaces"] = len(isolated["groups"]) == 2
    wall_shell = copy.deepcopy(shell)
    wall_shell["boxes"] = [{"kind": "wall", "xb": [.15, .25, -2., 4., 0., 3.]}]
    p, n = join([floor, shared])
    wall = fit_supports(wall_shell, p, n, paired)
    checks["shell_wall_is_not_furniture_or_shared_bridge"] = not wall["parts"] and len(wall["groups"]) == 2
    # Rotate the actual input, not the requested output, and use the exact
    # inverse shell frame. Primitive position must be frame independent.
    theta = .37
    rotation = np.array([[np.cos(theta), -np.sin(theta), 0.],
                         [np.sin(theta), np.cos(theta), 0.], [0., 0., 1.]])
    rotated_shell = copy.deepcopy(shell)
    rotated_shell["transform"]["rotation_world_to_aligned"] = rotation.tolist()
    p, n = join([floor, shared])
    rotated = fit_supports(rotated_shell, p @ rotation.T, n @ rotation.T, paired)
    checks["rotation_frame_has_same_support_count_and_groups"] = (
        len(rotated["parts"]) == len(grouped["parts"]) and len(rotated["groups"]) == len(grouped["groups"]))
    return {"passed": all(checks.values()), "checks": checks,
            "shared_panel_group": grouped["groups"], "L_post_lip_parts": lshape["parts"]}


def fit_supports(shell, xyz, normals, tabletops, support_predictions=None):
    """Return measured support parts and cautiously shared support groups.

    XYZ/normals are world coordinates. The shell supplies the exact room frame.
    Table ``top_xb`` bounds and returned primitives use that aligned local frame.
    ``support_predictions`` is an optional mapping by object_id, never a source
    of physical coordinates. Unobserved bottom support does not delete a top.
    """
    cell = float(shell.get("cell", .1))
    rotation = np.asarray(shell["transform"]["rotation_world_to_aligned"], float)
    origin = np.asarray(shell["transform"]["origin_aligned"], float)
    room = _box(shell["transform"]["crop_bounds"])
    points = np.asarray(xyz, dtype=float) @ rotation - origin
    if normals is None:
        raise ValueError("Measured normals are required for conservative support fitting")
    normal = np.asarray(normals, dtype=float) @ rotation
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    # Real room walls may lie in a top's narrow search fringe. They are already
    # represented by the shell and must never become a furniture support or a
    # shared bridge joining a row of neighbouring workstations.
    shell_wall_points = np.zeros(len(points), bool)
    for part in shell.get("boxes", []):
        if part.get("kind") != "wall":
            continue
        wb = _box(part["xb"])
        for axis in (0, 1):
            if wb[axis, 1] - wb[axis, 0] <= 2.1 * cell:
                for face in wb[axis]:
                    shell_wall_points |= ((np.abs(points[:, axis] - face) <= .55 * cell)
                        & (np.abs(normal[:, axis]) >= .7)
                        & (points[:, 1 - axis] >= wb[1 - axis, 0] - cell)
                        & (points[:, 1 - axis] <= wb[1 - axis, 1] + cell))
    candidates = _tops(tabletops)
    objects, all_parts, diagnostics = [], [], []
    for candidate in candidates:
        oid, b = candidate["object_id"], _box(candidate["top_xb"])
        lo, hi = b[:, 0].copy(), b[:, 1].copy()
        # A one-cell fringe permits a real side frame just outside the measured
        # top. It is not a broad neighbouring-furniture search rectangle.
        lo[:2] -= cell
        hi[:2] += cell
        lo[2], hi[2] = max(.075, cell * .75), b[2, 0] - .035
        lo = np.maximum(lo, room[:, 0])
        hi = np.minimum(hi, room[:, 1])
        mask = ((points >= lo) & (points <= hi)).all(1) & ~shell_wall_points
        ids = np.flatnonzero(mask)
        p, n = points[ids], normal[ids]
        primitive = _vertical_planes(p, n, ids, b, cell) + _vertical_columns(p, n, ids, b, cell)
        primitive = _deduplicate(primitive)
        prediction = copy.deepcopy((support_predictions or {}).get(oid))
        start = len(all_parts)
        for index, part in enumerate(primitive):
            part.update(part_id=f"{oid}_support_{index + 1:02d}", owner_ids=[oid],
                        kind="table", rgb=[140, 90, 45], opacity=1.,
                        support_is_assumed=False, neural_shape_prior=prediction,
                        semantic_identity_verified=False,
                        source="observed_raw_points_with_axis_aligned_grid_quantization")
            # Replace the local temporary sample hash with original row IDs.
            part["evidence"]["raw_point_index_sha256"] = hashlib.sha256(np.sort(part["_ids"]).astype("<i8").tobytes()).hexdigest()
            part["evidence"]["raw_point_index_sample"] = part["_ids"][np.linspace(0, len(part["_ids"]) - 1, min(12, len(part["_ids"])), dtype=int)].tolist()
            all_parts.append(part)
        observed = sum(len(p["_ids"]) for p in primitive)
        status = "observed_partial_supports" if primitive else "no_reliable_support_fit_keep_observed_surface"
        objects.append({**candidate, "support_part_indices": list(range(start, len(all_parts))),
            "support_class_prior": prediction, "support_status": status,
            "support_point_count_with_repeated_panel_rows": observed,
            "raw_context_points": len(ids), "raw_context_bounds": np.column_stack([lo, hi]).ravel().tolist(),
            "complete_physical_object": False, "surface_identity_verified": False,
            "assumed_corner_legs": 0,
            "under_modelled_reason": "Only observed under-surface primitives are represented; missing supports and equipment are not completed."})
    # A pair of nearby tops is not a single equipment unit merely because
    # their inferred bounding boxes touch. Require substantial shared raw
    # support rows, i.e. the *same measured structure* enters both fits.
    parent = list(range(len(objects)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = []
    comparisons = []
    for j, a in enumerate(objects):
        for i, b in enumerate(objects[:j]):
            ba, bb = _box(a["top_xb"]), _box(b["top_xb"])
            gap = np.maximum(0., -_overlap(ba[:2], bb[:2]))
            if np.linalg.norm(gap) > 3 * cell + EPS:
                continue
            evidence = None
            for ia in a["support_part_indices"]:
                for ib in b["support_part_indices"]:
                    pa, pb = all_parts[ia], all_parts[ib]
                    shared = np.intersect1d(pa["_ids"], pb["_ids"])
                    fraction = len(shared) / max(1, min(len(pa["_ids"]), len(pb["_ids"])))
                    if len(shared) >= 30 and fraction >= .25:
                        evidence = {"object_ids": [a["object_id"], b["object_id"]],
                            "part_ids": [pa["part_id"], pb["part_id"]],
                            "reason": "same_observed_under_surface_structure",
                            "shared_raw_support_rows": len(shared), "shared_fraction_of_smaller_part": round(fraction, 5)}
                        break
                if evidence:
                    break
            if evidence:
                parent[find(j)] = find(i)
                edges.append(evidence)
            else:
                comparisons.append({"object_ids": [a["object_id"], b["object_id"]],
                    "reason": "nearby_surfaces_but_no_shared_observed_support_structure",
                    "xy_gap_m": np.round(gap, 5).tolist(), "merged": False})
    units = {}
    for index, obj in enumerate(objects):
        units.setdefault(find(index), []).append(obj["object_id"])
    groups = [{"group_id": f"unit_{i + 1:03d}", "child_ids": ids,
               "grouping_status": "shared_observed_support" if len(ids) > 1 else "separate_observed_surface_candidate",
               "identity": "unverified_work_surface_or_equipment_unit",
               "not_a_confirmed_table_instance": True}
              for i, ids in enumerate(units.values())]
    for part in all_parts:
        part.pop("_ids", None)
    return {"schema": "raw_observed_support_primitives_v1", "objects": objects, "groups": groups,
        "parts": all_parts, "evidence": {"shared_support_group_edges": edges,
             "kept_separate_nearby_surfaces": comparisons}, "diagnostics": diagnostics,
        "metrics": {"input_surfaces": len(candidates), "support_parts": len(all_parts),
            "support_parts_by_role": dict(Counter(p["role"] for p in all_parts)),
            "observed_units": len(groups), "multi_surface_units": sum(len(g["child_ids"]) > 1 for g in groups),
            "surfaces_without_reliable_support": sum(not o["support_part_indices"] for o in objects),
            "fixed_corner_legs_created": 0, "manual_ROIs_read": False,
            "shell_wall_points_excluded": int(shell_wall_points.sum()),
            "neural_shape_prior_supplied": support_predictions is not None,
            "no_complete_object_or_ground_truth_claim": True},
        "assumptions": ["Grid-aligned envelopes approximate observed support surfaces, not internal solid material.",
            "A maximum one-cell gap may be closed at the floor or observed top; larger missing vertical spans remain open.",
            "Only measured panel/column footprints and height coverage generate solids; a classifier never invents legs.",
            "Same-height neighbouring tops stay separate unless shared raw supporting geometry is observed."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=ROOT / "out/layout/lab/geometry.json")
    parser.add_argument("--pred", type=Path, default=ROOT / "test/lab_fit/lab/pred.npz")
    parser.add_argument("--out", type=Path, default=ROOT / "out/support/lab")
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--fixtures", action="store_true")
    args = parser.parse_args()
    if args.fixtures:
        args.out.mkdir(parents=True, exist_ok=True)
        checks = _fixtures()
        (args.out / "fixtures.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(checks["checks"]))
        if not checks["passed"]:
            raise AssertionError("Support fitting fixture failed")
        return
    original = json.loads(args.geometry.read_text(encoding="utf-8"))
    g = original.get("geometry", original)
    tables = [o for o in g["template_objects"] if o["kind"] == "table"]
    with np.load(args.pred, allow_pickle=False) as raw:
        xyz, normal = raw["xyz"], raw["normal"]
        result = fit_supports(g, xyz, normal, tables)
        if args.render:
            args.out.mkdir(parents=True, exist_ok=True)
            _render_review(g, xyz, raw["rgb"], result, args.out / "review.png")
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "observed.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False))
    print(path)


if __name__ == "__main__":
    main()

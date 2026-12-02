"""Conservative, fixed-parameter point-cloud to FDS cuboid approximation.

Construction consumes predicted labels only.  No reference annotation, room name,
or hand-entered room dimensions is read here.  All lengths are assumed to be m.
This is a geometric approximation, not semantic shape completion: a cuboid tagged
``table`` is supported by table predictions, but is not a recovered CAD table.

Rows transform as ``local = world @ rotation_world_to_aligned - origin_aligned``.
Every exported cuboid and the domain is snapped to ``cell``.  The baseline marks
only occupied surface cells, not the closed solid interior of the scan.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks


NAMES = ("ceiling", "floor", "wall", "beam", "column", "window", "door",
         "table", "chair", "sofa", "bookcase", "board", "clutter")


def transform_points(xyz: np.ndarray, transform: dict) -> np.ndarray:
    """Transform world coordinates to the local coordinates of the FDS model."""
    return (np.asarray(xyz, dtype=np.float64)
            @ np.asarray(transform["rotation_world_to_aligned"], dtype=np.float64)
            - np.asarray(transform["origin_aligned"], dtype=np.float64))


def _voxel_indices(points: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    grid = np.floor(points / step + 1e-8).astype(np.int64)
    unique, first = np.unique(grid, axis=0, return_index=True)
    return unique, first


def _snap_xb(xb: list[float], cell: float) -> list[float]:
    a = np.asarray(xb, dtype=np.float64).reshape(3, 2)
    a[:, 0] = np.floor(a[:, 0] / cell + 1e-6) * cell
    a[:, 1] = np.ceil(a[:, 1] / cell - 1e-6) * cell
    a[:, 1] = np.maximum(a[:, 1], a[:, 0] + cell)
    return np.round(a.reshape(-1), 8).tolist()


def _yaw_from_normals(labels: np.ndarray, normals: np.ndarray | None,
                      confidence: np.ndarray) -> tuple[float, dict]:
    if normals is None:
        return 0.0, {"used": False, "reason": "No normals; original XY axes retained."}
    norm = np.linalg.norm(normals, axis=1)
    valid = (np.isfinite(normals).all(axis=1) & (norm > .5)
             & (np.abs(normals[:, 2]) < .3 * np.maximum(norm, 1e-8))
             & np.isin(labels, [2, 4, 5, 6]) & (confidence >= .3))
    n = int(valid.sum())
    if n < 200:
        return 0.0, {"used": False, "support_points": n,
                     "reason": "Insufficient vertical normal evidence; original XY axes retained."}
    angle = np.mod(np.arctan2(normals[valid, 1], normals[valid, 0]), np.pi / 2)
    weights = confidence[valid].astype(np.float64)
    hist, _ = np.histogram(angle, bins=90, range=(0, np.pi / 2), weights=weights)
    smooth = sum(np.roll(hist, offset) for offset in range(-3, 4))
    center = (int(smooth.argmax()) + .5) * np.pi / 180
    delta = (angle - center + np.pi / 4) % (np.pi / 2) - np.pi / 4
    selected = np.abs(delta) <= np.deg2rad(12)
    yaw = center + float(np.median(delta[selected]))
    yaw = (yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return yaw, {"used": True, "support_points": n,
                 "dominant_orientation_fraction": round(float(weights[selected].sum() / weights.sum()), 5),
                 "method": "Most supported horizontal normal direction modulo 90 degrees; no tilt correction."}


def _level(z: np.ndarray, labels: np.ndarray, confidence: np.ndarray,
           normals: np.ndarray | None, kind: str, cell: float) -> tuple[float, dict]:
    low, high = np.quantile(z, [.005, .995])
    is_floor = kind == "floor"
    class_id = 1 if is_floor else 0
    region = z <= low + .45 * (high - low) if is_floor else z >= low + .55 * (high - low)
    orient = np.ones(len(z), dtype=bool) if normals is None else np.abs(normals[:, 2]) >= .65
    selected = (labels == class_id) & (confidence >= .3) & region & orient
    minimum = max(60, int(.0005 * len(z)))
    source = "predicted_class_and_horizontal_normal"
    if selected.sum() < minimum:
        selected = region & orient
        source = "raw_horizontal_surface_fallback"
    if selected.sum() < minimum:
        value = float(low if is_floor else high)
        return value, {"supported": False, "source": "robust_height_quantile_fallback",
                       "level_world_aligned": value, "support_points": int(selected.sum()),
                       "residual_p95_m": None}
    selected_z = z[selected]
    step = max(.025, cell / 2)
    begin = np.floor(low / step) * step
    end = np.ceil(high / step) * step + step
    edges = np.arange(begin, end + step / 2, step)
    hist, _ = np.histogram(selected_z, bins=edges, weights=confidence[selected])
    hist = np.convolve(hist, [1., 2., 1.], mode="same")
    peak = int(hist.argmax())
    middle = float((edges[peak] + edges[peak + 1]) / 2)
    near = selected_z[np.abs(selected_z - middle) <= 1.25 * cell]
    value = float(np.median(near))
    residual = np.abs(near - value)
    # A horizontal candidate must have substantial support, not just one thin
    # table/ledge classified as ceiling or floor.
    supported = len(near) >= minimum
    return value, {"supported": bool(supported), "source": source,
                   "level_world_aligned": value, "support_points": int(len(near)),
                   "residual_p95_m": round(float(np.quantile(residual, .95)), 6)}


def _rectangles(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Exact 2D mask cover by rectangles, merging identical row intervals."""
    active: dict[tuple[int, int], list[int]] = {}
    done: list[tuple[int, int, int, int]] = []
    for row in range(mask.shape[0]):
        edges = np.diff(np.pad(mask[row].astype(np.int8), (1, 1)))
        runs = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
        present = set(runs)
        for key in list(active):
            if key not in present:
                first, stop = active.pop(key)
                done.append((first, stop, int(key[0]), int(key[1])))
        for begin, end in runs:
            key = (int(begin), int(end))
            if key in active:
                active[key][1] = row + 1
            else:
                active[key] = [row, row + 1]
    for key, (first, stop) in active.items():
        done.append((first, stop, key[0], key[1]))
    return done


def _small_holes(mask: np.ndarray, maximum_cells: int = 4) -> np.ndarray:
    holes = ndimage.binary_fill_holes(mask) & ~mask
    parts, n = ndimage.label(holes)
    if not n:
        return mask
    counts = np.bincount(parts.ravel())
    allowed = counts <= maximum_cells
    allowed[0] = False
    return mask | allowed[parts]


def _wall_boxes(points: np.ndarray, labels: np.ndarray, confidence: np.ndarray,
                normals: np.ndarray | None, ceiling: float, cell: float) -> tuple[list[dict], dict]:
    """Fit axis-aligned observed wall patches, preserving large unsupported gaps.

    A 20cm wall evidence grid is closed only over small gaps.  It is not filled
    to the entire room bounding box.  Each retained patch is exactly planar.
    """
    selected = (labels == 2) & (confidence >= .3) & (points[:, 2] >= -.15)
    selected &= points[:, 2] <= ceiling + .15
    result: list[dict] = []
    details: list[dict] = []
    discarded = Counter()
    step = 2 * cell
    candidates: list[tuple[float, int, float, np.ndarray]] = []
    for axis in [0, 1]:
        oriented = selected.copy()
        if normals is not None:
            oriented &= (np.abs(normals[:, axis]) >= .82)
        ids = np.flatnonzero(oriented)
        if len(ids) < 100:
            continue
        bins = np.floor(points[ids, axis] / cell).astype(int)
        minimum, maximum = int(bins.min()), int(bins.max())
        counts = np.bincount(bins - minimum, weights=confidence[ids], minlength=maximum - minimum + 1)
        smooth = np.convolve(counts, [1., 2., 1.], mode="same")
        # Padding lets the boundary planes be selected as peaks.
        peaks, _ = find_peaks(np.pad(smooth, (1, 1)), distance=3,
                              height=max(40., float(smooth.max()) * .035))
        for peak in peaks - 1:
            position = (minimum + int(peak) + .5) * cell
            near = ids[np.abs(points[ids, axis] - position) <= 1.5 * cell]
            if len(near) < 100:
                continue
            plane = float(np.median(points[near, axis]))
            residual = np.abs(points[near, axis] - plane)
            near = near[residual <= 1.25 * cell]
            if len(near) < 100:
                continue
            tangent = 1 - axis
            u0, u1 = np.quantile(points[near, tangent], [.01, .99])
            z0, z1 = np.quantile(points[near, 2], [.01, .99])
            if u1 - u0 < .8 or z1 - z0 < 1.25:
                discarded["short_or_low_plane_candidates"] += 1
                continue
            score = (u1 - u0) * (z1 - z0)
            candidates.append((float(score), axis, plane, near))
    candidates.sort(key=lambda entry: entry[0], reverse=True)
    accepted_planes: list[tuple[int, float]] = []
    for _, axis, plane, ids in candidates:
        if any(a == axis and abs(p - plane) < 2.5 * cell for a, p in accepted_planes):
            continue
        if len(accepted_planes) >= 24:
            discarded["plane_limit_candidates"] += 1
            continue
        tangent = 1 - axis
        u = points[ids, tangent]
        z = points[ids, 2]
        u0 = np.floor(float(np.quantile(u, .005)) / step) * step
        u1 = np.ceil(float(np.quantile(u, .995)) / step) * step
        z0 = max(0., np.floor(float(np.quantile(z, .005)) / step) * step)
        z1 = min(ceiling, np.ceil(float(np.quantile(z, .995)) / step) * step)
        shape = (int(round((z1 - z0) / step)), int(round((u1 - u0) / step)))
        if min(shape) < 2 or np.prod(shape) > 1_000_000:
            discarded["invalid_wall_grid"] += 1
            continue
        uv = np.floor(np.c_[(z - z0) / step, (u - u0) / step] + 1e-7).astype(int)
        inside = (uv >= 0).all(axis=1) & (uv < shape).all(axis=1)
        observed = np.zeros(shape, dtype=bool)
        observed[tuple(uv[inside].T)] = True
        if observed.mean() < .12:
            discarded["sparse_plane_candidates"] += 1
            continue
        # Pad before closing, otherwise SciPy erodes the wall's outer boundary.
        regular = ndimage.binary_closing(np.pad(observed, 2), structure=np.ones((3, 3), bool))[2:-2, 2:-2]
        regular = _small_holes(regular, 4)
        components, n = ndimage.label(regular)
        sizes = np.bincount(components.ravel())
        keep = sizes >= 6
        keep[0] = False
        regular &= keep[components]
        rectangles = _rectangles(regular)
        rectangles.sort(key=lambda r: (r[1] - r[0]) * (r[3] - r[2]), reverse=True)
        kept_mask = np.zeros(shape, bool)
        count_before = len(result)
        plane_grid = np.round(plane / cell) * cell
        rect_ignored = 0
        for r0, r1, c0, c1 in rectangles:
            area = (r1 - r0) * (c1 - c0) * step * step
            if area < .12 - 1e-8 or len(result) - count_before >= 40:
                rect_ignored += (r1 - r0) * (c1 - c0)
                continue
            xb = [0.] * 6
            xb[axis * 2:axis * 2 + 2] = [plane_grid - cell, plane_grid + cell]
            xb[tangent * 2:tangent * 2 + 2] = [u0 + c0 * step, u0 + c1 * step]
            xb[4:6] = [z0 + r0 * step, z0 + r1 * step]
            result.append({"xb": _snap_xb(xb, cell), "kind": "wall",
                           "source": "predicted_wall_planar_patch",
                           "plane_id": len(accepted_planes), "axis": "xy"[axis]})
            kept_mask[r0:r1, c0:c1] = True
        if len(result) == count_before:
            continue
        accepted_planes.append((axis, plane))
        details.append({"axis": "xy"[axis], "plane_m": round(plane_grid, 6),
                        "predicted_support_points": int(len(ids)),
                        "residual_p95_m": round(float(np.quantile(np.abs(points[ids, axis] - plane), .95)), 6),
                        "rectangles": len(result) - count_before,
                        "observed_grid_cells": int(observed.sum()),
                        "retained_grid_cells": int(kept_mask.sum()),
                        "filled_unobserved_grid_cells": int((kept_mask & ~observed).sum()),
                        "discarded_small_or_excess_grid_cells": int(rect_ignored),
                        "unfilled_cells_in_patch_bounds": int((~kept_mask).sum()),
                        "grid_step_m": step})
    return result, {"planes": details, "plane_count": len(accepted_planes),
                    "discarded": dict(discarded), "wall_grid_m": step,
                    "small_gap_closing_span_m": 3 * step,
                    "filled_unobserved_area_m2": round(sum(d["filled_unobserved_grid_cells"] for d in details) * step * step, 6)}


def _cluster_boxes(points: np.ndarray, labels: np.ndarray, confidence: np.ndarray,
                   ceiling: float, cell: float) -> tuple[list[dict], dict]:
    cluster_step = max(.2, 2 * cell)
    result: list[dict] = []
    counts: dict[str, dict] = {}
    for class_id in [4, 3, 7, 8, 9, 10]:
        kind = NAMES[class_id]
        mask = ((labels == class_id) & (confidence >= .4)
                & (points[:, 2] >= -.1) & (points[:, 2] <= ceiling + .1))
        ids = np.flatnonzero(mask)
        info = {"predicted_support_points": int(len(ids)), "clusters": 0, "accepted": 0,
                "rejected_small": 0, "rejected_dimensions": 0, "rejected_limit": 0}
        counts[kind] = info
        if len(ids) < 12:
            continue
        grid = np.floor(points[ids] / cluster_step).astype(int)
        base = grid.min(axis=0)
        grid -= base
        shape = grid.max(axis=0) + 1
        if np.prod(shape, dtype=np.int64) > 50_000_000:
            info["rejected_dimensions"] = 1
            info["reason"] = "Sparse component grid exceeds memory limit."
            continue
        occupied = np.zeros(shape, bool)
        occupied[tuple(grid.T)] = True
        # 26-neighbour adjacency at a fixed 20cm grid.  Closing is deliberately
        # absent: neighbouring furniture may still merge and then be rejected.
        components, n = ndimage.label(occupied, structure=np.ones((3, 3, 3), bool))
        component_ids = components[tuple(grid.T)]
        sizes = np.bincount(component_ids, minlength=n + 1)
        ordering = np.argsort(sizes[1:])[::-1] + 1
        info["clusters"] = int(n)
        for component in ordering:
            selected = ids[component_ids == component]
            if len(selected) < 12:
                info["rejected_small"] += 1
                continue
            p = points[selected]
            lo, hi = np.quantile(p, [.015, .985], axis=0)
            lo[2] = max(0., lo[2])
            hi[2] = min(ceiling, hi[2])
            d = hi - lo
            xy = np.sort(d[:2])
            footprint = float(np.prod(d[:2]))
            good = bool((d > .05).all())
            if kind == "column":
                good &= (.12 <= xy[0] <= 1.5 and xy[1] <= 1.8 and footprint <= 2. and
                         xy[1] / max(xy[0], .001) <= 4. and 1. <= d[2] <= 6. and lo[2] <= .5)
            elif kind == "beam":
                good &= (.1 <= d[2] <= 1. and xy[1] >= 1. and xy[0] <= 1. and lo[2] >= 1.8)
            elif kind == "table":
                good &= (.3 <= xy[0] <= 3. and xy[1] <= 6. and footprint <= 12. and
                         hi[2] <= 1.8 and hi[2] >= .35 and d[2] >= .08)
            elif kind == "chair":
                good &= (.2 <= xy[0] <= 1.2 and xy[1] <= 1.6 and footprint <= 1.8 and
                         .35 <= hi[2] <= 1.8 and d[2] >= .2)
            elif kind == "sofa":
                good &= (.45 <= xy[0] <= 2. and xy[1] <= 4.5 and footprint <= 8. and
                         .3 <= hi[2] <= 1.8 and d[2] >= .2)
            elif kind == "bookcase":
                good &= (.15 <= xy[0] <= 2. and xy[1] <= 5. and footprint <= 8. and
                         .6 <= hi[2] <= 3.5 and d[2] >= .5)
            if not good:
                info["rejected_dimensions"] += 1
                continue
            if info["accepted"] >= 30:
                info["rejected_limit"] += 1
                continue
            # Only near-floor column evidence is extended a short way to the
            # floor.  Furniture is not fabricated down to z=0 or to the roof.
            grounded = kind == "column" and lo[2] <= .25
            if grounded:
                lo[2] = 0.
            xb = _snap_xb([lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]], cell)
            result.append({"xb": xb, "kind": kind, "source": "predicted_class_connected_component_cuboid",
                           "support_points": int(len(selected)), "extended_to_floor": bool(grounded),
                           "filled_interior_approximation": True})
            info["accepted"] += 1
    return result, {"classes": counts, "cluster_grid_m": cluster_step,
                    "confidence_threshold": .4,
                    "note": "Connected predicted points are bounded by upright cuboids. Dimensions/legs/interiors are not reconstructed; merged or implausible components are rejected."}


def _box_metrics(boxes: list[dict], cell: float) -> dict:
    if not boxes:
        return {"box_count": 0, "counts_by_kind": {}, "one_cell_boxes": 0,
                "tiny_boxes": 0, "tiny_fraction": 0., "summed_box_volume_m3": 0.}
    bounds = np.asarray([b["xb"] for b in boxes]).reshape(-1, 3, 2)
    cells = np.rint(np.diff(bounds, axis=2)[..., 0] / cell).astype(int)
    volume_cells = np.prod(cells, axis=1)
    tiny = volume_cells <= 8
    return {"box_count": len(boxes), "counts_by_kind": dict(Counter(b["kind"] for b in boxes)),
            "one_cell_boxes": int((volume_cells == 1).sum()), "tiny_boxes": int(tiny.sum()),
            "tiny_fraction": round(float(tiny.mean()), 6),
            "tiny_definition": "Cuboid volume <= 8 computational cells; thin large walls are not called tiny.",
            "summed_box_volume_m3": round(float(volume_cells.sum()) * cell ** 3, 6)}


def build_geometry(xyz: np.ndarray, labels: np.ndarray, confidence: np.ndarray | None = None,
                   normals: np.ndarray | None = None, cell: float = .10) -> dict[str, Any]:
    """Build one reproducible simplified scene from predictions, without GT.

    Fixed defaults are shared across every case.  Returns JSON-compatible
    geometry, transform, explicit assumptions and construction diagnostics.
    """
    if not (.02 <= cell <= .5):
        raise ValueError("cell must be in [0.02,0.5] metres")
    xyz = np.asarray(xyz, dtype=np.float64)
    labels = np.asarray(labels).reshape(-1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) != len(labels):
        raise ValueError("XYZ and labels must have equal point counts")
    confidence = np.ones(len(xyz), dtype=np.float32) if confidence is None else np.asarray(confidence).reshape(-1)
    if len(confidence) != len(xyz):
        raise ValueError("Confidence count differs from XYZ")
    valid = np.isfinite(xyz).all(axis=1) & np.isfinite(confidence)
    if valid.sum() < 100:
        raise ValueError("At least 100 finite points are needed")
    p = xyz[valid]
    lab = labels[valid]
    conf = np.clip(confidence[valid], 0., 1.)
    norm = None
    if normals is not None:
        norm = np.asarray(normals, dtype=np.float64)[valid]
        lengths = np.linalg.norm(norm, axis=1)
        usable = np.isfinite(norm).all(axis=1) & (lengths > 1e-5)
        norm[usable] /= lengths[usable, None]
        norm[~usable] = 0.
    yaw, yaw_info = _yaw_from_normals(lab, norm, conf)
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    rotation = np.asarray([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    aligned = p @ rotation
    if norm is not None:
        norm = norm @ rotation
    floor, floor_info = _level(aligned[:, 2], lab, conf, norm, "floor", cell)
    ceiling, ceiling_info = _level(aligned[:, 2], lab, conf, norm, "ceiling", cell)
    ceiling_supported = (ceiling_info["supported"] and ceiling_info["source"] == "predicted_class_and_horizontal_normal"
                         and 1.8 <= ceiling - floor <= 8.)
    if ceiling - floor < 1.8:
        ceiling = float(np.quantile(aligned[:, 2], .998))
        ceiling_supported = False
    # 0.2% tails on each horizontal axis are excluded from construction bounds.
    # Every original point stays in the source NPZ; exclusion is reported.
    lo = np.quantile(aligned, .002, axis=0)
    hi = np.quantile(aligned, .998, axis=0)
    origin = np.asarray([np.floor(lo[0] / cell) * cell,
                         np.floor(lo[1] / cell) * cell,
                         np.round(floor / cell) * cell])
    local = aligned - origin
    height = float(np.round((ceiling - origin[2]) / cell) * cell)
    height = max(1.8, height)
    length = np.ceil((hi[:2] - origin[:2]) / cell) * cell
    crop = [0., float(length[0]), 0., float(length[1]),
            float(np.floor((lo[2] - origin[2]) / cell) * cell),
            float(np.ceil((hi[2] - origin[2]) / cell) * cell)]
    inside = ((local[:, 0] >= crop[0]) & (local[:, 0] <= crop[1]) &
              (local[:, 1] >= crop[2]) & (local[:, 1] <= crop[3]) &
              (local[:, 2] >= crop[4]) & (local[:, 2] <= crop[5]))
    local, lab, conf = local[inside], lab[inside], conf[inside]
    if norm is not None:
        norm = norm[inside]
    _, indices = _voxel_indices(local, max(.05, cell / 2))
    sample = local[indices]
    sample_labels, sample_conf = lab[indices], conf[indices]
    sample_norm = None if norm is None else norm[indices]
    boxes = [{"xb": _snap_xb([0., length[0], 0., length[1], -cell, 0.], cell),
              "kind": "floor", "source": "one_flat_observed_XY_bounding_rectangle",
              "filled_unobserved_regions": True}]
    if ceiling_supported:
        boxes.append({"xb": _snap_xb([0., length[0], 0., length[1], height, height + cell], cell),
                      "kind": "ceiling", "source": "one_flat_observed_XY_bounding_rectangle",
                      "filled_unobserved_regions": True})
    wall, wall_info = _wall_boxes(sample, sample_labels, sample_conf, sample_norm, height, cell)
    furniture, furniture_info = _cluster_boxes(sample, sample_labels, sample_conf, height, cell)
    boxes.extend(wall)
    boxes.extend(furniture)
    transform = {"rotation_world_to_aligned": rotation.tolist(), "origin_aligned": origin.tolist(),
                 "origin_world": (origin @ rotation.T).tolist(),
                 "yaw_degrees": round(float(np.rad2deg(yaw)), 6),
                 "equation": "local = world @ rotation_world_to_aligned - origin_aligned",
                 "crop_bounds": [round(float(v), 8) for v in crop], "yaw_evidence": yaw_info}
    all_bounds = np.asarray([b["xb"] for b in boxes]).reshape(-1, 3, 2)
    minima = np.minimum(all_bounds[:, :, 0].min(axis=0), [0., 0., crop[4]])
    maxima = np.maximum(all_bounds[:, :, 1].max(axis=0), [length[0], length[1], crop[5]])
    domain = _snap_xb([minima[0] - .3, maxima[0] + .3,
                       minima[1] - .3, maxima[1] + .3,
                       minima[2] - .2, maxima[2] + .3], cell)
    domain_array = np.asarray(domain).reshape(3, 2)
    mesh_ijk = np.rint(np.diff(domain_array, axis=1)[:, 0] / cell).astype(int).tolist()
    metrics = _box_metrics(boxes, cell)
    metrics.update({"input_points": int(len(xyz)), "finite_points": int(valid.sum()),
                    "construction_points_inside_crop": int(inside.sum()),
                    "excluded_by_robust_crop": int((~inside).sum()),
                    "construction_sample_points": int(len(sample)),
                    "observed_footprint_rectangle_m": [round(float(v), 6) for v in length],
                    "room_height_estimate_m": round(height, 6),
                    "floor_fit": floor_info, "ceiling_fit": ceiling_info,
                    "ceiling_created": bool(ceiling_supported),
                    "walls": wall_info, "objects": furniture_info,
                    "mesh_cells": int(np.prod(mesh_ijk, dtype=np.int64))})
    return {"schema": "predicted_points_to_cuboids_v1", "cell": float(cell),
            "boxes": boxes, "transform": transform, "domain": domain, "mesh_ijk": mesh_ijk,
            "metrics": metrics,
            "assumptions": [
                "Coordinates are assumed metres and Z-up; no external ruler/unit calibration or tilt correction was available.",
                "Manhattan XY orientation is fitted from predicted vertical-surface normals; nonrectangular/curved surfaces are approximated.",
                "Horizontal extent uses 0.2%-99.8% coordinate quantiles rounded outward to the mesh; excluded points are counted and original files are unchanged.",
                "The floor is ONE flat observed-bounds rectangle, including unobserved regions. It is an explicit modelling assumption, not measured room completion.",
                "A full rectangular ceiling is created only with predicted ceiling support; observed height and roof shape are approximated.",
                "Walls come only from supported predicted wall planes; no automatic four bounding walls. A 20cm evidence grid closes small gaps; this may close narrow real openings.",
                "Large unsupported wall regions are retained as gaps, but missing scan data cannot be distinguished reliably from a real doorway/window.",
                "Only filtered connected predicted column/beam/table/chair/sofa/bookcase components become upright cuboids. Wrong/missing network labels propagate into geometry.",
                "Furniture cuboids fill their interior and omit legs, handles and fine detail. Window/door/clutter predictions do not become solid boxes.",
                "This is an initialization/geometry demonstration; openings, materials, thicknesses, mesh independence and fire conditions require further verification."]}


def _surface_cover(grid: np.ndarray) -> list[tuple[int, int, int, int, int, int]]:
    """Exactly merge occupied cells via X runs, equal Y runs, equal Z slabs."""
    if not len(grid):
        return []
    order = np.lexsort((grid[:, 0], grid[:, 1], grid[:, 2]))
    ordered = grid[order]
    z_values, z_start = np.unique(ordered[:, 2], return_index=True)
    z_stop = np.r_[z_start[1:], len(ordered)]
    active: dict[tuple[int, int, int, int], list[int]] = {}
    finished: list[tuple[int, int, int, int, int, int]] = []
    last_z = None
    for z, start, stop in zip(z_values, z_start, z_stop):
        if last_z is not None and z != last_z + 1:
            for key, (bottom, top) in active.items():
                finished.append((*key, bottom, top))
            active.clear()
        plane = ordered[start:stop]
        ymin, ymax = int(plane[:, 1].min()), int(plane[:, 1].max())
        xmin, xmax = int(plane[:, 0].min()), int(plane[:, 0].max())
        mask = np.zeros((ymax - ymin + 1, xmax - xmin + 1), bool)
        mask[plane[:, 1] - ymin, plane[:, 0] - xmin] = True
        rectangles = [(x0 + xmin, x1 + xmin, y0 + ymin, y1 + ymin)
                      for y0, y1, x0, x1 in _rectangles(mask)]
        current = set(rectangles)
        for key in list(active):
            if key not in current:
                bottom, top = active.pop(key)
                finished.append((*key, bottom, top))
        for key in rectangles:
            if key in active:
                active[key][1] = int(z) + 1
            else:
                active[key] = [int(z), int(z) + 1]
        last_z = z
    for key, (bottom, top) in active.items():
        finished.append((*key, bottom, top))
    return finished


def baseline_geometry(xyz: np.ndarray, cell: float = .10, transform: dict | None = None,
                      max_boxes: int | None = None) -> dict[str, Any]:
    """All-point occupied-surface voxel baseline, exact rectangular merging.

    ``max_boxes=0`` returns only counts; metrics always describe ALL boxes.
    No interior filling, semantic labels, smoothing, or manual edits are used.
    Pass the simplified model's transform to compare the same crop/orientation.
    """
    p = np.asarray(xyz, dtype=np.float64)
    p = p[np.isfinite(p).all(axis=1)]
    if transform is None:
        origin = np.floor(np.min(p, axis=0) / cell) * cell
        transform = {"rotation_world_to_aligned": np.eye(3).tolist(),
                     "origin_aligned": origin.tolist(), "origin_world": origin.tolist(),
                     "yaw_degrees": 0.}
    p = transform_points(p, transform)
    crop = transform.get("crop_bounds")
    excluded = 0
    if crop is not None:
        bounds = np.asarray(crop).reshape(3, 2)
        inside = ((p >= bounds[:, 0]) & (p <= bounds[:, 1])).all(axis=1)
        excluded = int((~inside).sum())
        p = p[inside]
    grid, _ = _voxel_indices(p, cell)
    merged = _surface_cover(grid)
    cells = np.asarray(merged, dtype=np.int64).reshape(-1, 3, 2)
    volume_cells = np.prod(np.diff(cells, axis=2)[..., 0], axis=1)
    if int(volume_cells.sum()) != len(grid):
        raise AssertionError("Surface voxel merge changed occupied volume")
    n_components = None
    if len(grid):
        base = grid.min(axis=0)
        shape = grid.max(axis=0) - base + 1
        if np.prod(shape, dtype=np.int64) <= 50_000_000:
            occupied = np.zeros(shape, bool)
            occupied[tuple((grid - base).T)] = True
            _, n_components = ndimage.label(occupied, structure=np.ones((3, 3, 3), bool))
    count = len(merged)
    number_returned = count if max_boxes is None else max(0, min(count, int(max_boxes)))
    boxes = [{"xb": np.round(np.asarray(b) * cell, 8).tolist(),
              "kind": "surface", "source": "occupied_voxel_exact_merge"}
             for b in merged[:number_returned]]
    minimum = grid.min(axis=0) * cell
    maximum = (grid.max(axis=0) + 1) * cell
    domain = _snap_xb([minimum[0] - .3, maximum[0] + .3,
                       minimum[1] - .3, maximum[1] + .3,
                       minimum[2] - .2, maximum[2] + .3], cell)
    metrics = {"box_count": count, "occupied_voxels": int(len(grid)),
               "one_cell_boxes": int((volume_cells == 1).sum()),
               "tiny_boxes": int((volume_cells <= 8).sum()),
               "tiny_fraction": round(float((volume_cells <= 8).mean()), 6) if count else 0.,
               "tiny_definition": "Cuboid volume <= 8 computational cells.",
               "connected_components_26": int(n_components) if n_components is not None else None,
               "summed_box_volume_m3": round(float(len(grid)) * cell ** 3, 6),
               "excluded_by_robust_crop": excluded,
               "counts_by_kind": {"surface": count},
               "exact_occupied_voxel_cover": True}
    return {"schema": "occupied_surface_baseline_v1", "cell": float(cell),
            "boxes": boxes, "returned_box_count": number_returned,
            "boxes_truncated": number_returned < count,
            "transform": transform, "domain": domain, "metrics": metrics,
            "assumptions": ["All finite source points inside the same robust crop occupy 10cm cells.",
                            "Exact run/rectangle merging preserves occupied surface voxel volume; it does not fill watertight solid interiors."]}

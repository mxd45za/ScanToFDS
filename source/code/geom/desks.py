"""Recover measured desk/workbench tops without requiring scanned table legs.

This module consumes the current network predictions and observed normals. It
does not train, read historic geometry, use review ROIs or reinterpret chair
surfaces as tables. A top is evidence; any later leg template is an explicitly
separate engineering approximation, not a measured or neural completion.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage, signal

TABLE_NAMES = {"table", "desk", "coffee table", "end table", "dining table",
               "counter", "kitchen counter", "bathroom counter"}
CHAIR_NAMES = {"chair", "office chair", "armchair", "sofa chair", "folded chair",
               "stool", "seat", "bench"}
ROOT = Path(__file__).resolve().parents[2]


def _counts(values, names):
    return dict(Counter(names[int(v)] for v in values))


def _iou(a, b):
    a, b = np.asarray(a).reshape(3, 2), np.asarray(b).reshape(3, 2)
    intersection = np.maximum(0., np.minimum(a[:2, 1], b[:2, 1]) - np.maximum(a[:2, 0], b[:2, 0]))
    area = float(np.prod(intersection))
    return area / max(min(np.prod(np.diff(a[:2], axis=1)), np.prod(np.diff(b[:2], axis=1))), 1e-8)


def _semantic_voxel_evidence(points, table_mask, chair_mask):
    """Report equal-voxel semantic evidence in addition to raw point scores.

    This diagnostic does not silently reinterpret an ambiguous patch or raise
    a prediction score into a correctness probability. It exposes whether a
    dense small region is dominating the raw point fraction.
    """
    _, inverse = np.unique(np.floor(points / .02).astype(np.int64), axis=0, return_inverse=True)
    counts = np.bincount(inverse)
    table = np.bincount(inverse, weights=np.asarray(table_mask, float), minlength=len(counts)) / counts
    chair = np.bincount(inverse, weights=np.asarray(chair_mask, float), minlength=len(counts)) / counts
    return {'semantic_evidence_voxel_m': .02, 'semantic_evidence_voxels': len(counts),
            'semantic_table_fraction_voxel_balanced': float(table.mean()),
            'semantic_chair_fraction_voxel_balanced': float(chair.mean()),
            'voxel_balance_is_diagnostic_not_a_new_recognition_model': True}


def _split_plane(points, step=.08):
    """Split broad L/U-shaped connected tops by their measured XY occupancy.

    Minimize two child bounding-rectangle areas, require >=20% less filled
    area, usable dimensions and many occupied cells on both sides. No scene
    coordinates or object identities enter the split. Rectangular surfaces
    stay whole, including a long continuous workbench.
    """
    result = []

    def recurse(indices, depth):
        p = points[indices, :2]
        cells = np.unique(np.floor(p / step).astype(int), axis=0)
        lo, hi = np.quantile(p, [.02, .98], axis=0)
        area = float(np.prod(hi - lo))
        coverage = len(cells) * step**2 / max(area, 1e-8)
        if depth >= 3 or len(cells) < 60 or coverage >= .75:
            result.append(indices)
            return
        best = None
        for axis in (0, 1):
            for edge in np.unique(cells[:, axis])[:-1]:
                plane = (edge + 1) * step
                masks = (p[:, axis] < plane, p[:, axis] >= plane)
                bounds, good = [], True
                for side, selected in enumerate(masks):
                    child = p[selected]
                    child_cells = cells[cells[:, axis] <= edge] if side == 0 else cells[cells[:, axis] > edge]
                    if len(child) < 80 or len(child_cells) < 20:
                        good = False
                        break
                    a, b = np.quantile(child, [.02, .98], axis=0)
                    size = b - a
                    if min(size) < .32 or np.prod(size) < .18:
                        good = False
                        break
                    bounds.append(float(np.prod(size)))
                if good:
                    cost = sum(bounds)
                    if best is None or cost < best[0]:
                        best = (cost, masks)
        if best is None or best[0] > area * .80:
            result.append(indices)
            return
        for selected in best[1]:
            recurse(indices[selected], depth + 1)

    recurse(np.arange(len(points)), 0)
    return result


def _coplanar_merge_pair(a, b, points, labels, confidence, table_ids, chair_ids,
                         cell, crop, names, original_indices):
    """Join only a nearly rectangular continuous observed work surface.

    Two adjacent objects can have indistinguishable coplanar tops, so this is
    explicitly a *surface* merge, not an asserted object-instance identity.
    Empty L corners, large gaps, different levels and chair-dominated bridge
    strips remain separate. All evidence is remeasured from raw points.
    """
    if abs(a['height'] - b['height']) > .035:
        return None
    aa = np.asarray(a['observed_bounds']).reshape(3, 2)
    bb = np.asarray(b['observed_bounds']).reshape(3, 2)
    widths_a, widths_b = np.diff(aa[:2], axis=1).ravel(), np.diff(bb[:2], axis=1).ravel()
    overlap = np.minimum(aa[:2, 1], bb[:2, 1]) - np.maximum(aa[:2, 0], bb[:2, 0])
    gaps = np.maximum(0., -overlap)
    if gaps.max() > .16 or np.count_nonzero(overlap > 0) == 0:
        return None
    axis = int(np.argmax(gaps)) if gaps.max() else int(np.argmax(np.abs(aa[:2].mean(1) - bb[:2].mean(1))))
    across = 1 - axis
    if overlap[across] / max(min(widths_a[across], widths_b[across]), 1e-8) < .65:
        return None
    lower, upper = np.minimum(aa[:2, 0], bb[:2, 0]), np.maximum(aa[:2, 1], bb[:2, 1])
    filled = float(np.prod(widths_a) + np.prod(widths_b) - np.prod(np.maximum(0., overlap)))
    area = float(np.prod(upper - lower))
    if area > filled * 1.15:
        return None
    height = float(np.median([a['height'], b['height']]))
    in_box = np.all((points[:, :2] >= lower - .015) & (points[:, :2] <= upper + .015), axis=1)
    ids = np.flatnonzero(in_box & (np.abs(points[:, 2] - height) <= .04))
    if len(ids) < 80:
        return None
    q, qlab, qconf = points[ids], labels[ids], confidence[ids]
    semantic = np.isin(qlab, table_ids) & (qconf >= .5)
    chair = np.isin(qlab, chair_ids) & (qconf >= .5)
    if semantic.sum() < 50 or semantic.mean() < .2 or chair.sum() > semantic.sum():
        return None
    # The connector must not rely on a high-confidence chair strip. This can
    # veto accidental table-chair fusion even if a much larger table wins the
    # global point majority. Lack of connector points alone does not prove a
    # different object, hence the short-gap and rectangle-fill limits above.
    lo_gap = min(aa[axis, 1], bb[axis, 1])
    hi_gap = max(aa[axis, 0], bb[axis, 0])
    connector = (q[:, axis] >= lo_gap - .04) & (q[:, axis] <= hi_gap + .04)
    if connector.any() and chair[connector].sum() > semantic[connector].sum():
        return None
    # Do not replace raw evidence by averaging already fitted coordinates.
    lo, hi = np.quantile(q, [.02, .98], axis=0)
    plane = float(np.median(q[:, 2]))
    residual = float(np.quantile(np.abs(q[:, 2] - plane), .9))
    if residual > .04:
        return None
    result = dict(a)
    evidence = dict(a['evidence'])
    evidence.update(measured_plane_m=plane, measured_plane_points=len(q),
                    semantic_table_points=int(semantic.sum()), semantic_table_fraction=float(semantic.mean()),
                    semantic_table_confidence_mean=float(qconf[semantic].mean()),
                    all_class_counts=_counts(qlab, names), other_class_counts=_counts(qlab[~semantic], names),
                    high_confidence_chair_points=int(chair.sum()), plane_residual_p90_m=residual,
                    observed_bounds=np.column_stack([lo, hi]).ravel().tolist(),
                    source_index_range=[int(original_indices[ids].min()), int(original_indices[ids].max())],
                    same_plane_surface_merge=True, surface_merge_claims_single_object_identity=False)
    coverage = min(1., len(np.unique(np.floor(q[:, :2] / .08).astype(int), axis=0)) * .08**2 / max(area, 1e-8))
    evidence['plane_coverage'] = float(coverage)
    evidence.update(_semantic_voxel_evidence(q, semantic, chair))
    bound = np.column_stack([lo, hi])
    bound[:2, 0] = np.maximum(np.floor(bound[:2, 0] / cell + 1e-7) * cell, crop[:2, 0])
    bound[:2, 1] = np.minimum(np.ceil(bound[:2, 1] / cell - 1e-7) * cell, crop[:2, 1])
    bound[2] = [np.floor(plane / cell + 1e-7) * cell, (np.floor(plane / cell + 1e-7) + 1) * cell]
    result.update(height=plane, observed_bounds=evidence['observed_bounds'], evidence=evidence,
                  xb=np.round(bound.ravel(), 8).tolist(), score=float(semantic.sum() * coverage),
                  merged_observed_patches=a.get('merged_observed_patches', 1) + b.get('merged_observed_patches', 1))
    return result


def detect_desks(shell, xyz, labels, confidence, normals, class_names, source_backend="s3dis13"):
    """Return flat observed top candidates and diagnostics in the shell frame.

    ``xb`` is a one-cell top slab containing the measured median plane, never
    a floor-to-top solid. ``observed_bounds`` is the unsnapped 2--98% bound of
    supporting plane points. Output leg locations are intentionally absent.
    """
    start = time.perf_counter()
    names = [str(n).strip().lower() for n in class_names]
    table_ids = [i for i, n in enumerate(names) if n in TABLE_NAMES]
    chair_ids = [i for i, n in enumerate(names) if n in CHAIR_NAMES]
    if not table_ids:
        return {"candidates": [], "boxes": [], "diagnostics": [], "metrics": {
            "reason": "current_network_has_no_table_family", "source_backend": source_backend}}
    rotation = np.asarray(shell["transform"]["rotation_world_to_aligned"], float)
    origin = np.asarray(shell["transform"]["origin_aligned"], float)
    crop = np.asarray(shell["transform"].get("crop_bounds", shell["domain"]), float).reshape(3, 2)
    cell = float(shell["cell"])
    points = np.asarray(xyz) @ rotation - origin
    n = np.asarray(normals) @ rotation
    length = np.linalg.norm(n, axis=1)
    n /= np.maximum(length[:, None], 1e-8)
    labels, confidence = np.asarray(labels), np.asarray(confidence)
    valid = ((points >= crop[:, 0]).all(1) & (points <= crop[:, 1]).all(1)
             & np.isfinite(points).all(1) & np.isfinite(confidence)
             & np.isfinite(n).all(1) & (length > 1e-6))
    # Search geometry first. A chair-only horizontal patch remains chair-only;
    # semantic table support is tested independently below.
    horizontal = valid & (points[:, 2] >= .55) & (points[:, 2] <= 1.25) & (np.abs(n[:, 2]) >= .85)
    idx = np.flatnonzero(horizontal)
    p, lab, conf = points[idx], labels[idx], confidence[idx]
    xy_step, z_step, tolerance = .08, .02, .045
    hist = np.bincount(np.floor(p[:, 2] / z_step).astype(int), minlength=65)
    peaks, _ = signal.find_peaks(hist, height=80, prominence=35, distance=3)
    peaks = sorted(peaks, key=lambda i: (-int(hist[i]), int(i)))
    proposals, diagnostics, rejects = [], [], Counter()
    occupancy_split_count = 0
    for peak in peaks:
        seed_z = (peak + .5) * z_step
        level_mask = np.abs(p[:, 2] - seed_z) <= tolerance
        layer = p[level_mask]
        layer_lab, layer_conf, layer_idx = lab[level_mask], conf[level_mask], idx[level_mask]
        if len(layer) < 80:
            continue
        grid = np.floor(layer[:, :2] / xy_step).astype(np.int32)
        lower = grid.min(0) - 2
        g = grid - lower
        occupied = np.zeros(g.max(0) + 3, dtype=bool)
        occupied[tuple(g.T)] = True
        # A 3x3 XY closing bridges short holes (up to two missing 8-cm cells);
        # output top bounds still come exclusively from observed coordinates.
        joined = ndimage.binary_closing(occupied, structure=np.ones((3, 3), bool)) | occupied
        components, total = ndimage.label(joined, structure=np.ones((3, 3), bool))
        ids = components[tuple(g.T)]
        counts = np.bincount(ids, minlength=total + 1)
        plane_components = []
        for component in np.flatnonzero(counts >= 80):
            if component == 0:
                continue
            component_indices = np.flatnonzero(ids == component)
            split = _split_plane(layer[component_indices], xy_step)
            occupancy_split_count += max(0, len(split) - 1)
            for child in split:
                plane_components.append(component_indices[child])
        for take in plane_components:
            q, qlab, qconf, qidx = layer[take], layer_lab[take], layer_conf[take], layer_idx[take]
            height = float(np.median(q[:, 2]))
            # Refine once around this component's own plane; neighbouring top
            # levels are considered by independent histogram peaks.
            near = np.abs(q[:, 2] - height) <= .04
            q, qlab, qconf, qidx = q[near], qlab[near], qconf[near], qidx[near]
            if len(q) < 80:
                continue
            lo, hi = np.quantile(q, [.02, .98], axis=0)
            size = hi[:2] - lo[:2]
            area = float(np.prod(size))
            semantic = np.isin(qlab, table_ids) & (qconf >= .5)
            table_count = int(semantic.sum())
            table_fraction = table_count / len(q)
            chair_count = int((np.isin(qlab, chair_ids) & (qconf >= .5)).sum())
            coverage = min(1., len(np.unique(np.floor(q[:, :2] / xy_step).astype(int), axis=0)) * xy_step**2 / max(area, 1e-8))
            residual = float(np.quantile(np.abs(q[:, 2] - height), .9))
            evidence = {"measured_plane_m": height, "measured_plane_points": len(q),
                "semantic_table_points": table_count, "semantic_table_fraction": table_fraction,
                "semantic_table_confidence_mean": float(qconf[semantic].mean()) if table_count else None,
                "other_class_counts": _counts(qlab[~semantic], names),
                "all_class_counts": _counts(qlab, names), "high_confidence_chair_points": chair_count,
                "plane_coverage": float(coverage), "plane_residual_p90_m": residual,
                "observed_bounds": np.column_stack([lo, hi]).ravel().tolist(),
                "source_index_range": [int(qidx.min()), int(qidx.max())],
                "source_index_range_is_not_an_object_mask": True,
                "observed_table_legs_required": False, "review_ROIs_read": False,
                "low_coverage_L_shape_split_uses_occupancy_not_ROIs": True,
                "rgb_used_for_recognition": False}
            evidence.update(_semantic_voxel_evidence(q, semantic,
                np.isin(qlab, chair_ids) & (qconf >= .5)))
            reasons = []
            if min(size) < .32 or max(size) > 8. or max(size) / max(min(size), 1e-8) > 14 or area < .18:
                reasons.append("horizontal_dimensions_not_desk_like")
            if coverage < .30 or residual > .04:
                reasons.append("insufficient_planarity_or_rectangle_coverage")
            if table_count < 50 or table_fraction < .20:
                reasons.append("insufficient_independent_table_neural_evidence")
            if chair_count > table_count:
                reasons.append("chair_dominant_horizontal_surface_not_relabelled_as_table")
            record = {"height": height, "observed_bounds": evidence["observed_bounds"],
                      "evidence": evidence, "reasons": reasons}
            if reasons:
                rejects.update(reasons)
                diagnostics.append(record)
                continue
            bound = np.column_stack([lo, hi])
            bound[:2, 0] = np.floor(bound[:2, 0] / cell + 1e-7) * cell
            bound[:2, 1] = np.ceil(bound[:2, 1] / cell - 1e-7) * cell
            bound[:2, 0] = np.maximum(bound[:2, 0], crop[:2, 0])
            bound[:2, 1] = np.minimum(bound[:2, 1], crop[:2, 1])
            bound[2, 0] = np.floor(height / cell + 1e-7) * cell
            bound[2, 1] = bound[2, 0] + cell
            score = float(table_count * coverage)
            record.update(xb=np.round(bound.ravel(), 8).tolist(), score=score, kind="table",
                          role="observed_tabletop", verified=False, source_backend=source_backend)
            proposals.append(record)
    accepted = []
    # Histogram windows can detect the same measured slab twice. Prefer the
    # candidate with more semantic support; do not export duplicate desktops.
    for candidate in sorted(proposals, key=lambda row: -row["score"]):
        duplicate = next((old for old in accepted if abs(candidate["height"] - old["height"]) <= .10
                          and _iou(candidate["xb"], old["xb"]) >= .65), None)
        if duplicate is not None:
            candidate["reasons"] = ["duplicate_detection_of_same_observed_top"]
            diagnostics.append(candidate)
            rejects.update(candidate["reasons"])
            continue
        accepted.append(candidate)
    # Rejoin rectangular fragments after the occupancy L/U split. This makes
    # short scanning holes less likely to become separate four-legged tables.
    # The L/U decomposition itself remains when the enclosing rectangle would
    # invent substantial unsupported floor-plan area.
    surface_merges = 0
    changed = True
    while changed:
        changed = False
        for ia in range(len(accepted)):
            for ib in range(ia + 1, len(accepted)):
                merged = _coplanar_merge_pair(accepted[ia], accepted[ib], p, lab, conf,
                                              table_ids, chair_ids, cell, crop, names, idx)
                if merged is not None:
                    accepted[ia] = merged
                    accepted.pop(ib)
                    surface_merges += 1
                    changed = True
                    break
            if changed:
                break
    accepted.sort(key=lambda row: (row["xb"][2], row["xb"][0], row["height"]))
    for i, row in enumerate(accepted, 1):
        row["object_id"] = f"desk_{i:03d}"
        row["assumptions"] = ["Rectangular top approximates a measured, horizontal neural-table-supported surface.",
            "Measured top existence does not require visible legs; no legs were fitted by this detector.",
            "Any later standard supports are explicit engineering templates, not observed or trained completion.",
            "Coplanar rectangular surface merging does not prove two patches belong to one physical object.",
            "Network table confidence is a prediction score, not identity accuracy."]
    return {"candidates": accepted, "boxes": [], "diagnostics": diagnostics,
        "metrics": {"source_backend": source_backend, "horizontal_search_points": len(p),
            "height_peak_count": len(peaks), "proposals_before_duplicate_filter": len(proposals),
            "accepted_tabletops": len(accepted), "rejected_reasons": dict(rejects),
            "coplanar_rectangular_surface_merges": surface_merges,
            "coplanar_merge_max_height_difference_m": .035,
            "coplanar_merge_max_short_gap_m": .16,
            "coplanar_merge_max_rectangle_area_over_observed_union": 1.15,
            "coplanar_merge_chair_connector_veto": True,
            "low_coverage_occupancy_splits": occupancy_split_count,
            "shape_split_rectangle_fill_area_reduction_min": .20,
            "table_family_names": [names[i] for i in table_ids], "height_search_m": [.55, 1.25],
            "horizontal_normal_abs_nz_min": .85, "xy_connectivity_cell_m": xy_step,
            "xy_closing_structure_cells": [3, 3],
            "xy_short_gap_bridge_nominal_m": 2 * xy_step,
            "height_histogram_step_m": z_step,
            "level_window_half_width_m": tolerance, "semantic_confidence_min": .5,
            "semantic_table_fraction_min": .2, "semantic_table_points_min": 50,
            "new_neural_training": False, "review_ROIs_used": False,
            "prior_geometry_read_for_detection": False, "requires_observed_legs": False,
            "elapsed_s": time.perf_counter() - start}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, default=ROOT / "test/lab_fit/lab")
    parser.add_argument("--shell", type=Path, default=ROOT / "out/shell/lab/geometry.json")
    parser.add_argument("--out", type=Path, default=ROOT / "out/desks/lab")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to((ROOT / "origin_cloud").resolve()) or args.out.resolve().is_relative_to((ROOT / "model").resolve()):
        raise ValueError("Output cannot modify originals or model weights")
    with np.load(args.prediction_dir / "pred.npz", allow_pickle=False) as data:
        shell = json.loads(args.shell.read_text(encoding="utf-8"))["geometry"]
        result = detect_desks(shell, data["xyz"], data["label"], data["confidence"], data["normal"], data["class_names"].tolist())
    args.out.mkdir(parents=True, exist_ok=True)
    result["code_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result["prediction_dir"] = str(args.prediction_dir)
    result["shell"] = str(args.shell)
    (args.out / "candidates.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False), flush=True)
    for row in result["candidates"]:
        print(row["object_id"], row["xb"], row["height"], row["evidence"]["semantic_table_points"], row["evidence"]["semantic_table_fraction"], flush=True)


if __name__ == "__main__":
    main()

"""Small support-pattern classifier with portable NumPy inference.

The network is trained only on programmatically sampled support geometry. It
does not identify objects, instruments or computers. A support label is a
proposal, never a measured truth. Coordinates must be in a room-aligned frame
whose floor is z=0; top_xb is the observed worktop bounding box in that frame.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ("leg_frame", "panel_base", "single_support", "unknown")
GRID = (8, 8, 6)
SCHEMA = "support_occupancy_v1"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def extract_features(points, top_xb, *, max_points=12000):
    """Return reproducible occupancy features and measured coverage diagnostics.

    We exclude the top itself, the immediate floor and all points outside its
    footprint. No colour, neural semantic label, FDS leg or candidate ID enters
    these features. The crop can include neighbouring equipment: diagnostics
    and the learned unknown class do not constitute an instance mask.
    """
    p = np.asarray(points, dtype=np.float64)
    b = np.asarray(top_xb, dtype=np.float64).reshape(3, 2)
    if p.ndim != 2 or p.shape[1] < 3 or not np.isfinite(b).all():
        raise ValueError("Expected finite XYZ and a six-coordinate top_xb")
    width, depth = b[:2, 1] - b[:2, 0]
    height = float(b[2, 0])
    if min(width, depth, height) <= 0:
        raise ValueError("Top footprint and floor-to-top height must be positive")
    lo = np.array([b[0, 0], b[1, 0], max(.06, .06 * height)])
    hi = np.array([b[0, 1], b[1, 1], height - max(.035, .035 * height)])
    keep = np.isfinite(p[:, :3]).all(1) & (p[:, :3] >= lo).all(1) & (p[:, :3] <= hi).all(1)
    p = p[keep, :3]
    count = len(p)
    if len(p) > max_points:
        # Fixed index-stratified reduction, no dependence on persistent RNG.
        p = p[np.linspace(0, len(p) - 1, max_points, dtype=np.int64)]
    normalized = (p - [b[0, 0], b[1, 0], 0.]) / [width, depth, height]
    ijk = np.clip((normalized * GRID).astype(np.int64), 0, np.array(GRID) - 1)
    occupancy = np.zeros(GRID, dtype=np.float32)
    if len(ijk):
        occupancy[tuple(ijk.T)] = 1.
    # Full occupancy plus xy support by height and z support fraction. Binary
    # cells reduce sensitivity to scan density and duplicating raw points.
    low = occupancy[:, :, :2].max(2)
    mid = occupancy[:, :, 2:4].max(2)
    high = occupancy[:, :, 4:].max(2)
    zcov = occupancy.mean((0, 1))
    union = occupancy.max(2)
    span = (np.ptp(normalized[:, 2]) if len(normalized) else 0.)
    complete_columns = (occupancy.sum(2) >= 4).sum()
    dense_columns = (occupancy.sum(2) >= 2).sum()
    stats = np.array([
        min(count / 1000., 3.), min(width / depth, 5.) / 5.,
        min(depth / width, 5.) / 5., min(height / max(width, depth), 3.) / 3.,
        span, complete_columns / 64., dense_columns / 64.,
        np.mean(union), np.mean(low), np.mean(mid), np.mean(high),
    ], dtype=np.float32)
    features = np.concatenate([occupancy.ravel(), low.ravel(), mid.ravel(), high.ravel(), zcov, stats])
    diag = {
        "point_count_below_top": count, "sampled_below_top": len(p),
        "occupied_voxels": int(occupancy.sum()),
        "occupied_xy_cells": int(union.sum()),
        "lower_xy_cells": int(low.sum()), "middle_xy_cells": int(mid.sum()),
        "upper_xy_cells": int(high.sum()),
        "vertical_span_fraction": round(float(span), 6),
        "columns_with_4_of_6_height_bins": int(complete_columns),
        "top_xb": b.ravel().tolist(),
        "crop_is_instance_mask": False,
    }
    return features.astype(np.float32), diag


def _load(path):
    path = Path(path or ROOT / "model/fit/support.npz")
    with np.load(path, allow_pickle=False) as source:
        return {k: source[k] for k in source.files}


def _forward(features, state):
    x = (np.asarray(features, dtype=np.float32) - state["mean"]) / state["std"]
    for i in range(3):
        x = x @ state[f"w{i}"] + state[f"b{i}"]
        if i < 2:
            x = np.maximum(x, 0.)
    x /= float(state["temperature"])
    x -= x.max(axis=-1, keepdims=True)
    x = np.exp(x)
    return x / x.sum(axis=-1, keepdims=True)


def predict_features(features, *, model_path=None):
    state = _load(model_path)
    return _forward(features, state)


def predict_support(points, top_xb, *, model_path=None):
    """Predict a support proposal, with abstention on insufficient/OOD evidence.

    The return object includes the raw class and probabilities even when
    decision='unknown'. Callers must not use a low-confidence proposal to
    invent legs. Data-trained proposal != verified laboratory support type.
    """
    state = _load(model_path)
    features, evidence = extract_features(points, top_xb)
    probabilities = _forward(features[None], state)[0]
    order = np.argsort(probabilities)[::-1]
    k = int(order[0])
    distance = float(np.sqrt(np.mean(((features - state["centroids"][k]) / state["ood_scale"]) ** 2)))
    reasons = []
    if evidence["point_count_below_top"] < 120:
        reasons.append("fewer_than_120_observed_below_top_points")
    if evidence["vertical_span_fraction"] < .45:
        reasons.append("insufficient_vertical_observation")
    if evidence["occupied_xy_cells"] < 4:
        reasons.append("insufficient_spatial_observation")
    if float(probabilities[k]) < float(state["min_probability"]):
        reasons.append("low_calibrated_synthetic_probability")
    if float(probabilities[k] - probabilities[order[1]]) < float(state["min_margin"]):
        reasons.append("ambiguous_support_pattern")
    if distance > float(state["ood_limit"]):
        reasons.append("feature_distance_beyond_synthetic_validation_limit")
    if k == 3:
        reasons.append("learned_incomplete_or_conflicting_geometry")
    decision = CLASSES[k] if not reasons else "unknown"
    return {
        "schema": SCHEMA, "decision": decision, "proposed_class": CLASSES[k],
        "probabilities": {name: round(float(probabilities[i]), 6) for i, name in enumerate(CLASSES)},
        "abstention_reasons": reasons,
        "feature_distance": round(distance, 6), "ood_limit": float(state["ood_limit"]),
        "evidence": evidence, "training_domain": "programmatically_sampled_geometric_supports",
        "real_lab_identity_verified": False, "semantics_or_rgb_used": False,
        "fills_missing_supports": False,
    }


def diagnose(geometry_path, prediction_path, output_path):
    """Read-only diagnostic for candidates; never edits geometry or original PLY."""
    data = json.loads(Path(geometry_path).read_text(encoding="utf-8"))
    g = data.get("geometry", data)
    with np.load(prediction_path, allow_pickle=False) as raw:
        xyz = raw["xyz"]
    xyz = xyz @ np.asarray(g["transform"]["rotation_world_to_aligned"]) - np.asarray(g["transform"]["origin_aligned"])
    rows = []
    for obj in g.get("template_objects", []):
        if obj["kind"] != "table":
            continue
        tops = [g["boxes"][i] for i in obj.get("box_indices", []) if g["boxes"][i].get("role") == "observed_tabletop"]
        if not tops:
            continue
        prediction = predict_support(xyz, tops[0]["xb"])
        rows.append(dict(object_id=obj["object_id"], **prediction))
    output = {
        "geometry_sha256": sha256(geometry_path), "prediction_sha256": sha256(prediction_path),
        "model_npz_sha256": sha256(ROOT / "model/fit/support.npz"),
        "ground_truth_for_these_objects": False,
        "scope": "Raw XYZ below observed top only; no assumed FDS legs used as input or labels. No real-lab accuracy can be computed without verified support masks.",
        "objects": rows,
    }
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", default=str(ROOT / "out/layout/lab/geometry.json"))
    parser.add_argument("--prediction", default=str(ROOT / "test/lab_fit/lab/pred.npz"))
    parser.add_argument("--out", default=str(ROOT / "log/support/lab.json"))
    args = parser.parse_args()
    result = diagnose(args.geometry, args.prediction, args.out)
    for row in result["objects"]:
        print(row["object_id"], row["decision"], row["proposed_class"], row["probabilities"], flush=True)

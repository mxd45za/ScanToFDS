"""Observed support reconstruction with a separately trained shape prior.

The semantic PTv3 model stays unchanged. The support network was trained on
synthetic geometry; every emitted support still requires observed raw points.
Missing supports remain incomplete rather than becoming four invented legs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import time

import numpy as np

from shell import build_shell, _write_shell_fds
from interior import _bounds, _clip, _grounded, _review_vetoes, _sha, _volume_intersection, select_layout
from objects200 import fit_objects
from desks import detect_desks
from support_net import predict_support
from support_fit import fit_supports

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-7


def _subtract(box, blocker):
    """Disjoint cuboid subtraction on the same Cartesian grid."""
    a, b = np.asarray(box).reshape(3, 2), np.asarray(blocker).reshape(3, 2)
    lo, hi = np.maximum(a[:, 0], b[:, 0]), np.minimum(a[:, 1], b[:, 1])
    if np.any(hi - lo <= EPS):
        return [a.ravel().tolist()]
    pieces = []
    remaining = a.copy()
    for axis in range(3):
        if lo[axis] - remaining[axis, 0] > EPS:
            piece = remaining.copy()
            piece[axis, 1] = lo[axis]
            pieces.append(piece.ravel().tolist())
            remaining[axis, 0] = lo[axis]
        if remaining[axis, 1] - hi[axis] > EPS:
            piece = remaining.copy()
            piece[axis, 0] = hi[axis]
            pieces.append(piece.ravel().tolist())
            remaining[axis, 1] = hi[axis]
    return pieces


def _insert(parts, candidate, room, cell, diagnostics):
    clipped = _clip(candidate, room, cell)
    if clipped is None:
        diagnostics.append({"part": candidate, "reason": "outside_retained_room_after_grid_clip"})
        return []
    bounds = [clipped["xb"]]
    for old in parts:
        bounds = [piece for box in bounds for piece in _subtract(box, old["xb"])]
        if not bounds:
            break
    created = []
    if not bounds:
        diagnostics.append({"part": candidate, "reason": "observed_volume_already_represented_by_preferred_part"})
    for box in bounds:
        part = copy.deepcopy(clipped)
        part["xb"] = np.round(box, 8).tolist()
        if not np.allclose(part["xb"], candidate["xb"], atol=EPS, rtol=0):
            part["before_room_and_overlap_clip_xb"] = candidate["xb"]
            part["overlap_or_room_clipping_applied"] = True
            part["evidence_scope"] = "Observed source primitive before disjoint clipping; not an independently refitted child"
        created.append(len(parts))
        parts.append(part)
    return created


def assemble(shell, baseline, observed, predictions):
    """Keep measured tops, replace all template legs, retain uncertainty."""
    g = copy.deepcopy(shell)
    g["schema"] = "observed_platform_support_units_with_synthetic_shape_prior_v1"
    room, cell = _bounds({"xb": g["transform"]["crop_bounds"]}), float(g["cell"])
    diagnostics = []
    table_objects = [o for o in baseline["template_objects"] if o["kind"] == "table"]
    top_indices, support_indices = {}, {}
    # These are the measured top proposals from the same semantic selection,
    # never their earlier four-corner support templates.
    for obj in table_objects:
        top = next(copy.deepcopy(baseline["boxes"][i]) for i in obj["box_indices"]
                   if baseline["boxes"][i].get("role") == "observed_tabletop")
        top.update(kind="platform", source="observed_horizontal_plane_with_neural_table_support",
                   source_surface_id=obj["object_id"], support_is_assumed=False)
        top_indices[obj["object_id"]] = _insert(g["boxes"], top, room, cell, diagnostics)
    for part in observed["parts"]:
        candidate = copy.deepcopy(part)
        candidate.update(kind="support", rgb=[135, 143, 150], support_is_assumed=False)
        ids = _insert(g["boxes"], candidate, room, cell, diagnostics)
        for owner in candidate["owner_ids"]:
            support_indices.setdefault(owner, []).extend(ids)
    units = []
    observations = {o["object_id"]: o for o in observed["objects"]}
    source_objects = {o["object_id"]: o for o in table_objects}
    for group in observed["groups"]:
        children = group["child_ids"]
        indices = sorted(set(i for oid in children for i in top_indices.get(oid, []) + support_indices.get(oid, [])))
        selected = [g["boxes"][i] for i in indices]
        reached = _grounded(selected)
        n_top = sum(g["boxes"][i]["kind"] == "platform" for i in indices)
        n_support = len(indices) - n_top
        units.append({"object_id": group["group_id"], "kind": "station", "verified": False,
            "identity": "work_surface_or_equipment_unit_candidate",
            "child_surface_ids": children, "grouping_status": group["grouping_status"],
            "box_indices": indices, "parts": len(indices), "selected_parts": copy.deepcopy(selected),
            "observed_surface_parts": n_top, "observed_support_parts_after_clipping": n_support,
            "assumed_corner_legs": 0,
            "floor_connected_parts": len(reached), "floor_connected_fraction": len(reached) / max(1, len(indices)),
            "complete_physical_object": False,
            "support_shape_predictions": {oid: predictions[oid] for oid in children},
            "surface_evidence": {oid: source_objects[oid]["evidence"] for oid in children},
            "observed_support_context": {oid: observations[oid] for oid in children},
            "under_modelled_reason": "Missing equipment and support spans remain unmodelled; an observed plate may have no restored path to the floor.",
            "semantic_class_is_not_newly_trained_equipment_recognition": True})
    # Prior storage hypotheses remain explicitly separate from measured support
    # planes; subtract already represented volumes instead of duplicating them.
    for old in baseline["template_objects"]:
        if old["kind"] == "table":
            continue
        obj = copy.deepcopy(old)
        indices = []
        for i in obj["box_indices"]:
            box = copy.deepcopy(baseline["boxes"][i])
            box["source"] = "unverified_semantic_storage_envelope_not_measured_solid_interior"
            indices.extend(_insert(g["boxes"], box, room, cell, diagnostics))
        if indices:
            obj.update(box_indices=indices, parts=len(indices), selected_parts=[copy.deepcopy(g["boxes"][i]) for i in indices])
            units.append(obj)
    overlaps = [[j, i] for i, a in enumerate(g["boxes"]) for j, b in enumerate(g["boxes"][:i])
                if _volume_intersection(_bounds(a), _bounds(b))]
    if overlaps or g["boxes"][:len(shell["boxes"])] != shell["boxes"]:
        raise AssertionError("Repair changed the shell or created overlapping geometry")
    if any(b.get("support_is_assumed") or b.get("role") == "assumed_corner_leg" for b in g["boxes"]):
        raise AssertionError("Assumed corner supports leaked into observed reconstruction")
    g["template_objects"] = units
    g["diagnostic_objects"] = copy.deepcopy(baseline.get("diagnostic_objects", [])) + diagnostics
    g["metrics"]["shell"]["furniture_created"] = bool(units)
    g["metrics"]["repair"] = {"source_observed_surfaces": len(table_objects),
        "observed_surface_parts": sum(b["kind"] == "platform" for b in g["boxes"]),
        "observed_support_parts": sum(b["kind"] == "support" for b in g["boxes"]),
        "source_support_primitive_count": len(observed["parts"]),
        "work_surface_or_equipment_units": len(observed["groups"]),
        "multi_surface_units": observed["metrics"]["multi_surface_units"],
        "support_decisions": dict(Counter(v["decision"] for v in predictions.values())),
        "fixed_corner_legs_created": 0, "old_fixed_corner_legs_removed": len(table_objects) * 4,
        "positive_volume_overlap_pairs": overlaps,
        "station_parts_without_floor_connection": sum(o["parts"] - o["floor_connected_parts"] for o in units if o["kind"] == "station"),
        "units_with_incomplete_ground_connection": sum(o["floor_connected_fraction"] < 1 for o in units if o["kind"] == "station"),
        "raw_support_fitter": observed["metrics"],
        "manual_identity_exclusions_used": baseline["metrics"]["interior"].get("manual_identity_exclusions_used", False),
        "real_scan_support_ground_truth_available": False, "PTv3_retrained": False,
        "trained_support_prior_used_for_coordinates": False,
        "learned_prior_role": "Classifies support shape or abstains; all emitted physical coordinates independently require observed raw support evidence"}
    g["metrics"]["previous_layout_selection"] = baseline["metrics"]["interior"]
    g["support_group_evidence"] = observed["evidence"]
    g["room_shell_assumptions"] = copy.deepcopy(shell["assumptions"])
    g["assumptions"] = list(observed["assumptions"]) + [
        "The small support classifier was trained on synthetic support geometry only; its laboratory predictions are unverified.",
        "No standard four-corner support templates are exported in this stage.",
        "Observed surfaces stay present when support scans are incomplete; floor connection is reported rather than invented.",
        "Same observed support evidence can link multiple surfaces; proximity alone does not establish an equipment instance.",
        "Unresolved separate surfaces are not counted as confirmed separate tables or recognized instruments.",
        "Current semantic-network table candidates and explicit human non-table veto are retained; no equipment/PC semantic labels were trained.",
        "Unverified storage envelopes still fill their interiors as a separate coarse approximation.",
        "Only geometry initialization is supplied; scale, materials, fire load and equipment boundaries remain unvalidated."]
    return g


def build(prediction_dir, out, cell=.1, source_backend="s3dis13", check=True, chid=None, review=None, support_model=None, room_mode="closed"):
    from build200 import semantic_mapping, _host_path
    from fds_io import validate_fds
    from geometry import _box_metrics
    started = time.perf_counter()
    prediction_dir, out = Path(prediction_dir).resolve(), Path(out).resolve()
    support_model = Path(support_model or ROOT / "model/fit/support.npz").resolve()
    if out == prediction_dir or any(out.is_relative_to((ROOT / name).resolve()) for name in ("origin_cloud", "model", "env")):
        raise ValueError("Choose separate reconstruction output; originals, predictions and weights are read only")
    support_sha = _sha(support_model)
    training_report = support_model.with_suffix('.json')
    training_metadata = json.loads(training_report.read_text(encoding='utf-8-sig'))
    if training_metadata.get('support_npz_sha256') != support_sha:
        raise ValueError('Support network weights do not match their training report')
    report = json.loads((prediction_dir / "report.json").read_text(encoding="utf-8-sig"))
    revoked = json.loads((ROOT / "model/fit/revoked.json").read_text(encoding="utf-8"))
    if report.get("checkpoint_sha256") in {r["sha256"] for r in revoked["checkpoints"]}:
        raise ValueError("Withdrawn semantic checkpoint")
    with np.load(prediction_dir / "pred.npz", allow_pickle=False) as raw:
        xyz, rgb, normals = raw["xyz"], raw["rgb"], raw["normal"]
        labels, confidence, names = raw["label"], raw["confidence"], raw["class_names"].tolist()
    from build200 import resolve_source
    source = resolve_source(report)
    before_source = _sha(source)
    if before_source != report["input_sha256"]:
        raise ValueError("Prediction and original source differ")
    canonical, mapping = semantic_mapping(names, labels, source_backend)
    shell = build_shell(xyz, rgb, canonical, confidence, normals, cell=cell, room_mode=room_mode)
    vetoes, review_record = _review_vetoes(review, shell, before_source)
    fitted = fit_objects(shell, xyz, rgb, labels, confidence, normals, names, source_backend)
    detected = detect_desks(shell, xyz, labels, confidence, normals, names, source_backend)
    baseline = select_layout(shell, fitted, detected, vetoes)
    tables = [o for o in baseline["template_objects"] if o["kind"] == "table"]
    aligned = xyz @ np.asarray(shell["transform"]["rotation_world_to_aligned"]) - np.asarray(shell["transform"]["origin_aligned"])
    predictions = {}
    for obj in tables:
        top = next(baseline["boxes"][i] for i in obj["box_indices"] if baseline["boxes"][i].get("role") == "observed_tabletop")
        predictions[obj["object_id"]] = predict_support(aligned, top["xb"], model_path=support_model)
    observed = fit_supports(shell, xyz, normals, tables, predictions)
    geometry = assemble(shell, baseline, observed, predictions)
    geometry["metrics"].update(_box_metrics(geometry["boxes"], cell))
    out.mkdir(parents=True, exist_ok=True)
    exported = _write_shell_fds(out / "model.fds", geometry, chid or out.name)
    text = (out / "model.fds").read_text(encoding="ascii")
    text = text.replace("Three-wall floor-supported room shell with open cut", "Observed support repair with learned synthetic shape prior")
    text = text.replace("! No ground-truth annotations are read by this exporter.", "! Any explicit human identity veto is recorded; no manual support point labels are used.")
    text = "! Observed support primitives only; no standard corner legs. Synthetic support-network predictions are unverified priors.\n" + text
    (out / "model.fds").write_text(text, encoding="ascii")
    exported["sha256"] = _sha(out / "model.fds")
    validation = validate_fds(out / "model.fds", ROOT / "log/fds/repair" / exported["chid"]) if check else {"success": None, "status": "not_run"}
    if _sha(source) != before_source or _sha(support_model) != support_sha:
        raise RuntimeError("Read-only source or learned support weights changed during reconstruction")
    m = geometry["metrics"]["repair"]
    result = {"schema": "learned_support_prior_observed_geometry_repair_v1", "source_backend": source_backend,
        "source": str(source), "input_sha256": before_source, "point_count": len(xyz),
        "prediction_dir": str(prediction_dir), "prediction_report_sha256": _sha(prediction_dir / "report.json"),
        "model_checkpoint_sha256": report["checkpoint_sha256"], "semantic_mapping_13": mapping,
        "support_model": {"path": str(support_model), "sha256": support_sha,
            "trained_on": "programmatically sampled support geometry", "real_scan_accuracy_claimed": False,
            "training_report": str(training_report), "training_report_sha256": _sha(training_report),
            "weights_match_training_report": True},
        "support_predictions": predictions, "geometry": geometry, "export": exported, "validation": validation,
        "after_regularization_counts": dict(Counter(b["kind"] for b in geometry["boxes"])),
        "identity_review": review_record, "ground_truth_or_review_ROIs_used_for_geometry": m["manual_identity_exclusions_used"],
        "original_unchanged": True, "PTv3_retrained": False, "new_support_network_trained_separately": True,
        "elapsed_s": time.perf_counter() - started,
        "scope": "Synthetic-domain learned support-shape prior plus measured support primitives; no verified lab semantic or complete-equipment reconstruction claim"}
    (out / "geometry.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (out / "observed.json").write_text(json.dumps(observed, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    lines = ["本轮新训练的是合成支撑形态小网络；原PTv3语义权重与原始点云均未修改。",
        f"支撑形态提议：{m['support_decisions']}；真实实验室没有支撑类型真值，不能报告实测准确率。",
        f"保留观测台面{m['source_observed_surfaces']}处，当前未核实单元{m['work_surface_or_equipment_units']}组，其中共享支撑多面单元{m['multi_surface_units']}组。",
        f"原假设四角腿{m['old_fixed_corner_legs_removed']}根全部移除；新假设四角腿0；按原始点拟合支撑部件{m['observed_support_parts']}块。",
        f"含未恢复完整接地链的单元{m['units_with_incomplete_ground_connection']}组；保留真实观测台面，不为接地编造支撑。",
        "多片台面只有共享实际支撑证据时才合并；无证据时仍为分离的未确认承载面，不能称独立桌数或设备识别成功。",
        "每个支撑是观测竖板/杆柱的结构化网格近似，小间隙最多一格补接；实物内部、遮挡范围仍不确定。",
        "B沿用显式人工身份否决；电脑和具体实验仪器类别尚未学会。",
        f"总OBST={len(geometry['boxes'])}；全体正体积重叠0；FDS初始化={validation.get('success')}，仅几何检查。"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "obst": len(geometry["boxes"]), "repair": m, "fds": validation.get("success")}, ensure_ascii=False), flush=True)
    if check and not validation.get("success"):
        raise RuntimeError("FDS repair initialization failed; inspect validation")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, default=ROOT / "test/lab_fit/lab")
    parser.add_argument("--out", type=Path, default=ROOT / "out/repair/lab")
    parser.add_argument("--review", type=Path)
    parser.add_argument("--support-model", type=Path, default=ROOT / "model/fit/support.npz")
    parser.add_argument("--chid", default="lab_repair")
    parser.add_argument("--no-check", action="store_true")
    a = parser.parse_args()
    build(a.prediction_dir, a.out, check=not a.no_check, chid=a.chid, review=a.review, support_model=a.support_model)

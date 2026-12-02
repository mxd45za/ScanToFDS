"""Observed, simple interior candidates inside the frozen C-shaped room shell.

The neural predictions are read only. This stage fits fresh geometry, selects
conservative grounded objects and records uncertain candidates separately. It
does not train a network or invent computer semantics. An explicitly supplied
identity review may veto known errors; it never supplies object positions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from shell import build_shell, _write_shell_fds
from objects200 import fit_objects

ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-7


def _sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _bounds(part):
    return np.asarray(part["xb"], dtype=float).reshape(3, 2)


def _overlap(a, b):
    return np.minimum(a[:, 1], b[:, 1]) - np.maximum(a[:, 0], b[:, 0])


def _volume_intersection(a, b):
    return bool((_overlap(a, b) > EPS).all())


def _face_contact(a, b):
    overlap = _overlap(a, b)
    # A supporting connection must have positive area, not an edge/corner.
    return bool((overlap >= -EPS).all() and (overlap > EPS).sum() >= 2)


def _grounded(parts):
    reached = {i for i, part in enumerate(parts) if abs(_bounds(part)[2, 0]) <= EPS}
    while True:
        added = {i for i, part in enumerate(parts) if i not in reached
                 and any(_face_contact(_bounds(part), _bounds(parts[j])) for j in reached)}
        if not added:
            break
        reached |= added
    return reached


def _clip(part, room, cell):
    original = _bounds(part)
    box = original.copy()
    box[:, 0] = np.maximum(box[:, 0], np.ceil(room[:, 0] / cell - EPS) * cell)
    box[:, 1] = np.minimum(box[:, 1], np.floor(room[:, 1] / cell + EPS) * cell)
    if ((box[:, 1] - box[:, 0]) < cell - EPS).any():
        return None
    result = copy.deepcopy(part)
    result["xb"] = np.round(box.ravel(), 8).tolist()
    if not np.allclose(box, original, atol=EPS, rtol=0):
        result["pre_room_clip_xb"] = original.ravel().tolist()
        result["room_clipping_applied"] = True
    return result


def select_interior(shell, fitted):
    """Select fresh semantic fits; all uncertain instances remain diagnostics."""
    geometry = copy.deepcopy(shell)
    room = np.asarray(geometry["transform"]["crop_bounds"], float).reshape(3, 2)
    cell = float(geometry["cell"])
    shell_boxes = copy.deepcopy(geometry["boxes"])
    exported, diagnostics, strict_rejected = [], [], Counter()
    # Prefer measured desk support over overlapping broad storage envelopes.
    ordered = sorted(fitted["objects"], key=lambda obj: (
        {"table": 0, "cabinet": 1, "chair": 2}.get(obj["kind"], 3),
        -obj.get("support_points", 0), obj["object_id"]))
    for original in ordered:
        candidate = copy.deepcopy(original)
        parts = [copy.deepcopy(fitted["boxes"][i]) for i in candidate["box_indices"]]
        candidate.update(source_family=candidate["semantic_family"],
                         fitted_bounds=np.column_stack([
                             np.min([_bounds(p)[:, 0] for p in parts], axis=0),
                             np.max([_bounds(p)[:, 1] for p in parts], axis=0)]).ravel().tolist(),
                         formal_export=False, needs_review=True,
                         original_fitted_parts=copy.deepcopy(parts),
                         review_reasons=[], part_rejections=[])
        candidate.pop("box_indices", None)
        if candidate["kind"] == "chair":
            surface = candidate.get("evidence", {}).get("horizontal_surface") or {}
            seat_height = surface.get("observed_plane_m")
            seat = next((p for p in parts if p.get("role") == "observed_seat"), None)
            size = np.diff(_bounds(seat)[:2], axis=1).ravel() if seat else np.array([0., 0.])
            if seat_height is None or not .25 <= seat_height <= .65:
                candidate["review_reasons"].append("chair_seat_height_outside_conservative_0.25_to_0.65m_range")
            if max(size) > 1.0 + EPS or np.prod(size) > .8:
                candidate["review_reasons"].append("chair_horizontal_surface_too_large_or_mixed_with_nearby_objects")
        clipped = []
        for part in parts:
            value = _clip(part, room, cell)
            if value is None:
                candidate["part_rejections"].append({"role": part.get("role"), "xb": part["xb"],
                    "reason": "outside_or_too_thin_after_clipping_to_room_interior"})
            else:
                clipped.append(value)
        parts = clipped
        surface = next((p for p in parts if p.get("role") in {"tabletop", "observed_seat"}), None)
        if candidate["kind"] in {"table", "chair"}:
            if surface is None:
                candidate["review_reasons"].append("no_interior_horizontal_surface")
            else:
                top = _bounds(surface)
                fixed = [surface]
                for part in parts:
                    if part is surface:
                        continue
                    if part.get("role") == "observed_support":
                        box = _bounds(part)
                        box[:2, 0] = np.maximum(box[:2, 0], top[:2, 0])
                        box[:2, 1] = np.minimum(box[:2, 1], top[:2, 1])
                        if ((box[:2, 1] - box[:2, 0]) < cell - EPS).any():
                            candidate["part_rejections"].append({"role": part.get("role"), "xb": part["xb"],
                                "reason": "observed_support_has_no_positive_area_connection_under_surface"})
                            continue
                        part["pre_support_footprint_clip_xb"] = part["xb"]
                        part["xb"] = np.round(box.ravel(), 8).tolist()
                        part["surface_footprint_clip_applied"] = True
                    fixed.append(part)
                parts = fixed
                supports = [p for p in parts if p.get("role") == "observed_support"
                            and _face_contact(_bounds(p), top) and abs(_bounds(p)[2, 0]) <= EPS]
                if len(supports) < 2:
                    candidate["review_reasons"].append("fewer_than_two_observed_grounded_supports_with_positive_area_surface_contact")
        reached = _grounded(parts)
        grounded = []
        for i, part in enumerate(parts):
            if i not in reached:
                candidate["part_rejections"].append({"role": part.get("role"), "xb": part["xb"],
                    "reason": "detached_from_floor_supported_object_graph_no_bridge_invented"})
            else:
                grounded.append(part)
        parts = grounded
        if not parts:
            candidate["review_reasons"].append("no_ground_supported_parts")
        # Strict zero-volume collision policy. Touching faces are allowed.
        for i, part in enumerate(parts):
            if any(_volume_intersection(_bounds(part), _bounds(old)) for old in shell_boxes):
                candidate["review_reasons"].append("positive_volume_intersection_with_frozen_room_shell")
            if any(_volume_intersection(_bounds(part), _bounds(old)) for old in geometry["boxes"][len(shell_boxes):]):
                candidate["review_reasons"].append("positive_volume_intersection_with_preferred_interior_candidate")
            if any(_volume_intersection(_bounds(part), _bounds(other)) for other in parts[i + 1:]):
                candidate["review_reasons"].append("positive_volume_intersection_between_parts_of_same_object")
        candidate["review_reasons"] = sorted(set(candidate["review_reasons"]))
        candidate["selected_parts"] = copy.deepcopy(parts)
        candidate["parts"] = len(parts)
        candidate["rules"] = ["neural semantic component then observed geometric fit",
            "clip to current C-shell interior, never translate to a convenient location",
            "require floor contact through positive-area measured support graph",
            "reject positive-volume collisions; no arbitrary corner legs",
            "retain uncertainty and do not rename bookcase predictions as confirmed equipment cabinets"]
        candidate["uncertainties"] = ["network semantics are predictions, not manually verified identities",
            "axis-aligned cell-snapped simplification and partially observed dimensions",
            "semantic label does not identify material, combustible load or experimental equipment"]
        if candidate["review_reasons"]:
            strict_rejected.update(candidate["review_reasons"])
            candidate["status"] = "needs_review_not_exported"
            diagnostics.append(candidate)
            continue
        candidate.update(formal_export=True, needs_review=False, status="conservative_unverified_candidate_exported")
        candidate["box_indices"] = list(range(len(geometry["boxes"]), len(geometry["boxes"]) + len(parts)))
        for part in parts:
            part.update(formal_export=True, semantic_identity_verified=False)
        geometry["boxes"].extend(parts)
        exported.append(candidate)
    geometry["schema"] = "three_wall_shell_with_observed_interior_candidates_v1"
    geometry["template_objects"] = exported
    geometry["diagnostic_objects"] = diagnostics
    geometry["metrics"]["shell"]["furniture_created"] = bool(exported)
    geometry["metrics"]["interior"] = {
        "frozen_shell_obst_count": len(shell_boxes), "raw_fitted_objects": len(fitted["objects"]),
        "formal_objects": len(exported), "formal_objects_by_kind": dict(Counter(o["kind"] for o in exported)),
        "formal_furniture_parts": len(geometry["boxes"]) - len(shell_boxes),
        "diagnostic_objects": len(diagnostics), "strict_rejected_reasons": dict(strict_rejected),
        "upstream_fitter": fitted["metrics"], "chair_conservative_seat_height_range_m": [.25, .65],
        "all_exported_parts_floor_connected": all(len(_grounded(o["selected_parts"])) == o["parts"] for o in exported),
        "positive_volume_overlap_pairs": [], "furniture_refitted_in_current_shell_frame": True,
        "prior_geometry_coordinates_read": False, "manual_review_ROIs_used": False,
        "new_neural_training_performed": False, "computer_semantics_available": fitted["metrics"]["computer_neural_classes_available"]}
    for i, box in enumerate(geometry["boxes"]):
        for j in range(i + 1, len(geometry["boxes"])):
            if _volume_intersection(_bounds(box), _bounds(geometry["boxes"][j])):
                geometry["metrics"]["interior"]["positive_volume_overlap_pairs"].append([i, j])
    if geometry["metrics"]["interior"]["positive_volume_overlap_pairs"]:
        raise AssertionError("Interior selection exported positive-volume OBST intersections")
    if geometry["boxes"][:len(shell_boxes)] != shell_boxes:
        raise AssertionError("Interior stage changed the frozen shell")
    geometry["room_shell_assumptions"] = copy.deepcopy(shell["assumptions"])
    geometry["assumptions"] = list(fitted["assumptions"]) + [
        "The five room-shell solids and explicit cut OPEN are unchanged from automatic shell construction.",
        "Formal export denotes selected unverified geometry candidates, not confirmed furniture identities.",
        "High or oversized chair surfaces are review-only rather than silently relabelled as tables.",
        "Unconnected backrest fragments are removed without invented bridges; insufficiently supported objects are review-only.",
        "The current S3DIS13 model has no computer category; no black computer boxes are fabricated."]
    return geometry


def _review_vetoes(path, shell, source_sha256):
    """Optional explicit human identity veto, never an object placement tool."""
    if path is None:
        return [], None
    path = Path(path).resolve()
    review = json.loads(path.read_text(encoding="utf-8-sig"))
    if review.get("source_sha256") != source_sha256:
        raise ValueError("Review identity file is for a different original point cloud")
    old = review["render_transform"]
    old_r = np.asarray(old["rotation_world_to_aligned"])
    old_o = np.asarray(old["origin_aligned"])
    current = shell["transform"]
    rotation = np.asarray(current["rotation_world_to_aligned"])
    origin = np.asarray(current["origin_aligned"])
    non_table = {"chair", "chair_with_computer", "computer", "cabinet", "bookcase", "equipment", "sofa"}
    vetoes = []
    for item in review.get("items", []):
        identity = item.get("confirmed_identity")
        if identity not in non_table or not item.get("identity_confirmation"):
            continue
        bounds = np.asarray(item["roi"]).reshape(3, 2)
        vertices = np.array([[x, y, z] for x in bounds[0] for y in bounds[1] for z in bounds[2]])
        local = (vertices + old_o) @ old_r.T @ rotation - origin
        vetoes.append({"review_id": item["id"], "confirmed_identity": identity,
            "confirmation": item["identity_confirmation"],
            "bounds_current_frame": np.column_stack([local.min(0), local.max(0)]).ravel().tolist(),
            "scope": "human-confirmed non-table identity veto only; not point labels or model placement"})
    return vetoes, {"file": str(path), "sha256": _sha(path), "source_sha256": source_sha256,
        "vetoes": vetoes, "automatic_case_name_discovery": False,
        "training_or_point_labels_used": False, "geometry_positions_created_from_review": False}


def select_layout(shell, fitted, detected, vetoes=None):
    """Keep measured table tops; missing scanned legs use an explicit template.

    Semantic and plane evidence remain mandatory. Standard corner legs are a
    modelling assumption, never reported as observed geometry or AI completion.
    The older strict selector remains available as a comparison policy.
    """
    baseline = select_interior(shell, fitted)
    geometry = copy.deepcopy(shell)
    room = np.asarray(shell["transform"]["crop_bounds"]).reshape(3, 2)
    cell = float(shell["cell"])
    objects, diagnostics = [], []
    detected = copy.deepcopy(detected)
    candidates = list(detected["candidates"])
    # Only current semantic fits supplement the plane detector, never historic
    # object coordinates. Duplicates are removed before template construction.
    for obj in fitted["objects"]:
        if obj["kind"] != "table":
            continue
        top = next((fitted["boxes"][i] for i in obj["box_indices"]
                    if fitted["boxes"][i].get("role") == "tabletop"), None)
        if top is None:
            continue
        evidence = obj["evidence"]["horizontal_surface"]
        candidates.append({"xb": top["xb"], "height": evidence["observed_plane_m"],
            "score": evidence["plane_support_points"] * evidence["observed_plane_coverage"],
            "evidence": {"upstream_semantic_fit": copy.deepcopy(obj),
                "measured_plane_m": evidence["observed_plane_m"],
                "measured_plane_points": evidence["plane_support_points"],
                "plane_coverage": evidence["observed_plane_coverage"],
                "plane_residual_p90_m": evidence["plane_residual_p90_m"],
                "semantic_table_confidence_mean": obj["mean_neural_confidence"],
                "source": "current_neural_table_fit_observed_horizontal_surface"}})
    selected_tops = []
    identity_veto_count = 0
    for c in sorted(candidates, key=lambda row: -row["score"]):
        top = _clip({"xb": c["xb"], "kind": "table"}, room, cell)
        if top is None:
            diagnostics.append({"kind": "table", "candidate": c,
                                "review_reasons": ["outside_current_room"]})
            continue
        b = _bounds(top)
        area = float(np.prod(b[:2, 1] - b[:2, 0]))
        veto = next((v for v in (vetoes or []) if
            np.prod(np.maximum(0., _overlap(np.asarray(v["bounds_current_frame"]).reshape(3, 2), b)[:2])) / area >= .5
            and v["bounds_current_frame"][4] <= c["height"] <= v["bounds_current_frame"][5]), None)
        if veto:
            diagnostics.append({"kind": "table_prediction_identity_conflict", "candidate": c,
                "review_reasons": ["explicit_human_confirmed_non_table_identity_veto"], "identity_review": veto,
                "status": "unresolved_neural_misclassification_not_exported"})
            identity_veto_count += 1
            continue
        conflict = None
        for old in selected_tops:
            a = _bounds(old)
            intersection = np.prod(np.maximum(0., _overlap(a, b)[:2]))
            fraction = intersection / min(area, np.prod(a[:2, 1] - a[:2, 0]))
            if fraction > .50:
                conflict = "duplicate_or_stacked_surface_on_same_footprint"
                break
        if conflict:
            diagnostics.append({"kind": "table", "candidate": c,
                                "review_reasons": [conflict]})
            continue
        oid = f"table_{len(objects) + 1:03d}"
        common = {"kind": "table", "object_id": oid, "rgb": [140, 90, 45],
            "opacity": 1., "verified": False, "semantic_identity_verified": False,
            "source": "neural_table_evidence_and_observed_plane_with_template_supports"}
        top.update(common, role="observed_tabletop", support_is_assumed=False,
                   plane_evidence=copy.deepcopy(c["evidence"]))
        parts = [top]
        for x in (b[0, 0], b[0, 1] - cell):
            for y in (b[1, 0], b[1, 1] - cell):
                leg = dict(common, xb=np.round([x, x + cell, y, y + cell, 0., b[2, 0]], 8).tolist(),
                           role="assumed_corner_leg", support_is_assumed=True,
                           source="standard_four_corner_support_template_not_scanned_legs")
                parts.append(leg)
        if any(_volume_intersection(_bounds(p), _bounds(old))
               for p in parts for old in geometry["boxes"]):
            diagnostics.append({"kind": "table", "candidate": c,
                "review_reasons": ["template_conflicts_with_shell_or_preferred_table"]})
            continue
        if any(_volume_intersection(_bounds(a), _bounds(bpart))
               for i, a in enumerate(parts) for bpart in parts[i + 1:]):
            raise AssertionError("Standard table parts overlap")
        start = len(geometry["boxes"])
        geometry["boxes"].extend(parts)
        selected_tops.append(top)
        objects.append({"object_id": oid, "kind": "table", "semantic_family": "table",
            "source_family": "table", "verified": False,
            "formal_export": True, "needs_review": False,
            "status": "observed_tabletop_with_assumed_support_template",
            "mean_neural_confidence": c["evidence"].get("semantic_table_confidence_mean"),
            "evidence": c["evidence"], "parts": len(parts),
            "box_indices": list(range(start, start + len(parts))),
            "selected_parts": copy.deepcopy(parts),
            "fitted_bounds": [*top["xb"][:4], 0., top["xb"][5]],
            "assumed_support_count": 4, "observed_support_required": False,
            "assumptions": ["Table top position and dimensions follow an observed neural-table-supported horizontal surface.",
                "Four one-cell corner legs are a standard engineering template, not scanned supports or neural completion.",
                "Semantic identity, physical leg arrangement, materials and mechanical stability are unverified."]})
    # Storage is retained when it does not conflict with the recovered desks.
    for original in baseline["template_objects"]:
        if original["kind"] == "table":
            continue
        obj = copy.deepcopy(original)
        parts = copy.deepcopy(obj["selected_parts"])
        if any(_volume_intersection(_bounds(p), _bounds(old))
               for p in parts for old in geometry["boxes"]):
            obj.update(status="needs_review_not_exported", formal_export=False,
                       needs_review=True, review_reasons=["overlap_with_preferred_observed_table_template"])
            obj.pop("box_indices", None)
            diagnostics.append(obj)
            continue
        start = len(geometry["boxes"])
        geometry["boxes"].extend(parts)
        obj["box_indices"] = list(range(start, start + len(parts)))
        objects.append(obj)
    diagnostics.extend(copy.deepcopy(o) for o in baseline["diagnostic_objects"] if o["kind"] != "table")
    overlap = [[j, i] for i, a in enumerate(geometry["boxes"])
               for j, b in enumerate(geometry["boxes"][:i])
               if _volume_intersection(_bounds(a), _bounds(b))]
    if overlap or geometry["boxes"][:len(shell["boxes"])] != shell["boxes"]:
        raise AssertionError("Layout changed the shell or contains overlapping solids")
    geometry["schema"] = "c_room_measured_tabletops_with_explicit_support_templates_v1"
    geometry["template_objects"] = objects
    geometry["diagnostic_objects"] = diagnostics
    geometry["table_detection_diagnostics"] = detected.get("diagnostics", [])
    geometry["metrics"]["shell"]["furniture_created"] = bool(objects)
    geometry["metrics"]["interior"] = {"policy": "preserve_measured_tabletops_template_missing_legs",
        "frozen_shell_obst_count": len(shell["boxes"]), "formal_objects": len(objects),
        "formal_objects_by_kind": dict(Counter(o["kind"] for o in objects)),
        "formal_furniture_parts": len(geometry["boxes"]) - len(shell["boxes"]),
        "diagnostic_objects": len(diagnostics), "table_detector": detected["metrics"],
        "previous_strict_selector": baseline["metrics"]["interior"],
        "positive_volume_overlap_pairs": overlap,
        "all_exported_parts_floor_connected": all(len(_grounded(o["selected_parts"])) == o["parts"] for o in objects),
        "standard_corner_legs_are_assumed": True, "manual_review_ROIs_used": identity_veto_count > 0,
        "manual_identity_exclusions_used": identity_veto_count > 0,
        "manual_identity_vetoed_table_proposals": identity_veto_count,
        "new_neural_training_performed": False, "computer_semantics_available": fitted["metrics"]["computer_neural_classes_available"]}
    geometry["room_shell_assumptions"] = copy.deepcopy(shell["assumptions"])
    geometry["assumptions"] = ["The original C-shaped shell and single cut OPEN remain unchanged.",
        "Measured table tops are retained without requiring all legs to have been scanned.",
        "Four standard one-cell corner supports per desk are modelling assumptions, not observed legs or newly trained completion.",
        "Geometry and neural table evidence are required; chair-only surfaces are not renamed as desks.",
        "Storage cuboids are unverified bookcase-family candidates; uncertain chair/device regions remain unmodelled.",
        "All coordinates and colours are geometric/display approximations, not measured materials or validated fire physics."]
    if identity_veto_count:
        geometry["assumptions"].append("An explicitly supplied human identity review vetoed known non-table regions. This run is not fully free of manual semantic prior information.")
    return geometry


def build(prediction_dir, out, cell=.1, source_backend="s3dis13", check=True, chid=None, policy="layout", review=None, room_mode="closed"):
    from build200 import semantic_mapping, _host_path
    from fds_io import validate_fds
    from geometry import _box_metrics
    prediction_dir, out = Path(prediction_dir).resolve(), Path(out).resolve()
    if out == prediction_dir or any(out.is_relative_to((ROOT / name).resolve()) for name in ("origin_cloud", "model", "env")):
        raise ValueError("Choose a separate output directory; originals, weights and neural predictions are protected")
    started = time.perf_counter()
    report_file = prediction_dir / "report.json"
    report = json.loads(report_file.read_text(encoding="utf-8-sig"))
    revoked = ROOT / "model/fit/revoked.json"
    if revoked.is_file() and report.get("checkpoint_sha256") in {
            row["sha256"] for row in json.loads(revoked.read_text(encoding="utf-8"))["checkpoints"]}:
        raise ValueError("Prediction uses a withdrawn checkpoint")
    with np.load(prediction_dir / "pred.npz", allow_pickle=False) as data:
        xyz, rgb, labels, conf = data["xyz"], data["rgb"], data["label"], data["confidence"]
        normals, names = data["normal"], data["class_names"].tolist()
    if xyz.shape != rgb.shape or xyz.shape != normals.shape or labels.shape != (len(xyz),) or conf.shape != labels.shape:
        raise ValueError("Prediction array shape mismatch")
    if not np.isfinite(xyz).all() or not np.isfinite(normals).all() or not np.isfinite(conf).all():
        raise ValueError("Nonfinite input geometry, normals or confidence")
    canonical, mapping = semantic_mapping(names, labels, source_backend)
    from build200 import resolve_source
    source = resolve_source(report)
    source_sha = _sha(source) if source.is_file() else None
    if source_sha is not None and source_sha != report.get("input_sha256"):
        raise ValueError("Original PLY hash differs from prediction report")
    print(f"Fitting shell and interiors from {len(xyz):,} current semantic points", flush=True)
    shell = build_shell(xyz, rgb, canonical, conf, normals, cell=cell, room_mode=room_mode)
    vetoes, review_record = _review_vetoes(review, shell, report.get("input_sha256"))
    fitted = fit_objects(shell, xyz, rgb, labels, conf, normals, names, source_backend)
    if policy == "layout":
        from desks import detect_desks
        detected = detect_desks(shell, xyz, labels, conf, normals, names, source_backend)
        geometry = select_layout(shell, fitted, detected, vetoes)
    elif policy == "strict":
        geometry = select_interior(shell, fitted)
    else:
        raise ValueError("Unknown interior selection policy")
    geometry["source_backend"] = source_backend
    geometry["metrics"].update(_box_metrics(geometry["boxes"], cell))
    out.mkdir(parents=True, exist_ok=True)
    exported = _write_shell_fds(out / "model.fds", geometry, str(chid or out.name))
    text = (out / "model.fds").read_text(encoding="ascii")
    text = "! INTERIOR: unverified furniture candidates; no new neural training.\n" + text
    if policy == "layout":
        text = "! TABLE LEGS: four standard corner supports are engineering assumptions, not scanned legs.\n" + text
    text = text.replace("Three-wall floor-supported room shell with open cut", "C-room shell with conservative observed interior candidates")
    if geometry["metrics"]["interior"].get("manual_identity_exclusions_used"):
        text = text.replace("! No ground-truth annotations are read by this exporter.",
                            "! Explicit human identity review vetoes known non-table regions; it does not place objects.")
    (out / "model.fds").write_text(text, encoding="ascii")
    exported["sha256"] = _sha(out / "model.fds")
    validation = validate_fds(out / "model.fds", ROOT / "log/fds" / ("layout" if policy == "layout" else "interior") / exported["chid"]) if check else {
        "success": None, "status": "not_run", "geometry_only": True}
    if source_sha and _sha(source) != source_sha:
        raise RuntimeError("Original PLY changed during interior fitting")
    result = {"schema": "observed_interior_candidates_to_fds_v1", "source_backend": source_backend, "policy": policy,
        "prediction_dir": str(prediction_dir), "prediction_report_sha256": _sha(report_file),
        "source": str(source), "input_sha256": report.get("input_sha256"), "point_count": len(xyz),
        "model_checkpoint_sha256": report.get("checkpoint_sha256"), "semantic_mapping_13": mapping,
        "geometry": geometry, "export": exported, "validation": validation,
        "after_regularization_counts": dict(Counter(b["kind"] for b in geometry["boxes"])),
        "original_unchanged": True if source_sha else None,
        "ground_truth_or_review_ROIs_used_for_geometry": geometry["metrics"]["interior"].get("manual_identity_exclusions_used", False),
        "identity_review": review_record,
        "new_neural_training_performed": False, "elapsed_s": time.perf_counter() - started,
        "scope": "Measured semantic-supported surfaces plus engineering templates; optional explicit human identity veto is recorded; not newly trained completion or fire-physics validation"}
    (out / "geometry.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    metric = geometry["metrics"]["interior"]
    lines = ["固定3面墙、平地面及顶面共5个外壳OBST；尾端唯一CUT_OPEN保持不变。",
        "在当前外壳坐标内重新拟合几何，未复用历史家具坐标或训练点标签；显式review只可作人工身份否决。",
        f"正式候选：{metric['formal_objects']}个对象，分类={metric['formal_objects_by_kind']}，家具部件={metric['formal_furniture_parts']}；总OBST={len(geometry['boxes'])}。",
        f"诊断候选：{metric['diagnostic_objects']}个，不导出到FDS；原因详见geometry.json的diagnostic_objects。",
        ("台面来自观测平面和table神经类别；每张桌四根角腿为标准模板假设，不是实测腿，不再因桌腿扫描不全删除台面。"
         if policy == "layout" else "桌面只连接检测到的支撑，支撑必须正面积接触台面；没有观测依据时不补四腿。"),
        "高于0.65m的椅座面或过大椅面暂待复核；浮空椅背不补连接，移至部件拒绝记录。",
        "cabinet是网络bookcase/储物语义的简化包围盒候选，不能称已确认实验器材柜，实心化是FDS建模近似。",
        "S3DIS13没有电脑类别，因此本版未凭颜色或形状造电脑；没有重新训练神经网络。",
        ("本次显式使用已有人工身份确认，否决已确认非桌子的区域；它不用于摆放或生成台面，不是纯自动身份判断。"
         if geometry["metrics"]["interior"].get("manual_identity_exclusions_used") else "本次没有使用人工身份否决。"),
        f"全体物块正体积重叠={len(metric['positive_volume_overlap_pairs'])}；正式家具每个部件均与地面存在正面积接触链={metric['all_exported_parts_floor_connected']}。",
        f"FDS初始化={validation.get('success')}；仅验证解析和实际网格几何导入，不代表身份/材料/火灾物理验证。"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), "formal_objects": metric["formal_objects"], "kinds": metric["formal_objects_by_kind"],
        "obst": len(geometry["boxes"]), "diagnostics": metric["diagnostic_objects"], "fds": validation.get("success")}, ensure_ascii=False), flush=True)
    if check and not validation.get("success"):
        raise RuntimeError("FDS interior initialization failed; inspect geometry.json validation")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, default=ROOT / "test/lab_fit/lab")
    parser.add_argument("--out", type=Path, default=ROOT / "out/layout/lab")
    parser.add_argument("--cell", type=float, default=.1)
    parser.add_argument("--source-backend", choices=("s3dis13", "scannet200"), default="s3dis13")
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("--chid")
    parser.add_argument("--policy", choices=("layout", "strict"), default="layout")
    parser.add_argument("--review", type=Path, help="Optional explicit human identity review manifest; used only to veto known non-table regions")
    args = parser.parse_args()
    build(args.prediction_dir, args.out, args.cell, args.source_backend, not args.no_check, args.chid, args.policy, args.review)


if __name__ == "__main__":
    main()

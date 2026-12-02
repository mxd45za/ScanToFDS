"""Replace partial under-platform supports with user-requested four-corner tables.

This stage does not train a network or infer missing legs from point evidence.
It preserves the measured platform boxes and explicitly applies an engineering
template: four one-cell-square legs extending from the floor to the top's base.
The observed-support stage and its files remain available as a separate result.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import time

import numpy as np

from interior import _bounds, _grounded, _sha, _volume_intersection
from shell import _write_shell_fds


ROOT = Path(__file__).resolve().parents[2]
EPS = 1e-7
TABLE_RGB = [140, 90, 45]


def _validate_geometry(geometry):
    """Check actual exported boxes without clipping away a required corner leg."""
    cell = float(geometry["cell"])
    domain = np.asarray(geometry["domain"], dtype=float).reshape(3, 2)
    if not np.isfinite(cell) or cell <= 0 or not np.isfinite(domain).all():
        raise ValueError("Finite positive cell size and finite domain required")
    overlaps = []
    for i, box in enumerate(geometry["boxes"]):
        b = _bounds(box)
        if not np.isfinite(b).all() or np.any(b[:, 1] - b[:, 0] < cell - EPS):
            raise ValueError(f"Box {i} is nonfinite or thinner than one cell")
        if np.any(b[:, 0] < domain[:, 0] - EPS) or np.any(b[:, 1] > domain[:, 1] + EPS):
            raise ValueError(f"Box {i} lies outside the domain")
        grid = (b - domain[:, 0, None]) / cell
        if not np.allclose(grid, np.rint(grid), atol=1e-5, rtol=0):
            raise ValueError(f"Box {i} is not grid aligned")
        for j, old in enumerate(geometry["boxes"][:i]):
            if _volume_intersection(b, _bounds(old)):
                overlaps.append([j, i])
    if overlaps:
        raise ValueError(f"Four-corner completion collides with retained geometry: {overlaps}")
    return {"grid_aligned": True, "positive_volume_overlap_pairs": overlaps,
            "every_box_has_positive_volume": True, "every_box_inside_domain": True}


def _four_legs(top, unit_id, floor_z, cell):
    b = _bounds(top)
    widths = b[:, 1] - b[:, 0]
    # Three XY cells leave a real gap between the two opposite corner legs.
    if np.any(widths[:2] < 3 * cell - EPS) or b[2, 0] - floor_z < cell - EPS:
        raise ValueError(f"Platform {top.get('object_id')} is too small for four distinct corner legs")
    legs = []
    for ix in range(2):
        for iy in range(2):
            x = b[0, ix] - (cell if ix else 0)
            y = b[1, iy] - (cell if iy else 0)
            legs.append({"kind": "support", "role": "assumed_corner_leg",
                "xb": np.round([x, x + cell, y, y + cell, floor_z, b[2, 0]], 8).tolist(),
                "rgb": TABLE_RGB.copy(), "opacity": 1.0,
                "object_id": unit_id, "source_surface_id": top["source_surface_id"],
                "part_id": f"{unit_id}_corner_{ix}_{iy}", "corner": [ix, iy],
                "source": "user_requested_four_corner_table_template",
                "support_is_assumed": True, "user_requested": True,
                "observed_support_required": False, "verified": False,
                "semantic_identity_verified": False,
                "evidence": {"method": "engineering_template_not_point_cloud_measurement",
                    "leg_width_m": cell, "leg_bottom_m": floor_z,
                    "leg_top_m": float(b[2, 0]),
                    "position_rule": "one cell inside each XY corner of unchanged observed tabletop",
                    "training_or_neural_completion_used": False}})
    return legs


def complete_tables(result):
    """Return a new full result dict; never mutate the input result.

    Input is the JSON result emitted by repair.build, containing ``geometry``.
    Every retained platform becomes a simplified four-corner table candidate.
    An empty platform set is valid: retain the shell and other objects so that
    rooms without detected tables can still proceed to columns and FDS export.
    Its observed support pieces are replaced, and all other boxes are retained.
    A collision or insufficient platform dimension raises instead of quietly
    shortening/deleting a leg or moving the measured platform.
    """
    from geometry import _box_metrics

    output = copy.deepcopy(result)
    source_geometry = result["geometry"]
    g = output["geometry"]
    cell = float(g["cell"])
    room = np.asarray(g["transform"]["crop_bounds"], dtype=float).reshape(3, 2)
    floor_z = float(room[2, 0])
    boxes = source_geometry["boxes"]
    platforms = [(i, box) for i, box in enumerate(boxes)
                 if box.get("kind") == "platform" and box.get("role") == "observed_tabletop"]
    if any(box.get("kind") == "platform" and box.get("role") != "observed_tabletop" for box in boxes):
        raise ValueError("Every input platform must carry observed_tabletop provenance")
    source_units = [o for o in source_geometry["template_objects"] if o.get("kind") == "station"]
    owner_by_index = {}
    for unit in source_units:
        for index in unit["box_indices"]:
            if not isinstance(index, int) or not 0 <= index < len(boxes):
                raise ValueError("Invalid source unit box index")
            owner_by_index.setdefault(index, []).append(unit)
    # Every removed support has a current station owner. Do not accidentally
    # discard a future building column or unrelated support introduced upstream.
    removed_support = [i for i, b in enumerate(boxes) if b.get("kind") == "support"]
    if any(i not in owner_by_index for i in removed_support):
        raise ValueError("Refusing to remove an unowned support primitive")
    replaced_indices = {i for i, _ in platforms} | set(removed_support)
    retained_indices = [i for i in range(len(boxes)) if i not in replaced_indices]
    g["boxes"] = [copy.deepcopy(boxes[i]) for i in retained_indices]
    index_map = {old: new for new, old in enumerate(retained_indices)}
    units = []
    for old in source_geometry["template_objects"]:
        if old.get("kind") == "station":
            continue
        obj = copy.deepcopy(old)
        if any(i not in index_map for i in old["box_indices"]):
            raise ValueError("A non-station object refers to a replaced platform/support")
        obj["box_indices"] = [index_map[i] for i in old["box_indices"]]
        obj["selected_parts"] = [copy.deepcopy(g["boxes"][i]) for i in obj["box_indices"]]
        units.append(obj)
    completed = []
    for index, source_top in platforms:
        owners = owner_by_index.get(index, [])
        if len(owners) != 1:
            raise ValueError("Each platform must have exactly one source station owner")
        source_unit = owners[0]
        source_id = source_top.get("source_surface_id", source_top.get("object_id"))
        if not source_id:
            raise ValueError("Observed platform is missing its source identity")
        unit_tops = [i for i in source_unit["box_indices"] if i in {k for k, _ in platforms}]
        unit_id = source_unit["object_id"] if len(unit_tops) == 1 else f"{source_unit['object_id']}_{source_id}"
        top = copy.deepcopy(source_top)
        top["source_surface_id"] = source_id
        legs = _four_legs(top, unit_id, floor_z, cell)
        parts = [top] + legs
        start = len(g["boxes"])
        g["boxes"].extend(parts)
        local_parts = copy.deepcopy(parts)
        for part in local_parts:
            part["xb"][4] -= floor_z
            part["xb"][5] -= floor_z
        reached = _grounded(local_parts)
        if len(reached) != 5:
            raise AssertionError("A completed table does not connect all five parts to the floor")
        unit = {"object_id": unit_id, "kind": "station", "verified": False,
            "identity": "simplified_four_corner_table_candidate",
            "child_surface_ids": [source_id], "source_unit_id": source_unit["object_id"],
            "grouping_status": "one_template_per_retained_observed_surface",
            "box_indices": list(range(start, start + 5)), "parts": 5,
            "selected_parts": copy.deepcopy(parts), "observed_surface_parts": 1,
            "observed_support_parts_after_clipping": 0, "assumed_corner_legs": 4,
            "floor_connected_parts": 5, "floor_connected_fraction": 1.0,
            "complete_physical_object": False, "simplified_template_complete": True,
            "support_is_assumed": True, "user_requested": True,
            "surface_evidence": copy.deepcopy(source_unit.get("surface_evidence", {})),
            "under_modelled_reason": "Four-corner table is an authorized simplification; actual equipment, drawers, cabinets and real support shapes are not restored.",
            "semantic_class_is_not_newly_trained_equipment_recognition": True,
            "completion_rule": "Keep observed tabletop unchanged; replace partial observed supports with four grid-aligned floor-to-top corner legs."}
        units.append(unit)
        completed.append({"object_id": unit_id, "source_surface_id": source_id,
            "unchanged_top_xb": copy.deepcopy(source_top["xb"]),
            "leg_xbs": [copy.deepcopy(p["xb"]) for p in legs],
            "replaced_observed_support_parts": sum(boxes[i].get("kind") == "support" for i in source_unit["box_indices"])})
    checked = _validate_geometry(g)
    g["template_objects"] = units
    prior_repair = g["metrics"].pop("repair", {})
    prior_evidence = g.pop("support_group_evidence", {})
    g["schema"] = "user_requested_four_corner_table_geometry_v1"
    g["assumptions"] = list(g.get("room_shell_assumptions", [])) + [
        "Every retained observed platform is represented as a simplified four-corner table at the user's explicit request; the candidate is not a verified table identity.",
        "The four legs per platform are engineering assumptions, not observed legs, neural predictions or newly trained completion results.",
        "All previous observed under-platform support pieces are replaced in this variant; the observed-support reconstruction remains preserved separately.",
        "Tabletop locations, XY extents and heights are copied unchanged from the observed-platform result.",
        "One-cell square legs run from the retained room floor to the unchanged platform underside; contacts share faces and have no positive-volume overlap.",
        "Existing non-table identity exclusions remain in force; no additional candidate was introduced from B or another rejected area.",
        "Unverified storage envelopes remain a coarse filled-interior approximation.",
        "Unit scale, equipment identity, material properties and fire loads have not been validated."]
    g["metrics"]["table_completion"] = {
        "observed_platforms": len(platforms), "completed_table_templates": len(completed),
        "assumed_corner_legs_created": 4 * len(completed),
        "observed_support_parts_replaced": len(removed_support),
        "remaining_observed_support_parts": 0,
        "units_with_incomplete_ground_connection": 0,
        "all_tabletops_unchanged": all(row["unchanged_top_xb"] == g["boxes"][unit["box_indices"][0]]["xb"]
            for row, unit in zip(completed, [u for u in units if u["kind"] == "station"])),
        "leg_width_m": cell, "leg_floor_z_m": floor_z,
        "user_requested": True, "neural_completion_used": False,
        "identity_review_retained": copy.deepcopy(result.get("identity_review")),
        "completed_units": completed, **checked}
    g["metrics"].update(_box_metrics(g["boxes"], cell))
    output["previous_stage"] = {"schema": result.get("schema"),
        "export": copy.deepcopy(result.get("export")),
        "validation": copy.deepcopy(result.get("validation")),
        "observed_repair_metrics": prior_repair,
        "support_group_evidence": prior_evidence,
        "support_network_role_in_this_stage": "Not used to construct corner legs; retained only as upstream provenance."}
    output.pop("export", None)
    output.pop("validation", None)
    output["schema"] = "user_requested_four_corner_table_completion_v1"
    output["after_regularization_counts"] = dict(Counter(b["kind"] for b in g["boxes"]))
    output["training_performed_this_stage"] = False
    output["neural_completion_used_this_stage"] = False
    output["support_model_used_this_stage"] = False
    output["scope"] = "User-requested simplified four-corner table templates at unchanged observed-platform locations; not learned geometric completion or verified real table recognition."
    return output


def build(input_json, out, check=True, chid=None):
    """Read an observed-support result and export a separately stored variant."""
    from fds_io import validate_fds

    started = time.perf_counter()
    input_json, out = Path(input_json).resolve(), Path(out).resolve()
    protected = [(ROOT / name).resolve() for name in ("origin_cloud", "model", "env", "out/repair")]
    if out.is_relative_to(input_json.parent) or any(out.is_relative_to(p) for p in protected):
        raise ValueError("Use a separate output directory; source results, originals and weights are read only")
    before = _sha(input_json)
    source = json.loads(input_json.read_text(encoding="utf-8-sig"))
    result = complete_tables(source)
    result["source_geometry_file"] = str(input_json)
    result["source_geometry_sha256"] = before
    out.mkdir(parents=True, exist_ok=True)
    exported = _write_shell_fds(out / "model.fds", result["geometry"], chid or "lab_tables")
    text = (out / "model.fds").read_text(encoding="ascii")
    text = text.replace("Three-wall floor-supported room shell with open cut", "Observed platforms with user-requested four-corner table templates")
    text = text.replace("! No ground-truth annotations are read by this exporter.", "! Existing explicit human non-table veto is retained from the source result.")
    text = "! TABLE COMPLETION: corner legs are user-requested engineering assumptions, not observed or learned.\n" + text
    (out / "model.fds").write_text(text, encoding="ascii")
    exported["sha256"] = _sha(out / "model.fds")
    result["export"] = exported
    result["validation"] = validate_fds(out / "model.fds", ROOT / "log/fds/tables" / exported["chid"]) if check else {"success": None, "status": "not_run", "geometry_only": True}
    if _sha(input_json) != before:
        raise RuntimeError("Read-only source geometry changed during completion")
    result["source_geometry_unchanged"] = True
    result["elapsed_s"] = time.perf_counter() - started
    (out / "geometry.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    m = result["geometry"]["metrics"]["table_completion"]
    lines = ["按用户本轮要求，将不完整台面统一表示为完整的四角桌模板；没有重新训练网络。",
        f"保留观测台面{m['observed_platforms']}处，位置、长宽、高度及厚度保持不变。",
        f"撤下旧观测支撑{m['observed_support_parts_replaced']}块，补建明确标为假设的四角腿{m['assumed_corner_legs_created']}根。",
        f"每根腿宽{m['leg_width_m']:g} m，由地面连接至原台面底部；每张简化桌共5块OBST。",
        "四角腿是用户授权的规则模型近似，不是从遮挡中识别出的真实桌腿；不能说明所有台面实物都是桌子。",
        f"原外壳及唯一截口OPEN保持；{result['after_regularization_counts'].get('cabinet', 0)}个柜体候选和既有人工身份否决沿用上游结果。",
        f"总OBST={len(result['geometry']['boxes'])}；正体积重叠0；未接地桌模板0；FDS初始化={result['validation'].get('success')}。",
        "原始PLY、权重、仅外壳lab.fds及原out/repair/lab结果未改写；本轮仅验证FDS解析和几何初始化。"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if check and not result["validation"].get("success"):
        raise RuntimeError("FDS table completion initialization failed; inspect geometry.json validation")
    return result


def build_from_prediction(prediction_dir, out, cell=.1, source_backend="s3dis13", check=True,
                          chid=None, review=None, support_model=None, room_mode="closed"):
    """Regenerate observed proposals, then apply the explicit table variant.

    The intermediate observed result belongs to this job's sibling directory;
    the standalone out/repair/lab result is never overwritten.
    """
    from repair import build as build_observed

    out = Path(out).resolve()
    intermediate = out.parent / "observed"
    protected = [(ROOT / name).resolve() for name in ("origin_cloud", "model", "env", "out/repair")]
    if any(target.is_relative_to(p) for target in (out, intermediate) for p in protected):
        raise ValueError("Use a separate job directory; originals, weights and existing observed results are read only")
    if intermediate == out:
        raise ValueError("Output must differ from the observed intermediate directory")
    build_observed(prediction_dir, intermediate, cell=cell, source_backend=source_backend,
                   check=False, chid=(chid or "lab_tables") + "_observed", review=review,
                   support_model=support_model, room_mode=room_mode)
    return build(intermediate / "geometry.json", out, check=check, chid=chid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "out/repair/lab/geometry.json")
    parser.add_argument("--out", type=Path, default=ROOT / "out/tables/lab")
    parser.add_argument("--chid", default="lab_tables")
    parser.add_argument("--no-check", action="store_true")
    args = parser.parse_args()
    result = build(args.input, args.out, check=not args.no_check, chid=args.chid)
    m = result["geometry"]["metrics"]["table_completion"]
    print(json.dumps({"out": str(args.out), "obst": len(result["geometry"]["boxes"]),
        "tables": m["completed_table_templates"], "assumed_legs": m["assumed_corner_legs_created"],
        "fds": result["validation"].get("success")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

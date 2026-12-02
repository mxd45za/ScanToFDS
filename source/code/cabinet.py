"""Predicted bookcase surfaces -> compact, collision-free structured cabinets.

``refine(geometry, prediction, cell=None) -> (new_geometry, evidence)`` accepts
the bare geometry dictionary (``boxes``, ``domain``, ``transform``) and either
the bridge ``pred.npz`` path/directory or an in-memory array mapping.  Prediction
XYZ/normals are in the original world frame; returned OBST bounds use the
geometry's existing local frame, metres and MESH origin.  No class annotations,
case names, expected counts, neural weights, colour heuristics or scene ROIs
are consulted.  Input dictionaries/arrays and source files are never changed.

Cabinet identity starts with predicted storage labels. Each export is one solid
outer box on the Cartesian grid. Interior filling and any short floor
continuation are engineering approximations. A cabinet that can only fit by
losing too much observed support is left for review.
"""
from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import numpy as np
from scipy import ndimage

VERSION = "semantic_cabinet_envelope_v2"
EPS = 1e-7
CLASS_TYPES = {
    "bookcase": "bookcase", "bookshelf": "bookcase",
    "cabinet": "unknown", "shelf": "unknown", "wardrobe": "storage_cabinet",
    "storage cabinet": "storage_cabinet", "file cabinet": "storage_cabinet",
    "filing cabinet": "storage_cabinet", "closet": "storage_cabinet",
    "kitchen cabinet": "storage_cabinet",
    "electrical cabinet": "electrical_cabinet", "switchgear": "electrical_cabinet",
    "switchgear cabinet": "electrical_cabinet", "electrical enclosure": "electrical_cabinet",
    "power distribution cabinet": "electrical_cabinet", "control cabinet": "electrical_cabinet",
    "server rack": "server_rack", "rack cabinet": "server_rack",
    "server cabinet": "server_rack", "network rack": "server_rack",
}
STORAGE_NAMES = CLASS_TYPES.keys()
STORAGE_KINDS = {"cabinet", "bookcase", "storage"}
POLICY = {
    "component_cell_m": .12, "minimum_component_points": 60,
    "minimum_height_m": .60,
    "maximum_height_m": 3.2, "minimum_horizontal_extent_m": .15,
    "maximum_horizontal_extent_m": 6., "maximum_footprint_m2": 6.,
    "vertical_normal_fraction_minimum": .30,
    "semantic_fraction_in_observed_envelope_minimum": .55,
    "vertical_projection_10cm_coverage_minimum": .25,
    "short_floor_continuation_maximum_m": .60,
    "quantile_trim": [.02, .98],
    "remaining_envelope_volume_fraction_minimum": .55,
    "retained_semantic_surface_fraction_minimum": .65,
    "retained_legacy_body_volume_fraction_minimum": .65,
    "maximum_rectangle_candidates": 512, "maximum_parts_per_cabinet": 1,
    "score_policy": "hard class labels only; no neural confidence threshold",
    "training_or_ground_truth_used": False,
}


def _bounds(item):
    return np.asarray(item["xb"] if isinstance(item, dict) else item,
                      dtype=float).reshape(3, 2)


def _volume(b):
    return float(np.prod(np.maximum(0., b[:, 1] - b[:, 0])))


def _inside(p, b, margin=0.):
    return ((p >= b[:, 0] - margin) & (p <= b[:, 1] + margin)).all(1)


def _intersection(a, b):
    return np.column_stack([np.maximum(a[:, 0], b[:, 0]), np.minimum(a[:, 1], b[:, 1])])


def _clear_envelope(initial, obstacles, points, cell, old_parts=()):
    """Search grid-aligned boxes by clipping whole faces, never emit fragments."""
    initial_volume = _volume(initial)
    old_volume = sum(_volume(part) for part in old_parts)
    conflicts = [i for i, box in enumerate(obstacles)
                 if _volume(_intersection(initial, _bounds(box))) > EPS]
    candidates = [initial]
    limit = POLICY["maximum_rectangle_candidates"]
    truncated = False
    for i in conflicts:
        cut = _bounds(obstacles[i])
        next_bounds = {}
        for box in candidates:
            if _volume(_intersection(box, cut)) <= EPS:
                next_bounds[tuple(box.ravel())] = box
                continue
            for axis in range(3):
                for side in (0, 1):
                    clipped = box.copy()
                    clipped[axis, side] = cut[axis, 1 - side]
                    if (np.all(clipped[:, 1] - clipped[:, 0] >= cell - EPS)
                            and _volume(clipped) >= initial_volume * POLICY["remaining_envelope_volume_fraction_minimum"] - EPS):
                        next_bounds[tuple(clipped.ravel())] = clipped
        candidates = sorted(next_bounds.values(), key=lambda b: (-_volume(b), tuple(b.ravel())))
        if len(candidates) > limit:
            truncated = True
            candidates = candidates[:limit]
        if not candidates:
            break
    receipt = {"existing_conflicts": [{"box_index": i, "kind": obstacles[i].get("kind"),
                                       "object_id": obstacles[i].get("object_id")} for i in conflicts],
               "conflict_resolution": "clip whole cabinet faces and choose one supported rectangle",
               "rectangle_search_truncated": truncated, "final_part_count": 0,
               "remaining_envelope_volume_fraction": 0., "retained_semantic_surface_fraction": 0.}
    for box in candidates:
        remaining = _volume(box) / max(initial_volume, EPS)
        fraction = float(_inside(points, box, .51 * cell).mean()) if len(points) else 0.
        kept_legacy = sum(_volume(_intersection(box, part)) for part in old_parts)
        unchanged_legacy = bool(old_parts) and not conflicts
        receipt["remaining_envelope_volume_fraction"] = max(receipt["remaining_envelope_volume_fraction"], remaining)
        receipt["retained_semantic_surface_fraction"] = max(receipt["retained_semantic_surface_fraction"], fraction)
        if (remaining >= POLICY["remaining_envelope_volume_fraction_minimum"] - EPS
                and (unchanged_legacy or fraction >= POLICY["retained_semantic_surface_fraction_minimum"] - EPS)
                and (not old_parts or kept_legacy >= old_volume * POLICY["retained_legacy_body_volume_fraction_minimum"] - EPS)):
            receipt.update(final_part_count=1, remaining_envelope_volume_fraction=remaining,
                           retained_semantic_surface_fraction=fraction)
            if old_parts:
                receipt["retained_legacy_body_volume_fraction"] = kept_legacy / max(old_volume, EPS)
            return box, receipt
    return None, receipt


def _type_from_labels(names):
    subtypes = {CLASS_TYPES.get(str(name).strip().lower(), "unknown") for name in names}
    subtype = next(iter(subtypes)) if len(subtypes) == 1 else "unknown"
    return {"cabinet_type": subtype,
            "cabinet_type_source": "predicted_class" if subtype != "unknown" else "unresolved"}


def _components(p, step, minimum):
    if len(p) < minimum:
        return []
    ij = np.floor(p / step).astype(np.int64)
    ij -= ij.min(0)
    shape = ij.max(0) + 1
    if int(np.prod(shape)) > 24_000_000:
        raise ValueError("Cabinet component grid exceeds the fixed memory budget")
    image = np.zeros(tuple(shape), dtype=bool)
    image[tuple(ij.T)] = True
    labels, _ = ndimage.label(image, np.ones((3, 3, 3), dtype=bool))
    ids = labels[tuple(ij.T)]
    return sorted((np.flatnonzero(ids == k) for k in np.unique(ids)
                   if np.count_nonzero(ids == k) >= minimum),
                  key=lambda group: (-len(group), int(group.min())))


def _snap(b, origin, cell, room):
    b = b.copy()
    b[:, 0] = origin + np.floor((b[:, 0] - origin) / cell + EPS) * cell
    b[:, 1] = origin + np.ceil((b[:, 1] - origin) / cell - EPS) * cell
    b[:, 0] = np.maximum(b[:, 0], room[:, 0])
    b[:, 1] = np.minimum(b[:, 1], room[:, 1])
    return np.round(b, 8)


def _orientation(q):
    xy = q[:, :2]
    _, vectors = np.linalg.eigh(np.cov(xy, rowvar=False))
    axis = vectors[:, -1]
    angle = float(np.degrees(np.arctan2(axis[1], axis[0])))
    return {"dominant_xy_yaw_degrees": angle,
            "distance_to_room_axis_degrees": abs((angle + 45.) % 90. - 45.),
            "grid_shape_is_engineering_approximation": True}


def _simplify_existing(g, points, cell, audit):
    """Only consolidate boxes sharing one unambiguous automatic cabinet ID."""
    boxes, objects = g["boxes"], g["template_objects"]
    owners = {}
    for obj in objects:
        for i in obj.get("box_indices", []):
            owners.setdefault(i, []).append(obj)
    replacements = {}
    merged_into = {}
    removed_objects = set()
    for obj in objects:
        if obj.get("kind") not in STORAGE_KINDS:
            continue
        indices = sorted(set(obj.get("box_indices", [])))
        if not indices:
            continue
        parts = [boxes[i] for i in indices]
        names = set(obj.get("semantic_class_counts", {})) | set(obj.get("evidence", {}).get("source_class_names", []))
        for part in parts:
            names.update(part.get("evidence", {}).get("source_class_names", []))
        for key, value in _type_from_labels(names).items():
            obj.setdefault(key, value)
            for part in parts:
                if part.get("kind") in STORAGE_KINDS:
                    part.setdefault(key, obj[key])
        if "selected_parts" in obj:
            obj["selected_parts"] = copy.deepcopy(parts)
        if len(parts) == 1:
            continue
        record = {"object_id": obj.get("object_id"), "original_part_count": len(parts)}
        if (not obj.get("object_id") or not all(part.get("kind") in STORAGE_KINDS
                and part.get("object_id") == obj["object_id"] and len(owners[i]) == 1
                for i, part in zip(indices, parts))
                or any(item.get(key) for item in [obj, *parts]
                       for key in ("user_added", "user_revised", "review_group_id", "verified"))):
            audit["existing_cabinet_simplifications"].append(
                {**record, "status": "preserved_manual_or_ambiguous_ownership", "needs_review": True})
            continue
        previous = np.array([_bounds(part) for part in parts])
        outer = np.column_stack((previous[:, :, 0].min(0), previous[:, :, 1].max(0)))
        # Earlier accepted replacements are obstacles too, even before reindexing.
        obstacles = [replacements.get(i, b) for i, b in enumerate(boxes) if i not in indices
                     and replacements.get(i, b) is not None] + g.get("holes", [])
        local = points[_inside(points, outer, .51 * cell)]
        supported = np.logical_or.reduce([_inside(local, b, .51 * cell) for b in previous])
        best, receipt = _clear_envelope(outer, obstacles, local[supported], cell, list(previous))
        record.update(receipt)
        for i in indices:
            replacements[i] = None
        if best is None:
            removed_objects.add(id(obj))
            record.update(status="omitted_unsupported_single_box", needs_review=True)
        else:
            exemplar = copy.deepcopy(parts[0])
            exemplar["xb"] = np.round(best, 8).ravel().tolist()
            exemplar["evidence"] = {**exemplar.get("evidence", {}), **receipt}
            replacements[indices[0]] = exemplar
            merged_into.update({i: indices[0] for i in indices[1:]})
            record.update(status="simplified_to_single_box", selected_xb=exemplar["xb"])
        audit["existing_cabinet_simplifications"].append(record)
    if not replacements:
        return
    new_boxes, old_to_new = [], {}
    for i, box in enumerate(boxes):
        result = replacements.get(i, box)
        if result is not None:
            old_to_new[i] = len(new_boxes)
            new_boxes.append(result)
    old_to_new.update({i: old_to_new[primary] for i, primary in merged_into.items()})
    boxes[:] = new_boxes
    objects[:] = [obj for obj in objects if id(obj) not in removed_objects]
    for key in ("template_objects", "element_objects", "wall_segments", "holes"):
        for item in g.get(key, []):
            if "box_indices" in item:
                item["box_indices"] = list(dict.fromkeys(old_to_new[i] for i in item["box_indices"] if i in old_to_new))
                if isinstance(item.get("parts"), int):
                    item["parts"] = len(item["box_indices"])
                if "selected_parts" in item:
                    item["selected_parts"] = [copy.deepcopy(boxes[i]) for i in item["box_indices"]]
            if "wall_indices" in item:
                item["wall_indices"] = list(dict.fromkeys(old_to_new[i] for i in item["wall_indices"] if i in old_to_new))
    audit["existing_geometry_modified"] = True


def _load(prediction):
    if isinstance(prediction, (str, Path)):
        path = Path(prediction)
        if path.is_dir(): path /= "pred.npz"
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key].copy() for key in data.files}
        with path.open("rb") as stream:
            identity = hashlib.file_digest(stream, "sha256").hexdigest()
        source = {"prediction_file": str(path), "prediction_sha256": identity}
    else:
        values = prediction
        source = {"prediction_file": None, "arrays_supplied_in_memory": True}
    return values, source


def refine(geometry, prediction, cell=None):
    """Return a deep-copied bare geometry and a JSON-serializable audit.

    Walls, openings, furniture and other objects retain priority. Previously
    generated fragments can be consolidated only within one known cabinet.
    """
    g = copy.deepcopy(geometry)
    values, source = _load(prediction)
    xyz = np.asarray(values["xyz"], dtype=float)
    normals = np.asarray(values["normal"], dtype=float)
    labels = np.asarray(values.get("label", values.get("labels")))
    names = [str(v).strip().lower() for v in values["class_names"]]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or normals.shape != xyz.shape or labels.shape != (len(xyz),):
        raise ValueError("Cabinet prediction requires aligned XYZ, normal and label arrays")
    if not np.issubdtype(labels.dtype, np.integer) or (labels < 0).any() or (labels >= len(names)).any():
        raise ValueError("Prediction label indexes differ from class_names")
    cell = float(g["cell"] if cell is None else cell)
    if not np.isfinite(cell) or cell <= 0 or abs(cell - float(g["cell"])) > EPS:
        raise ValueError("Cabinet cell must match the existing structured MESH")
    domain = np.asarray(g["domain"], dtype=float).reshape(3, 2)
    room = np.asarray(g["transform"]["crop_bounds"], dtype=float).reshape(3, 2)
    rotation = np.asarray(g["transform"]["rotation_world_to_aligned"], dtype=float)
    origin_aligned = np.asarray(g["transform"]["origin_aligned"], dtype=float)
    if rotation.shape != (3, 3) or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
        raise ValueError("Invalid world-to-local rigid rotation")
    p, n = xyz @ rotation - origin_aligned, normals @ rotation
    norm = np.linalg.norm(n, axis=1)
    n = np.divide(n, norm[:, None], out=np.zeros_like(n), where=norm[:, None] > EPS)
    valid = np.isfinite(p).all(1) & np.isfinite(n).all(1) & _inside(p, room)
    row_index = np.flatnonzero(valid)
    p, n, labels = p[valid], n[valid], labels[valid]
    valid_norm = norm[valid]
    storage_ids = [i for i, name in enumerate(names) if name in STORAGE_NAMES]
    storage = np.isin(labels, storage_ids)
    chosen = np.flatnonzero(storage)
    groups = _components(p[chosen], POLICY["component_cell_m"], POLICY["minimum_component_points"])
    audit = {"version": VERSION, "policy": copy.deepcopy(POLICY), **source,
             "prediction_coordinates": "world XYZ; transformed by existing geometry rigid transform",
             "output_coordinates": "existing FDS local frame and MESH lattice, metres",
             "semantic_seed_points": int(len(chosen)), "components": len(groups),
             "accepted": [], "rejected": [], "ground_truth_read": False,
             "existing_cabinet_simplifications": [],
             "training_performed": False, "existing_geometry_modified": False}
    boxes = g["boxes"]
    objects = g.setdefault("template_objects", [])
    used_ids = {str(o.get("object_id")) for o in [*objects, *boxes]}
    _simplify_existing(g, p[chosen], cell, audit)
    for part in boxes:
        if part.get("kind") in STORAGE_KINDS:
            for key, value in _type_from_labels(part.get("evidence", {}).get("source_class_names", [])).items():
                part.setdefault(key, value)
    for gi, group in enumerate(groups):
        ids = chosen[group]
        q = p[ids]
        lo, hi = np.quantile(q, POLICY["quantile_trim"], axis=0)
        extent = hi - lo
        bound = np.column_stack([lo, hi])
        local = _inside(p, bound, .025)
        purity = float(storage[local].mean()) if local.any() else 0.
        vertical = float(((abs(n[ids, 2]) <= .5) & (valid_norm[ids] > .5)).mean())
        long_axis = int(np.argmax(extent[:2]))
        uv = np.floor((q[:, [long_axis, 2]] - lo[[long_axis, 2]]) / .1).astype(int)
        coverage = min(1., len(np.unique(uv, axis=0)) * .01 / max(extent[long_axis] * extent[2], .01))
        evidence = {"component_index": gi, "semantic_points": int(len(ids)),
                    "source_class_names": sorted({names[int(k)] for k in labels[ids]}),
                    "observed_bounds_q02_q98": bound.ravel().tolist(),
                    "semantic_fraction_in_observed_envelope": purity,
                    "vertical_normal_fraction": vertical,
                    "vertical_projection_10cm_coverage": float(coverage),
                    "source_prediction_rows_sha256": hashlib.sha256(np.ascontiguousarray(row_index[ids], dtype=np.int64).tobytes()).hexdigest(),
                    "solid_envelope_is_engineering_approximation": True,
                    "semantic_identity_verified": False, "ground_truth_read": False}
        reasons = []
        if min(extent[:2]) < POLICY["minimum_horizontal_extent_m"]: reasons.append("thin_panel_without_cabinet_depth")
        if max(extent[:2]) > POLICY["maximum_horizontal_extent_m"] or np.prod(extent[:2]) > POLICY["maximum_footprint_m2"]: reasons.append("footprint_too_large")
        if not POLICY["minimum_height_m"] <= extent[2] <= POLICY["maximum_height_m"]: reasons.append("insufficient_or_excessive_vertical_extent")
        if purity < POLICY["semantic_fraction_in_observed_envelope_minimum"]: reasons.append("mixed_semantics")
        if vertical < POLICY["vertical_normal_fraction_minimum"]: reasons.append("insufficient_vertical_surface_normals")
        if coverage < POLICY["vertical_projection_10cm_coverage_minimum"]: reasons.append("sparse_vertical_surface_support")
        if reasons:
            audit["rejected"].append({**evidence, "reasons": reasons}); continue
        gap = max(0., float(lo[2] - room[2, 0]))
        extend_floor = gap <= POLICY["short_floor_continuation_maximum_m"]
        if extend_floor: bound[2, 0] = room[2, 0]
        evidence.update(observed_bottom_m=float(lo[2]),
                        floor_continuation_is_engineering_assumption=bool(extend_floor and gap > cell),
                        unobserved_floor_continuation_m=float(gap if extend_floor else 0.),
                        elevated_observed_storage=bool(not extend_floor),
                        hidden_support_geometry_reconstructed=False)
        evidence.update(_orientation(q))
        initial = _snap(bound, domain[:, 0], cell, room)
        if np.any(initial[:, 1] - initial[:, 0] < cell - EPS):
            audit["rejected"].append({**evidence, "reasons": ["empty_after_mesh_snapping"]}); continue
        duplicate = False
        for existing in boxes:
            if existing.get("kind") not in STORAGE_KINDS: continue
            obstacle = _bounds(existing)
            intersection = _volume(_intersection(initial, obstacle))
            if intersection / max(EPS, min(_volume(initial), _volume(obstacle))) > .30:
                duplicate = True; break
        if duplicate:
            audit["rejected"].append({**evidence, "reasons": ["duplicate_existing_storage_envelope"]}); continue
        selected, receipt = _clear_envelope(initial, boxes + g.get("holes", []), q, cell)
        evidence.update(receipt)
        if selected is None:
            audit["rejected"].append({**evidence, "needs_review": True,
                                      "reasons": ["no_supported_collision_free_single_box"]}); continue
        counter = 1
        while f"cabinet_refine_{counter:03d}" in used_ids: counter += 1
        oid = f"cabinet_refine_{counter:03d}"
        used_ids.add(oid)
        first = len(boxes)
        subtype = _type_from_labels(evidence["source_class_names"])
        boxes.append({"xb": np.round(selected, 8).ravel().tolist(), "kind": "cabinet",
                      "role": "semantic_cabinet_solid_envelope", "object_id": oid,
                      "rgb": [139, 107, 78], "opacity": 1., **subtype,
                      "source": VERSION, "verified": False,
                      "semantic_identity_verified": False, "engineering_template": True,
                      "support_is_assumed": bool(extend_floor and gap > cell),
                      "evidence": copy.deepcopy(evidence)})
        obj = {"object_id": oid, "kind": "cabinet", "semantic_family": "bookcase_or_storage",
               **subtype,
               "verified": False, "semantic_identity_verified": False,
               "recognition_source": "predicted_storage_semantics_and_connected_observed_surface",
               "engineering_template": True, "formal_export": True,
               "parts": 1, "box_indices": [first],
               "selected_parts": copy.deepcopy(boxes[first:]), "evidence": evidence}
        objects.append(obj)
        audit["accepted"].append({"object_id": oid, **subtype, **evidence})
    audit.update(accepted_count=len(audit["accepted"]), rejected_count=len(audit["rejected"]),
                 added_obst_count=sum(x["final_part_count"] for x in audit["accepted"]))
    g.setdefault("metrics", {})["cabinet_refinement"] = copy.deepcopy(audit)
    g.setdefault("assumptions", []).append(
        "Predicted bookcase/cabinet connected surfaces are fitted by solid envelopes on the existing structured grid. "
        "Each automatic cabinet is one outer box; its filled interior and small floor continuation are engineering approximations. "
        "High observed cabinets retain their measured lower extent; hidden mounts/supports are unresolved. "
        "Whole-face clipping may keep a supported collision-free rectangle; cabinets that would require fragments are left for review.")
    return g, audit


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    document = json.loads(args.geometry.read_text(encoding="utf-8-sig"))
    geometry = document.get("result", document).get("geometry", document)
    new_geometry, audit = refine(geometry, args.prediction)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "geometry.json").write_text(json.dumps(new_geometry, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (args.out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False))

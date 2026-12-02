"""Draft structured geometry from covered and registered photo observations.

This step consumes jointly visible original PLY points. Explicit electrical
cabinet detector labels can suggest a solid envelope with measured support.
Doors with strong multiview support can be treated as solid panels. Reviewed doors replace
solid wall cells and never produce an FDS HOLE.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import json

import numpy as np

from geom.chair_fit import bounds, intersection, subtract_box, volume
from materials import CABINET_MATERIAL_CHOICES, CABINET_TYPES
import quality


VERSION = "photo_geometry_v3"
EPS = 1e-7
STRUCTURE = {"wall", "floor", "ceiling"}
ELECTRICAL_CABINET_LABELS = {
    "electrical cabinet", "electrical enclosure", "electrical panel cabinet",
    "electrical distribution cabinet", "power distribution cabinet",
    "switchgear cabinet", "electrical switchgear cabinet",
}


def _grid_box(b, cell, origin):
    indexes = (b - origin[:, None]) / cell
    return origin[:, None] + cell * np.column_stack(
        (np.floor(indexes[:, 0] + EPS), np.ceil(indexes[:, 1] - EPS)))


def _list(b):
    return np.round(b, 8).ravel().tolist()


def _overlaps(a, b):
    return intersection(a, b) is not None


def _base_floor(g, b, tolerance):
    values = []
    for part in g["boxes"]:
        if part.get("kind") != "floor":
            continue
        floor = bounds(part)
        # A door at a wall interface can sit just outside a floor rectangle.
        xy_overlap = np.minimum(floor[:2, 1], b[:2, 1] + tolerance) - np.maximum(floor[:2, 0], b[:2, 0] - tolerance)
        if (xy_overlap > EPS).all() and abs(floor[2, 1] - b[2, 0]) <= tolerance + EPS:
            values.append(float(floor[2, 1]))
    return min(values, key=lambda z: (abs(z - b[2, 0]), -z)) if values else None


def _replace_boxes(g, boxes, sources):
    """Reindex geometry groups and wall links after exact splits or merges."""
    index = defaultdict(list)
    for new_index, identities in enumerate(sources):
        for old_index in identities:
            index[old_index].append(new_index)
    g["boxes"] = boxes
    for key in ("template_objects", "element_objects", "wall_segments", "holes"):
        for obj in g.get(key, []):
            for field in ("box_indices", "wall_indices"):
                if field in obj:
                    obj[field] = sorted({new for old in obj[field] for new in index[old]})
            if "box_indices" in obj:
                members = obj["box_indices"]
                if "selected_parts" in obj:
                    obj["selected_parts"] = [copy.deepcopy(boxes[i]) for i in members]
                if isinstance(obj.get("parts"), int):
                    obj["parts"] = len(members)


def _merge_structure(g):
    """Merge only exact face neighbours with identical geometry-box metadata."""
    parts = [(copy.deepcopy(p), {i}) for i, p in enumerate(g["boxes"])]
    changed = True
    while changed:
        count = len(parts)
        for axis in range(3):
            groups = defaultdict(list)
            fixed = []
            for box, ids in parts:
                if box.get("kind") not in STRUCTURE or box.get("fds_id"):
                    fixed.append((box, ids))
                    continue
                a = bounds(box)
                metadata = json.dumps({k: v for k, v in box.items() if k != "xb"}, sort_keys=True)
                spans = tuple(np.delete(a, axis, axis=0).ravel())
                groups[(metadata, spans)].append((box, ids))
            for items in groups.values():
                ordered = sorted(items, key=lambda pair: bounds(pair[0])[axis, 0])
                merged = []
                for box, ids in ordered:
                    if merged:
                        old, old_ids = merged[-1]
                        a, b = bounds(old), bounds(box)
                        if abs(float(a[axis, 1] - b[axis, 0])) <= EPS:
                            a[axis, 1] = b[axis, 1]
                            old["xb"] = _list(a)
                            old_ids.update(ids)
                            continue
                    merged.append((box, ids))
                fixed.extend(merged)
            parts = sorted(fixed, key=lambda item: min(item[1]))
        changed = len(parts) < count
    before = len(g["boxes"])
    if len(parts) < before:
        _replace_boxes(g, [p for p, _ in parts], [ids for _, ids in parts])
    return before - len(parts)


def simplify_structure(geometry):
    """Return occupancy-identical structure and the number of removed OBSTs."""
    g = copy.deepcopy(geometry)
    return g, _merge_structure(g)


def _confirmed_record(data, confirmation):
    photo, index = confirmation["photo"], confirmation["detection"]
    if not isinstance(photo, str) or type(index) is not int or index < 0:
        raise ValueError("A photo and nonnegative detection index are required")
    record = data["photos"][photo]["detections"][index]
    if record.get("status") != "multi_view_point_support" or record.get("views", 0) < 2:
        raise ValueError("No independently matched photo support")
    xyz = np.asarray(record.get("xyz"), dtype=float)
    rows = record.get("source_rows")
    if (xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 32 or not np.isfinite(xyz).all()
            or not isinstance(rows, list) or len(rows) != len(xyz)
            or any(type(i) is not int or i < 0 for i in rows) or len(set(rows)) != len(rows)):
        raise ValueError("Insufficient sampled original PLY point rows")
    return photo, index, record, xyz


def _label(text):
    return " ".join(str(text).lower().replace("_", " ").replace("-", " ").split())


def _local_points(g, world):
    t = g["transform"]
    return world @ np.asarray(t["rotation_world_to_aligned"], dtype=float) - np.asarray(t["origin_aligned"], dtype=float)


def _support(g, evidence, item):
    photo, index, record, world = _confirmed_record(evidence, item)
    p = _local_points(g, world)
    return (photo, index, record, p, np.quantile(p, [.01, .99], axis=0).T)


def _matching_support(target_kind, supported, old):
    points, bounds_a = set(supported[2]["source_rows"]), supported[4]
    for kind, earlier in old:
        if kind != target_kind:
            continue
        previous, bounds_b = set(earlier[2]["source_rows"]), earlier[4]
        shared = len(points & previous)
        if shared >= max(10, .15 * min(len(previous), len(points))):
            return earlier
        distance = float(np.linalg.norm(bounds_a.mean(1) - bounds_b.mean(1)))
        overlap = intersection(bounds_a, bounds_b)
        if distance <= .12 or (overlap is not None and distance <= .35
                and volume(overlap) >= .70 * min(volume(bounds_a), volume(bounds_b))):
            return earlier
    return None


def _surface_fill(p, observed, axes, step):
    low = observed[axes, 0]
    dims = np.ceil(np.ptp(observed[axes], axis=1) / step).astype(int)
    tiles = np.floor((p[:, axes] - low) / step).astype(int)
    interior = tiles[((tiles >= 0) & (tiles < dims)).all(1)]
    return len(np.unique(interior, axis=0)) / int(np.prod(dims))


def _door_wall(g, r, normal, cell):
    other = 1 - normal
    plane = float(r[normal].mean())
    support = defaultdict(float)
    for part in g["boxes"]:
        if part.get("kind") != "wall":
            continue
        wall = bounds(part)
        thick = wall[normal, 1] - wall[normal, 0]
        if (thick > max(.40, 3 * cell) + EPS
                or plane < wall[normal, 0] - 1.5 * cell or plane > wall[normal, 1] + 1.5 * cell):
            continue
        yz = np.minimum(wall[[other, 2], 1], r[[other, 2], 1]) - np.maximum(wall[[other, 2], 0], r[[other, 2], 0])
        if (yz > EPS).all():
            support[tuple(wall[normal])] += float(yz.prod())
    if not support:
        raise ValueError("Door has no matching local wall band")
    bands = sorted(support, key=lambda pair: (-support[pair], abs(np.mean(pair) - plane), pair))
    if len(bands) > 1 and support[bands[1]] >= support[bands[0]] * .90:
        raise ValueError("Door wall thickness or placement is ambiguous")
    return bands[0]


def _split_leaves(b, tangent, cfg, origin, cell):
    count = cfg.get("leaf_count")
    if type(count) is not int or count not in (1, 2):
        raise ValueError("A reviewed one- or two-leaf door layout is required")
    if count == 1:
        return [b]
    split_keys = {"split_m", "split_fraction"} & cfg.keys()
    if len(split_keys) != 1:
        raise ValueError("A double door requires one reviewed leaf seam")
    split = cfg[next(iter(split_keys))]
    if type(split) not in (int, float) or not np.isfinite(split):
        raise ValueError("The reviewed door seam must be a finite number")
    if "split_fraction" in split_keys:
        if not 0 < split < 1:
            raise ValueError("A door seam fraction must be inside both leaves")
        split = b[tangent, 0] + split * np.ptp(b[tangent])
    value = origin[tangent] + np.rint((split - origin[tangent]) / cell) * cell
    if (value - b[tangent, 0] < max(.30, cell) - EPS
            or b[tangent, 1] - value < max(.30, cell) - EPS):
        raise ValueError("A reviewed door seam yields a subwidth leaf")
    left, right = b.copy(), b.copy()
    left[tangent, 1] = value
    right[tangent, 0] = value
    return [left, right]


def _door(g, p, b, observed, cfg, origin, cell, *, automatic=False):
    planar = np.ptp(observed[:2], axis=1)
    normal = int(np.argmin(planar))
    tangent = 1 - normal
    if (planar[normal] > .16 or not .50 <= planar[tangent] <= 2.6
            or not 1.60 <= np.ptp(observed[2]) <= 2.8):
        raise ValueError("Photo support is not a compact axis-aligned door panel")
    # Door panels must have distributed support, instead of only edge/jamb hits.
    fill = _surface_fill(p, observed, [tangent, 2], .20)
    if fill < (.80 if automatic else .65):
        raise ValueError("Door panel interior lacks distributed point support")
    floor = _base_floor(g, observed, max(.16, 1.6 * cell))
    if floor is None:
        raise ValueError("Door panel does not align with a measured floor")
    b[normal] = _door_wall(g, b, normal, cell)
    b[2, 0] = floor
    if not automatic and cfg.get("state") != "closed":
        raise ValueError("Closed-door state must be explicitly reviewed")
    panes = [b] if automatic else _split_leaves(b, tangent, cfg, origin, cell)
    if any(_overlaps(b, hole) for hole in g.get("holes", [])):
        raise ValueError("Solid door candidate conflicts with a declared aperture")
    named = cfg.get("replace_object_ids", [])
    if not isinstance(named, list) or any(not isinstance(k, str) for k in named):
        raise ValueError("replace_object_ids must contain explicit existing IDs")
    overridden = set()
    for existing in g["boxes"]:
        if existing.get("kind") == "wall" or not _overlaps(b, existing):
            continue
        identity = existing.get("object_id")
        unverified_panel = (existing.get("verified") is False and
                            np.allclose(bounds(existing)[normal], b[normal], atol=EPS, rtol=0))
        authorized = (bool(identity) and existing.get("kind") == "window" if automatic else
                      identity in named and existing.get("kind") in {"window", "door"})
        if not (unverified_panel and authorized):
            raise ValueError(f"Solid door candidate overlaps existing non-wall geometry: {identity or existing.get('kind')}")
        overridden.add(identity)
    if not automatic and overridden != set(named):
        raise ValueError("A named replacement is not intersecting unverified same-plane geometry")
    return panes, normal, fill, overridden


def _cabinet(g, b, observed, cfg, cell):
    cabinet_type, material = cfg.get("cabinet_type"), cfg.get("cabinet_material", "auto")
    if (not isinstance(cabinet_type, str) or cabinet_type not in CABINET_TYPES or cabinet_type == "unknown"
            or not isinstance(material, str) or material not in CABINET_MATERIAL_CHOICES):
        raise ValueError("Review a cabinet subtype and valid material choice first")
    spans = np.ptp(observed, axis=1)
    if min(spans[:2]) < .07 or max(spans[:2]) < .25 or spans[2] < .30 or spans.max() > 4.5:
        raise ValueError("Cabinet evidence lacks measurable width, depth or height")
    floor = _base_floor(g, observed, max(.12, cell))
    if floor is not None:
        b[2, 0] = floor
    if any(_overlaps(b, obstacle) for obstacle in [*g["boxes"], *g.get("holes", [])]):
        raise ValueError("Single reviewed cabinet envelope overlaps a retained solid or aperture")
    return cabinet_type, material


def _make_object(g, cfg, supported, *, automatic=False):
    photo, index, record, p, observed = supported
    kind = cfg.get("kind")
    label = _label(record["label"])
    if (kind not in ("door", "cabinet") or (kind == "door" and label != "door")
            or (kind == "cabinet" and not any(word in label for word in ("cabinet", "rack", "bookcase")))):
        raise ValueError("Photo label does not support the reviewed category")

    domain = bounds(g["domain"])
    origin, cell = domain[:, 0], float(g["cell"])
    b = _grid_box(observed, cell, origin)
    metadata = {"photo": photo, "detection": index, "photo_label": record["label"],
                "independent_photo_views": record["views"], "candidate_point_count": record["point_count"],
                "fitted_sample_count": len(p), "observed_quantile_xb": _list(observed),
                "inferred_depth_or_grid_simplification": True,
                "geometry_basis": "photo_model_candidate" if automatic else "case_confirmed_photo_review"}

    replaced_ids = set()
    if kind == "door":
        parts, normal, fill, replaced_ids = _door(g, p, b, observed, cfg, origin, cell, automatic=automatic)
        state = "observed_solid" if automatic else "closed"
        leaf_count = None if automatic else len(parts)
        metadata.update(door_normal_axis="xyz"[normal], photo_panel_projection_fill=fill,
                        leaf_count=leaf_count, state=state, fds_hole_created=False)
        attributes = {"door_state": state, "door_leaf_count": leaf_count, "verified": not automatic,
                      "role": "photo_supported_solid_door" if automatic else "photo_reviewed_closed_door_leaf",
                      "rgb": [185, 127, 76]}
    else:
        if automatic:
            x, y, z = np.ptp(observed, axis=1)
            if not (.09 <= min(x, y) <= 1.75 and .28 <= max(x, y) <= 3.5 and .30 <= z <= 3.6):
                raise ValueError("Automatic cabinet lacks a compact measured 3D envelope")
            fill = _surface_fill(p, observed, [int(x < y), 2], .20)
            if fill < .55:
                raise ValueError("Automatic cabinet outer face lacks distributed measured support")
            metadata.update(photo_panel_projection_fill=fill, detector_score=record["score"])
        cabinet_type, material = _cabinet(g, b, observed, cfg, cell)
        parts = [b]
        attributes = {"cabinet_type": cabinet_type,
                      "cabinet_type_source": "predicted_class" if automatic else "confirmed",
                      "cabinet_material_profile": material,
                      "role": "photo_predicted_cabinet_envelope" if automatic else "photo_reviewed_cabinet_envelope",
                      "verified": not automatic, "rgb": [106, 111, 120]}
    if np.any(b[:, 0] < domain[:, 0] - EPS) or np.any(b[:, 1] > domain[:, 1] + EPS):
        raise ValueError("Reviewed object lies outside the existing MESH")
    ids = {part.get("object_id") for part in g["boxes"]}
    i = 1
    while f"photo_{kind}_{i:03d}" in ids:
        i += 1
    oid = f"photo_{kind}_{i:03d}"
    boxes = []
    provenance = []
    removed_volume = 0.
    replaced_panel_volume = 0.
    for i, old in enumerate(g["boxes"]):
        is_wall = old.get("kind") == "wall"
        eligible = is_wall or old.get("object_id") in replaced_ids
        cut = intersection(old, b) if kind == "door" and eligible else None
        if cut is None:
            boxes.append(old)
            provenance.append({i})
            continue
        if is_wall:
            removed_volume += volume(cut)
        else:
            replaced_panel_volume += volume(cut)
        for remainder in subtract_box(old, b):
            boxes.append({**old, "xb": _list(remainder)})
            provenance.append({i})
    _replace_boxes(g, boxes, provenance)
    for old in g.get("element_objects", []):
        old_id = old.get("object_id")
        if old_id not in replaced_ids:
            continue
        indices = [i for i, part in enumerate(boxes) if part.get("object_id") == old_id]
        if indices:
            old["pre_review_xb"] = old.get("xb")
            old["box_indices"] = indices
            old["selected_parts"] = [copy.deepcopy(boxes[i]) for i in indices]
            old["parts"] = len(indices)
            old["partially_replaced_by_photo_door" if automatic else "partially_replaced_by_confirmed_door"] = True
        else:
            old["accepted"] = False
            old["replaced_by_photo_door" if automatic else "replaced_by_confirmed_door"] = True
    start = len(boxes)
    for i, panel in enumerate(parts, 1):
        leaf = {"door_leaf_index": i} if kind == "door" and not automatic else {}
        boxes.append({"xb": _list(panel), "object_id": oid, "kind": kind, "source": VERSION,
                      "opacity": 1., **attributes, **leaf, "evidence": metadata})
    members = list(range(start, len(boxes)))
    g.setdefault("template_objects", []).append(
        {"object_id": oid, "kind": kind, "parts": len(parts), "box_indices": members,
         "selected_parts": copy.deepcopy(boxes[start:]), "engineering_template": True,
         "formal_export": True, **attributes, "evidence": metadata})
    return {"object_id": oid, "kind": kind, "parts": [_list(v) for v in parts],
            "wall_volume_replaced_m3": removed_volume,
            "unverified_panel_volume_replaced_m3": replaced_panel_volume,
            "replaced_panel_ids": sorted(replaced_ids), **metadata}


def _automatic_requests(evidence):
    candidates = []
    for name, meta in evidence.get("photos", {}).items():
        for index, detection in enumerate(meta.get("detections", [])):
            label, score = _label(detection.get("label")), detection.get("score")
            if (label not in ELECTRICAL_CABINET_LABELS and label != "door"
                    or isinstance(score, bool) or not isinstance(score, (int, float))
                    or not .45 <= score <= 1):
                continue
            provenance = detection.get("origin")
            if provenance is None:
                provenance = "detector" if not _label(evidence.get("model")).startswith("human reviewed") else None
            if provenance != "detector":
                continue
            kind = "door" if label == "door" else "cabinet"
            candidates.append(({"photo": name, "detection": index, "kind": kind,
                                "cabinet_type": "electrical_cabinet"}, detection))
    candidates.sort(key=lambda v: (v[0]["kind"] == "door" and not _strong_door_detection(v[1]),
                                  -int(v[1].get("point_count", 0)), -float(v[1]["score"]),
                                  v[0]["photo"], v[0]["detection"]))
    return candidates


def _strong_door_detection(record):
    sides = record.get("depth_boundary_sides")
    return record["score"] >= .70 and type(sides) is int and sides >= 3


def refine(geometry, evidence, confirmations=(), *, source_sha256=None, simplify=True, automatic=True):
    """Apply case-aligned reviews and strong explicit electrical-cabinet candidates.

    A confirmation is a photo name, a zero-based detection index and the
    reviewed kind. Doors also provide state=closed, leaf_count and (only for
    double doors) one split_m or split_fraction along increasing local width.
    An explicitly named unverified same-plane window/door may be clipped only
    in the overlapping rectangle via replace_object_ids.
    Cabinet confirmations provide cabinet_type and optionally cabinet_material.
    The optional manifest stores the same list under objects with source_sha256.
    Strong multiview solid doors may be modeled without inferring a leaf seam.
    Ambiguous detections remain pending.
    """
    g = copy.deepcopy(geometry)
    if (not isinstance(evidence, dict) or evidence.get("schema") != "photo_point_evidence_v1"
            or not evidence.get("source_sha256")
            or source_sha256 is not None and evidence["source_sha256"] != source_sha256):
        raise ValueError("Photo evidence identity must match the current source point cloud")
    if isinstance(confirmations, dict):
        if confirmations.get("source_sha256") != evidence["source_sha256"]:
            raise ValueError("Photo confirmations belong to another point cloud")
        confirmations = confirmations.get("objects")
    if not isinstance(confirmations, (tuple, list)):
        raise ValueError("Photo confirmations must be a list of reviewed objects")
    audit = {"version": VERSION, "source_sha256": evidence["source_sha256"],
             "requested_reviews": len(confirmations), "applied": [], "unresolved": [],
             "structural_obsts_merged": 0, "automatic_applied": 0,
             "pending_doors": [], "duplicates": []}
    reviewed, automatic_additions, pending = [], [], []
    for item in confirmations:
        if not isinstance(item, dict):
            raise ValueError("Each photo confirmation must be an object")
        described = {key: item.get(key) for key in ("kind", "photo", "detection")}
        try:
            supported = _support(g, evidence, item)
            duplicate = _matching_support(item.get("kind"), supported, reviewed)
            if duplicate is not None:
                audit["duplicates"].append({**described, "matches_photo": duplicate[0], "matches_detection": duplicate[1]})
                continue
            reviewed.append((item.get("kind"), supported))
            audit["applied"].append(_make_object(g, item, supported))
        except (ValueError, KeyError, IndexError) as exc:
            audit["unresolved"].append({**described, "reason": str(exc)})
    for item, detection in _automatic_requests(evidence) if automatic else ():
        kind = item["kind"]
        described = {key: item[key] for key in ("kind", "photo", "detection")}
        try:
            supported = _support(g, evidence, item)
        except (ValueError, KeyError, IndexError) as exc:
            if kind == "door":
                audit["pending_doors"].append({**described, "state": "unknown", "leaf_count": None,
                                               "point_count": 0, "score": detection["score"], "reason": str(exc)})
            else:
                audit["unresolved"].append({**described, "reason": str(exc), "automatic": True})
            continue
        duplicate = _matching_support(kind, supported, [*reviewed, *automatic_additions, *pending])
        if duplicate is not None:
            audit["duplicates"].append({**described, "matches_photo": duplicate[0], "matches_detection": duplicate[1]})
            continue
        try:
            if kind == "door" and not _strong_door_detection(detection):
                raise ValueError("Door confidence or measured boundaries require review")
            audit["applied"].append(_make_object(g, item, supported, automatic=True))
        except (ValueError, KeyError, IndexError) as exc:
            if kind == "door":
                audit["pending_doors"].append({**described, "state": "unknown", "leaf_count": None,
                                              "point_count": detection["point_count"], "score": detection["score"],
                                              "observed_quantile_xb": _list(supported[4]), "reason": str(exc)})
                pending.append((kind, supported))
            else:
                audit["unresolved"].append({**described, "reason": str(exc), "automatic": True})
            continue
        automatic_additions.append((kind, supported))
        audit["automatic_applied"] += 1
    if audit["applied"]:
        if simplify:
            audit["structural_obsts_merged"] = _merge_structure(g)
        check = quality.check(g)
        if not check["passed"]:
            raise ValueError("Photo-assisted geometry failed the structured FDS checks: " + "; ".join(check["errors"]))
        audit["quality_passed"] = True
        g.setdefault("metrics", {})["photo_geometry"] = copy.deepcopy(audit)
    return g, audit

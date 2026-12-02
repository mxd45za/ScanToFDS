"""Conservative neural-semantic furniture/device fitting for structured FDS.

Only observed point positions and predicted semantic classes are consumed.
No room names, review ROIs, manual object identities, dark-color recognition,
or completed CAD shapes enter this module.  Components are candidates, not GT.
"""
from __future__ import annotations

from collections import Counter
import numpy as np
from scipy import ndimage


STRUCTURE = {"floor", "ceiling", "wall", "column", "beam"}
FAMILIES = {
    "table": {"table", "desk", "coffee table", "end table", "dining table", "counter", "kitchen counter", "bathroom counter"},
    "chair": {"chair", "office chair", "armchair", "sofa chair", "folded chair", "stool", "seat", "bench"},
    "storage": {"cabinet", "kitchen cabinet", "file cabinet", "bathroom cabinet", "bookshelf", "bookcase", "shelf", "wardrobe", "closet", "dresser", "nightstand"},
    "sofa": {"couch", "sofa"},
    "monitor": {"monitor"}, "laptop": {"laptop"}, "tower": {"computer tower"},
}
RGB = {"table": [140, 90, 45], "chair": [127, 133, 138], "cabinet": [139, 107, 78],
       "sofa": [127, 133, 138], "computer": [20, 20, 20]}


def _sample(points, step):
    if not len(points):
        return np.empty(0, dtype=np.int64)
    return np.unique(np.floor(points / step).astype(np.int32), axis=0, return_index=True)[1]


def _components(points, step=.10, minimum=20):
    """26-neighbour occupied-cell components, without filling missing cells."""
    if not len(points):
        return []
    q = np.floor(points / step).astype(np.int64)
    q -= q.min(0)
    shape = q.max(0) + 1
    if np.prod(shape, dtype=np.int64) > 15_000_000:
        return []
    occupied = np.zeros(shape, bool)
    occupied[tuple(q.T)] = True
    component, _ = ndimage.label(occupied, structure=np.ones((3,) * points.shape[1], bool))
    ids = component[tuple(q.T)]
    count = np.bincount(ids)
    order = sorted(np.flatnonzero(count >= minimum), key=lambda i: (-int(count[i]), int(i)))
    return [np.flatnonzero(ids == i) for i in order if i]


def _snap(bounds, cell, domain):
    b = np.asarray(bounds, float).reshape(3, 2).copy()
    d = np.asarray(domain, float).reshape(3, 2)
    b[:, 0] = np.floor(b[:, 0] / cell + 1e-7) * cell
    b[:, 1] = np.ceil(b[:, 1] / cell - 1e-7) * cell
    b[:, 0] = np.maximum(b[:, 0], d[:, 0])
    b[:, 1] = np.minimum(b[:, 1], d[:, 1])
    if np.any(b[:, 1] - b[:, 0] < cell * .99):
        return None
    return np.round(b.ravel(), 8).tolist()


def _part(bounds, kind, role, cell, domain, support):
    xb = _snap(bounds, cell, domain)
    return None if xb is None else {"xb": xb, "kind": kind, "role": role,
        "rgb": RGB[kind], "opacity": 1., "support_points": int(support),
        "verified": False, "observed_support_required": True}


def _plane(points, normal, horizontal, cell, domain, kind, role, minimum=15):
    """Axis-aligned slab only when measured normals/plane coverage support it."""
    if len(points) < minimum:
        return None, None
    mask = np.abs(normal[:, 2]) >= .80 if horizontal else np.abs(normal[:, 2]) <= .45
    p, n = points[mask], normal[mask]
    if len(p) < minimum:
        return None, None
    axis = 2 if horizontal else int(np.argmax(np.abs(n[:, :2]).mean(0)))
    if not horizontal:
        select = np.abs(n[:, axis]) >= .70
        p = p[select]
    if len(p) < minimum:
        return None, None
    bins = np.floor(p[:, axis] / .04).astype(int)
    unique, count = np.unique(bins, return_counts=True)
    center = (unique[int(np.argmax(count))] + .5) * .04
    p = p[np.abs(p[:, axis] - center) <= .055]
    if len(p) < minimum:
        return None, None
    plane = float(np.median(p[:, axis]))
    others = [i for i in range(3) if i != axis]
    lo, hi = np.quantile(p, [.02, .98], axis=0)
    size = hi[others] - lo[others]
    if np.min(size) < .15 or np.max(size) > 4.5:
        return None, None
    coverage = min(1., len(np.unique(np.floor(p[:, others] / .06).astype(int), axis=0)) * .06 ** 2 / max(np.prod(size), 1e-8))
    residual = float(np.quantile(np.abs(p[:, axis] - plane), .90))
    if coverage < .25 or residual > .05:
        return None, None
    # One computational-cell slab contains the observed plane; no mesh/STL.
    lo[axis] = np.floor(plane / cell + 1e-7) * cell
    hi[axis] = lo[axis] + cell
    b = _part(np.column_stack([lo, hi]), kind, role, cell, domain, len(p))
    return b, {"normal_axis": axis, "observed_plane_m": plane, "plane_support_points": len(p),
        "observed_plane_coverage": float(coverage), "plane_residual_p90_m": residual,
        "observed_bounds": np.column_stack(np.quantile(p, [.02, .98], axis=0)).ravel().tolist()}


def _supports(raw, raw_n, raw_labels, raw_conf, allowed_ids, top, cell, domain, kind):
    """Fit up to four observed vertical supports, never assumed corner legs."""
    b = np.asarray(top["xb"]).reshape(3, 2)
    if b[2, 0] < .25:
        return []
    mask = ((raw[:, 0] >= b[0, 0] - .03) & (raw[:, 0] <= b[0, 1] + .03)
            & (raw[:, 1] >= b[1, 0] - .03) & (raw[:, 1] <= b[1, 1] + .03)
            & (raw[:, 2] >= .025) & (raw[:, 2] <= b[2, 0] + .035)
            & (np.abs(raw_n[:, 2]) < .65)
            & (np.isin(raw_labels, allowed_ids) | (raw_conf < .30)))
    p = raw[mask]
    if len(p) < 12:
        return []
    grid = np.floor(p[:, :2] / .12).astype(int)
    unique, inverse = np.unique(grid, axis=0, return_inverse=True)
    selected = []
    for i in range(len(unique)):
        q = p[inverse == i]
        if len(q) < 7:
            continue
        lo, hi = np.quantile(q, [.02, .98], axis=0)
        z_bins = len(np.unique(np.floor(q[:, 2] / .10).astype(int)))
        if lo[2] > .20 or hi[2] < b[2, 0] - .14 or hi[2] - lo[2] < .28 or z_bins < 4:
            continue
        selected.append((i, q, lo, hi))
    if not selected:
        return []
    # Adjacent support cells are one measured support rather than many legs.
    support_xy = np.array([unique[t[0]] for t in selected])
    components = _components(support_xy.astype(float), 1., minimum=1)
    result = []
    for component in components:
        q = np.concatenate([selected[int(i)][1] for i in component])
        lo, hi = np.quantile(q, [.02, .98], axis=0)
        if np.max(hi[:2] - lo[:2]) > .35:
            continue
        # Scans often observe only one side of a thin leg. Give that measured
        # support location the minimum representable cross-section, rather
        # than silently dropping a zero-thickness sampled surface.
        for axis in (0, 1):
            if hi[axis] - lo[axis] < cell * .25:
                center = .5 * (hi[axis] + lo[axis])
                lo[axis] = np.floor(center / cell + 1e-7) * cell
                hi[axis] = lo[axis] + cell
        # At most 20 cm of observed bottom support is snapped to the floor;
        # contact with the top is a one-cell geometric approximation.
        lo[2], hi[2] = 0., b[2, 0]
        part = _part(np.column_stack([lo, hi]), kind, "observed_support", cell, domain, len(q))
        if part:
            part["minimum_cross_section_is_one_computational_cell"] = True
            result.append(part)
    return sorted(result, key=lambda x: -x["support_points"])[:4]


def _collision(parts, existing):
    """Reject containment and major wall/solid conflicts, do not shift objects."""
    for part in parts:
        b = np.asarray(part["xb"]).reshape(3, 2)
        volume = np.prod(b[:, 1] - b[:, 0])
        for old in existing:
            a = np.asarray(old["xb"]).reshape(3, 2)
            intersection = np.prod(np.maximum(0., np.minimum(a[:, 1], b[:, 1]) - np.maximum(a[:, 0], b[:, 0])))
            if intersection <= 1e-9:
                continue
            contained = ((b[:, 0] >= a[:, 0] - 1e-7) & (b[:, 1] <= a[:, 1] + 1e-7)).all()
            contains = ((a[:, 0] >= b[:, 0] - 1e-7) & (a[:, 1] <= b[:, 1] + 1e-7)).all()
            if contained or (contains and old.get("kind") not in {"floor", "ceiling"}):
                return True
            if old.get("kind") in {"wall", "beam", "column"} and intersection / volume > .35:
                return True
    return False


def fit_objects(geometry, xyz, rgb, labels, confidence, normals, class_names,
                source_backend="scannet200"):
    """Return observed semantic candidate parts and explicit rejection metrics.

    Input ``geometry`` must retain its world-to-local transform. Structure is
    supplied by the separate regularizer; no old furniture/template is reused.
    """
    names = [str(x).strip().lower() for x in class_names]
    xyz, labels, confidence = np.asarray(xyz), np.asarray(labels), np.asarray(confidence)
    if normals is None:
        raise ValueError("Observed normal estimates are required for conservative object slabs.")
    rotation = np.asarray(geometry["transform"]["rotation_world_to_aligned"])
    points = xyz @ rotation - np.asarray(geometry["transform"]["origin_aligned"])
    normal = np.asarray(normals) @ rotation
    normal_length = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(normal_length[:, None], 1e-8)
    crop = np.asarray(geometry["transform"].get("crop_bounds", geometry["domain"])).reshape(3, 2)
    valid = (np.isfinite(points).all(1) & np.isfinite(normal).all(1)
             & np.isfinite(confidence) & (normal_length > 1e-6))
    valid &= (points >= crop[:, 0]).all(1) & (points <= crop[:, 1]).all(1)
    points, normal, labels, confidence = points[valid], normal[valid], labels[valid], confidence[valid]
    raw_index = _sample(points, .05)
    raw, raw_n, raw_lab, raw_conf = points[raw_index], normal[raw_index], labels[raw_index], confidence[raw_index]
    cell, domain = float(geometry["cell"]), geometry["domain"]
    structure = [b for b in geometry["boxes"] if b.get("kind") in STRUCTURE]
    boxes, objects, rejected = [], [], Counter()
    unknown_ids = [i for i, name in enumerate(names) if name in {"clutter", "object", "furniture"}]
    families = dict(FAMILIES)
    if source_backend == "s3dis13":
        families = {key: value for key, value in families.items() if key not in {"monitor", "laptop", "tower"}}
    candidate_counts = Counter()
    # Devices go first so a coarse cabinet envelope cannot swallow a monitor.
    for family in ("monitor", "laptop", "tower", "chair", "table", "storage", "sofa"):
        if family not in families:
            continue
        ids = [i for i, name in enumerate(names) if name in families[family]]
        if not ids:
            continue
        threshold = .45 if family in {"monitor", "laptop", "tower"} else .50
        chosen = np.flatnonzero(np.isin(labels, ids) & (confidence >= threshold))
        if not len(chosen):
            continue
        chosen = chosen[_sample(points[chosen], .04)]
        p, n, sem, score = points[chosen], normal[chosen], labels[chosen], confidence[chosen]
        minimum = 18 if family in {"monitor", "laptop", "tower"} else 35
        for component in _components(p, .10, minimum):
            q, qn, qs, qc = p[component], n[component], sem[component], score[component]
            candidate_counts[family] += 1
            if float(qc.mean()) < .52:
                rejected[family + ":weak_mean_confidence"] += 1
                continue
            lo, hi = np.quantile(q, [.02, .98], axis=0)
            extent = hi - lo
            parts, evidence = [], {}
            kind = "computer" if family in {"monitor", "laptop", "tower"} else "cabinet" if family == "storage" else family
            if family in {"table", "chair"}:
                low, high = (.42, 1.25) if family == "table" else (.25, 1.05)
                candidate_mask = (q[:, 2] >= low) & (q[:, 2] <= high)
                top, plane = _plane(q[candidate_mask], qn[candidate_mask], True, cell, domain, kind,
                                    "tabletop" if family == "table" else "observed_seat", minimum=18)
                if top is None:
                    rejected[family + ":no_observed_horizontal_surface"] += 1
                    continue
                top_b = np.asarray(top["xb"]).reshape(3, 2)
                size = top_b[:2, 1] - top_b[:2, 0]
                if min(size) < (.35 if family == "table" else .25) or max(size) > (4.5 if family == "table" else 1.8):
                    rejected[family + ":surface_dimensions"] += 1
                    continue
                supports = _supports(raw, raw_n, raw_lab, raw_conf, ids + unknown_ids, top, cell, domain, kind)
                if len(supports) < 2:
                    rejected[family + ":insufficient_observed_ground_support"] += 1
                    continue
                parts = [top] + supports
                evidence = {"horizontal_surface": plane, "observed_support_parts": len(supports),
                            "assumed_corner_legs": False, "max_ground_gap_snapped_m": .20}
                if family == "chair":
                    above = q[:, 2] > plane["observed_plane_m"] + .10
                    back, back_info = _plane(q[above], qn[above], False, cell, domain, kind, "observed_backrest", minimum=18)
                    if back is not None:
                        parts.append(back)
                    evidence["backrest"] = back_info
                    evidence["unobserved_backrest_added"] = False
            elif family in {"monitor", "laptop"}:
                panel, info = _plane(q, qn, False, cell, domain, kind, "observed_display_panel", minimum=15)
                if panel is not None:
                    b = np.asarray(panel["xb"]).reshape(3, 2)
                    horizontal = 1 - int(info["normal_axis"])
                    if b[2, 1] - b[2, 0] > 1.4 or b[horizontal, 1] - b[horizontal, 0] > 1.8:
                        panel = None
                    else:
                        parts.append(panel)
                        evidence["display_panel"] = info
                        evidence["plane_normal_axis"] = info["normal_axis"]
                if family == "laptop":
                    base, base_info = _plane(q, qn, True, cell, domain, kind, "observed_laptop_base", minimum=12)
                    if base is not None:
                        b = np.asarray(base["xb"]).reshape(3, 2)
                        if max(b[:2, 1] - b[:2, 0]) <= 1.2:
                            parts.append(base)
                            evidence["laptop_base"] = base_info
                if not parts:
                    rejected[family + ":no_observed_device_plane"] += 1
                    continue
                evidence.update(tabletop_context_required=False, dark_color_used_for_recognition=False,
                                unobserved_device_parts_added=False)
            else:
                if family == "tower":
                    acceptable = (.12 <= min(extent[:2]) <= .85 and max(extent[:2]) <= 1.1 and .18 <= extent[2] <= 1.3)
                else:
                    acceptable = (lo[2] <= .22 and min(extent[:2]) >= .18 and max(extent[:2]) <= 4.
                                  and .40 <= extent[2] <= 3.2 and np.prod(extent[:2]) <= 9.)
                if not acceptable:
                    rejected[family + ":floating_or_implausible_dimensions"] += 1
                    continue
                if family != "tower":
                    lo[2] = 0.  # Only grounded observed components pass above.
                part = _part(np.column_stack([lo, hi]), kind, "observed_semantic_envelope", cell, domain, len(q))
                if part:
                    parts = [part]
                evidence.update(observed_bottom_m=float(np.quantile(q[:, 2], .02)),
                                filled_interior_approximation=True, max_ground_gap_snapped_m=.22 if family != "tower" else None)
            if not parts or _collision(parts, structure + boxes):
                rejected[family + ":structural_collision_or_containment"] += 1
                continue
            # Remove duplicate/contained parts within a single template too.
            keep = []
            for part in parts:
                b = np.asarray(part["xb"]).reshape(3, 2)
                if any(np.all(b[:, 0] >= np.asarray(old["xb"]).reshape(3, 2)[:, 0] - 1e-7)
                       and np.all(b[:, 1] <= np.asarray(old["xb"]).reshape(3, 2)[:, 1] + 1e-7) for old in keep):
                    continue
                keep.append(part)
            object_id = f"{kind}_{len(objects) + 1:03d}"
            source = source_backend + "_neural_semantic_observed_geometry"
            for part in keep:
                part.update(object_id=object_id, source=source, semantic_family=family)
            start = len(boxes)
            boxes.extend(keep)
            counts = Counter(names[int(value)] for value in qs)
            objects.append({"object_id": object_id, "kind": kind, "semantic_family": family,
                "semantic_class_counts": dict(counts), "source_backend": source_backend,
                "recognition_source": source, "mean_neural_confidence": float(qc.mean()),
                "support_points": len(q), "verified": False, "parts": len(keep),
                "box_indices": list(range(start, len(boxes))), "evidence": evidence,
                "semantic_status": "Network-semantic candidate with conservative measured geometric support; no GT confirmation."})
    metrics = {"candidate_components": dict(candidate_counts), "accepted_objects": len(objects),
        "accepted_objects_by_kind": dict(Counter(obj["kind"] for obj in objects)),
        "accepted_objects_by_semantic_family": dict(Counter(obj["semantic_family"] for obj in objects)),
        "exported_object_parts": len(boxes), "rejected": dict(rejected),
        "raw_geometry_support_voxel_m": .05, "semantic_component_sample_m": .04,
        "semantic_component_connectivity_m": .10, "furniture_confidence_min": .50,
        "device_confidence_min": .45, "component_mean_confidence_min": .52,
        "computer_neural_classes_available": source_backend == "scannet200",
        "computer_recognition_by_color": False, "computer_requires_nearby_table": False,
        "training_or_GT_labels_read": False, "unmodelled_semantics_not_fabricated": True}
    return {"boxes": boxes, "objects": objects, "metrics": metrics,
        "assumptions": [
            "Furniture and devices require predicted neural-semantic support, then measured geometric support; predictions are not ground truth.",
            "Table/chair supports are fitted only at observed vertical support locations; no arbitrary four corner legs or unobserved backrest is added.",
            "Grounded storage envelopes fill their interior as an FDS cuboid approximation; high floating storage fragments are rejected.",
            "Monitor/laptop/computer-tower are independent ScanNet200 semantics. Device search is not restricted to desks and does not use a dark-color recognizer.",
            "For the 13-class comparison no computer semantic class is available; no computer is invented by geometric/color rules.",
            "All parts are axis-aligned and snapped to the computational mesh. Conservative rejection can omit real furniture or electronics."]}

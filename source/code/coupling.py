"""Conservatively connect opposite faces of verified one-cell furniture panels.

Run after materials.apply and before splitting a uniform MESH. No geometry or
material thickness is changed. Whole cabinet/sofa envelopes are never panels.
Any later mesh split must preserve each reported normal-axis gas-pair interval.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import re

import materials
import panels

VERSION = "verified_panel_pair_v1"
ROLES = {
    "table": {"tabletop", "observed_tabletop"},
    "platform": {"tabletop", "observed_tabletop"},
    "chair": {"observed_seat", "observed_seat_template_slab",
              "observed_back_direction_template_slab",
              "observed_low_back_direction_template_slab", "completed_chair_back_template_slab",
              "chair_seat", "chair_back"},
}
SOURCE = "https://github.com/firemodels/fds/blob/FDS-6.11.1/Manuals/FDS_User_Guide/FDS_User_Guide.tex#L2191-L2202"
TOL = 1e-7


def _faces(block):
    """FDS order is X-, X+, Y-, Y+, Z-, Z+."""
    field, values, span = materials._surface_field(block)
    if field == "SURF_ID" and len(values) == 1:
        return values * 6, span
    if field == "SURF_IDS" and len(values) == 3:
        top, side, bottom = values
        return [side, side, side, side, bottom, top], span
    if field == "SURF_ID6" and len(values) == 6:
        return values, span
    raise ValueError("unsupported_surface_assignment")


def _bounds_valid(xb):
    return len(xb) == 6 and all(math.isfinite(x) for x in xb) and all(xb[2*d+1] > xb[2*d] for d in range(3))


def _overlap(left, right, axes=(0, 1, 2)):
    return all(min(left[2*d+1], right[2*d+1])-max(left[2*d], right[2*d]) > TOL for d in axes)


def _snap(xb, mesh, spacing):
    result = []
    for d in range(3):
        for coordinate in xb[2*d:2*d+2]:
            index = (coordinate-mesh[2*d])/spacing[d]
            nearest = math.floor(index+.5) if index >= 0 else math.ceil(index-.5)
            result.append(mesh[2*d]+nearest*spacing[d])
        if abs(result[2*d+1]-result[2*d]) < TOL:
            # Treat zero-cell sheets as blocking both neighboring footprints;
            # this may skip a valid panel but never proves a false clear path.
            result[2*d] -= spacing[d]*.5
            result[2*d+1] += spacing[d]*.5
    return result


def _gas_pair(xb, axis, others, mesh, spacing):
    tangential = [d for d in range(3) if d != axis]
    ranges = [range(round((xb[2*d]-mesh[2*d])/spacing[d]),
                    round((xb[2*d+1]-mesh[2*d])/spacing[d])) for d in tangential]
    best = None
    for i in ranges[0]:
        for j in ranges[1]:
            footprint = list(xb)
            point = [(xb[2*d]+xb[2*d+1])/2 for d in range(3)]
            for d, n in zip(tangential, (i, j)):
                footprint[2*d:2*d+2] = [mesh[2*d]+n*spacing[d], mesh[2*d]+(n+1)*spacing[d]]
                point[d] = mesh[2*d]+(n+.5)*spacing[d]
            low, high = list(footprint), list(footprint)
            low[2*axis:2*axis+2] = [xb[2*axis]-spacing[axis], xb[2*axis]]
            high[2*axis:2*axis+2] = [xb[2*axis+1], xb[2*axis+1]+spacing[axis]]
            if any(_overlap(low, other) or _overlap(high, other) for other in others):
                continue
            distance = sum((point[d]-(xb[2*d]+xb[2*d+1])/2)**2 for d in tangential)
            candidate = (distance, point, low, high)
            if best is None or candidate[0] < best[0]:
                best = candidate
    return None if best is None else best[1:]


def apply(path, assignments, geometry=None, *, prescribed_faces_on=(), reactive_on=()):
    """Atomically add EXPOSED pairs; return accepted panels and skip reasons.

    assignments accepts materials.apply's report or its assignments list. Role
    metadata and XB must match, so object names alone cannot enable pairing.
    geometry can additionally supply the same model.json used by materials.
    This is engineering postprocessing, not a neural-network prediction.
    """
    path = materials._fds_path(path, must_exist=True)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    records = list(materials._records(text))
    if isinstance(assignments, dict):
        assignments = assignments["assignments"]
    assigned = {item["id"]: item for item in assignments}
    prescribed_faces_on = frozenset(prescribed_faces_on)
    reactive_on = frozenset(reactive_on)
    if len(assigned) != len(assignments):
        raise ValueError("Duplicate material assignment IDs")
    meshes = [r for r in records if r[0] == "MESH"]
    report = {"policy": VERSION, "source": str(path), "source_sha256": hashlib.sha256(raw).hexdigest(),
              "coupled": [], "skipped": [], "changed": False, "geometry_changed": False,
              "solver_coupling_verified": False, "source_url": SOURCE,
              "notes": ["Only thickness-direction conduction; no lateral 3-D solid heat transfer.",
                        "Material properties and physical thickness remain explicit reference assumptions.",
                        "Excluded parts retain their existing conductive surface layers.",
                        "Later mesh splits must not separate a panel from either adjacent gas cell."]}
    obstacles = [r for r in records if r[0] == "OBST"]
    boxes = materials._geometry_boxes(geometry)
    if boxes is not None and len(boxes) != len(obstacles):
        raise ValueError("Geometry metadata count differs from OBST count")
    if len(meshes) != 1 or any(r[0] in {"TRNX", "TRNY", "TRNZ", "MULT"} for r in records):
        report.update(status="skipped_unsupported_mesh", reason="requires_one_uniform_mesh_before_split",
                      coupled_count=0, skipped_count=len(obstacles), output_sha256=report["source_sha256"])
        return report
    mesh_record = meshes[0][3]
    if re.search(r"\b(?:MULT_ID|CYLINDRICAL)\s*=", mesh_record, re.I):
        raise ValueError("Repeated/cylindrical mesh unsupported")
    mesh = materials._coords(mesh_record)
    ijk, _ = panels._numbers(mesh_record, "IJK", 3)
    if not _bounds_valid(mesh) or any(v < 1 or not v.is_integer() for v in ijk):
        raise ValueError("Invalid uniform MESH")
    spacing = [(mesh[2*d+1]-mesh[2*d])/ijk[d] for d in range(3)]
    surfaces = {}
    obstacle_data = []
    ids = set()
    for record in records:
        kind, _, _, block = record
        rid, _ = materials._string_field(block, "ID")
        if kind == "SURF":
            if not rid or rid in surfaces:
                raise ValueError("SURF IDs must be unique")
            surfaces[rid] = block
        elif kind == "OBST":
            if not rid or rid in ids:
                raise ValueError("OBST IDs must be unique")
            ids.add(rid)
            obstacle_data.append((rid, materials._coords(block), record))
    device_ids = {materials._string_field(r[3], "ID")[0] for r in records if r[0] == "DEVC"}
    holes = [materials._coords(r[3]) for r in records if r[0] == "HOLE"]
    vents = [materials._coords(r[3]) for r in records if r[0] == "VENT" and re.search(r"\bXB\s*=", r[3], re.I)]
    additions, edits = [], []
    for index, (identity, xb, record) in enumerate(obstacle_data):
        assignment = assigned.get(identity)
        def skip(reason):
            report["skipped"].append({"id": identity, "reason": reason,
                                      "role": assignment.get("role") if assignment else None})
        if assignment is None:
            skip("no_matching_material_assignment"); continue
        if len(assignment.get("xb", [])) != 6 or any(abs(float(a)-b) > 1.1e-5 for a, b in zip(assignment["xb"], xb)):
            raise ValueError("Material metadata XB mismatch: " + identity)
        if boxes is not None:
            meta = boxes[index]
            if meta.get("role") != assignment.get("role") or meta.get("kind") != assignment.get("kind") or len(meta.get("xb", [])) != 6 or any(abs(float(a)-b) > 1.1e-5 for a, b in zip(meta["xb"], xb)):
                raise ValueError("Geometry metadata mismatch: " + identity)
        if not assignment.get("metadata_used") or assignment.get("role") not in ROLES.get(assignment.get("kind"), set()):
            skip("not_verified_tabletop_seat_or_back"); continue
        if assignment.get("status") == "unresolved" or assignment.get("thermal_proxy"):
            skip("material_unresolved_proxy"); continue
        if assignment.get("heat_model", "surface1d") != "surface1d":
            skip("not_one_dimensional"); continue
        if identity in prescribed_faces_on:
            skip("prescribed_burner_replaces_surface"); continue
        if identity in reactive_on:
            skip("kinetic_layer_uses_one_surface"); continue
        if not _bounds_valid(xb):
            skip("nonpositive_or_invalid_geometry"); continue
        if re.search(r"\b(?:CTRL_ID|DEVC_ID|MULT_ID|HT3D)\s*=", record[3], re.I):
            skip("dynamic_or_3d_obstruction"); continue
        sizes = [xb[2*d+1]-xb[2*d] for d in range(3)]
        axis = min(range(3), key=lambda d: sizes[d])
        if any(sizes[axis] >= sizes[d]-TOL for d in range(3) if d != axis):
            skip("no_unique_thin_axis"); continue
        if any(abs((xb[2*d+k]-mesh[2*d])/spacing[d]-round((xb[2*d+k]-mesh[2*d])/spacing[d])) > 1e-6 for d in range(3) for k in range(2)):
            skip("panel_not_grid_aligned"); continue
        if not math.isclose(sizes[axis], spacing[axis], abs_tol=TOL, rel_tol=0):
            skip("normal_thickness_not_one_cell"); continue
        if any(xb[2*d] < mesh[2*d]-TOL or xb[2*d+1] > mesh[2*d+1]+TOL for d in range(3)) or xb[2*axis]-spacing[axis] < mesh[2*axis]-TOL or xb[2*axis+1]+spacing[axis] > mesh[2*axis+1]+TOL:
            skip("no_gas_cell_inside_mesh_on_both_sides"); continue
        if any(_overlap(xb, hole) for hole in holes):
            skip("intersects_hole"); continue
        tangential = [d for d in range(3) if d != axis]
        if any(_overlap(xb, vent, tangential) and any(vent[2*axis]-TOL <= xb[2*axis+s] <= vent[2*axis+1]+TOL for s in (0, 1)) for vent in vents):
            skip("vent_overrides_paired_face"); continue
        try:
            faces, span = _faces(record[3])
            low_id, high_id = faces[2*axis:2*axis+2]
            low_mat, depth = panels._surface_data(surfaces[low_id])
            high_mat, high_depth = panels._surface_data(surfaces[high_id])
        except (ValueError, KeyError):
            skip("explicit_single_material_layer_required"); continue
        if low_mat != high_mat or not math.isclose(depth, high_depth, rel_tol=1e-9):
            skip("opposite_material_or_thickness_mismatch"); continue
        if not math.isfinite(depth) or depth <= 0 or sizes[axis]-depth >= spacing[axis]-TOL:
            skip("invalid_or_incompatible_physical_thickness"); continue
        if depth > sizes[axis]+TOL:
            skip("physical_layer_thicker_than_panel_geometry"); continue
        if any(re.search(r"\b(?:GEOMETRY|HT3D|TMP_FRONT|TMP_BACK|ADIABATIC)\s*=", surfaces[sid], re.I) for sid in (low_id, high_id)):
            skip("nonstandard_thermal_boundary"); continue
        others = [_snap(other, mesh, spacing) for rid, other, _ in obstacle_data if rid != identity]
        pair = _gas_pair(xb, axis, others, mesh, spacing)
        if pair is None:
            skip("no_common_clear_gas_cell_pair"); continue
        point, low_gas, high_gas = pair
        stem = "CP_" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:10] + "_" + "XYZ"[axis]
        new_ids = [stem+"_N", stem+"_P"]
        already = [low_id, high_id] == new_ids
        original_faces = list(faces)
        origin_marker = "! CP_ORIGIN " + stem + " "
        if already:
            origins = [line[len(origin_marker):] for line in text.splitlines() if line.startswith(origin_marker)]
            if len(origins) != 1:
                raise ValueError("Previously paired origin record missing/ambiguous: " + identity)
            original_faces = json.loads(origins[0])
            if len(original_faces) != 6 or any(s not in surfaces for s in original_faces):
                raise ValueError("Previously paired original surfaces missing: " + identity)
        if already and any(materials._string_field(surfaces[s], "BACKING")[0] != "EXPOSED" for s in new_ids):
            raise ValueError("Previously paired surface was changed: " + identity)
        probes = []
        if not already:
            additions.append(origin_marker + json.dumps(original_faces))
            for old, new in zip((low_id, high_id), new_ids):
                if new in surfaces:
                    raise ValueError("Generated SURF ID collision: " + new)
                block = panels._replace_string(surfaces[old], "ID", new)
                additions.append(panels._replace_string(block, "BACKING", "EXPOSED"))
            faces[2*axis:2*axis+2] = new_ids
            field = "SURF_ID6=" + ",".join("'"+s.replace("'", "''")+"'" for s in faces)
            original = text[record[1]:record[2]]
            edits.append((record[1], record[2], original[:span[0]]+field+original[span[1]:]))
        for suffix, side, quantity in [("N_T", 0, "WALL TEMPERATURE"), ("P_T", 1, "WALL TEMPERATURE"), ("N_BACK_T", 0, "BACK WALL TEMPERATURE")]:
            probe_id = stem+"_"+suffix
            xyz = list(point); xyz[axis] = xb[2*axis+side]
            ior = (axis+1)*(1 if side else -1)
            probes.append({"id": probe_id, "xyz": xyz, "ior": ior, "quantity": quantity})
            if not already:
                if probe_id in device_ids:
                    raise ValueError("Generated DEVC ID collision: " + probe_id)
                additions.append(f"&DEVC ID='{probe_id}', XYZ={','.join(materials._fmt(v) for v in xyz)}, IOR={ior}, QUANTITY='{quantity}', TIME_AVERAGED=.FALSE. /")
            elif probe_id not in device_ids:
                raise ValueError("Previously paired probe is missing: " + probe_id)
        report["coupled"].append({"id": identity, "kind": assignment["kind"], "role": assignment["role"],
                                  "axis": "XYZ"[axis], "xb": xb, "material": low_mat,
                                  "physical_thickness": depth, "geometric_thickness": sizes[axis],
                                  "surfaces": faces, "original_surfaces": original_faces,
                                  "already_coupled": already, "paired_probes": probes,
                                  "gas_pair_bounds": [low_gas, high_gas],
                                  "forbidden_split_interval": [xb[2*axis]-spacing[axis], xb[2*axis+1]+spacing[axis]],
                                  "partial_contact_possible": True})
    if additions:
        tails = [r for r in records if r[0] == "TAIL"]
        if len(tails) != 1:
            raise ValueError("Exactly one TAIL required")
        edits.append((tails[0][1], tails[0][1], "\n! "+VERSION+"; paired faces only; geometry unchanged.\n"+"\n".join(additions)+"\n\n"))
        for start, end, replacement in sorted(edits, reverse=True):
            text = text[:start]+replacement+text[end:]
        encoded = text.encode("utf-8")
        materials._atomic_write(path, encoded)
        report["changed"] = True
    else:
        encoded = raw
    report.update(status="complete", mesh_spacing=spacing, coupled_count=len(report["coupled"]),
                  skipped_count=len(report["skipped"]),
                  skip_reasons=dict(Counter(r["reason"] for r in report["skipped"])),
                  output_sha256=hashlib.sha256(encoded).hexdigest())
    return report


def reconcile_meshes(path, report):
    """After mesh splitting, automatically undo pairs crossing mesh boundaries.

    Each local panel tile and both adjacent gas cells must be inside one mesh.
    Splits along a tangential direction remain valid. Unsafe panels revert to
    their original conductive SURFs, not INERT or an insulated surface.
    """
    result = copy.deepcopy(report)
    result.setdefault("reverted", [])
    if not result.get("coupled"):
        result["reverted_count"] = len(result["reverted"])
        return result
    path = materials._fds_path(path, must_exist=True)
    raw = path.read_bytes()
    text = raw.decode("utf-8-sig")
    records = list(materials._records(text))
    meshes = []
    unsupported = any(r[0] in {"TRNX", "TRNY", "TRNZ", "MULT"} for r in records)
    for kind, _, _, block in records:
        if kind != "MESH":
            continue
        if re.search(r"\b(?:MULT_ID|CYLINDRICAL)\s*=", block, re.I):
            unsupported = True
        bounds = materials._coords(block)
        counts, _ = panels._numbers(block, "IJK", 3)
        widths = [(bounds[2*d+1]-bounds[2*d])/counts[d] for d in range(3)]
        meshes.append((bounds, widths))
    if not meshes:
        unsupported = True

    def safe(panel):
        if unsupported:
            return False
        axis = "XYZ".index(panel["axis"])
        transverse = [d for d in range(3) if d != axis]
        box = panel["xb"]
        start, end = panel["forbidden_split_interval"]
        compatible = []
        for bounds, widths in meshes:
            if bounds[2*axis] <= start+TOL and bounds[2*axis+1] >= end-TOL and all(math.isclose(a, b, abs_tol=TOL, rel_tol=0) for a, b in zip(widths, result["mesh_spacing"])):
                compatible.append(bounds)
        # Partition the whole transverse footprint by every mesh boundary.
        # This handles a panel that spans several side-by-side meshes without
        # permitting its opposite faces to communicate across a normal split.
        breaks = []
        for d in transverse:
            values = {box[2*d], box[2*d+1]}
            values.update(v for bounds, _ in meshes for v in bounds[2*d:2*d+2] if box[2*d] < v < box[2*d+1])
            breaks.append(sorted(values))
        for i in range(len(breaks[0])-1):
            for j in range(len(breaks[1])-1):
                point = [(breaks[0][i]+breaks[0][i+1])/2, (breaks[1][j]+breaks[1][j+1])/2]
                if not any(all(bounds[2*d]-TOL <= value <= bounds[2*d+1]+TOL for d, value in zip(transverse, point)) for bounds in compatible):
                    return False
        return True

    reverted = [panel for panel in result["coupled"] if not safe(panel)]
    if reverted:
        changes = []
        lookup = {panel["id"]: panel for panel in reverted}
        removable_surfaces = set()
        removable_devices = set()
        for panel in reverted:
            axis = "XYZ".index(panel["axis"])
            removable_surfaces.update(panel["surfaces"][2*axis:2*axis+2])
            removable_devices.update(p["id"] for p in panel["paired_probes"])
        for kind, start, end, block in records:
            rid, _ = materials._string_field(block, "ID")
            if kind == "OBST" and rid in lookup:
                panel = lookup[rid]
                _, span = _faces(block)
                field = "SURF_ID6=" + ",".join("'"+sid.replace("'", "''")+"'" for sid in panel["original_surfaces"])
                original = text[start:end]
                changes.append((start, end, original[:span[0]]+field+original[span[1]:]))
            elif (kind == "SURF" and rid in removable_surfaces) or (kind == "DEVC" and rid in removable_devices):
                changes.append((start, end, ""))
        for start, end, replacement in sorted(changes, reverse=True):
            text = text[:start]+replacement+text[end:]
        for panel in reverted:
            stem = panel["paired_probes"][0]["id"].rsplit("_N_T", 1)[0]
            text = "".join(line for line in text.splitlines(keepends=True) if not line.startswith("! CP_ORIGIN "+stem+" "))
            panel["reason"] = "pair_or_adjacent_gas_cells_cross_mesh_boundary"
            panel["reverted_to_original_conductive_surfaces"] = True
        materials._atomic_write(path, text.encode("utf-8"))
        result["changed"] = True
    result["coupled"] = [panel for panel in result["coupled"] if panel not in reverted]
    result["reverted"].extend(reverted)
    result.update(coupled_count=len(result["coupled"]), reverted_count=len(result["reverted"]),
                  meshes_reconciled=True, output_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return result

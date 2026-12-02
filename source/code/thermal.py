"""Thermal audit and recorded repair for this project's generated FDS files.

This is intentionally stricter than the FDS input language: every physical
OBST/VENT face needs a finite 1-D material layer, an HT3D surface belonging
to an OBST with a valid homogeneous bulk material, or an explicit exception
for a native FDS boundary. audit/require are read-only; repair changes only its supplied copy and
records explicit corrections and fallback material assumptions.
It is a boundary-input audit, not proof of correct geometry or fire prediction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import tempfile

try:
    from . import materials
except ImportError:
    import materials


POLICY = "conductive-surfaces-v2-ht3d"
FACE_NAMES = ("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?\Z")
HTC_FIELDS = {"HEAT_TRANSFER_COEFFICIENT", "HEAT_TRANSFER_COEFFICIENT_BACK"}
PRESCRIBED_WALL_FIELDS = {"temperature": "TMP_FRONT", "heat_flux": "NET_HEAT_FLUX", "adiabatic": "ADIABATIC"}
# Not valid SURF inputs in the supported FDS 6 namelist. Fail explicitly rather
# than silently ignoring a guessed old spelling and claiming the file is safe.
HTC_UNSUPPORTED = {"H_FIXED", "H_FIXED_B", "HEAT_TRANS_COEF", "HEAT_TRANSFER_COEF",
                   "HEAT_TRANSFER_COEFFICIENT_FRONT", "HEAT_TRANSFER_COEFFICIENT_6"}


def _fields(block):
    """Assignments outside quoted strings, including indexed MATL_ID arrays."""
    masked = list(block)
    quote = None
    i = 0
    while i < len(block):
        char = block[i]
        if quote:
            masked[i] = " "
            if char == quote:
                if i + 1 < len(block) and block[i + 1] == quote:
                    masked[i + 1] = " "
                    i += 2
                    continue
                quote = None
        elif char in "'\"":
            quote = char
            masked[i] = " "
        i += 1
    pattern = r"\b([A-Za-z][A-Za-z0-9_]*)\s*(\([^=()]*\))?\s*="
    matches = list(re.finditer(pattern, "".join(masked)))
    result = {}
    for index, match in enumerate(matches):
        end = matches[index + 1].start() if index + 1 < len(matches) else len(block) - 1
        value = block[match.end():end].strip().rstrip(",").strip()
        result.setdefault(match.group(1).upper(), []).append({
            "index": match.group(2), "value": value, "offset": match.start(),
        })
    return result


def _values(raw):
    """Fortran comma/whitespace lists and N*value repetition; no eval()."""
    tokens = []
    token = []
    quote = None
    i = 0
    while i < len(raw):
        char = raw[i]
        if quote:
            token.append(char)
            if char == quote:
                if i + 1 < len(raw) and raw[i + 1] == quote:
                    token.append(raw[i + 1])
                    i += 2
                    continue
                quote = None
        elif char in "'\"":
            quote = char
            token.append(char)
        elif char == "," or char.isspace():
            if token:
                tokens.append("".join(token))
                token = []
        else:
            token.append(char)
        i += 1
    if quote:
        raise ValueError("unterminated quoted value")
    if token:
        tokens.append("".join(token))
    expanded = []
    for token in tokens:
        repeated = re.fullmatch(r"(\d+)\*(.+)", token, re.S)
        count = int(repeated.group(1)) if repeated else 1
        value = repeated.group(2) if repeated else token
        if not 1 <= count <= 10000:
            raise ValueError("unsupported Fortran repetition count")
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            quote = value[0]
            parsed = value[1:-1].replace(quote * 2, quote)
        elif NUMBER.fullmatch(value):
            parsed = float(value.replace("D", "e").replace("d", "e"))
            if not math.isfinite(parsed):
                raise ValueError("non-finite numeric value")
        elif value.upper() in (".TRUE.", "T", ".T."):
            parsed = True
        elif value.upper() in (".FALSE.", "F", ".F."):
            parsed = False
        else:
            raise ValueError("unsupported value syntax: " + value)
        expanded.extend([parsed] * count)
    return expanded


def _get(record, key):
    return [value for entry in record["fields"].get(key, []) for value in _values(entry["value"])]


def _one(record, key, default=None):
    values = _get(record, key)
    if not values:
        return default
    if len(values) != 1:
        raise ValueError(key + " must be scalar")
    return values[0]


def _positive(values):
    return bool(values) and all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in values)


def _layers(record, key):
    """Resolve ordinary FDS thermal layer arrays; reject ambiguous sections.

    For MATL_ID, the first Fortran index is the layer and the second is the
    mixture component. Unindexed lists fill successive layers, not mixtures.
    """
    assignments = {}
    for entry in record["fields"].get(key, []):
        values = _values(entry["value"])
        index = entry["index"]
        if index is None:
            slots = [(number + 1, 1) for number in range(len(values))]
        else:
            axes = index[1:-1].split(",")
            expected = 2 if key == "MATL_ID" else 1
            if len(axes) != expected:
                raise ValueError(key + " needs " + str(expected) + " array indices")
            expanded = []
            has_section = False
            for axis in axes:
                parts = axis.strip().split(":")
                if not 1 <= len(parts) <= 2 or any(not part.strip().isdigit() for part in parts):
                    raise ValueError("Unsupported " + key + " array section " + index + "; use explicit positive bounds")
                first = int(parts[0])
                last = int(parts[-1])
                if first < 1 or last < first or last - first > 1000:
                    raise ValueError("Invalid " + key + " array bounds " + index)
                expanded.append(list(range(first, last + 1)))
                has_section = has_section or len(parts) == 2
            if len(expanded) == 1:
                expanded.append([1])
            if not has_section:
                # A scalar array index is a starting element in a namelist list.
                slots = [(expanded[0][0] + number, expanded[1][0]) for number in range(len(values))]
            else:
                slots = [(layer, component) for component in expanded[1] for layer in expanded[0]]
                if len(slots) != len(values):
                    raise ValueError(key + " array section/value count differs")
        for slot, value in zip(slots, values):
            if slot in assignments:
                raise ValueError(key + " assigns the same layer/component more than once")
            assignments[slot] = value
    return assignments


def _bulk_contact_conflicts(path, obstructions, faces, defined_materials):
    """Follow exposed HT3D gas-cell normals through contiguous solid cells."""
    import numpy as np

    try:
        from .fire_picker import Scene
    except ImportError:
        from fire_picker import Scene

    if any(row["vent_line"] is not None or "HOLE_INTERIOR" in row["faces"] for row in faces):
        raise ValueError("HT3D VENT or explicitly overridden HOLE faces need native contact validation")
    ids = list(obstructions)
    number = {identity: index for index, identity in enumerate(ids, 1)}
    def has_bulk(record):
        values = _get(record, "MATL_ID")
        return len(values) == 1 and isinstance(values[0], str) and values[0] in defined_materials

    core = np.array([False, *map(has_bulk, obstructions.values())])
    active_faces = np.zeros((6, len(ids) + 1), dtype=bool)
    for row in faces:
        for face in row["faces"]:
            active_faces[FACE_NAMES.index(face), number[row["obst_id"]]] = True

    scene = Scene(path)
    origin = [min(mesh.xb[2 * axis] for mesh in scene.meshes) for axis in range(3)]
    spacing = [scene.meshes[0].spacing(axis) for axis in range(3)]
    offsets = []
    for mesh in scene.meshes:
        offset = [(mesh.xb[2 * axis] - origin[axis]) / spacing[axis] for axis in range(3)]
        if any(not math.isclose(mesh.spacing(axis), spacing[axis], rel_tol=1e-7)
               or abs(offset[axis] - round(offset[axis])) > 1e-6 for axis in range(3)):
            raise ValueError("Contact validation requires aligned mesh faces with one uniform spacing per axis")
        offsets.append(tuple(map(round, offset)))
    shape = tuple(max(offset[axis] + mesh.ijk[axis] for offset, mesh in zip(offsets, scene.meshes))
                  for axis in range(3))
    if math.prod(shape) != sum(math.prod(mesh.ijk) for mesh in scene.meshes):
        raise ValueError("Contact validation requires a fully tiled rectangular domain")
    if math.prod(shape) > 16_000_000:
        raise ValueError("This mesh exceeds the static contact validation size")

    solid = np.zeros(shape, dtype=np.int32)
    for box in scene.boxes:
        if box.id not in number:
            raise ValueError("Contact validation requires unique explicit OBST IDs")
        region = tuple(slice(offsets[box.mesh][axis] + box.ijxb[2*axis],
                             offsets[box.mesh][axis] + box.ijxb[2*axis+1]) for axis in range(3))
        solid[region] = number[box.id]

    missing, incompatible, unavailable_axes = set(), set(), set()
    active_core = active_faces.any(axis=0)
    reached_owners = set()
    for face in range(6):
        layers = np.moveaxis(solid, face // 2, 0)
        if face % 2 == 0:
            reached = np.zeros(layers.shape, dtype=bool)
        if face % 2:
            layers = layers[::-1]
            reached = reached[::-1]
        owner = layers[0]
        # Each tangential cell tracks the HT3D face owner until its ray reaches gas again.
        ray = np.zeros_like(owner)
        for plane, layer in enumerate(layers[1:], 1):
            crossing = (ray != 0) & (layer != 0) & (owner != layer) & ~core[layer]
            if crossing.any():
                pairs = np.unique(np.column_stack((ray[crossing], layer[crossing])), axis=0)
                missing.update((ids[start-1], ids[end-1], FACE_NAMES[face]) for start, end in pairs)
            leaving = (ray != 0) & (owner != 0) & (layer == 0) & ~active_faces[face ^ 1, owner]
            if leaving.any():
                pairs = np.unique(np.column_stack((ray[leaving], owner[leaving])), axis=0)
                incompatible.update((ids[start-1], ids[end-1], FACE_NAMES[face]) for start, end in pairs)
            ray[layer == 0] = 0
            entering = (owner == 0) & active_faces[face, layer]
            ray[entering] = layer[entering]
            reached[plane] |= ray != 0
            owner = layer
        if face % 2:
            axis = "XYZ"[face // 2]
            reached_owners.update(np.unique(layers[reached]))
            if not (axis == "Y" and shape[1] == 1):
                unavailable_axes.update((owner, axis) for owner in np.unique(layers[~reached & active_core[layers]]))
    uncovered = sorted((ids[owner-1], axis) for owner, axis in unavailable_axes if owner in reached_owners)
    return sorted(missing), sorted(incompatible - missing), uncovered


def audit(path, *, geometry_only_ids=(), prescribed_surfaces=(), adiabatic_surfaces=(),
          prescribed_wall_surfaces=None):
    """Return JSON-compatible findings; never write the file or launch FDS.

    report['ok'] is false on any error. Each finding has code, line, surface,
    message and (where applicable) material. Unused SURFs cannot change this
    deck's OBSTs, so they are listed but are not rejected. Default SURF handling
    follows &SURF DEFAULT=.TRUE.; omission on OBST/VENT otherwise means INERT.
    """
    path = Path(path).resolve()
    geometry_only_ids = frozenset(geometry_only_ids)
    prescribed_surfaces = frozenset(prescribed_surfaces)
    adiabatic_surfaces = frozenset(adiabatic_surfaces)
    prescribed_wall_surfaces = prescribed_wall_surfaces or {}
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise ValueError("Cannot decode FDS input: " + str(path))
    report = {"path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
              "policy": POLICY, "ok": False, "errors": [], "warnings": [],
              "used_surfaces": [], "unused_surfaces": [], "physical_objects": 0,
              "ht3d_objects": [], "ht3d_surfaces": [], "ht3d_faces": [], "ht3d_vents": [], "layer_surfaces": [],
              "burn_away_objects": [],
              "physical_vents": 0, "open_vents": 0, "default_surface": "INERT",
              "geometry_only_objects": [], "prescribed_surfaces": [], "ht3d_contact_checked": False,
              "scope": "Declared thermal boundaries, HT3D bulk assignments and static contacts on supported Cartesian grids; not native solver initialization or solid-grid resolution validation."}
    seen = set()

    def finding(code, message, record=None, surface=None, material=None, warning=False, contact=None):
        item = {"code": code, "line": record["line"] if record else 1,
                "surface": surface, "message": message}
        if material is not None:
            item["material"] = material
        if contact is not None:
            item["contact"] = contact
        marker = (warning, code, item["line"], surface, material, message)
        if marker not in seen:
            report["warnings" if warning else "errors"].append(item)
            seen.add(marker)

    records = []
    try:
        for name, start, _, block in materials._records(text):
            records.append({"name": name, "line": text.count("\n", 0, start) + 1,
                            "fields": _fields(block), "block": block})
    except ValueError as exc:
        finding("parse_error", str(exc))
        return report

    surfaces, matls, ramps = {}, {}, {}
    default_records = []
    for record in records:
        try:
            name = record["name"]
            if name not in ("SURF", "MATL", "RAMP"):
                continue
            default = name == "SURF" and _one(record, "DEFAULT", False) is True
            identity = _one(record, "ID", "DEFAULT SURF" if default else None)
            if not isinstance(identity, str) or not identity:
                finding("missing_id", name + " needs a quoted ID", record)
                continue
            record["id"] = identity
            if name == "RAMP":
                ramps.setdefault(identity, []).append(record)
            else:
                destination = surfaces if name == "SURF" else matls
                if identity in destination:
                    finding("duplicate_id", name + " ID is defined more than once", record,
                            surface=identity if name == "SURF" else None,
                            material=identity if name == "MATL" else None)
                destination[identity] = record
            if default:
                default_records.append(record)
        except ValueError as exc:
            finding("parse_error", str(exc), record)
    if len(default_records) > 1:
        finding("multiple_defaults", "More than one SURF has DEFAULT=.TRUE.", default_records[-1])
    if default_records:
        report["default_surface"] = default_records[-1]["id"]

    def ramp_positive(identity, owner, surface, material, code):
        points = ramps.get(identity)
        if not points:
            finding("missing_ramp", "Referenced RAMP is not defined: " + str(identity), owner, surface, material)
            return
        for point in points:
            try:
                f = _get(point, "F")
                t = _get(point, "T")
                if not _positive(f) or len(f) != 1 or len(t) != 1 or type(t[0]) not in (float, int):
                    finding(code, "RAMP " + str(identity) + " needs finite T and strictly positive F at every point",
                            point, surface, material)
            except ValueError as exc:
                finding("unsupported_ramp", str(exc), point, surface, material)

    checked_matls = set()

    def check_matl(identity, owner, surface):
        material = matls.get(identity)
        if not material:
            finding("missing_material", "MATL_ID is not defined: " + str(identity), owner, surface, identity)
            return
        # Keep a separate finding per using surface: it identifies the affected object input.
        if (identity, surface) in checked_matls:
            return
        checked_matls.add((identity, surface))
        try:
            density = _get(material, "DENSITY")
            if len(density) != 1 or not _positive(density):
                finding("invalid_density", "MATL requires positive DENSITY", material, surface, identity)
            for field, ramp in (("CONDUCTIVITY", "CONDUCTIVITY_RAMP"),
                                ("SPECIFIC_HEAT", "SPECIFIC_HEAT_RAMP")):
                value = _get(material, field)
                ramp_id = _one(material, ramp)
                if ramp_id is not None and ramp_id != "null":
                    if not isinstance(ramp_id, str):
                        finding("unsupported_property_ramp", ramp + " must name a RAMP", material, surface, identity)
                    else:
                        ramp_positive(ramp_id, material, surface, identity, "invalid_property_ramp")
                    if value and (len(value) != 1 or not _positive(value)):
                        finding("invalid_material_property", field + " is explicitly nonpositive", material, surface, identity)
                elif len(value) != 1 or not _positive(value):
                    finding("invalid_material_property", "MATL requires positive " + field + " or a positive " + ramp,
                            material, surface, identity)
        except ValueError as exc:
            finding("unsupported_material", str(exc), material, surface, identity)

    checked_surfs = set()
    checked_bulk = set()

    def vent_bulk_owner(usage, surface):
        """Resolve an explicit planar VENT wholly on one declared OBST face.

        This deliberately does not infer solids from OPEN boundaries, nearest
        neighbours, or a VENT's material label. Split-face, dynamic, repeated,
        and non-XB definitions need native geometry handling beyond this audit.
        """
        bounds = _get(usage, "XB")
        ior = _one(usage, "IOR")
        if len(bounds) != 6 or any(type(v) not in (int, float) for v in bounds):
            finding("unsupported_ht3d_owner", "HT3D VENT needs explicit planar XB to identify its solid OBST owner",
                    usage, surface)
            return None
        tolerance = max(1e-7, max(abs(v) for v in bounds) * 1e-10)
        widths = [bounds[2*d+1] - bounds[2*d] for d in range(3)]
        axes = [d for d, width in enumerate(widths) if abs(width) <= tolerance]
        if len(axes) != 1 or any(width < -tolerance for width in widths):
            finding("invalid_ht3d_vent", "HT3D VENT XB must be a positive-area planar rectangle", usage, surface)
            return None
        axis = axes[0]
        if ior is not None and (type(ior) not in (int, float) or ior not in (-3, -2, -1, 1, 2, 3) or abs(ior) != axis+1):
            finding("invalid_ht3d_vent", "HT3D VENT IOR must match the normal axis of its XB plane", usage, surface)
            return None
        sides = [1 if ior > 0 else 0] if ior is not None else [0, 1]
        matches = []
        for owner in records:
            if owner["name"] != "OBST":
                continue
            box = _get(owner, "XB")
            if len(box) != 6 or any(type(v) not in (int, float) for v in box):
                continue
            if any(box[2*d+1] < box[2*d] - tolerance for d in range(3)):
                continue
            if not all(bounds[2*d] >= box[2*d] - tolerance and bounds[2*d+1] <= box[2*d+1] + tolerance
                       for d in range(3) if d != axis):
                continue
            for side in sides:
                if abs(bounds[2*axis] - box[2*axis+side]) <= tolerance:
                    matches.append((owner, FACE_NAMES[2 * axis + side]))
        if len(matches) != 1:
            finding("unsupported_ht3d_owner", "HT3D VENT must match exactly one OBST face; found " + str(len(matches)) +
                    ". Empty-space or ambiguous material ownership is not guessed", usage, surface)
            return None
        owner, face = matches[0]
        if any(key in owner["fields"] for key in ("MULT_ID", "CTRL_ID", "DEVC_ID")):
            finding("unsupported_ht3d_owner", "HT3D VENT owner is repeated or dynamic; this static audit cannot infer its active face",
                    usage, surface)
            return None
        return owner, face

    def check_bulk(usage, surface, faces, *, vent=None):
        """HT3D thermal storage belongs to OBST, never an invented SURF layer.

        This exporter supports homogeneous bulk material only. In particular,
        a SURF MATL_ID (also used for prescribed fuel) cannot replace the OBST
        assignment. Check every owner, even when several objects share a SURF.
        """
        if usage["name"] == "VENT":
            attachment = vent_bulk_owner(usage, surface)
            if attachment is None:
                return
            owner, face = attachment
            check_bulk(owner, surface, [face], vent=usage)
            bulk = _get(owner, "MATL_ID")
            boundary_materials = _get(surfaces[surface], "MATL_ID")
            report["ht3d_vents"].append({
                "line": usage["line"], "surface": surface,
                "owner": _one(owner, "ID", "OBST at line " + str(owner["line"])),
                "bulk_materials": bulk, "surface_materials": boundary_materials,
                "method": "unique declared XB/IOR OBST face; not mesh-snapped exposure validation"})
            if boundary_materials and boundary_materials != bulk:
                finding("ht3d_surface_bulk_material_difference", "HT3D VENT SURF material differs from its OBST bulk; audit validates both independently and does not replace the bulk or create a lining",
                        usage, surface, warning=True)
            return
        identity = _one(usage, "ID", "OBST at line " + str(usage["line"]))
        bulk = _get(usage, "MATL_ID")
        report["ht3d_faces"].append({
            "obst_id": identity, "obst_line": usage["line"], "faces": faces, "surface": surface,
            "bulk_materials": bulk, "vent_line": vent["line"] if vent else None})
        if not bulk:
            finding("missing_ht3d_material", "HT3D OBST " + str(identity) + " requires its own MATL_ID on line "
                    + str(usage["line"]) + " (faces: " + ", ".join(faces) + ")",
                    usage, surface)
        elif len(bulk) != 1 or any(entry["index"] for entry in usage["fields"]["MATL_ID"]):
            finding("unsupported_ht3d_material", "This bulk-material policy supports one unindexed homogeneous OBST MATL_ID",
                    usage, surface)
        elif not isinstance(bulk[0], str) or not bulk[0] or bulk[0] == "null":
            finding("invalid_ht3d_material", "HT3D OBST MATL_ID must name a defined material", usage, surface)
        elif usage["line"] not in checked_bulk:
            check_matl(bulk[0], usage, surface)
        if usage["line"] not in checked_bulk:
            checked_bulk.add(usage["line"])
            report["ht3d_objects"].append(identity)

    def check_surf(identity, usage, faces):
        if identity == "null":
            identity = report["default_surface"]
        if not isinstance(identity, str):
            finding("invalid_surface_id", "Surface IDs must be quoted strings", usage)
            return
        if identity not in report["used_surfaces"]:
            report["used_surfaces"].append(identity)
        if identity == "OPEN":
            if usage["name"] == "VENT":
                report["open_vents"] += 1
            else:
                finding("open_on_object", "OPEN is a computational VENT, not an OBST material", usage, identity)
            return
        if identity == "ADIABATIC":
            finding("adiabatic_builtin", "Built-in ADIABATIC forbids heat transfer", usage, identity)
            return
        if identity == "INERT":
            object_id = _one(usage, "ID")
            if usage["name"] == "OBST" and object_id in geometry_only_ids and not _get(usage, "MATL_ID"):
                report["geometry_only_objects"].append(object_id)
                return
            finding("fixed_ambient_inert", "Built-in INERT fixes ambient surface temperature; it is not a finite conducting material layer",
                    usage, identity)
            return
        surface = surfaces.get(identity)
        if surface is None:
            finding("unknown_surface", "Surface is undefined or an unsupported built-in: " + identity, usage, identity)
            return
        try:
            ht3d_value = _one(surface, "HT3D", False)
            if type(ht3d_value) is not bool:
                finding("invalid_ht3d_flag", "SURF HT3D must be a logical value", surface, identity)
            is_bulk = ht3d_value is True
            burn_away = _one(surface, "BURN_AWAY", False)
            if type(burn_away) is not bool:
                finding("invalid_burn_away_flag", "SURF BURN_AWAY must be a logical value", surface, identity)
            if burn_away is True:
                if is_bulk:
                    finding("ht3d_burn_away", "FDS cannot combine HT3D and BURN_AWAY", surface, identity)
                if usage["name"] != "OBST":
                    finding("burn_away_requires_obst", "BURN_AWAY must belong to an OBST", usage, identity)
                elif not set(FACE_NAMES).issubset(faces) and not _positive(_get(usage, "BULK_DENSITY")):
                    finding("burn_away_mixed_faces", "Use one surface on the entire OBST for BURN_AWAY without BULK_DENSITY",
                            usage, identity)
                else:
                    object_id = _one(usage, "ID", "OBST at line " + str(usage["line"]))
                    if object_id not in report["burn_away_objects"]:
                        report["burn_away_objects"].append(object_id)
            fuel_flux = any(type(value) in (int, float) and value > 0 for field in ("HRRPUA", "MLRPUA")
                            for value in _get(surface, field))
            if is_bulk and (identity in prescribed_surfaces or fuel_flux):
                finding("ht3d_prescribed_source", "Use separate SURFs for prescribed combustion and HT3D conduction",
                        surface, identity)
            if is_bulk:
                if identity not in report["ht3d_surfaces"]:
                    report["ht3d_surfaces"].append(identity)
                check_bulk(usage, identity, faces)
            if identity in checked_surfs:
                return
            checked_surfs.add(identity)
            prescribed_wall = prescribed_wall_surfaces.get(identity)
            wall_field = PRESCRIBED_WALL_FIELDS.get(prescribed_wall)
            explicit_wall = (usage["name"] == "OBST" and _one(usage, "ID") in geometry_only_ids
                             and wall_field in surface["fields"] and not is_bulk)
            explicit_adiabatic = (_one(surface, "ADIABATIC", False) is True and
                                  (identity in adiabatic_surfaces or explicit_wall and prescribed_wall == "adiabatic"))
            if _one(surface, "ADIABATIC", False) is True and not explicit_adiabatic:
                finding("adiabatic", "ADIABATIC=.TRUE. is prohibited by the conductive-surface policy", surface, identity)
            backing = _one(surface, "BACKING")
            if isinstance(backing, str) and backing.upper() == "INSULATED":
                finding("insulated_backing", "BACKING='INSULATED' blocks rear-face heat transfer", surface, identity)
            elif backing is not None and backing not in ("VOID", "EXPOSED"):
                finding("unsupported_backing", "Unsupported BACKING: " + str(backing), surface, identity)
            for field in HTC_FIELDS:
                entries = surface["fields"].get(field, [])
                values = _get(surface, field)
                if any(entry["index"] for entry in entries) or len(values) > 1:
                    finding("unsupported_htc", field + " must be a scalar for FDS SURF", surface, identity)
                if any(type(value) in (float, int) and value == 0 for value in values):
                    finding("zero_convection_coefficient", field + "=0 disables convection; omit the override to use FDS correlations",
                            surface, identity)
                for value in values:
                    if type(value) not in (float, int):
                        finding("invalid_htc", field + " must be numeric", surface, identity)
            for field in HTC_UNSUPPORTED.intersection(surface["fields"]):
                finding("unsupported_htc_alias", field + " is not a supported FDS 6 SURF coefficient name; it cannot be audited as an alias",
                        surface, identity)
            for field in ("RAMP_HEAT_TRANSFER_COEFFICIENT", "RAMP_HEAT_TRANSFER_COEFFICIENT_BACK"):
                ramp_id = _one(surface, field)
                if ramp_id is not None and ramp_id != "null":
                    ramp_positive(ramp_id, surface, identity, None, "zero_or_negative_htc_ramp")
            for value in _get(surface, "NET_HEAT_FLUX"):
                if type(value) in (float, int) and value == 0 and not (explicit_wall and prescribed_wall == "heat_flux"):
                    finding("zero_net_heat_flux", "NET_HEAT_FLUX=0 imposes a zero net-heat-flux boundary", surface, identity)
            for value in _get(surface, "CONVECTIVE_HEAT_FLUX"):
                if type(value) in (float, int) and value == 0:
                    finding("redundant_zero_convective_flux", "CONVECTIVE_HEAT_FLUX=0 is FDS's default sentinel, not a zero convection coefficient; remove the redundant export field for clarity",
                            surface, identity, warning=True)
            # A prescribed temperature or nonzero heat-flux BC can override the
            # intended material response. Report it without calling it insulation.
            if "TMP_FRONT" in surface["fields"]:
                finding("prescribed_temperature", "TMP_FRONT is explicitly prescribed; verify this deliberate temperature boundary with the FDS version",
                        surface, identity, warning=True)
            material_ids = _get(surface, "MATL_ID")
            thicknesses = _get(surface, "THICKNESS")
            explicit_source = identity in prescribed_surfaces and _positive(_get(surface, "HRRPUA"))
            flow_boundary = (usage["name"] == "VENT" and identity in {"BC_XMIN", "BC_XMAX", "BC_YMIN", "BC_YMAX", "BC_ZMIN", "BC_ZMAX"}
                             and {"VEL", "MASS_FLUX", "MASS_FLUX_TOTAL"}.intersection(surface["fields"]))
            native_boundary = not material_ids and not thicknesses and (
                explicit_source or flow_boundary or explicit_adiabatic or explicit_wall)
            if explicit_source:
                report["prescribed_surfaces"].append(identity)
            if not is_bulk and material_ids:
                report["layer_surfaces"].append(identity)
            if not is_bulk and not native_boundary and not material_ids:
                finding("missing_material_layer", "Physical SURF requires MATL_ID and positive THICKNESS", surface, identity)
            if not is_bulk and not native_boundary and not _positive(thicknesses):
                finding("invalid_thickness", "Physical SURF requires strictly positive THICKNESS for every declared layer", surface, identity)
            material_layers = {index[0] for index in _layers(surface, "MATL_ID")} if not is_bulk else set()
            thickness_layers = {index[0] for index in _layers(surface, "THICKNESS")} if not is_bulk else set()
            if material_layers and thickness_layers:
                all_layers = material_layers | thickness_layers
                contiguous = set(range(1, max(all_layers) + 1))
                if material_layers != thickness_layers or all_layers != contiguous:
                    finding("layer_mismatch", "MATL_ID and THICKNESS must cover the same contiguous layers starting at 1", surface, identity)
            for material_id in material_ids:
                if not isinstance(material_id, str) or material_id == "null":
                    finding("invalid_material_id", "Every declared MATL_ID must name a defined material", surface, identity)
                else:
                    check_matl(material_id, surface, identity)
        except ValueError as exc:
            finding("unsupported_surface", str(exc), surface, identity)

    for record in records:
        if record["name"] not in ("OBST", "VENT"):
            continue
        if record["name"] == "OBST":
            report["physical_objects"] += 1
        try:
            selectors = [key for key in ("SURF_ID", "SURF_IDS", "SURF_ID6") if key in record["fields"]]
            if len(selectors) > 1:
                finding("multiple_surface_assignments", "Use only one of SURF_ID, SURF_IDS, SURF_ID6", record)
                continue
            if selectors:
                selector = selectors[0]
                if any(entry["index"] for entry in record["fields"][selector]):
                    finding("unsupported_surface_array", "Indexed " + selector + " is not supported by this audit; use an explicit complete list", record)
                    continue
                identities = _get(record, selector)
                expected = {"SURF_ID": 1, "SURF_IDS": 3, "SURF_ID6": 6}[selector]
                if len(identities) != expected:
                    finding("surface_count", selector + " needs " + str(expected) + " IDs", record)
                    continue
            else:
                selector = "SURF_ID"
                identities = [report["default_surface"]]
            if record["name"] == "VENT" and identities != ["OPEN"]:
                report["physical_vents"] += 1
            if record["name"] == "VENT":
                for identity in dict.fromkeys(identities):
                    check_surf(identity, record, [])
                continue
            if selector == "SURF_ID":
                identities *= 6
            elif selector == "SURF_IDS":
                top, sides, bottom = identities
                identities = [sides, sides, sides, sides, bottom, top]
            by_surface = {}
            for face, identity in zip(FACE_NAMES, identities, strict=True):
                identity = report["default_surface"] if identity == "null" else identity
                by_surface.setdefault(identity, []).append(face)
            interior = _one(record, "SURF_ID_INTERIOR")
            if interior not in (None, "null"):
                by_surface.setdefault(interior, []).append("HOLE_INTERIOR")
            for identity, faces in by_surface.items():
                check_surf(identity, record, faces)
        except ValueError as exc:
            finding("unsupported_assignment", str(exc), record)
    if report["ht3d_objects"] and not report["errors"]:
        objects = [record for record in records if record["name"] == "OBST"]
        try:
            obstructions = {_one(row, "ID"): row for row in objects}
            if None in obstructions or len(obstructions) != len(objects):
                raise ValueError("Contact validation requires unique explicit OBST IDs")
            missing, mixed, uncovered = _bulk_contact_conflicts(path, obstructions, report["ht3d_faces"], matls)
        except ValueError as exc:
            finding("ht3d_contact_not_checked", str(exc), warning=True)
        else:
            report["ht3d_contact_checked"] = True
            for start, target, face in missing:
                finding("ht3d_contact_missing_bulk",
                        f"HT3D path from {start} {face} enters {target}, which has no approved bulk MATL_ID. "
                        "Review the touching objects' thermal construction before export.",
                        obstructions[target], contact={"source": start, "target": target, "axis": face[0]})
            for start, target, face in mixed:
                finding("ht3d_contact_mixed_face",
                        f"HT3D path from {start} {face} ends at a non-HT3D back face on {target}. "
                        "Review the touching objects' thermal construction before export.",
                        obstructions[target], contact={"source": start, "target": target, "axis": face[0]})
            for target, axis in uncovered:
                finding("ht3d_contact_missing_exposed_axis",
                        f"Part of HT3D OBST {target} has no exposed HT3D path along {axis} on this grid. "
                        "Check clearance and construction before export.",
                        obstructions[target], contact={"target": target, "axis": axis})
    report["unused_surfaces"] = sorted(set(surfaces) - set(report["used_surfaces"]))
    report["used_surfaces"].sort()
    report["ht3d_surfaces"].sort()
    report["layer_surfaces"].sort()
    report["ok"] = not report["errors"]
    return report


def require(path, **policy):
    """Return a passing report, or a readable ValueError before publication/run."""
    report = audit(path, **policy)
    if not report["ok"]:
        messages = []
        for error in report["errors"][:20]:
            location = "line " + str(error["line"])
            if error["surface"] is not None:
                location += ", SURF '" + str(error["surface"]) + "'"
            if error.get("material") is not None:
                location += ", MATL '" + str(error["material"]) + "'"
            messages.append(location + ": " + error["message"])
        if len(report["errors"]) > 20:
            messages.append("... " + str(len(report["errors"]) - 20) + " more findings; run code/thermal.py for the complete report")
        raise ValueError("Thermal boundary audit rejected " + str(path) + ":\n" + "\n".join(messages))
    return report


def repair(path, config=None):
    """Repair an explicitly supplied staging/run copy, atomically, then audit.

    The caller must copy any user-run/original file first. The function does not
    discover or alter other files. Corrections are recorded in ``changes``;
    unrecognized references/physics are never guessed. Positive existing layer
    properties, geometry, ignition temperatures and burning RAMPs are retained.
    """
    path = materials._fds_path(path, must_exist=True)
    before = audit(path)
    if before["ok"]:
        return {"ok": True, "path": str(path), "changed": False, "changes": [],
                "before_sha256": before["sha256"], "after_sha256": before["sha256"], "audit": before}
    data = path.read_bytes()
    for encoding in ("utf-8-sig", "gb18030", "cp1252"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if config is None:
        config = materials.DEFAULT_CONFIG
    if not isinstance(config, dict):
        config = json.loads(Path(config).read_text(encoding="utf-8-sig"))
    profile = config["profiles"]["UNKNOWN"]
    proxy_name = profile.get("material")
    proxy = config["materials"].get(proxy_name) if proxy_name is not None else None
    proxy_enabled = proxy is not None and profile.get("thickness") is not None
    proxy_fields = []
    if proxy_enabled:
        thickness = materials._number(profile["thickness"], "UNKNOWN.thickness", True)
        for key, field in (("density", "DENSITY"), ("specific_heat", "SPECIFIC_HEAT"), ("conductivity", "CONDUCTIVITY")):
            proxy_fields.append(field + "=" + materials._fmt(materials._number(proxy[key], "UNKNOWN." + key, True)))
        emissivity = materials._number(proxy.get("emissivity", 0.9), "UNKNOWN.emissivity", True)
        if emissivity > 1:
            raise ValueError("UNKNOWN emissivity exceeds 1")
        proxy_fields.append("EMISSIVITY=" + materials._fmt(emissivity))
    records = []
    defined = set()
    for name, start, end, block in materials._records(text):
        record = {"name": name, "start": start, "end": end,
                  "line": text.count("\n", 0, start) + 1, "fields": _fields(block), "block": block}
        records.append(record)
        if name in ("SURF", "MATL"):
            identity = _one(record, "ID", "DEFAULT SURF" if _one(record, "DEFAULT", False) is True else None)
            if identity:
                defined.add(identity)

    def unique(base):
        identity = base
        counter = 1
        while identity in defined:
            counter += 1
            identity = base + "_" + str(counter)
        defined.add(identity)
        return identity

    material_id = unique("AUTO_THERMAL_MATL")
    surface_id = unique("AUTO_THERMAL_SURF")
    additions = []
    need_proxy_material = False
    need_proxy_surface = False
    changes = []
    replacements = []

    def note(record, identity, field, old, new, reason):
        changes.append({"line": record["line"], "surface": identity, "field": field,
                        "old": old, "new": new, "reason": reason})

    def rewrite(record, remove, replacement_fields, extra):
        ordered = sorted(((entry["offset"], key, entry) for key, entries in record["fields"].items()
                          for entry in entries), key=lambda item: item[0])
        fields = []
        emitted = set()
        for _, key, entry in ordered:
            if key in remove:
                continue
            if key in replacement_fields:
                if key not in emitted:
                    fields.append(key + "=" + replacement_fields[key])
                    emitted.add(key)
            else:
                fields.append(key + (entry["index"] or "") + "=" + entry["value"])
        fields.extend(extra)
        return "&" + record["name"] + " " + ", ".join(fields) + " /"

    for record in records:
        if record["name"] == "SURF":
            identity = _one(record, "ID", "DEFAULT SURF" if _one(record, "DEFAULT", False) is True else None)
            if identity not in before["used_surfaces"]:
                continue
            remove, replacement_fields, extra = set(), {}, []
            for field in HTC_FIELDS:
                values = _get(record, field)
                if len(values) == 1 and type(values[0]) in (int, float) and values[0] == 0:
                    remove.add(field)
                    note(record, identity, field, 0, None, "Use FDS automatic convection instead of fixed zero")
            if _one(record, "ADIABATIC", False) is True:
                remove.add("ADIABATIC")
                note(record, identity, "ADIABATIC", True, None, "Allow material heat transfer")
            if _one(record, "NET_HEAT_FLUX") == 0:
                remove.add("NET_HEAT_FLUX")
                note(record, identity, "NET_HEAT_FLUX", 0, None, "Use coupled gas/surface heat balance")
            backing = _one(record, "BACKING")
            if isinstance(backing, str) and backing.upper() == "INSULATED":
                if _one(record, "HT3D", False) is True:
                    remove.add("BACKING")
                    note(record, identity, "BACKING", backing, None, "HT3D conduction uses the OBST bulk; remove the incompatible insulated 1-D backing")
                else:
                    replacement_fields["BACKING"] = "'VOID'"
                    note(record, identity, "BACKING", backing, "VOID", "Rear face exchanges heat with ambient gas; no assumed opposing solid")
            # A repair may only use a proxy explicitly supplied by the caller.
            is_bulk = _one(record, "HT3D", False) is True
            material_ids = _get(record, "MATL_ID")
            if proxy_enabled and not is_bulk and not material_ids:
                existing_layers = _layers(record, "THICKNESS")
                count = max((slot[0] for slot in existing_layers), default=1)
                extra.append("MATL_ID=" + ",".join("'" + material_id + "'" for _ in range(count)))
                need_proxy_material = True
                note(record, identity, "MATL_ID", None, material_id,
                     "Unknown actual material: use configured " + proxy_name + " conduction proxy; this is an assumption, not recognition")
            thicknesses = _get(record, "THICKNESS")
            if proxy_enabled and not is_bulk and not thicknesses:
                existing_layers = _layers(record, "MATL_ID")
                count = max((slot[0] for slot in existing_layers), default=1)
                extra.append("THICKNESS=" + ",".join(materials._fmt(thickness) for _ in range(count)))
                note(record, identity, "THICKNESS", None, thickness,
                     "Missing layer thickness: assume UNKNOWN proxy thickness; existing material and burning fields remain")
            if remove or replacement_fields or extra:
                replacements.append((record["start"], record["end"], rewrite(record, remove, replacement_fields, extra)))
        elif proxy_enabled and record["name"] in ("OBST", "VENT"):
            selectors = [key for key in ("SURF_ID", "SURF_IDS", "SURF_ID6") if key in record["fields"]]
            if len(selectors) > 1:
                continue  # Final audit explains the unsupported ambiguity.
            selector = selectors[0] if selectors else None
            identities = _get(record, selector) if selector else [before["default_surface"]]
            changed = [surface_id if identity in ("INERT", "ADIABATIC") or
                       (identity == "null" and before["default_surface"] in ("INERT", "ADIABATIC"))
                       else identity for identity in identities]
            if changed == identities:
                continue
            if selector and any(entry["index"] for entry in record["fields"][selector]):
                continue
            if not all(isinstance(value, str) for value in changed):
                continue
            value = ",".join("'" + identity.replace("'", "''") + "'" for identity in changed)
            replacement_fields = {selector: value} if selector else {}
            extra = [] if selector else ["SURF_ID=" + value]
            replacements.append((record["start"], record["end"], rewrite(record, set(), replacement_fields, extra)))
            need_proxy_material = need_proxy_surface = True
            note(record, None, selector or "SURF_ID", identities, changed,
                 "Replace fixed-temperature/adiabatic faces with finite UNKNOWN conduction proxy; other faces preserved")
    newline = "\r\n" if "\r\n" in text else "\n"
    if need_proxy_material:
        additions.extend(["! Automatic thermal correction: actual material is unresolved; conductive proxy is an explicit assumption.",
                          "! Proxy source: " + str(proxy.get("source_url", profile.get("source_url", ""))),
                          "&MATL ID='" + material_id + "', " + ", ".join(proxy_fields) + " /"])
    if need_proxy_surface:
        additions.append("&SURF ID='" + surface_id + "', MATL_ID='" + material_id + "', THICKNESS=" +
                         materials._fmt(thickness) + ", BACKING='VOID' /")
    for start, end, replacement in sorted(replacements, reverse=True):
        text = text[:start] + replacement + text[end:]
    if additions:
        # FDS ignores records after TAIL, so insert the new material before it.
        tail = next((start for name, start, _, _ in materials._records(text) if name == "TAIL"), len(text))
        text = text[:tail] + newline.join(additions) + newline + text[tail:]
    candidate = text.encode("utf-8")
    # Validate the complete candidate before atomically replacing the supplied
    # copy. An unsupported field leaves that file byte-for-byte unchanged.
    with tempfile.TemporaryDirectory(prefix="fds-thermal-") as temporary:
        check_path = Path(temporary) / "candidate.fds"
        check_path.write_bytes(candidate)
        after = require(check_path)
    materials._atomic_write(path, candidate)
    after["path"] = str(path)
    return {"ok": True, "path": str(path), "changed": candidate != data, "changes": changes,
            "before_sha256": before["sha256"], "after_sha256": after["sha256"], "audit": after}


def main():
    parser = argparse.ArgumentParser(description="Read-only audit: conducting materials, no forced zero convection/adiabatic boundaries")
    parser.add_argument("input", type=Path)
    parser.add_argument("--repair", action="store_true", help="Repair this explicitly supplied copy, recording all changes")
    args = parser.parse_args()
    report = repair(args.input) if args.repair else audit(args.input)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())

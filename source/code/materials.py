"""Apply sourced reference materials to Cartesian FDS solids or 1-D surfaces.

This is a material assignment step, not material recognition.  It never changes
geometry, simulation time, display colours, or adds an ignition source. Unknown
construction stays a flow obstacle without an assigned solid material. Reference
layers and explicitly confirmed bulk solids are kept separate.
Only the Python standard library is required (Windows and WSL).
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "materials.json"
USER_MATERIALS = DEFAULT_CONFIG.with_name("user_materials.json")
BEGIN = "! BEGIN POINTCLOUD MATERIAL PRESETS v1"
END = "! END POINTCLOUD MATERIAL PRESETS v1"
MODES = ("thermal", "reference_fire")
HEAT_MODELS = ("surface1d", "ht3d")
CABINET_KINDS = frozenset({"cabinet", "bookcase", "storage"})
CABINET_TYPES = frozenset({"unknown", "bookcase", "storage_cabinet", "electrical_cabinet", "server_rack"})
CABINET_MATERIAL_CHOICES = frozenset({"auto", "STEEL", "ALUMINUM", "PINE", "MDF", "PLYWOOD", "UNKNOWN"})
METAL_CABINET_TYPES = frozenset({"electrical_cabinet", "server_rack"})
THERMAL_PROPERTY_FIELDS = {
    "density": "DENSITY",
    "specific_heat": "SPECIFIC_HEAT",
    "conductivity": "CONDUCTIVITY",
    "emissivity": "EMISSIVITY",
}
LEG_ROLES = frozenset({"leg", "support", "assumed_corner_leg", "assumed_central_support", "table_support", "chair_leg"})
THERMAL_CATEGORIES = {
    "wall": "墙面", "floor": "地面", "ceiling": "天花板", "column": "柱子", "beam": "梁",
    "door": "门", "window": "窗", "table": "桌子 · 桌面", "table_support": "桌子 · 支撑",
    "chair": "椅子 · 座面和靠背", "chair_leg": "椅子 · 椅脚", "sofa": "沙发 · 座面和靠背",
    "sofa_frame": "沙发 · 底座和框架", "bed": "床", "cabinet": "柜子", "electrical_cabinet": "配电柜",
    "server_rack": "机柜", "bookcase": "书架", "computer": "电脑", "equipment": "设备", "board": "板面",
    "support": "支架", "platform": "平台", "clutter": "杂物", "object": "其他物体",
}


def thermal_category(obst_id, box, owner_kinds):
    kind = re.sub(r"_\d+$", "", obst_id).lower()
    kind = {"desk": "table", "stool": "chair", "storage": "cabinet", "panel": "board"}.get(kind, kind)
    role = box.get("role", "") or ""
    if kind == "chair" and role in LEG_ROLES:
        return "chair_leg"
    if kind == "sofa" and any(part in role for part in ("base", "frame", "leg", "support")):
        return "sofa_frame"
    desktop_owner = owner_kinds.get(box.get("object_id")) in {"table", "desk", "station"}
    if kind in {"table", "platform", "support"} and role in LEG_ROLES and (kind == "table" or desktop_owner):
        return "table_support"
    if kind == "platform" and (desktop_owner or role == "observed_tabletop"):
        return "table"
    if kind in CABINET_KINDS and box.get("cabinet_type_source") in {"confirmed", "predicted_class"}:
        if box.get("cabinet_type") in METAL_CABINET_TYPES:
            return box["cabinet_type"]
    return kind if kind in THERMAL_CATEGORIES else "object"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _safe_destination(path):
    path = Path(path).resolve()
    # Check actual components, so _神经网络2 is allowed and _神经网络 is not.
    if any(part.casefold() == "_神经网络" for part in path.parts):
        raise ValueError("The original _神经网络 project is protected from writes")
    return path


def _fds_path(path, must_exist=False, writing=True):
    path = _safe_destination(path) if writing else Path(path).resolve()
    if path.suffix.lower() != ".fds":
        raise ValueError("FDS input/output paths must end in .fds: " + str(path))
    if must_exist and not path.is_file():
        raise ValueError("Input FDS file does not exist: " + str(path))
    if path.exists() and not path.is_file():
        raise ValueError("Expected a file path: " + str(path))
    return path


def _same_file(left, right):
    left, right = Path(left).resolve(), Path(right).resolve()
    return left == right or (left.exists() and right.exists() and os.path.samefile(left, right))


def _atomic_write(path, data):
    path = _safe_destination(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _without_comments(text):
    """Blank comments but preserve offsets and quoted ! characters."""
    result = list(text)
    quote = None
    i = 0
    while i < len(text):
        char = text[i]
        if quote:
            if char == quote:
                if i + 1 < len(text) and text[i + 1] == quote:
                    i += 2
                    continue
                quote = None
        elif char in "\"'":
            quote = char
        elif char == "!":
            while i < len(text) and text[i] not in "\r\n":
                result[i] = " "
                i += 1
            continue
        i += 1
    return "".join(result)


def _records(text):
    """Yield namelists with original offsets; slash inside quotes is harmless."""
    clean = _without_comments(text)
    i = 0
    while i < len(clean):
        if clean[i] != "&":
            i += 1
            continue
        match = re.match(r"&([A-Za-z][A-Za-z0-9_]*)\b", clean[i:])
        if not match:
            i += 1
            continue
        start = i
        name = match.group(1).upper()
        i += match.end()
        quote = None
        while i < len(clean):
            char = clean[i]
            if quote:
                if char == quote:
                    if i + 1 < len(clean) and clean[i + 1] == quote:
                        i += 2
                        continue
                    quote = None
            elif char in "\"'":
                quote = char
            elif char == "/":
                i += 1
                yield name, start, i, clean[start:i]
                break
            i += 1
        else:
            raise ValueError("Unterminated FDS namelist: " + name)


def _string_field(block, key):
    pattern = r"(?<![A-Za-z0-9_])" + re.escape(key) + r"\s*=\s*('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")"
    match = re.search(pattern, block, re.I)
    if not match:
        return None, None
    raw = match.group(1)
    return raw[1:-1].replace(raw[0] * 2, raw[0]), match.span(1)


def _coords(block):
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
    match = re.search(r"\bXB\s*=\s*(" + number + r"(?:\s*,\s*" + number + r"){5})", block, re.I)
    if not match:
        raise ValueError("Every material-assigned OBST must have an explicit six-coordinate XB")
    return [float(value.strip().replace("D", "e").replace("d", "e")) for value in match.group(1).split(",")]


def _surface_field(block):
    quoted = r"(?:'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")"
    pattern = r"\b(SURF_ID6|SURF_IDS|SURF_ID)\s*=\s*(" + quoted + r"(?:\s*,\s*" + quoted + r")*)"
    matches = list(re.finditer(pattern, block, re.I))
    if len(matches) > 1:
        raise ValueError("Multiple surface assignments on one OBST are not supported")
    if not matches:
        if re.search(r"\bSURF_ID(?:S|6)?\s*=", block, re.I):
            raise ValueError("Malformed surface assignment")
        return None, [], None
    match = matches[0]
    values = [v[1:-1].replace(v[0] * 2, v[0]) for v in re.findall(quoted, match.group(2))]
    return match.group(1).upper(), values, match.span()


def _number(value, field, positive=False):
    if isinstance(value, bool):
        raise ValueError(field + " must be numeric")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(field + " must be numeric") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(field + " must be finite" + (" and positive" if positive else ""))
    return result


def _fmt(value):
    return format(float(value), ".12g")


def _id(value):
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", str(value)):
        raise ValueError("Preset IDs must contain ASCII letters, numbers and underscores: " + str(value))
    return str(value)


def _geometry_data(geometry):
    if isinstance(geometry, (str, os.PathLike)):
        geometry = json.loads(Path(geometry).read_text(encoding="utf-8-sig"))
    geometry = geometry or {}
    return geometry.get("geometry", geometry)


def _geometry_boxes(geometry):
    return _geometry_data(geometry).get("boxes")


def _thermal_policy(configuration):
    """Normalize a private copy to this project's conductive/automatic policy.

    Only explicit boundary overrides with a defined replacement are repaired.
    Material properties and unknown backing names still require valid input.
    """
    effective = copy.deepcopy(configuration)
    fixes = []
    for profile_id, profile in effective.get("profiles", {}).items():
        if str(profile.get("backing", "VOID")).strip().upper() == "INSULATED":
            previous = profile["backing"]
            profile["backing"] = "VOID"
            fixes.append({"profile": profile_id, "field": "backing", "before": previous,
                          "after": "VOID", "action": "replace_insulated_backing"})
        if profile.get("adiabatic") is True:
            previous = profile.pop("adiabatic")
            fixes.append({"profile": profile_id, "field": "adiabatic", "before": previous,
                          "after": None, "action": "remove_adiabatic_override"})
        if "heat_transfer_coefficient" in profile:
            previous = profile.pop("heat_transfer_coefficient")
            fixes.append({"profile": profile_id, "field": "heat_transfer_coefficient", "before": previous,
                          "after": None, "action": "restore_fds_automatic_convection"})
    return effective, fixes


def _combustion_data_status(profile, spec, config, unresolved):
    """Report data availability separately from whether this run enables fire."""
    if unresolved:
        return "unresolved"
    fire_profile = config.get("mode_overrides", {}).get("reference_fire", {}).get(profile, profile)
    candidates = (spec, config.get("profiles", {}).get(fire_profile, {}))
    for candidate in candidates:
        # Actual generation validates RAMP numbers and ignition parameters. Here
        # an absent curve must not be reported as a usable fire-data preset.
        if (candidate.get("hrrpua") is not None
                and candidate.get("ignition_temperature") is not None
                and len(candidate.get("ramp") or []) >= 2):
            return "available_reference_curve"
    if spec.get("combustible") is True:
        return "thermal_only_no_fire_data"
    if spec.get("combustible") is False:
        return "noncombustible_reference"
    return "thermal_only_combustibility_unassessed"


def _manual_properties(value, obst_id):
    properties = value.get("thermal_properties", {})
    if not isinstance(properties, dict) or properties.keys() - THERMAL_PROPERTY_FIELDS.keys():
        raise ValueError("物性参数仅支持密度、比热、导热系数和发射率：" + obst_id)
    checked = {key: _number(number, f"{obst_id}.{key}", True) for key, number in properties.items()}
    if checked.get("emissivity", 1) > 1:
        raise ValueError("发射率须大于 0 且不大于 1：" + obst_id)
    return checked


def user_material_entry(data, kinetics=None):
    name = data.get("name") if isinstance(data, dict) else None
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 80 or any(not c.isprintable() for c in name):
        raise ValueError("材料名称须为 1 至 80 个可显示字符。")
    properties = _manual_properties({"thermal_properties": data.get("properties")}, name)
    if properties.keys() != THERMAL_PROPERTY_FIELDS.keys():
        raise ValueError("请填写密度、比热容、导热系数和发射率。")
    depth = data.get("default_thickness_m")
    if depth is not None:
        depth = _number(depth, "1D 热学层厚度", True)
    entry = {"name": name.strip(), "properties": properties, "default_thickness_m": depth, **(kinetics or {})}
    identity = "USER_" + _sha(json.dumps(entry, ensure_ascii=False, sort_keys=True).encode("utf-8"))[:12].upper()
    return {"id": identity, **entry}


def read_user_materials(path=USER_MATERIALS):
    if not path.is_file():
        return {}
    catalog = json.loads(path.read_bytes())
    if not isinstance(catalog, dict) or catalog.get("version") != 1 or not isinstance(catalog.get("materials"), dict):
        raise ValueError("自定义材料库格式无效。")
    return catalog["materials"]


def save_user_material(entry, path=USER_MATERIALS):
    catalog = read_user_materials(path)
    identity = entry["id"]
    if any(key != identity and row["name"].casefold() == entry["name"].casefold() for key, row in catalog.items()):
        raise ValueError("已有同名自定义材料，请给新材料换一个名称。")
    catalog[identity] = entry
    _atomic_write(path, (json.dumps({"version": 1, "materials": catalog}, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def with_user_materials(config, path=USER_MATERIALS):
    catalog = read_user_materials(path)
    if not catalog:
        return config
    settings = copy.deepcopy(config) if isinstance(config, dict) else json.loads(Path(config).read_bytes())
    for identity, entry in catalog.items():
        if not re.fullmatch(r"USER_[A-F0-9]{12}", identity) or identity in settings["materials"]:
            raise ValueError("自定义材料 ID 无效或已被使用：" + identity)
        settings["materials"][identity] = {"name": entry["name"], "user_defined": True,
            "source_url": "User-defined material properties",
            **entry["properties"], **{key: entry[key] for key in ("pyrolysis_reference", "pyrolysis_parameters") if key in entry}}
        if entry.get("default_thickness_m") is not None:
            settings["profiles"][identity] = {"material": identity, "thickness": entry["default_thickness_m"]}
    return settings


def _material_choices(config):
    profiles = config["profiles"]
    thicknesses = {}
    for profile in profiles.values():
        if profile.get("material") and "thickness" in profile and not profile.get("hrrpua"):
            thicknesses.setdefault(profile["material"], profile["thickness"])
    return [
        {"id": key, "name": item.get("name", key),
         "properties": {name: item[name] for name in THERMAL_PROPERTY_FIELDS if name in item},
         "default_thickness_m": profiles.get(key, {}).get("thickness", thicknesses.get(key)),
         **{field: item[field] for field in ("user_defined", "pyrolysis_reference", "pyrolysis_parameters") if field in item}}
        for key, item in config["materials"].items()
        if key != "UNKNOWN" and not item.get("reference_material_id")
    ]


def _thermal_override(value, obst_id, config, heat_model, mode):
    if not isinstance(value, dict):
        raise ValueError("Invalid thermal specification for " + obst_id)
    kind = value.get("construction")
    properties = _manual_properties(value, obst_id)
    if kind == "unknown":
        if properties:
            raise ValueError("请先为物块开启导热，再填写材料参数：" + obst_id)
        return "UNKNOWN", "unmodeled", kind
    if kind not in {"thin", "solid"}:
        raise ValueError("Thermal construction must be thin, solid or unknown for " + obst_id)
    if kind == "solid" and (value.get("confirmed_solid") is not True or heat_model != "ht3d"):
        raise ValueError("HT3D requires explicit solid confirmation and the HT3D mode for " + obst_id)
    if kind == "solid" and value.get("thickness_m") is not None:
        raise ValueError("A confirmed solid uses its volume without a surface layer thickness: " + obst_id)
    material = value.get("material")
    base = value.get("profile")
    if base is not None and (not isinstance(base, str) or base == "UNKNOWN" or base not in config["profiles"]):
        raise ValueError("Unknown thermal profile for " + obst_id)
    if base is not None and material is None:
        material = config["profiles"][base].get("material")
    if not isinstance(material, str) or material == "UNKNOWN" or material not in config["materials"]:
        raise ValueError("Choose an explicit reference material for " + obst_id)
    if base is not None and config["profiles"][base].get("material") != material:
        raise ValueError("Thermal profile and material do not match for " + obst_id)
    base = base or material
    if properties:
        signature = _sha(json.dumps(properties, sort_keys=True).encode("ascii"))[:12]
        identity = f"{material}_U{signature}"
        config["materials"][identity] = {
            **config["materials"][material], **properties,
            "reference_material_id": material, "manual_thermal_properties": properties,
        }
        material = identity
    if kind == "solid":
        # Prescribed fire belongs to a separate boundary, not an HT3D surface.
        profile = _id(material) + "_HT3D"
        config["profiles"][profile] = {"material": material}
        return profile, "ht3d", kind
    thickness = _number(value.get("thickness_m"), obst_id + ".thickness_m", True)
    curve = config.get("mode_overrides", {}).get(mode, {}).get(base, base)
    signature_input = _fmt(thickness) + (":" + material if properties else "")
    signature = _sha(signature_input.encode("ascii"))[:12]
    profile = _id(curve) + "_T" + signature
    spec = {**config["profiles"].get(curve, {}), "material": material, "thickness": thickness}
    if spec.get("hrrpua") is not None:
        original_side = spec.get("thermal_profile")
        if not isinstance(original_side, str) or original_side not in config["profiles"]:
            raise ValueError("Burning profile " + curve + " requires an explicit valid thermal_profile")
        side = _id(original_side) + "_T" + signature
        spec["thermal_profile"] = side
        config["profiles"][side] = {**config["profiles"][original_side], "thickness": thickness}
        if properties:
            config["profiles"][side]["material"] = material
    config["profiles"][profile] = spec
    return profile, "surface1d", kind


def _assignment(obst_id, xb, index, boxes, config, mode, heat_model, solid_cell, thermal_overrides):
    # Kind is generated by the existing writer, not inferred from appearance.
    kind = re.sub(r"_\d+$", "", obst_id).lower()
    role = None
    metadata_used = False
    cabinet = {}
    explicit = None
    if boxes is not None:
        if index >= len(boxes):
            raise ValueError("Geometry metadata has fewer boxes than the FDS deck")
        box = boxes[index]
        if len(box.get("xb", [])) != 6 or any(abs(float(a) - b) > 1.1e-5 for a, b in zip(box["xb"], xb)):
            raise ValueError("Geometry metadata XB does not match OBST " + obst_id)
        if str(box.get("kind", kind)).lower() != kind:
            raise ValueError("Geometry metadata kind does not match OBST " + obst_id)
        role = box.get("role")
        metadata_used = True
        explicit = box.get("thermal")
        if kind in CABINET_KINDS:
            cabinet_type = box.get("cabinet_type", "unknown")
            material_choice = box.get("cabinet_material_profile", "auto")
            if (not isinstance(cabinet_type, str) or cabinet_type not in CABINET_TYPES
                    or not isinstance(material_choice, str) or material_choice not in CABINET_MATERIAL_CHOICES):
                raise ValueError("Invalid cabinet type or material for " + obst_id)
            cabinet = {"cabinet_type": cabinet_type,
                       "cabinet_type_source": box.get("cabinet_type_source", "unresolved"),
                       "cabinet_material_choice": material_choice}
    profile = config.get("objects", {}).get(kind, "UNKNOWN")
    reason = "semantic-class reference assumption" if profile != "UNKNOWN" else "material not identified"
    # A geometric support role alone does not confirm material or construction.
    if role in LEG_ROLES and kind in {"table", "platform", "chair"}:
        part_key = "chair_leg" if kind == "chair" else "table_leg"
        profile = config.get("parts", {}).get(part_key, "UNKNOWN")
        reason = "explicit furniture part; configuration parts." + part_key
    # An independent support uses objects.support. Observed tabletops retain
    # objects.table/platform; neither editable mapping is silently overridden.
    missing_parts = boxes is None and kind in config.get("require_part_metadata", [])
    if missing_parts:
        profile = "UNKNOWN"
        reason = "missing part metadata: material assignment requires matching geometry boxes for " + kind
    if cabinet:
        material_choice = cabinet["cabinet_material_choice"]
        if material_choice != "auto":
            profile = material_choice
            reason = "explicit object material review"
    override = config.get("overrides", {}).get(obst_id)
    if override is not None:
        if isinstance(override, dict):
            profile = override.get("profile", profile)
            explicit = override if "construction" in override else override.get("thermal", explicit)
        else:
            profile = override
        reason = "explicit configuration override"
    if not missing_parts or override is not None:
        profile = config.get("mode_overrides", {}).get(mode, {}).get(profile, profile)
    explicit = thermal_overrides.get(obst_id, explicit)
    use_model, construction = "surface1d", "reference_layer"
    if heat_model == "geometry_only":
        profile, use_model, construction = "UNKNOWN", "unmodeled", "unknown"
        reason = "geometry-only export"
    elif explicit is not None or obst_id in thermal_overrides:
        profile, use_model, construction = _thermal_override(explicit, obst_id, config, heat_model, mode)
        reason = "explicit thermal construction and reference material" if use_model != "unmodeled" else "construction explicitly left unknown"
    if profile not in config["profiles"]:
        raise ValueError("Unknown profile " + str(profile) + " for " + obst_id)
    spec = config["profiles"][profile]
    material = spec.get("material")
    unresolved = profile == "UNKNOWN" or material in (None, "UNKNOWN")
    if unresolved:
        material, use_model, construction = None, "unmodeled", "unknown"
    elif material not in config["materials"]:
        raise ValueError("Profile " + profile + " requires an existing reference material")
    combustion_data_status = _combustion_data_status(profile, spec, config, unresolved)
    combustion = bool(not unresolved and mode == "reference_fire" and spec.get("hrrpua") is not None)
    side_profile = None
    burning_faces = None
    burning_area = 0.0
    surface = "INERT" if unresolved else "SUR_" + _id(profile)
    surface_ids = None
    if combustion:
        side_profile = spec.get("thermal_profile")
        if not isinstance(side_profile, str) or side_profile not in config["profiles"]:
            raise ValueError("Burning profile " + profile + " requires an explicit valid thermal_profile")
        thermal = config["profiles"][side_profile]
        if thermal.get("hrrpua") is not None or thermal.get("material") in (None, "UNKNOWN"):
            raise ValueError("thermal_profile must define a known conductive material without prescribed burning")
        # Combustible furniture defaults to all six faces, each with its own
        # temperature trigger. Explicit partial-face research profiles remain
        # configurable; solid-solid contact faces have no gas boundary to burn.
        burning_faces = spec.get("burning_faces", "all")
        if burning_faces not in ("top", "top_sides", "all"):
            raise ValueError("burning_faces must be top, top_sides, or all for " + profile)
        thermal_surface = "SUR_" + _id(side_profile)
        surface_ids = [surface, thermal_surface, thermal_surface]
        dx, dy, dz = xb[1] - xb[0], xb[3] - xb[2], xb[5] - xb[4]
        burning_area = dx * dy
        if burning_faces in ("top_sides", "all"):
            surface_ids[1] = surface
            burning_area += 2 * dz * (dx + dy)
        if burning_faces == "all":
            surface_ids[2] = surface
            burning_area += dx * dy
    dimensions = [xb[i + 1] - xb[i] for i in (0, 2, 4)]
    if any(not math.isfinite(length) or length < 0 for length in dimensions) or dimensions.count(0) > 1:
        raise ValueError("Invalid geometry dimensions for " + obst_id)
    if use_model == "ht3d" and 0 in dimensions:
        raise ValueError("A zero-thickness OBST cannot represent a confirmed HT3D volume: " + obst_id)
    volume = math.prod(dimensions)
    thickness = _number(spec.get("thickness"), profile + ".thickness", True) if use_model == "surface1d" else None
    material_spec = config["materials"].get(material, {})
    properties = {key: material_spec[key] for key in THERMAL_PROPERTY_FIELDS if key in material_spec}
    manual = material_spec.get("manual_thermal_properties", {})
    density = _number(properties["density"], material + ".density", True) if material else None
    thermal_volume, mass_basis = None, "unknown"
    if use_model == "ht3d":
        thermal_volume, mass_basis = volume, "confirmed_solid_envelope"
    elif thickness is not None:
        thermal_volume = thickness * max(dimensions[0] * dimensions[1], dimensions[0] * dimensions[2], dimensions[1] * dimensions[2])
        mass_basis = "one_major_face_reference_layer"
    return {"id": obst_id, "kind": kind, "role": role, "metadata_used": metadata_used, **cabinet,
            "xb": xb, "profile": profile, "material": material,
            "reference_material_id": material_spec.get("reference_material_id", material),
            "thermal_properties": properties, "manual_thermal_properties": manual,
            "material_parameter_source": "manual" if manual else ("preset" if material else None),
            "surface": surface, "surface_ids": surface_ids,
            "side_profile": side_profile if combustion else None,
            "status": "unresolved" if unresolved else "reference_assumption",
            "thermal_proxy": False, "conduction_enabled": not unresolved,
            "construction": construction, "confirmed_solid": use_model == "ht3d",
            "heat_model": use_model, "filled_bulk_assumption": use_model == "ht3d",
            "solid_cell_m": solid_cell if use_model == "ht3d" else None,
            "geometry_dimensions_m": dimensions, "geometry_volume_m3": volume,
            "thermal_volume_m3": thermal_volume, "density_kg_m3": density,
            "estimated_mass_kg": density * thermal_volume if thermal_volume is not None else None,
            "mass_basis": mass_basis,
            "reason": reason, "combustible": None if unresolved else spec.get("combustible"),
            "combustion_data_status": combustion_data_status,
            "combustion_enabled": combustion, "burning_faces": burning_faces,
            "nominal_burning_area_m2": burning_area,
            "thermal_thickness_m": thickness, "backing": spec.get("backing", "VOID") if thickness is not None else None,
            "source_url": (spec.get("source_url") or config["materials"][material].get("source_url")) if material else None,
            "assumptions": spec.get("assumptions", [])}


def _render(config, profiles, mode, config_hash, newline, heat_model="surface1d", solid_cell=None):
    lines = [BEGIN, "! Reference material properties and thicknesses; not measurements of this room.",
             "! Assignment uses semantic/part rules, not AI material recognition.",
             "! Unknown construction uses the fixed-ambient INERT boundary without a material mass.",
             "! Only explicitly confirmed solids use HT3D. THICKNESS is an independent 1-D layer depth.",
             "! No initial fire/ignition source is inserted; geometry and simulation time are unchanged.",
             "! Fire-mode faces follow each profile: top, top_sides, or all; other faces are conductive.",
             "! mode=" + mode + "; heat_model=" + heat_model + "; config_sha256=" + config_hash]
    used_materials = sorted({config["profiles"][p]["material"] for p in profiles})
    for material_id in used_materials:
        material = config["materials"][material_id]
        fields = ["ID='MAT_" + _id(material_id) + "'"]
        for json_key, fds_key in THERMAL_PROPERTY_FIELDS.items():
            if json_key == "emissivity":
                continue
            fields.append(fds_key + "=" + _fmt(_number(material[json_key], material_id + "." + json_key, True)))
        emissivity = _number(material["emissivity"], material_id + ".emissivity")
        if not 0 < emissivity <= 1:
            raise ValueError("Emissivity must lie in (0,1]")
        fields.append("EMISSIVITY=" + _fmt(emissivity))
        if mode == "reference_fire" and material.get("heat_of_combustion") is not None:
            # Material HOC scales the reported solid mass-loss rate relative to
            # the surrogate gas. It does not add a solid pyrolysis reaction.
            fields.append("HEAT_OF_COMBUSTION=" + _fmt(_number(
                material["heat_of_combustion"], material_id + ".heat_of_combustion", True)))
        note = "; user-set " + ", ".join(material["manual_thermal_properties"]) if material.get("manual_thermal_properties") else ""
        lines.append("! " + material_id + " source: " + str(material.get("source_url", "")) + note)
        lines.append("&MATL " + ", ".join(fields) + " /")
    burning = False
    for profile_id in sorted(profiles):
        profile = config["profiles"][profile_id]
        backing = str(profile.get("backing", "VOID")).upper()
        if backing not in {"EXPOSED", "VOID"}:
            raise ValueError("Material presets require non-insulated BACKING='VOID' or 'EXPOSED': " + backing)
        if profile.get("adiabatic"):
            raise ValueError("Adiabatic material profiles are not allowed: " + profile_id)
        if profile.get("heat_transfer_coefficient") is not None:
            raise ValueError("Presets use FDS automatic convection; remove heat_transfer_coefficient from " + profile_id)
        fields = ["ID='SUR_" + _id(profile_id) + "'", "MATL_ID='MAT_" + _id(profile["material"]) + "'"]
        if profiles[profile_id] == "ht3d":
            # This is a solid boundary, with the material attached to the OBST.
            fields = [fields[0], "HT3D=.TRUE.", "EMISSIVITY=" + _fmt(config["materials"][profile["material"]]["emissivity"])]
            if solid_cell is not None:
                fields.append("CELL_SIZE=" + _fmt(solid_cell))
        else:
            fields += ["THICKNESS=" + _fmt(_number(profile["thickness"], profile_id + ".thickness", True)), "BACKING='" + backing + "'"]
        if mode == "reference_fire" and profile.get("hrrpua") is not None:
            burning = True
            ignition = _number(profile["ignition_temperature"], profile_id + ".ignition_temperature")
            hrrpua = _number(profile["hrrpua"], profile_id + ".hrrpua", True)
            ramp = profile.get("ramp", [])
            if len(ramp) < 2:
                raise ValueError("Burning profiles require at least two RAMP points")
            previous = -math.inf
            for time, factor in ramp:
                time, factor = _number(time, "RAMP time"), _number(factor, "RAMP factor")
                if time < 0 or time <= previous or factor < 0:
                    raise ValueError("RAMP times must increase from >=0; factors must be nonnegative")
                previous = time
            if float(ramp[-1][1]) != 0:
                raise ValueError("RAMP must explicitly end at zero")
            fields += ["IGNITION_TEMPERATURE=" + _fmt(ignition), "HRRPUA=" + _fmt(hrrpua), "RAMP_Q='RMP_" + _id(profile_id) + "'", "BURN_AWAY=.FALSE."]
            lines.append("! Prescribed HRR approximation; ignition temperature is an explicit assumption.")
            lines.append("! RAMP time is relative to each surface cell ignition; no char/depletion prediction.")
        lines.append("&SURF " + ", ".join(fields) + " /")
        if mode == "reference_fire" and profile.get("hrrpua") is not None:
            lines.extend("&RAMP ID='RMP_" + profile_id + "', T=" + _fmt(t) + ", F=" + _fmt(f) + " /" for t, f in profile["ramp"])
    if burning:
        reaction = config.get("reaction")
        if not reaction or not reaction.get("source_url"):
            raise ValueError("reference_fire requires a sourced reaction configuration")
        fuel = str(reaction["fuel"])
        if not re.fullmatch(r"[A-Za-z0-9 _-]+", fuel):
            raise ValueError("Invalid reaction fuel")
        fields = ["ID='REAC_PRESET'", "FUEL='" + fuel + "'"]
        for key in ("heat_of_combustion", "soot_yield", "co_yield"):
            if key in reaction and reaction[key] is not None:
                value = _number(reaction[key], "reaction." + key)
                if value < 0 or (key == "heat_of_combustion" and value == 0):
                    raise ValueError("Invalid reaction parameter: " + key)
                fields.append(key.upper() + "=" + _fmt(value))
        lines.append("! Reaction source: " + str(reaction["source_url"]))
        lines.append("&REAC " + ", ".join(fields) + " /")
    lines.append(END)
    return newline.join(lines) + newline, burning


def _prepare(path, config, mode, geometry, heat_model, solid_cell, thermal_overrides, thermal_category_overrides):
    path = _fds_path(path, must_exist=True, writing=False)
    if mode not in MODES:
        raise ValueError("Unknown material mode: " + str(mode))
    if heat_model not in (*HEAT_MODELS, "geometry_only"):
        raise ValueError("Unknown heat model: " + str(heat_model))
    if thermal_overrides is None:
        thermal_overrides = {}
    if not isinstance(thermal_overrides, dict) or any(not isinstance(key, str) for key in thermal_overrides):
        raise ValueError("Thermal overrides must map OBST IDs to construction settings")
    if thermal_category_overrides is None:
        thermal_category_overrides = {}
    if not isinstance(thermal_category_overrides, dict) or any(
            key not in THERMAL_CATEGORIES or not isinstance(value, dict) for key, value in thermal_category_overrides.items()):
        raise ValueError("请选择已知的热学类别并填写构造设置。")
    if heat_model == "geometry_only" and any(
            not isinstance(row, dict) or row.get("construction") != "unknown"
            for row in (*thermal_overrides.values(), *thermal_category_overrides.values())):
        raise ValueError("Conductive overrides require a material export mode")
    if solid_cell is not None:
        solid_cell = _number(solid_cell, "solid_cell", True)
        if heat_model != "ht3d":
            raise ValueError("solid_cell applies only to HT3D")
    if isinstance(config, dict):
        configuration = config
        config_bytes = json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
        config_path = None
    else:
        config_path = str(Path(config).resolve())
        config_bytes = Path(config).read_bytes()
        configuration = json.loads(config_bytes.decode("utf-8-sig"))
    if configuration.get("schema_version") != 1:
        raise ValueError("Unsupported material configuration schema_version")
    configuration, thermal_policy_fixes = _thermal_policy(configuration)
    input_config_hash = _sha(config_bytes)
    # Retain original bytes/hash when there is nothing to normalize. This keeps
    # existing correct decks byte-identical, including their provenance header.
    effective_config_bytes = (json.dumps(configuration, sort_keys=True, ensure_ascii=False).encode("utf-8")
                              if thermal_policy_fixes else config_bytes)
    effective_config_hash = _sha(effective_config_bytes)
    source_bytes = path.read_bytes()
    original = source_bytes.decode("utf-8-sig")
    newline = "\r\n" if "\r\n" in original else "\n"
    if original.count(BEGIN) != original.count(END) or original.count(BEGIN) > 1:
        raise ValueError("Malformed managed material block")
    owned_surfaces = set()
    owned_materials = set()
    if BEGIN in original:
        a, b = original.index(BEGIN), original.index(END) + len(END)
        if b < len(original) and original[b:b + len(newline)] == newline:
            b += len(newline)
        for name, _, _, block in _records(original[a:b]):
            if name == "SURF":
                owned_surfaces.add(_string_field(block, "ID")[0])
            elif name == "MATL":
                owned_materials.add(_string_field(block, "ID")[0])
        text = original[:a] + original[b:]
    else:
        text = original
    # Replace only known obsolete exporter commentary, not user physics input.
    obsolete = ("! Geometry-only initialization: no fire, combustion, HVAC, or measured materials.",
                "! Runnable inert ambient geometry case: no fire, combustion, HVAC, or measured materials.",
                "! Built-in INERT surfaces are placeholders; semantic classes are only display colors.")
    text = "".join(line for line in text.splitlines(keepends=True) if line.strip() not in obsolete)
    geometry = _geometry_data(geometry)
    boxes = geometry.get("boxes")
    owner_kinds = {obj.get("object_id"): obj.get("kind") for row in ("template_objects", "element_objects")
                   for obj in geometry.get(row, []) if obj.get("object_id")}
    categories = {key: [] for key in THERMAL_CATEGORIES}
    effective = dict(thermal_overrides)
    assignments, replacements, ids = [], [], set()
    records = list(_records(text))
    for name, start, end, clean in records:
        if name != "OBST":
            continue
        obst_id, _ = _string_field(clean, "ID")
        if not obst_id or obst_id in ids:
            raise ValueError("Every OBST needs a unique ID for material assignment")
        ids.add(obst_id)
        old_key, old_surfaces, span = _surface_field(clean)
        if old_key == "SURF_ID6" or (old_key == "SURF_IDS" and not all(v in owned_surfaces for v in old_surfaces)):
            raise ValueError("Existing per-face surface assignment is protected: " + obst_id)
        if any(v != "INERT" and v not in owned_surfaces for v in old_surfaces):
            raise ValueError("Existing custom surface is protected: " + obst_id + " -> " + str(old_surfaces))
        index = len(assignments)
        box = boxes[index] if boxes is not None and index < len(boxes) else {}
        category = thermal_category(obst_id, box, owner_kinds)
        categories[category].append(obst_id)
        if category in thermal_category_overrides and obst_id not in effective:
            effective[obst_id] = thermal_category_overrides[category]
        assignment = _assignment(obst_id, _coords(clean), len(assignments), boxes, configuration, mode,
                                 heat_model, solid_cell, effective)
        assignment.update(category_id=category, category_label=THERMAL_CATEGORIES[category],
                          category_source=("individual" if obst_id in thermal_overrides else
                                           "category" if category in thermal_category_overrides else "preset"))
        assignment["previous_surface"] = old_surfaces or ["INERT"]
        assignments.append(assignment)
        replacement = ("SURF_IDS=" + ",".join("'" + v + "'" for v in assignment["surface_ids"])) if assignment["surface_ids"] else "SURF_ID='" + assignment["surface"] + "'"
        # Work on this OBST only; never rewrite geometry coordinates or colors.
        rewritten = text[start:end]
        if span:
            rewritten = rewritten[:span[0]] + replacement + rewritten[span[1]:]
        else:
            separator = " " if rewritten[:-1].rstrip().endswith(",") else ", "
            rewritten = rewritten[:-1] + separator + replacement + " /"
        bulk_clean = _without_comments(rewritten)
        bulk_fields = list(re.finditer(r"\bMATL_ID\s*(\([^)]*\))?\s*=", bulk_clean, re.I))
        bulk_id, bulk_span = _string_field(bulk_clean, "MATL_ID")
        if bulk_fields and (len(bulk_fields) != 1 or bulk_fields[0].group(1) or bulk_span is None
                            or re.match(r"\s*,\s*['\"]", bulk_clean[bulk_span[1]:])):
            raise ValueError("Existing custom bulk material assignment is protected: " + obst_id)
        if bulk_id is not None and bulk_id not in owned_materials:
            raise ValueError("Existing custom bulk material is protected: " + obst_id)
        if assignment["heat_model"] == "ht3d":
            value = "'MAT_" + _id(assignment["material"]) + "'"
            if bulk_span:
                rewritten = rewritten[:bulk_span[0]] + value + rewritten[bulk_span[1]:]
            else:
                rewritten = rewritten[:-1].rstrip().rstrip(',') + ", MATL_ID=" + value + " /"
        elif bulk_span:
            # Unconfirmed, thin, and unmodeled objects carry no bulk material.
            prefix = rewritten[:bulk_span[0]]
            field_start = re.search(r",?\s*\bMATL_ID\s*=\s*$", prefix, re.I).start()
            rewritten = rewritten[:field_start] + rewritten[bulk_span[1]:]
        replacements.append((start, end, rewritten))
    if boxes is not None and len(boxes) != len(assignments):
        raise ValueError("Geometry metadata box count differs from FDS OBST count")
    unknown_ids = set(thermal_overrides) - ids
    if unknown_ids:
        raise ValueError("Thermal override refers to an unknown OBST: " + ", ".join(sorted(unknown_ids)))
    profiles = {a["profile"]: a["heat_model"] for a in assignments if a["conduction_enabled"]}
    profiles.update({a["side_profile"]: "surface1d" for a in assignments if a["side_profile"]})
    block, burning = _render(configuration, profiles, mode, effective_config_hash, newline, heat_model, solid_cell)
    generated_ids = {(_name, _string_field(_clean, "ID")[0]) for _name, _, _, _clean in _records(block)}
    for name, _, _, clean in records:
        if name in {"MATL", "SURF", "RAMP", "REAC"}:
            identity = _string_field(clean, "ID")[0]
            if (name, identity) in generated_ids or (name == "REAC" and burning):
                raise ValueError("Existing " + name + " definition conflicts with presets: " + str(identity))
    for start, end, replacement in reversed(replacements):
        text = text[:start] + replacement + text[end:]
    # Place definitions after HEAD, away from changes to TIME/MESH/HOLE/VENT.
    heads = [r for r in _records(text) if r[0] == "HEAD"]
    if len(heads) != 1:
        raise ValueError("Exactly one HEAD namelist is required")
    location = heads[0][2]
    if text[location:location + len(newline)] == newline:
        location += len(newline)
        text = text[:location] + block + text[location:]
    else:
        text = text[:location] + newline + block + text[location:]
    output_bytes = text.encode("utf-8")
    # A second parse also rejects any malformed output before the atomic write.
    list(_records(text))
    used_materials = {configuration["profiles"][p]["material"] for p in profiles}
    missing_fire_data = [a["id"] for a in assignments
                         if mode == "reference_fire" and a["combustion_data_status"] == "thermal_only_no_fire_data"]
    warnings = []
    model_counts = dict.fromkeys(("surface1d", "ht3d", "unmodeled"), 0)
    model_counts.update(Counter(a["heat_model"] for a in assignments))
    if model_counts["ht3d"] and solid_cell is not None:
        warnings.append("Explicit uniform solid CELL_SIZE=" + _fmt(solid_cell) + " m is a numerical resolution choice.")
    if model_counts["surface1d"]:
        warnings.append("1-D reference mass uses one largest-area OBST face and the declared layer thickness, before HOLE and coverage deductions.")
    if model_counts["ht3d"]:
        warnings.append("Confirmed solids use the full OBST volume for mass with the selected reference density. Verify bulk dimensions and fill against the real object.")
    unresolved_ids = [a["id"] for a in assignments if a["status"] == "unresolved"]
    if unresolved_ids:
        warnings.append(str(len(unresolved_ids)) + " OBST(s) carry no assigned thermal mass. The default INERT boundary fixes surface temperature to ambient and does not imply noncombustibility.")
    if missing_fire_data:
        warnings.append(str(len(missing_fire_data)) + " combustible OBST(s) have no configured ignition/HRR curve; "
                        "they remain conduction-only and do not supply fuel. This does not mean the materials are noncombustible.")
    report = {"schema_version": 1, "file": str(path), "mode": mode, "heat_model": heat_model,
            "solid_cell_m": solid_cell if model_counts["ht3d"] else None,
            "bulk_material_overrides": {},
            "thermal_overrides": thermal_overrides,
            "thermal_category_overrides": thermal_category_overrides,
            "effective_thermal_overrides": effective,
            "categories": [{"id": key, "label": THERMAL_CATEGORIES[key], "obst_ids": ids}
                           for key, ids in categories.items() if ids],
            "input_sha256": _sha(source_bytes), "output_sha256": _sha(output_bytes),
            "config_path": config_path, "config_sha256": input_config_hash,
            "input_config_sha256": input_config_hash, "effective_config_sha256": effective_config_hash,
            "thermal_policy_fixes": thermal_policy_fixes,
            "obst_count": len(assignments), "assigned_count": sum(a["status"] != "unresolved" for a in assignments),
            "unresolved_count": sum(a["status"] == "unresolved" for a in assignments),
            "conductive_count": model_counts["surface1d"] + model_counts["ht3d"],
            "thermal_proxy_count": 0,
            "model_counts": model_counts,
            "profile_counts": dict(Counter(a["profile"] for a in assignments)),
            "combustion_data_status_counts": dict(Counter(a["combustion_data_status"] for a in assignments)),
            "combustible_without_fire_data_ids": missing_fire_data,
            "combustible_without_fire_data_count": len(missing_fire_data), "warnings": warnings,
            "assignments": assignments, "unresolved_ids": unresolved_ids,
            "material_choices": _material_choices(configuration),
            "materials": {m: configuration["materials"][m] for m in sorted(used_materials)},
            "profiles": {p: configuration["profiles"][p] for p in sorted(profiles)},
            "reaction": configuration.get("reaction") if burning else None,
            "nominal_burning_area_m2": sum(a["nominal_burning_area_m2"] for a in assignments),
            "burning_area_note": "Sum of selected OBST face areas (top, top_sides, or all) before HOLE/occlusion deductions; not measured exposed area.",
            "initial_fire_added": False, "geometry_changed": False, "simulation_time_changed": False,
            "material_recognition_performed": False, "measured_room_properties": False,
            "note": "Reference properties, thicknesses, and mass estimates. Point-cloud geometry does not identify material, internal construction, or physical mass."}
    return path, output_bytes, report


def preview(path, config=DEFAULT_CONFIG, mode="thermal", geometry=None, heat_model="surface1d", solid_cell=None,
            thermal_overrides=None, thermal_category_overrides=None):
    """Return the same material and mass table as export without writing files."""
    return _prepare(path, config, mode, geometry, heat_model, solid_cell, thermal_overrides, thermal_category_overrides)[2]


def apply(path, config=DEFAULT_CONFIG, mode="thermal", geometry=None, heat_model="surface1d", solid_cell=None,
          thermal_overrides=None, thermal_category_overrides=None):
    """Update one FDS deck atomically, replacing only its managed definitions."""
    path = _fds_path(path, must_exist=True)
    _, output, report = _prepare(path, config, mode, geometry, heat_model, solid_cell, thermal_overrides, thermal_category_overrides)
    _atomic_write(path, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, help="Output FDS; omit to update the input in place")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=MODES, default="thermal")
    parser.add_argument("--heat-model", choices=HEAT_MODELS, default="ht3d")
    parser.add_argument("--solid-cell", type=float, help="Optional uniform HT3D solid grid spacing in metres; default: FDS automatic stretched nodes")
    parser.add_argument("--geometry", type=Path, help="Optional matching model.json for furniture part roles")
    parser.add_argument("--report", type=Path, help="Optional full JSON assignment report")
    args = parser.parse_args()
    # Validate every destination and collision before any directory/file write.
    source = _fds_path(args.input, must_exist=True, writing=False)
    output = _fds_path(args.out or args.input)
    config_path = args.config.resolve()
    if not config_path.is_file():
        parser.error("Material configuration file does not exist: " + str(config_path))
    geometry_path = args.geometry.resolve() if args.geometry else None
    if geometry_path is not None and not geometry_path.is_file():
        parser.error("Geometry file does not exist: " + str(geometry_path))
    for protected in (config_path, geometry_path):
        if protected is not None and _same_file(output, protected):
            parser.error("Output must not replace configuration or geometry metadata")
    report_path = None
    if args.report:
        report_path = _safe_destination(args.report)
        if report_path.suffix.lower() != ".json":
            parser.error("Report path must end in .json")
        if report_path.exists() and not report_path.is_file():
            parser.error("Report destination must be a file path")
        for protected in (source, output, config_path, geometry_path):
            if protected is not None and _same_file(report_path, protected):
                parser.error("Report must not replace input, output, configuration, or geometry metadata")
    # Stage separate output so failed validation never overwrites an existing file.
    if output != source:
        output.parent.mkdir(parents=True, exist_ok=True)
        fd, stage = tempfile.mkstemp(prefix=output.stem + ".", suffix=".fds", dir=output.parent)
        os.close(fd)
        try:
            Path(stage).write_bytes(source.read_bytes())
            report = apply(stage, args.config, args.mode, args.geometry, args.heat_model, args.solid_cell)
            os.replace(stage, output)
            report["file"] = str(output)
        finally:
            if os.path.exists(stage):
                os.unlink(stage)
    else:
        report = apply(output, args.config, args.mode, args.geometry, args.heat_model, args.solid_cell)
    if report_path:
        _atomic_write(report_path, (json.dumps(report, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
    print(json.dumps({key: report[key] for key in ("file", "mode", "obst_count", "assigned_count", "unresolved_count", "profile_counts", "combustible_without_fire_data_count", "warnings", "output_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

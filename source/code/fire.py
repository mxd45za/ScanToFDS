"""Add sourced solid kinetics and an optional independent propane pilot."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys

import materials
import thermal


ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / 'config' / 'fire.json'
THERMAL_FIELDS = ('density', 'specific_heat', 'conductivity', 'emissivity')
KINETIC_FIELDS = {
    'arrhenius': ('A', 'E', 'N_S'),
    'reference_temperature': ('REFERENCE_TEMPERATURE', 'HEATING_RATE', 'PYROLYSIS_RANGE'),
}
KINETIC_HEATS = ('HEAT_OF_REACTION', 'HEAT_OF_COMBUSTION')
FDS_LABEL_LENGTH = 60
FDS_RATE_LIMIT = sys.float_info.max * .0001
BURN_AWAY_SOURCE = ('https://github.com/firemodels/fds/blob/FDS-6.11.1/'
                    'Manuals/FDS_User_Guide/FDS_User_Guide.tex#L2968-L2978')
PILOT_SOURCE = ('https://github.com/firemodels/fds/blob/FDS-6.11.1/'
                'Validation/NIST_Douglas_Firs/FDS_Input_Files/tree_2_m_14_pc.fds#L70-L76')
REACTION_SOURCE = ('https://github.com/firemodels/fds/blob/FDS-6.11.1/'
                   'Manuals/FDS_User_Guide/FDS_User_Guide.tex#L4427-L4445')


def set_end(text, seconds):
    """Change the generated deck's one TIME record, keeping other TIME fields."""
    entries = [(start, end) for name, start, end, _ in materials._records(text) if name == 'TIME']
    if len(entries) != 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('A single TIME record and positive T_END are required')
    start, end = entries[0]
    record, count = re.subn(r'\bT_END\s*=\s*[-+0-9.eEdD]+', f'T_END={seconds:.9g}', text[start:end], flags=re.I)
    if count != 1:
        raise ValueError('Missing or repeated T_END in generated deck')
    return text[:start] + record + text[end:]


def pilot_lines(selection, power_kw, duration_s):
    bounds = selection['gas_xb']
    radius = min(bounds[i + 1] - bounds[i] for i in (0, 2, 4)) / 4
    area = 4 * math.pi * radius**2
    hrrpua = power_kw / area
    gas_xyz = ','.join(f'{value:.12g}' for value in selection['gas_xyz'])
    cool_down = min(duration_s / 4, .1)
    lines = [
        "&REAC FUEL='PROPANE' /",
        f"&SURF ID='POINT_PILOT', GEOMETRY='SPHERICAL', RADIUS={radius:.12g}, "
        f"HRRPUA={hrrpua:.12g}, SPEC_ID='PROPANE', RAMP_Q='POINT_PILOT_Q' /",
        "&PART ID='POINT_PILOT', SURF_ID='POINT_PILOT', STATIC=T, SAMPLING_FACTOR=1 /",
        f"&INIT ID='POINT_PILOT', PART_ID='POINT_PILOT', XYZ={gas_xyz}, N_PARTICLES=1 /",
    ]
    for time, factor in ((0, 1), (duration_s - cool_down, 1), (duration_s, 0)):
        lines.append(f"&RAMP ID='POINT_PILOT_Q', T={time:.12g}, F={factor} /")
    return lines, {'representation': 'static spherical propane-releasing particle in adjacent gas cell',
                   'radius_m': radius, 'nominal_peak_kw': power_kw, 'hrrpua_kw_m2': hrrpua,
                   'duration_s': duration_s, 'source_url': PILOT_SOURCE}


def bulk_obstructions(records):
    """Yield obstructions that explicitly use a three-dimensional surface."""
    bulk_surfaces = set()
    default_surface = 'INERT'
    for name, _, _, clean in records:
        if name != 'SURF':
            continue
        surface = {'fields': thermal._fields(clean)}
        identity = thermal._one(surface, 'ID', 'DEFAULT SURF')
        if thermal._one(surface, 'DEFAULT', False) is True:
            default_surface = identity
        if thermal._one(surface, 'HT3D', False) is True:
            bulk_surfaces.add(identity)
    if bulk_surfaces:
        for record in records:
            if record[0] != 'OBST':
                continue
            _, identities, _ = materials._surface_field(record[3])
            if any((default_surface if identity == 'null' else identity) in bulk_surfaces
                   for identity in identities or [default_surface]):
                yield record


def _kinetic_id(base, suffix, parameters):
    if not parameters and len(base + suffix) <= FDS_LABEL_LENGTH:
        return base + suffix
    serialized = json.dumps([base, parameters], sort_keys=True, separators=(',', ':')).encode('ascii')
    fingerprint = '_K' + materials._sha(serialized)[:10]
    return base[:FDS_LABEL_LENGTH - len(suffix + fingerprint)] + fingerprint + suffix


def kinetic_material_id(base, removable=False, parameters=None):
    return _kinetic_id(base, '_PYRO_BURN_AWAY' if removable else '_PYRO', parameters)


def kinetic_parameters(entry, overrides=None, *, object_id=''):
    """Resolve the preset's one reaction and validate its editable FDS inputs."""
    first_material = next(materials._records(entry['fds'][0]))[3]
    material = {'fields': thermal._fields(first_material)}
    method = 'arrhenius' if 'A' in material['fields'] else 'reference_temperature'
    values = {key: thermal._one(material, key) for key in KINETIC_FIELDS[method] + KINETIC_HEATS}
    changes = {}
    prefix = (object_id + '：') if object_id else ''
    for key, raw in (overrides or {}).items():
        if key not in values:
            raise ValueError(prefix + f'{key} 不适用于所选热解预设。')
        try:
            value = materials._number(raw, prefix + key, key not in ('REFERENCE_TEMPERATURE', 'HEAT_OF_REACTION'))
        except OverflowError as exc:
            raise ValueError(prefix + f'{key} 必须为有限数值。') from exc
        value = float(materials._fmt(value)) or 0.0
        if key == 'REFERENCE_TEMPERATURE' and value <= -273.15:
            raise ValueError(prefix + '热解参考温度必须高于 −273.15 °C。')
        if value != values[key]:
            changes[key] = value
    values.update(changes)
    if method == 'reference_temperature':
        # FDS 6.11.1 READ_MATL (ERROR 269): too narrow a peak at the given
        # temperature can overflow the fitted Arrhenius factor.
        kelvin = values['REFERENCE_TEMPERATURE'] + 273.15
        peak_range = values['PYROLYSIS_RANGE']
        exponent = 2 * math.e * (kelvin / peak_range)
        log_peak_rate = math.log(values['HEATING_RATE']) - math.log(30) - math.log(peak_range)
        if exponent > math.log(FDS_RATE_LIMIT) or 1 + log_peak_rate + exponent > math.log(FDS_RATE_LIMIT):
            raise ValueError(prefix + '参考温度、热解范围和升温速率组合超出 FDS 可计算范围。')
    elif values['A'] > FDS_RATE_LIMIT:
        raise ValueError(prefix + 'A 超出 FDS 可计算范围。')
    return {
        'pyrolysis_parameters': values,
        'pyrolysis_method': method,
        'pyrolysis_products': {
            'fuel': thermal._one(material, 'SPEC_ID'),
            'gas_yield': thermal._one(material, 'NU_SPEC'),
            'residue_yield': thermal._one(material, 'NU_MATL', 0.0),
        },
        'pyrolysis_source_urls': entry['source_urls'],
        'manual_pyrolysis_parameters': changes,
    }


def kinetic_inputs(entry, manual=()):
    """Read numeric inputs and temperature curves from the FDS kinetic preset."""
    overrides = dict(manual)
    records = [record for text in entry['fds'] for record in materials._records(text)]
    material = {'fields': thermal._fields(records[0][3])}
    ramps = {}
    for kind, _, _, block in records[1:]:
        if kind != 'RAMP':
            continue
        record = {'fields': thermal._fields(block)}
        name = thermal._one(record, 'ID')
        ramps.setdefault(name, []).append([thermal._one(record, 'T'), thermal._one(record, 'F')])
    properties, curves = {}, {}
    for key in THERMAL_FIELDS:
        if key in overrides:
            properties[key] = overrides[key]
            continue
        constant = thermal._one(material, key.upper())
        ramp = thermal._one(material, key.upper() + '_RAMP')
        if ramp is not None:
            curves[key] = ramps[ramp]
        elif constant is not None:
            properties[key] = constant
    return properties, curves


def kinetic_material_choices(choices):
    catalog = json.loads(CATALOG.read_bytes())['materials']
    for choice in choices:
        reference = choice.get('pyrolysis_reference')
        preset = catalog.get('MAT_' + (reference or choice['id']))
        if preset is not None:
            properties = choice['properties'] if reference else {}
            choice['kinetic_properties'], choice['kinetic_curves'] = kinetic_inputs(preset, properties)
            choice.update(kinetic_parameters(preset, choice.get('pyrolysis_parameters') if reference else None))
    return choices


def _kinetic_definition(block, identity, new_id, properties, parameters):
    records = list(materials._records(block))
    if len(records) != 1 or records[0][0] != 'MATL':
        raise ValueError(f'Invalid replacement definition for {identity}')
    _, start, end, clean = records[0]
    defined_id, span = materials._string_field(clean, 'ID')
    if defined_id != identity:
        raise ValueError(f'Invalid replacement definition for {identity}')
    wire = block[start:end]
    wire = wire[:span[0]] + f"'{new_id}'" + wire[span[1]:]
    if not properties and not parameters:
        return wire
    fields = thermal._fields(wire)
    entries = sorted((item['offset'], name) for name, items in fields.items() for item in items)
    override_fields = {key.upper() for key in properties}
    remove = override_fields | {key + '_RAMP' for key in override_fields} | parameters.keys()
    for index in range(len(entries) - 1, -1, -1):
        offset, field = entries[index]
        if field in remove:
            end_offset = entries[index + 1][0] if index + 1 < len(entries) else wire.rfind('/')
            wire = wire[:offset] + wire[end_offset:]
    values = [f'{name}={materials._fmt(properties[name.lower()])}' for name in sorted(override_fields)]
    for key, value in sorted(parameters.items()):
        subscript = '(1,1)' if key == 'HEAT_OF_COMBUSTION' else '(1)'
        values.append(f'{key}{subscript}={materials._fmt(value)}')
    return wire[:-1].rstrip().rstrip(',') + ', ' + ', '.join(values) + ' /'


def apply(path, selection=None, *, power_kw=None, duration_s=None, end_seconds=None, pilot_enabled=True,
          object_ids=None, layer_rows=(), bulk_rows=()):
    """Assign kinetics to confirmed HT3D volumes or specified 1D layers."""
    path = Path(path)
    text = path.read_text(encoding='ascii')
    catalog_data = CATALOG.read_bytes()
    catalog = json.loads(catalog_data)['materials']
    records = list(materials._records(text))
    if any(name == 'REAC' for name, *_ in records):
        raise ValueError('Pyrolysis builds on a conduction-only deck')
    used_ids = {(name, materials._string_field(clean, 'ID')[0]) for name, _, _, clean in records}
    replacements, active, additions = [], {}, []
    reactive_obsts = []
    base_ids = set()
    variants = {}
    selected = None if object_ids is None else frozenset(object_ids)
    bulk_by_id = {row['id']: row for row in bulk_rows}

    def add_variant(base, reference, removable, properties, parameters):
        identity = kinetic_material_id(base, removable, parameters)
        config = reference, removable, properties, parameters
        if variants.setdefault(identity, config) != config:
            raise ValueError('热解材料参数冲突：' + identity)
        return identity

    for _, start, _, clean in bulk_obstructions(records):
        object_id = materials._string_field(clean, 'ID')[0]
        if selected is not None and object_id not in selected:
            continue
        material, span = materials._string_field(clean, 'MATL_ID')
        row = bulk_by_id.get(object_id, {})
        reference = row.get('kinetic_reference_material_id', material)
        if reference not in catalog or ('MATL', material) not in used_ids:
            continue
        new_id = add_variant(material, reference, False, row.get('kinetic_thermal_properties', {}),
                             row.get('manual_pyrolysis_parameters', {}))
        base_ids.add(material)
        reactive_obsts.append(object_id)
        replacements.append((start + span[0], start + span[1], f"'{new_id}'"))
    obstacles = {materials._string_field(record[3], 'ID')[0]: record for record in records if record[0] == 'OBST'}
    layer_surfaces = {}
    burn_away_obsts = []
    for row in layer_rows:
        identity = row['id']
        record = obstacles.get(identity)
        base = 'MAT_' + materials._id(row['material'])
        reference = row.get('kinetic_reference_material_id', base)
        removable = row['burn_away']
        if (record is None or identity in reactive_obsts or (selected is not None and identity not in selected)
                or reference not in catalog or ('MATL', base) not in used_ids):
            raise ValueError('热解层与物块材料配置不一致：' + identity)
        _, start, _, block = record
        if removable:
            bounds = materials._coords(block)
            if any(bounds[axis] >= bounds[axis + 1] for axis in (0, 2, 4)):
                raise ValueError('BURN_AWAY 需要有体积的物块：' + identity)
        selector, surfaces, location = materials._surface_field(block)
        if (selector != 'SURF_ID' or surfaces != [row['surface']] or
                any(key in thermal._fields(block) for key in ('SURF_ID_INTERIOR', 'BULK_DENSITY'))):
            raise ValueError('热解层需将同一表面分配给整个物块：' + identity)
        thickness = materials._fmt(materials._number(row['thermal_thickness_m'], identity + ' THICKNESS', True))
        parameters = row.get('manual_pyrolysis_parameters', {})
        surface = _kinetic_id(row['surface'], '_BURN_AWAY' if removable else '_PYRO', parameters)
        new_id = add_variant(base, reference, removable, row.get('kinetic_thermal_properties', {}), parameters)
        fields = [f"ID='{surface}'", f"MATL_ID='{new_id}'",
                  f'THICKNESS={thickness}', "BACKING='VOID'"]
        if removable:
            fields.append('BURN_AWAY=.TRUE.')
            burn_away_obsts.append(identity)
        definition = '&SURF ' + ', '.join(fields) + ' /'
        if layer_surfaces.setdefault(surface, definition) != definition:
            raise ValueError('热解表面参数冲突：' + surface)
        replacements.append((start + location[0], start + location[1], f"SURF_ID='{surface}'"))
        row.update(surface=surface, surface_ids=None)
        reactive_obsts.append(identity)
    if selected is not None and selected - set(reactive_obsts):
        raise ValueError('以下物块缺少有效的 1D 层或 HT3D 体材料热解参数：' + ', '.join(sorted(selected - set(reactive_obsts))))
    if not reactive_obsts:
        raise ValueError('没有已确认实心且支持热解的物体。请确认实心和材料，或关闭热解，仅设置规定火源。')
    emitted = set()
    for new_id, (identity, removable, properties, parameters) in sorted(variants.items()):
        entry = catalog[identity]
        first, *extra = entry['fds']
        kinetics = kinetic_parameters(entry, parameters)
        has_residue = kinetics['pyrolysis_products']['residue_yield'] > 0
        material = _kinetic_definition(first, identity, new_id, properties, parameters)
        if removable and not has_residue:
            # FDS enables shrinking by default. Override a preset's explicit
            # prohibition only for materials with no solid reaction residue.
            material = re.sub(r'\bALLOW_SHRINKING\s*=\s*\.FALSE\.', 'ALLOW_SHRINKING=.TRUE.', material)
        additions.append(material)
        if identity not in emitted:
            additions.extend(extra)
            emitted.add(identity)
        active[new_id] = {key: entry[key] for key in ('source_urls', 'note')}
        active[new_id].update(kinetics)
        if properties:
            active[new_id]['manual_thermal_properties'] = properties
        if removable:
            active[new_id]['note'] += (' 此预设含固体残余，开启 BURN_AWAY 后仍可能留下炭及对应几何。'
                                      if has_residue else ' 耗尽移除模式启用材料收缩。')
    additions.extend(layer_surfaces.values())
    for name, start, end, clean in records:
        if name != 'SURF':
            continue
        surface = {'fields': thermal._fields(clean)}
        if thermal._one(surface, 'HT3D', False) is not True or thermal._one(surface, 'MATL_ID') not in base_ids:
            continue
        if surface['fields'].keys() & {'HRRPUA', 'MLPUA', 'MASS_FLUX'}:
            raise ValueError('规定燃烧面不能同时用于三维固体热解。请配置独立燃烧器。')
        # Reacting HT3D materials belong to the OBST volume. Preserve the SURF's
        # remaining boundary fields and the material layer on any adjacent 1-D SURF.
        offset = surface['fields']['MATL_ID'][0]['offset']
        _, span = materials._string_field(clean[offset:], 'MATL_ID')
        if span is None:
            raise ValueError('Expected a managed HT3D surface material field')
        leading = text[start:start + offset].rstrip()
        trailing = text[start + offset + span[1]:end]
        if leading.endswith(','):
            leading = leading[:-1]
        else:
            trailing = trailing.lstrip().lstrip(',').lstrip()
        replacements.append((start, end, leading + ' ' + trailing.lstrip()))
    for start, end, replacement in sorted(replacements, reverse=True):
        text = text[:start] + replacement + text[end:]

    if pilot_enabled and (selection is None or power_kw is None or duration_s is None or end_seconds is None):
        raise ValueError('An independent pilot needs position, power, duration and T_END')
    pilot, description = pilot_lines(selection, power_kw, duration_s) if pilot_enabled else ([], None)
    if not re.search(r"&BNDF\b[^/]*QUANTITY\s*=\s*['\"]WALL TEMPERATURE['\"]", text, re.I):
        additions.append("&BNDF QUANTITY='WALL TEMPERATURE', CELL_CENTERED=T /")
    additions.append("&BNDF QUANTITY='BURNING RATE', CELL_CENTERED=T /")
    additions.extend(pilot)
    if not pilot_enabled:
        additions.append("&REAC FUEL='PROPANE' /")
    seen = set()
    for name, _, _, record in materials._records('\n'.join(additions)):
        identity = materials._string_field(record, 'ID')[0]
        key = (name, identity)
        if identity and (key in used_ids or (key in seen and name != 'RAMP')):
            raise ValueError(f'Fire definition conflicts with an existing {name}: {identity}')
        seen.add(key)
    tail = [start for name, start, _, _ in materials._records(text) if name == 'TAIL']
    if len(tail) != 1:
        raise ValueError('Expected exactly one TAIL record')
    header = [f'! {identity} kinetic source: {url}' for identity, entry in active.items() for url in entry['source_urls']]
    if pilot_enabled:
        header.append('! Independent propane pilot at the selected gas cell; kW is nominal fuel power.')
    header.append('! Gas reactions use FDS default one-step fast chemistry with propane surrogate.')
    text = text[:tail[0]] + '\n'.join(header + additions) + '\n' + text[tail[0]:]
    text = text.replace('! No initial fire/ignition source is inserted; geometry and simulation time are unchanged.\n', '')
    if end_seconds is not None:
        text = set_end(text, end_seconds)
    list(materials._records(text))
    materials._atomic_write(path, text.encode('ascii'))

    return {'selection': selection, 'pilot': description, 'requested_end_s': end_seconds,
            'gas_reaction': {'fuel': 'PROPANE', 'model': 'FDS default fast single-step',
                             'source_url': REACTION_SOURCE},
            'reactive_materials': active, 'reactive_obsts': reactive_obsts,
            'material_catalog_sha256': materials._sha(catalog_data),
            'geometry_changed': False, 'material_measured_from_cloud': False,
            'burn_away': bool(burn_away_obsts), 'burn_away_obsts': sorted(burn_away_obsts),
            'burn_away_source_url': BURN_AWAY_SOURCE if burn_away_obsts else None}

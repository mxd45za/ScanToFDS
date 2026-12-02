"""Preview and write a native FDS scenario over reviewed Cartesian geometry."""
from __future__ import annotations

from math import cos, floor, isfinite, prod, radians, sin
import os
import re

import fire
import fire_picker
import grid_split
import materials
import meshes
import thermal


FUELS = ('PROPANE', 'METHANE', 'N-HEPTANE', 'PROPYLENE', 'ETHANOL', 'METHANOL', 'HYDROGEN', 'ETHYLENE')
GFDS_CASES = ('https://github.com/mxd45za/GFDS2026/tree/'
              '531015567e1da10026370d60b4f238cad0a96880/case')
# GFDS case inputs are examples. They do not characterize an arbitrary fire.
FUEL_EXAMPLES = {
    'PROPANE': {'soot_yield': .024, 'co_yield': .005, 'case': 'Lattimer Corridor Ceiling'},
    'N-HEPTANE': {'soot_yield': .015, 'co_yield': 0., 'case': 'VTT 01 (CO uses FDS default)'},
    'PROPYLENE': {'soot_yield': .020, 'co_yield': 0., 'case': 'FM SNL 01 (CO uses FDS default)'},
    'METHANE': {'soot_yield': .001, 'co_yield': 0., 'case': 'NIST NRC Corner Effects (CO uses FDS default)'},
}
QUANTITIES = {
    'temperature': ('TEMPERATURE', None), 'velocity': ('VELOCITY', None),
    'density': ('DENSITY', None), 'pressure': ('PRESSURE', None),
    'oxygen': ('VOLUME FRACTION', 'OXYGEN'), 'soot': ('MASS FRACTION', 'SOOT'),
    'co': ('VOLUME FRACTION', 'CARBON MONOXIDE'),
}
FREQUENCIES = ('devc', 'hrr', 'smoke3d', 'slcf')
BOUNDARY_QUANTITIES = ('WALL TEMPERATURE', 'TOTAL HEAT FLUX', 'CONVECTIVE HEAT FLUX', 'RADIATIVE HEAT FLUX',
                       'INCIDENT HEAT FLUX', 'ADIABATIC SURFACE TEMPERATURE', 'HEAT TRANSFER COEFFICIENT', 'BURNING RATE')
BOUNDARY_QUANTITY_ALIASES = {'NET HEAT FLUX': 'TOTAL HEAT FLUX'}
FACE_NAMES = thermal.FACE_NAMES
SHELL = {'wall', 'floor', 'ceiling', 'door', 'window', 'column', 'beam', 'panel'}
CASE_PREFIX = 'FDS_CASE_BURNER'
ADIABATIC_ID = 'FDS_CASE_ADIABATIC'
WALL_CONDITIONS = {
    'temperature': ('TMP_FRONT', '壁面温度'),
    'heat_flux': ('NET_HEAT_FLUX', '壁面净热流密度'),
    'adiabatic': ('ADIABATIC', None),
}
CHID_LENGTH = 50
WIND_DEFAULT = {'enabled': False, 'speed': 0., 'direction': 270.}


def _read(path):
    path = materials._fds_path(path, must_exist=True, writing=False)
    raw = path.read_bytes()
    text = raw.decode('utf-8-sig')
    return path, text, list(materials._records(text)), raw.startswith(b'\xef\xbb\xbf')


def _one(records, kind, *, required=False):
    matches = [r for r in records if r[0] == kind]
    if len(matches) > 1 or required and not matches:
        raise ValueError(f'此工况要求 FDS 输入只有一个 {kind} 项。')
    return matches[0] if matches else None


def _get(record, key, default):
    if record is None:
        return default
    return thermal._one({'fields': thermal._fields(record[3])}, key, default)


def _domain(records):
    mesh = _one(records, 'MESH', required=True)
    meshes._fields(mesh[3])
    counts = meshes._numbers(mesh[3], 'IJK', 3)
    xb = meshes._numbers(mesh[3], 'XB', 6)
    if any(n < 1 or n.denominator != 1 for n in counts) or any(xb[i] >= xb[i + 1] for i in (0, 2, 4)):
        raise ValueError('计算域需要有效的正整数 IJK 和递增的 XB。')
    for kind, _, _, block in records:
        if kind in {'TRNX', 'TRNY', 'TRNZ', 'MULT', 'GEOM'}:
            raise ValueError('工况设置支持固定的结构化网格与 OBST/HOLE。')
        if {'MESH_ID', 'MESH_NUMBER'}.intersection(thermal._fields(block)):
            raise ValueError('工况设置需要先处理绑定到旧网格的记录。')
    return mesh, list(map(int, counts)), xb


def _on_exterior(vent, xb):
    face = _get(vent, 'MB', '')
    if face in FACE_NAMES:
        return face
    bounds = thermal._get({'fields': thermal._fields(vent[3])}, 'XB')
    if len(bounds) != 6:
        return None
    for index, coord in enumerate(xb):
        axis = 2 * (index // 2)
        if max(abs(bounds[axis + side] - float(coord)) for side in (0, 1)) <= 1e-7:
            return FACE_NAMES[index]
    return None


def _original_boundaries(records, xb):
    result = {face: {'mode': 'default'} for face in FACE_NAMES}
    for record in records:
        if record[0] == 'VENT' and _get(record, 'SURF_ID', '') == 'OPEN':
            face = _on_exterior(record, xb)
            if face:
                result[face] = {'mode': 'open'}
    return result


def _boundary_quantity(record):
    quantity = _get(record, 'QUANTITY', '')
    return BOUNDARY_QUANTITY_ALIASES.get(quantity, quantity)


def _reserved_chid(value):
    return value == 'null' or (
        os.name == 'nt' and re.fullmatch(r'CON|PRN|AUX|NUL|(?:COM|LPT)[1-9]', value, re.I) is not None)


def default_chid(stem):
    """Generate a portable output prefix from a filename stem."""
    value = re.sub(r'[^A-Za-z0-9_-]+', '_', stem).strip('_')[:CHID_LENGTH]
    return '' if _reserved_chid(value) else value


def _chid(value):
    if not isinstance(value, str) or not 1 <= len(value) <= CHID_LENGTH or not re.fullmatch(r'[A-Za-z0-9_-]+', value):
        raise ValueError(f'Job ID（CHID）需要 1 到 {CHID_LENGTH} 个英文字母、数字、下划线或连字符。')
    if _reserved_chid(value):
        raise ValueError('这个 Job ID（CHID）是保留名称，请换一个。')
    return value


def defaults(path, *, end=120, count=4, direction='XY', chid=None):
    """Suggested UI values, including all valid cuts for the base mesh."""
    source, _, records, _ = _read(path)
    _, counts, xb = _domain(records)
    time, dump, misc, radi = (_one(records, key) for key in ('TIME', 'DUMP', 'MISC', 'RADI'))
    gravity = thermal._get({'fields': thermal._fields(misc[3])}, 'GVEC') if misc else []
    boundary_outputs = {_boundary_quantity(row) for row in records if row[0] == 'BNDF'}
    if chid is None:
        chid = _get(_one(records, 'HEAD'), 'CHID', None) or default_chid(source.stem) or 'case'
    return {
        'chid': chid,
        't_begin': _get(time, 'T_BEGIN', 0), 't_end': end,
        'mesh_count': count, 'direction': direction, 'refinement': 1,
        'frequencies': {**{key: _get(dump, 'DT_' + key.upper(), 1) for key in FREQUENCIES},
                        'bndf': None if _get(dump, 'RAMP_BNDF', None) not in (None, 'null')
                        else _get(dump, 'DT_BNDF', None)},
        'boundary_quantities': [quantity for quantity in BOUNDARY_QUANTITIES if quantity in boundary_outputs],
        'boundary_quantity_choices': list(BOUNDARY_QUANTITIES),
        'slices': [], 'ambient': _get(misc, 'TMPA', 20), 'radiation': _get(radi, 'RADIATION', True),
        'gravity': gravity or [0, 0, -9.81], 'wall_mode': 'ht3d', 'pyrolysis': False, 'burner': None,
        'thermal_overrides': {}, 'thermal_category_overrides': {},
        'burners': [], 'boundaries': _original_boundaries(records, xb), 'wind': _source_wind(records),
        'domain': list(map(float, xb)), 'original_ijk': counts, 'fuels': list(FUELS),
        'reference_yields': FUEL_EXAMPLES, 'reference_cases': GFDS_CASES,
    }


def _real(value, name, *, positive=False):
    if not fire_picker._finite(value) or positive and value <= 0:
        adjective = '正数' if positive else '有限数字'
        raise ValueError(f'{name}必须是{adjective}。')
    return float(value)


def _vector(value, name):
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise ValueError(f'{name}需要 X、Y、Z 三个数字。')
    return [_real(part, name) for part in value]


def _flag(value, name):
    if type(value) is not bool:
        raise ValueError(f'{name}需要开或关。')
    return value


def _boundaries(config):
    if config is None:
        return None
    if not isinstance(config, dict) or set(config) - set(FACE_NAMES):
        raise ValueError('计算域边界只支持 XMIN、XMAX、YMIN、YMAX、ZMIN、ZMAX。')
    result = {}
    for face in FACE_NAMES:
        value = config.get(face, {'mode': 'default'})
        if not isinstance(value, dict) or value.get('mode') not in ('default', 'open', 'velocity', 'mass_flow'):
            raise ValueError(f'{face} 请选择默认、OPEN、速度或质量流量。')
        mode = value['mode']
        result[face] = {'mode': mode}
        if mode in ('velocity', 'mass_flow'):
            amount = _real(value.get('value'), f'{face} 流量或速度')
            if amount == 0:
                raise ValueError(f'{face} 的流量或速度为 0 时请选择默认。')
            result[face]['value'] = amount
    return result


def _boundary_plan(config, xb):
    return [
        {'face': face, **config[face],
         'xb': [float(xb[index] if j // 2 == index // 2 else coord) for j, coord in enumerate(xb)],
         'area_m2': float(prod(xb[2*a+1] - xb[2*a] for a in range(3) if a != index // 2)),
         'ior': (index // 2 + 1) * (1 if index % 2 == 0 else -1)}
        for index, face in enumerate(FACE_NAMES)
    ]


def _wind_settings(value):
    if value is None:
        return None
    if not isinstance(value, dict) or value.keys() - WIND_DEFAULT.keys():
        raise ValueError('背景风需要填写开关、风速和风向。')
    enabled = _flag(value.get('enabled', False), '背景风开关')
    speed = _real(value.get('speed', 0), '背景风速', positive=enabled)
    direction = _real(value.get('direction', 270), '来风方向')
    if speed < 0 or not 0 <= direction <= 360:
        raise ValueError('风速须大于或等于 0 m/s，来风方向须在 0° 至 360° 之间。')
    return {'enabled': enabled, 'speed': speed, 'direction': direction % 360}


def _source_wind(records):
    entry = _one(records, 'WIND')
    if entry is None:
        return dict(WIND_DEFAULT)
    if thermal._fields(entry[3]).keys() - {'SPEED', 'DIRECTION'}:
        return None  # An advanced source WIND is outside the constant-wind editor.
    try:
        speed = _real(_get(entry, 'SPEED', 0.), '背景风速')
        return _wind_settings({'enabled': speed > 0, 'speed': speed, 'direction': _get(entry, 'DIRECTION', 270.)})
    except ValueError:
        return None


def _wind_warning(wind, boundaries):
    if not wind or not wind['enabled']:
        return None
    angle = radians(wind['direction'])
    checks = ((-sin(angle), 'XMIN', 'XMAX'), (-cos(angle), 'YMIN', 'YMAX'))
    upstream = [positive if component > 0 else negative for component, positive, negative in checks
                if abs(component) > 1e-8]
    closed = [face for face in upstream if boundaries[face]['mode'] != 'open']
    if closed:
        return '背景风来向的 ' + '、'.join(closed) + ' 未设为 OPEN。需要持续外部来流时请核对这些边界。'
    return None


def _wall_boundary(setting):
    if 'wall_boundary' not in setting:
        return None
    boundary = setting['wall_boundary']
    if setting.get('construction') != 'unknown':
        raise ValueError('关闭固体导热后才能指定壁面条件。')
    if not isinstance(boundary, dict) or set(boundary) - {'mode', 'value'}:
        raise ValueError('请选择有效的壁面条件。')
    mode = boundary.get('mode')
    if mode not in ('default', *WALL_CONDITIONS):
        raise ValueError('请选择有效的壁面条件。')
    if mode in ('default', 'adiabatic'):
        if 'value' in boundary:
            raise ValueError('默认壁面和绝热壁面无需填写数值。')
        return {'mode': mode}
    value = _real(boundary.get('value'), WALL_CONDITIONS[mode][1])
    if mode == 'temperature' and value <= -273.15:
        raise ValueError('壁面温度必须高于绝对零度（-273.15 °C）。')
    if mode == 'heat_flux' and value >= 1e12:
        raise ValueError('壁面净热流密度必须小于 10¹² W/m²。')
    return {'mode': mode, 'value': value}


def _settings(spec):
    if not isinstance(spec, dict):
        raise ValueError('请输入有效的工况设置。')
    chid = _chid(spec['chid']) if 'chid' in spec else None
    start = _real(spec.get('t_begin', 0), '开始时间')
    end = _real(spec.get('t_end', 120), '结束时间')
    if start < 0:
        raise ValueError('开始时间必须大于或等于 0 s。')
    if end <= start:
        raise ValueError('结束时间必须晚于开始时间。')
    frequencies = spec.get('frequencies', {})
    if not isinstance(frequencies, dict) or set(frequencies) - {*FREQUENCIES, 'bndf'}:
        raise ValueError('输出间隔支持 DEVC、HRR、SMOKE3D、SLCF 和 BNDF。')
    boundary_interval = frequencies.get('bndf')
    if boundary_interval is not None and boundary_interval != '':
        boundary_interval = _real(boundary_interval, 'BNDF 输出间隔', positive=True)
    else:
        boundary_interval = None
    boundary_quantities = spec.get('boundary_quantities')
    if boundary_quantities is not None:
        if (not isinstance(boundary_quantities, list)
                or any(quantity not in BOUNDARY_QUANTITIES for quantity in boundary_quantities)):
            raise ValueError('请选择支持的 FDS 边界输出量。')
        boundary_quantities = list(dict.fromkeys(boundary_quantities))
    ambient = _real(spec.get('ambient', 20), '环境温度')
    if ambient <= -273.15:
        raise ValueError('环境温度必须高于绝对零度（-273.15 °C）。')
    wall_mode = spec.get('wall_mode', 'ht3d')
    if wall_mode not in ('basic', 'default', 'ht3d', 'adiabatic'):
        raise ValueError('请选择基础边界或一种高级壁面设置。')
    pyrolysis = _flag(spec.get('pyrolysis', False), '家具热解开关')
    thermal_overrides = spec.get('thermal_overrides', {})
    category_overrides = spec.get('thermal_category_overrides', {})
    if (not isinstance(thermal_overrides, dict) or
            any(not isinstance(key, str) or not isinstance(row, dict) for key, row in thermal_overrides.items())):
        raise ValueError('构件热学设置必须按 OBST 编号填写。')
    if (not isinstance(category_overrides, dict) or
            any(key not in materials.THERMAL_CATEGORIES or not isinstance(row, dict) for key, row in category_overrides.items())):
        raise ValueError('构件类别设置必须对应有效类别。')
    for row in (*thermal_overrides.values(), *category_overrides.values()):
        _wall_boundary(row)
    burner = spec.get('burner')
    burners = spec.get('burners', [])
    if (not isinstance(burners, list) or len(burners) > 20 or any(not isinstance(row, dict) for row in burners)
            or burners and burner is not None):
        raise ValueError('请选择一种火源编辑方式，最多支持 20 个燃烧器。')
    return {'chid': chid, 't_begin': start, 't_end': end, 'mesh_count': spec.get('mesh_count', 4),
            'direction': spec.get('direction', 'XY'), 'refinement': spec.get('refinement', 1),
            'frequencies': {**{key: _real(frequencies.get(key, 1), key.upper() + '输出间隔', positive=True)
                               for key in FREQUENCIES}, 'bndf': boundary_interval},
            'boundary_quantities': boundary_quantities,
            'slices': spec.get('slices', []), 'ambient': ambient, 'wall_mode': wall_mode,
            'radiation': _flag(spec.get('radiation', True), '辐射开关'),
            'gravity': _vector(spec.get('gravity', [0, 0, -9.81]), '重力'), 'burner': burner,
            'wind': _wind_settings(spec.get('wind')),
            'thermal_overrides': thermal_overrides, 'thermal_category_overrides': category_overrides,
            'pyrolysis': pyrolysis, 'boundaries': _boundaries(spec.get('boundaries')), 'burners': burners}


def _plane(value, axis, xb, ijk, label):
    start, end = (float(xb[2 * axis + i]) for i in (0, 1))
    if not start - 1e-8 <= value <= end + 1e-8:
        raise ValueError(f'{label}坐标 {value:g} 超出 {start:g} 至 {end:g} m。')
    return max(0, min(ijk[axis], floor((value - start) * ijk[axis] / (end - start) + .5)))


def _edge(xb, ijk, axis, index):
    return float(xb[2 * axis] + index * (xb[2 * axis + 1] - xb[2 * axis]) / ijk[axis])


def _slices(slices, xb, ijk):
    if not isinstance(slices, list):
        raise ValueError('切面设置需要一个列表。')
    planes = {}
    for item in slices:
        if not isinstance(item, dict) or item.get('axis') not in ('X', 'Y', 'Z'):
            raise ValueError('切面方向必须是 X、Y 或 Z。')
        quantities = item.get('quantities')
        if (not isinstance(quantities, list) or not quantities or
                any(not isinstance(q, str) or q not in QUANTITIES for q in quantities)):
            raise ValueError('每个切面至少需要一种受支持的物理量。')
        axis = 'XYZ'.index(item['axis'])
        target = _real(item.get('position'), '切面坐标')
        index = _plane(target, axis, xb, ijk, '切面')
        position = _edge(xb, ijk, axis, index)
        bounds = list(map(float, xb))
        bounds[2 * axis:2 * axis + 2] = [position, position]
        plane = planes.setdefault((axis, index), {'axis': item['axis'], 'position': position, 'xb': bounds,
                                                   'quantities': [], 'vector': False})
        plane['quantities'] = list(dict.fromkeys(plane['quantities'] + quantities))
        plane['vector'] |= _flag(item.get('vector', False), '速度矢量开关')
    return list(planes.values())


def _step_cells(value, spacing, name):
    count = floor(_real(value, name, positive=True) / spacing + .5)
    if count < 1:
        raise ValueError(f'{name}不足一个网格单元，请增加尺寸或加密网格。')
    return count


def _overlap(box, rect):
    return all(rect[i] < box[i] < rect[i + 1] if box[i] == box[i + 1]
               else min(box[i + 1], rect[i + 1]) > max(box[i], rect[i]) for i in (0, 2))


def _burner(config, raw, xb, grid):
    if config is None:
        return None
    if not isinstance(config, dict) or config.get('mode', 'surface') not in ('surface', 'block'):
        raise ValueError('请选择在既有表面上布火或新增燃烧器。')
    mode = config.get('mode', 'surface')
    xyz = _vector(config.get('xyz'), '火源坐标')
    ijk, spacing = grid['ijk'], grid['cell_size']
    width = _step_cells(config.get('width'), spacing[0], '火源宽度')
    depth = _step_cells(config.get('depth'), spacing[1], '火源进深')
    if width * depth < 2:
        raise ValueError('火源至少需要覆盖两个面网格，请增大火源或加密网格。')
    for axis in (0, 1):
        _plane(xyz[axis], axis, xb, ijk, '火源')
    i, j = [floor((xyz[a] - float(xb[2*a])) / spacing[a] - n / 2 + .5)
            for a, n in enumerate((width, depth))]
    rect = (i, i+width, j, j+depth)
    if i < 0 or j < 0 or rect[1] > ijk[0] or rect[3] > ijk[1]:
        raise ValueError('火源覆盖区域越过计算域，请移动中心或减小尺寸。')
    base = _plane(xyz[2], 2, xb, ijk, '火源')
    scene = fire_picker.Scene(raw)
    refinement = grid['ijk'][0] // scene.meshes[0].ijk[0]
    boxes = [(b.id, tuple(v * refinement for v in b.ijxb)) for b in scene.boxes]
    support = [(identity, box) for identity, box in boxes if box[5] == base and _overlap(box, rect)]
    if not all(
            any(box[0] <= a < box[1] and box[2] <= b < box[3] for _, box in support)
            for a in range(i, i+width) for b in range(j, j+depth)):
        raise ValueError('所选区域须完整落在同一高度的水平实体表面上；请重新选择中心或缩小尺寸。')
    height = _step_cells(config.get('height', spacing[2]), spacing[2], '燃烧器高度') if mode == 'block' else 0
    top = base + height
    if top >= ijk[2] or any(_overlap(box, rect) and box[4] < top + 1 and box[5] > base for _, box in boxes):
        raise ValueError('火源或其上方一个气相网格被障碍物遮挡，请改选位置或调小燃烧器。')
    area = width * depth * spacing[0] * spacing[1]
    xy = [_edge(xb, ijk, axis, index) for axis, index in zip((0, 0, 1, 1), rect)]
    z0, z1 = (_edge(xb, ijk, 2, index) for index in (base, top))
    return {**_combustion(config, area), 'mode': mode, 'xyz': xyz, 'xb': xy + [z1, z1],
            'block_xb': xy + [z0, z1] if height else None,
            'support_ids': sorted({identity for identity, _ in support}),
            'width': width * spacing[0], 'depth': depth * spacing[1], 'height': height * spacing[2]}


def _combustion(config, area):
    fuel = config.get('fuel', 'PROPANE')
    if fuel not in FUELS:
        raise ValueError('燃料必须选择 FDS 内置的快速单步反应预设。')
    example = FUEL_EXAMPLES.get(fuel, {})
    soot = _real(config.get('soot_yield', example.get('soot_yield', 0)), '烟炱产率')
    co = _real(config.get('co_yield', example.get('co_yield', 0)), 'CO 产率')
    if soot < 0 or co < 0 or soot + co > 1:
        raise ValueError('烟炱和 CO 产率以 kg/kg 输入，二者非负且和不超过 1。')
    if fuel == 'HYDROGEN' and (soot > 0 or co > 0):
        raise ValueError('氢气没有碳，烟炱和 CO 的产率需要设为 0。')
    ramp = config.get('ramp', [[0, 0], [5, 1]])
    if not isinstance(ramp, list) or len(ramp) < 2:
        raise ValueError('热释放速率 RAMP 至少需要两个时间点。')
    rows = []
    for pair in ramp:
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError('每个 RAMP 点需要相对时间（s）和倍率。')
        time, fraction = (_real(value, 'RAMP') for value in pair)
        if time < 0 or fraction < 0 or rows and time <= rows[-1][0]:
            raise ValueError('RAMP 时间须非负且严格递增，倍率须非负。')
        rows.append([time, fraction])
    if rows[0][0] != 0 or not any(fraction > 0 for _, fraction in rows):
        raise ValueError('RAMP 第一行从 0 s 开始，并至少有一个正倍率。')
    power = _real(config.get('power_kw'), '火源热释放速率', positive=True)
    return {'area_m2': area, 'power_kw': power, 'hrrpua_kw_m2': power / area, 'fuel': fuel,
            'co_yield': co, 'soot_yield': soot, 'ramp': rows,
            'yield_reference': {**example, 'url': GFDS_CASES} if example else None}


def _intersects(a, b):
    return all(max(a[i], b[i]) < min(a[i+1], b[i+1]) for i in (0, 2, 4))


def _face_patch(row, boxes, xb, ijk, spacing):
    if not isinstance(row, dict) or type(row.get('face')) is not int or not 0 <= row['face'] < 6:
        raise ValueError('请选择一个 OBST 的有效表面。')
    identity, face = row.get('obst_id'), row['face']
    coords = row.get('xb')
    if not isinstance(identity, str) or not isinstance(coords, (list, tuple)) or len(coords) != 6:
        raise ValueError('火源表面需要完整的 OBST 标识和六个坐标。')
    axis = face // 2
    tangents = [a for a in range(3) if a != axis]
    ijxb = [_plane(_real(coord, '火源范围'), i//2, xb, ijk, '火源') for i, coord in enumerate(coords)]
    plane = ijxb[2*axis]
    if ijxb[2*axis+1] != plane or any(ijxb[2*a+1] <= ijxb[2*a] for a in tangents):
        raise ValueError('火源表面应为网格上的非零矩形。请扩大选中的区域。')
    if not any(name == identity and box[face] == plane
               and all(box[2*a] <= ijxb[2*a] < ijxb[2*a+1] <= box[2*a+1] for a in tangents)
               for name, box in boxes):
        raise ValueError('选区超出该物体实际表面或跨过 HOLE。请缩小选区。')
    outward = 1 if face % 2 else -1
    adjacent = list(ijxb)
    adjacent[2*axis:2*axis+2] = [plane, plane+1] if outward == 1 else [plane-1, plane]
    if adjacent[2*axis] < 0 or adjacent[2*axis+1] > ijk[axis] or any(
            _intersects(adjacent, box) for _, box in boxes):
        raise ValueError('选中的火源面须直接接触计算域内的气相。请缩小区域或选择外露面。')
    area = prod((ijxb[2*a+1] - ijxb[2*a]) * spacing[a] for a in tangents)
    snapped = [_edge(xb, ijk, i//2, index) for i, index in enumerate(ijxb)]
    return {'obst_id': identity, 'face': face, 'xb': snapped, 'ior': outward*(axis+1),
            'area_m2': area, 'ijxb': ijxb}


def _patches_overlap(a, b):
    axis = a['face'] // 2
    if b['face'] // 2 != axis or a['ijxb'][2*axis] != b['ijxb'][2*axis]:
        return False
    return all(max(a['ijxb'][2*i], b['ijxb'][2*i]) < min(a['ijxb'][2*i+1], b['ijxb'][2*i+1])
               for i in range(3) if i != axis)


def _burner_groups(rows, source, xb, grid):
    if not rows:
        return []
    scene = fire_picker.Scene(source)
    ijk, spacing = grid['ijk'], grid['cell_size']
    scale = ijk[0] // scene.meshes[0].ijk[0]
    boxes = [(b.id, tuple(v*scale for v in b.ijxb)) for b in scene.boxes]
    result, all_faces, blocks = [], [], []
    for i, config in enumerate(rows, 1):
        name = f'BURNER{i}'
        if config.get('mode', 'surface') == 'block':
            block = _burner(config, source, xb, grid)
            if any(_intersects(block['block_xb'], old) for old in blocks):
                raise ValueError('新增燃烧器之间不能重叠。')
            blocks.append(block['block_xb'])
            result.append({**block, 'name': name, 'faces': []})
            continue
        faces = config.get('faces')
        if config.get('mode', 'surface') != 'surface' or not isinstance(faces, list) or not 1 <= len(faces) <= 40:
            raise ValueError(f'{name} 需要 1 至 40 个有效表面区域。')
        regions = []
        for row in faces:
            patch = _face_patch(row, boxes, xb, ijk, spacing)
            if any(_patches_overlap(patch, previous) for previous in all_faces):
                raise ValueError('两块燃烧表面区域重叠。请缩小或删除重复区域。')
            regions.append(patch)
            all_faces.append(patch)
        area = sum(p['area_m2'] for p in regions)
        result.append({**_combustion(config, area), 'name': name, 'mode': 'surface', 'block_xb': None,
                       'faces': regions, 'support_ids': sorted({p['obst_id'] for p in regions})})
    for patch in all_faces:
        axis = patch['face'] // 2
        gas = patch['xb'].copy()
        gas[2*axis + (patch['face'] % 2)] += spacing[axis] * (1 if patch['ior'] > 0 else -1)
        if any(_intersects(gas, block) for block in blocks):
            raise ValueError('新增燃烧器挡住了另一个燃烧器的燃烧面。')
    mixture = {(b['fuel'], b['soot_yield'], b['co_yield']) for b in result}
    if len(mixture) != 1:
        raise ValueError('快速单步反应使用同一燃料和产率。不同燃烧器可以分别指定功率和 RAMP。')
    return result


def _wall_plan(settings, assignments):
    individual = settings['thermal_overrides']
    categories = settings['thermal_category_overrides']
    if not any('wall_boundary' in row for row in (*individual.values(), *categories.values())):
        return {}
    if assignments is None:
        raise ValueError('设置壁面条件需要匹配物块与类别。')
    conditions, surfaces = {}, {}
    for row in assignments:
        identity = row['id']
        setting = individual.get(identity, categories.get(row['category_id'], {}))
        boundary = _wall_boundary(setting)
        if not boundary:
            continue
        if row['heat_model'] != 'unmodeled':
            raise ValueError(f'物块 {identity} 仍启用固体导热，无法设置此壁面条件。')
        mode = boundary['mode']
        surface = 'INERT' if mode == 'default' else surfaces.setdefault(
            (mode, boundary.get('value')), f'FDS_CASE_WALL_{len(surfaces) + 1:03d}')
        conditions[identity] = {**boundary, 'surface': surface}
    return conditions


def prescribed_wall_surfaces(plan):
    """Map generated surface IDs to the explicit wall conditions used in the export."""
    return {row['surface']: row['mode'] for row in plan.get('wall_conditions', {}).values()
            if row['mode'] != 'default'}


def add_wall_metadata(plan, assignments):
    for row in assignments:
        wall = plan['wall_conditions'].get(row['id'])
        if wall:
            row.update(surface=wall['surface'], wall_boundary=wall)


def _plan(source, records, spec, thermal_assignments=None):
    mesh, counts, xb = _domain(records)
    settings = _settings(spec)
    original_wind = _source_wind(records)
    if settings['wind'] is not None and original_wind is None:
        raise ValueError('输入文件已带高级 WIND 参数。请在原 FDS 文件中调整该背景风。')
    if settings['wind'] is None:
        settings['wind'] = original_wind
    boundaries = settings['boundaries'] or _original_boundaries(records, xb)
    burners = [*settings['burners'], *([settings['burner']] if isinstance(settings['burner'], dict) else [])]
    if settings['pyrolysis'] and any(row.get('fuel', 'PROPANE') != 'PROPANE' for row in burners):
        raise ValueError('现有家具热解参数采用等效丙烷气体。启用热解时请选择 PROPANE 燃料。')
    grid = grid_split.divide(counts, xb, settings['mesh_count'], settings['direction'],
                             refinement=settings['refinement'], identity=_get(mesh, 'ID', 'DOMAIN'))
    # FDS 6.11.1 on Windows can fault exchanging HT3D reactive walls between
    # processes. Keep the requested Cartesian partition on one shared rank.
    if settings['pyrolysis']:
        for chunk in grid['meshes']:
            chunk['mpi_process'] = 0
    process_count = grid_split.process_count([chunk['mpi_process'] for chunk in grid['meshes']])
    slices = _slices(settings['slices'], xb, grid['ijk'])
    burner = _burner(settings['burner'], source, xb, grid)
    burners = _burner_groups(settings['burners'], source, xb, grid)
    return mesh, xb, {**grid, 'settings': settings, 'slices': slices, 'burner': burner, 'burners': burners,
                      'wall_conditions': _wall_plan(settings, thermal_assignments),
                      'boundaries': _boundary_plan(boundaries, xb),
                      'wind_warning': _wind_warning(settings['wind'], boundaries),
                      'domain': list(map(float, xb)), 'original_ijk': counts,
                      'mpi_processes': process_count, 'omp_threads_per_process': 4 if process_count == 1 else 1,
                      'parallel_mode': 'shared_ht3d' if settings['pyrolysis'] else 'standard'}


def preview(path, spec, *, thermal_assignments=None):
    source, _, records, _ = _read(path)
    return _plan(source, records, spec, thermal_assignments)[2]


def _quoted(value):
    return "'" + value.replace("'", "''") + "'"


def _numbers(values):
    return ','.join(map(repr, values))


def _namelist(kind, fields):
    return '&' + kind + ' ' + ', '.join(f'{key}={value}' for key, value in fields.items()) + ' /'


def _rewrite(record, kind, replacements, *, remove=(), first=()):
    """Replace only owned fields and preserve unrelated namelist assignments."""
    fields = {key: replacements[key] for key in first}
    if record:
        for key, assignments in thermal._fields(record[3]).items():
            if key not in replacements and key not in remove:
                for entry in assignments:
                    fields[key + (entry['index'] or '')] = entry['value']
    fields.update(replacements)
    return _namelist(kind, fields)


def _truth(value):
    return '.TRUE.' if value else '.FALSE.'


def _configuration(records, settings):
    assignments = {
        'TIME': {'T_BEGIN': repr(settings['t_begin']), 'T_END': repr(settings['t_end'])},
        'DUMP': {'DT_' + name.upper(): repr(time) for name, time in settings['frequencies'].items() if time is not None},
        'MISC': {'TMPA': repr(settings['ambient']), 'GVEC': _numbers(settings['gravity'])},
        'RADI': {'RADIATION': _truth(settings['radiation'])},
    }
    for kind, fields in assignments.items():
        old = _one(records, kind)
        remove = ('RADIATION',) if kind == 'MISC' else ()
        if kind == 'DUMP' and 'DT_BNDF' in fields:
            remove = ('RAMP_BNDF',)
        yield old, _rewrite(old, kind, fields, remove=remove)


def _boundary_outputs(records, quantities):
    if quantities is None:
        return [], []
    edits, existing = [], set()
    for row in records:
        if row[0] != 'BNDF':
            continue
        quantity = _boundary_quantity(row)
        if quantity in BOUNDARY_QUANTITIES and quantity not in quantities:
            edits.append((row[1], row[2], ''))
        existing.add(quantity)
    additions = [_namelist('BNDF', {'QUANTITY': _quoted(quantity), 'CELL_CENTERED': '.TRUE.'})
                 for quantity in quantities if quantity not in existing]
    return edits, additions


def _boundary_records(records, boundaries):
    # FDS supplies the AIR background species for simple chemistry. Explicitly
    # redeclaring it would fail once a REAC is present.
    if any(b['mode'] == 'mass_flow' and b['value'] > 0 for b in boundaries) and any(
            row[0] == 'SPEC' and _get(row, 'BACKGROUND', False) and _get(row, 'ID', '') != 'AIR' for row in records):
        raise ValueError('指定进气质量流量要求 AIR 为背景气体。')
    for row in boundaries:
        face, mode = row['face'], row['mode']
        if mode == 'default':
            continue
        surface = 'OPEN'
        if mode != 'open':
            surface = 'BC_' + face
            value = row['value']
            fields = {'ID': _quoted(surface)}
            if mode == 'velocity':
                fields['VEL'] = repr(-value)
            elif value > 0:
                fields.update({'SPEC_ID(1)': _quoted('AIR'), 'MASS_FLUX(1)': format(value / row['area_m2'], '.12g')})
            else:
                fields['MASS_FLUX_TOTAL'] = format(-value / row['area_m2'], '.12g')
            yield _namelist('SURF', fields)
        yield _namelist('VENT', {'ID': _quoted(face), 'XB': _numbers(row['xb']),
                                  'SURF_ID': _quoted(surface)})


def _slice_records(slices):
    for plane in slices:
        vector_quantity = 'velocity' if 'velocity' in plane['quantities'] else plane['quantities'][0]
        for key in plane['quantities']:
            quantity, species = QUANTITIES[key]
            fields = {'PB' + plane['axis']: repr(plane['position']), 'QUANTITY': _quoted(quantity)}
            if species:
                fields['SPEC_ID'] = _quoted(species)
            if plane['vector'] and key == vector_quantity:
                fields['VECTOR'] = '.TRUE.'
            yield _namelist('SLCF', fields)


def _tracer_records(records, slices, burner):
    requested = {name for plane in slices for name in plane['quantities']}
    explicit = {_get(row, 'ID', '') for row in records if row[0] == 'SPEC'}
    reactions = [r for r in records if r[0] == 'REAC']
    for alias, key in (('soot', 'SOOT'), ('co', 'CARBON MONOXIDE')):
        yield_name = alias + '_yield'
        output_yield = burner[yield_name] if burner else max((_get(row, yield_name.upper(), 0) for row in reactions), default=0)
        if alias in requested and key not in explicit and output_yield <= 0:
            yield _namelist('SPEC', {'ID': _quoted(key)})


def _check_burner_support(records, support_ids):
    """Do not put a non-HT3D prescribed VENT on a 3-D conducting obstruction."""
    if any(_get(row, 'ID', '') in support_ids for row in fire.bulk_obstructions(records)):
        raise ValueError('指定的燃烧面位于三维导热物体上。请选择独立燃烧器，或改选使用 1D 导热的面。')


def _fire_records(records, burner, t_begin):
    prefix = burner.get('name', CASE_PREFIX)
    reactions = [r for r in records if r[0] == 'REAC']
    existing = next((r for r in reactions if _get(r, 'FUEL', '').upper() == burner['fuel']), None)
    if reactions and (len(reactions) != 1 or existing is None):
        raise ValueError('新火源的燃料与已有材料热解反应不一致，请使用同一燃料。')
    reaction = _rewrite(existing, 'REAC', {'FUEL': _quoted(burner['fuel']), 'CO_YIELD': repr(burner['co_yield']),
                                           'SOOT_YIELD': repr(burner['soot_yield'])})
    lines = []
    burner_surface = {'ID': _quoted(prefix), 'HRRPUA': format(burner['hrrpua_kw_m2'], '.12g'),
                      'RAMP_Q': _quoted(prefix + '_Q'), 'RGB': '178,65,35'}
    if burner.get('faces'):
        _check_burner_support(records, {patch['obst_id'] for patch in burner['faces']})
        for i, patch in enumerate(burner['faces'], 1):
            surface = f'{prefix}_SURF{i}'
            fields = {**burner_surface, 'ID': _quoted(surface)}
            lines.append(_namelist('SURF', fields))
            lines.append(_namelist('VENT', {'ID': _quoted(f'{prefix}_FACE{i}'), 'XB': _numbers(patch['xb']),
                                          'IOR': patch['ior'], 'SURF_ID': _quoted(surface)}))
    else:
        lines.append(_namelist('SURF', burner_surface))
        if burner['block_xb']:
            block_fields = {'ID': _quoted(prefix + '_BLOCK'), 'XB': _numbers(burner['block_xb']),
                            'PERMIT_HOLE': '.FALSE.', 'SURF_IDS': ','.join(map(_quoted, (prefix, 'INERT', 'INERT')))}
            lines.append(_namelist('OBST', block_fields))
        else:
            _check_burner_support(records, set(burner['support_ids']))
            lines.append(_namelist('VENT', {'ID': _quoted(prefix + '_PATCH'), 'XB': _numbers(burner['xb']),
                                          'IOR': '3', 'SURF_ID': _quoted(prefix)}))
    # For an already active surface FDS evaluates RAMP_Q against absolute time.
    lines.extend(_namelist('RAMP', {'ID': _quoted(prefix + '_Q'), 'T': repr(t_begin + t), 'F': repr(f)})
                 for t, f in burner['ramp'])
    return existing, reaction, lines


def _wall_records(records, conditions):
    if not conditions:
        return [], []
    patches, surfaces = [], {}
    defined = {_get(record, 'ID', '') for record in records if record[0] == 'SURF'}
    for record in records:
        if record[0] != 'OBST':
            continue
        identity = _get(record, 'ID', '')
        boundary = conditions.get(identity)
        if not boundary or boundary['mode'] == 'default':
            continue
        if (_get(record, 'SURF_ID', 'INERT') != 'INERT'
                or {'SURF_IDS', 'SURF_ID6', 'MATL_ID'}.intersection(thermal._fields(record[3]))):
            raise ValueError(f'物块 {identity} 已有材料或专用表面，无法覆盖为关闭导热的壁面条件。')
        mode = boundary['mode']
        surface = boundary['surface']
        if surface in defined:
            raise ValueError(f'壁面名称 {surface} 与已有 FDS 表面重复。')
        field = WALL_CONDITIONS[mode][0]
        if mode == 'adiabatic':
            value = '.TRUE.'
        else:
            value = repr(boundary['value'] / 1000 if mode == 'heat_flux' else boundary['value'])
        surfaces[surface] = _namelist('SURF', {'ID': _quoted(surface), field: value})
        patches.append((record[1], record[2], _rewrite(record, 'OBST', {'SURF_ID': _quoted(surface)})))
    return patches, list(surfaces.values())


def apply(path, spec, output=None, *, thermal_assignments=None):
    """Write an FDS scenario atomically; preview and export share snapped geometry."""
    source, text, records, bom = _read(path)
    destination = materials._fds_path(output if output is not None else source)
    mesh, xb, plan = _plan(source, records, spec, thermal_assignments)
    settings = plan['settings']
    newline = '\r\n' if '\r\n' in text else '\n'
    _, start, end, _ = mesh
    mesh_lines = [_namelist('MESH', {'ID': _quoted(m['id']), 'IJK': _numbers(m['ijk']),
                                     'XB': _numbers(m['xb']), 'MPI_PROCESS': m['mpi_process']})
                  for m in plan['meshes']]
    explicit_boundaries = settings['boundaries'] is not None
    patches, vent_changes = meshes._boundary_vents(text, records, xb) if len(mesh_lines) > 1 and not explicit_boundaries else ([], [])
    patches.append((start, end, newline.join(mesh_lines)))
    if settings['chid'] is not None:
        head = _one(records, 'HEAD')
        header = _rewrite(head, 'HEAD', {'CHID': _quoted(settings['chid'])}, first=('CHID',))
        if head:
            patches.append((head[1], head[2], header))
        else:
            offset = records[0][1]
            patches.append((offset, offset, header + newline))
    insertions = []
    if explicit_boundaries:
        patches.extend((r[1], r[2], '') for r in records if r[0] == 'VENT' and _on_exterior(r, xb))
        insertions.extend(_boundary_records(records, plan['boundaries']))
    for old, record in _configuration(records, settings):
        if old:
            patches.append((old[1], old[2], record))
        else:
            insertions.append(record)
    if spec.get('wind') is not None:
        old = _one(records, 'WIND')
        wind = settings['wind']
        record = _namelist('WIND', {'SPEED': repr(wind['speed']), 'DIRECTION': repr(wind['direction'])}) if wind['enabled'] else ''
        if old:
            patches.append((old[1], old[2], record))
        elif record:
            insertions.append(record)
    # The configured slices own the slice outputs. Keep device and boundary output records.
    patches.extend((start, end, '') for kind, start, end, _ in records if kind == 'SLCF')
    insertions.extend(_slice_records(plan['slices']))
    boundary_edits, boundary_outputs = _boundary_outputs(records, settings['boundary_quantities'])
    patches.extend(boundary_edits)
    insertions.extend(boundary_outputs)
    burners = plan['burners'] or ([plan['burner']] if plan['burner'] else [])
    insertions.extend(_tracer_records(records, plan['slices'], burners[0] if burners else None))
    wall_edits, wall_surfaces = _wall_records(records, plan['wall_conditions'])
    patches.extend(wall_edits)
    insertions.extend(wall_surfaces)
    insulated = []
    if settings['wall_mode'] == 'adiabatic':
        solid_positions = {record[1] for record in fire.bulk_obstructions(records)}
        for record in records:
            if record[0] != 'OBST':
                continue
            identity = _get(record, 'ID', '')
            if identity.lower().split('_')[0] in SHELL and identity not in plan['wall_conditions']:
                if record[1] in solid_positions:
                    raise ValueError('已确认三维导热的围护构件不能同时选用绝热边界。')
                replacement = _rewrite(record, 'OBST', {'SURF_ID': _quoted(ADIABATIC_ID)},
                                       remove=('SURF_IDS', 'SURF_ID6'))
                patches.append((record[1], record[2], replacement))
                insulated.append(identity)
        if insulated:
            insertions.append(_namelist('SURF', {'ID': _quoted(ADIABATIC_ID), 'ADIABATIC': '.TRUE.'}))
    if burners:
        occupied = {(record[0], _get(record, 'ID', None)) for record in records
                    if record[0] in {'OBST', 'SURF', 'VENT', 'RAMP'}}
        for i, burner in enumerate(burners):
            reaction, replaced, fire_lines = _fire_records(records, burner, settings['t_begin'])
            names = {(record[0], _get(record, 'ID', None)) for record in materials._records('\n'.join(fire_lines))}
            if conflict := names & occupied:
                fields = '、'.join(f'{kind} {identity}' for kind, identity in sorted(conflict))
                raise ValueError(f'火源名称与现有配置重复：{fields}。请以原始几何配置为起点。')
            occupied.update(names)
            if i == 0:
                if reaction:
                    patches.append((reaction[1], reaction[2], replaced))
                else:
                    insertions.append(replaced)
            insertions.extend(fire_lines)
    tail = _one(records, 'TAIL', required=True)
    if insertions:
        patches.append((tail[1], tail[1], newline.join(insertions) + newline))
    for start, end, replacement in sorted(patches, reverse=True):
        text = text[:start] + replacement + text[end:]
    previous = '! No initial fire/ignition source is inserted; geometry and simulation time are unchanged.'
    message = ('! The workbench adds the prescribed burner defined below.' if burners
               else '! No prescribed burner is enabled for this scenario.')
    text = text.replace(previous, message)
    materials._atomic_write(destination, (b'\xef\xbb\xbf' if bom else b'') + text.encode('utf-8'))
    return {**plan, 'source': str(source), 'output': str(destination), 'adiabatic_obsts': insulated,
            'boundary_vent_conversions': vent_changes}

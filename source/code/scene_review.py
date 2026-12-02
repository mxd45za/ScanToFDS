"""Review semantic objects and place floor-supported Cartesian chair templates."""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
from uuid import uuid4

import materials
import quality
from seat_spec import DEFAULTS, dimensions, leg_corner_cells, seat_color


ROOT = Path(__file__).resolve().parents[1]
CLASSES = dict(floor='地面', wall='墙面', ceiling='天花板', column='柱子', beam='梁',
               door='门', window='窗', table='桌子', chair='椅子', sofa='沙发',
               cabinet='柜子', bookcase='书架', computer='电脑', board='板面',
               support='支架', bed='床', equipment='机械设备', clutter='杂物', object='待辨认物体')
ALIASES = {'station': 'table', 'platform': 'table', 'desk': 'table', 'storage': 'cabinet'}
ISSUE_REASONS = {'class', 'size', 'angle', 'position', 'conflict', 'duplicate', 'incorrect_detection', 'unsure'}
CHAIR_REASONS = {'missed_detection', 'count_low', 'scenario_addition', 'unsure'}
FURNITURE = {'table', 'chair', 'sofa', 'cabinet', 'bookcase', 'computer', 'support', 'clutter', 'object'}
EPS = 1.e-7


def _class(kind):
    return ALIASES.get(kind, kind if kind in CLASSES else 'object')


def _apply_cabinet_spec(box, spec):
    box['cabinet_material_profile'] = spec['material']
    if spec['type'] != 'unknown':
        box.update(cabinet_type=spec['type'], cabinet_type_source='confirmed')
    elif box.get('cabinet_type_source') != 'predicted_class':
        box.update(cabinet_type='unknown', cabinet_type_source='unresolved')


def _intersects(a, b):
    return all(min(a[i + 1], b[i + 1]) - max(a[i], b[i]) > EPS for i in (0, 2, 4))


def _wall_groups(boxes, indices, cell):
    # Use the normal interval to distinguish planes and follow along-wall
    # contact. Vertical lintels and split panels remain members of one wall.
    groups = []
    for index in indices:
        xb = boxes[index]['xb']
        axis = 0 if xb[1] - xb[0] <= xb[3] - xb[2] else 2
        along = 2 - axis
        key = (axis, round((xb[axis] + xb[axis + 1]) / (2 * cell), 5))
        lo, hi = xb[along:along + 2]
        matches = [g for g in groups if g['key'] == key and lo <= g['hi'] + EPS and hi >= g['lo'] - EPS]
        merged = {'key': key, 'lo': lo, 'hi': hi, 'indices': [index]}
        for group in matches:
            groups.remove(group)
            merged['lo'] = min(merged['lo'], group['lo'])
            merged['hi'] = max(merged['hi'], group['hi'])
            merged['indices'].extend(group['indices'])
        groups.append(merged)
    return [sorted(g['indices']) for g in groups]


def groups_for(geometry):
    boxes = geometry['boxes']
    owners, consumed = [], set()
    for entity in geometry.get('template_objects', []) + geometry.get('element_objects', []):
        indices = sorted(set(entity.get('box_indices', [])) - consumed)
        if not indices or any(not 0 <= i < len(boxes) for i in indices):
            continue
        owners.append((_class(entity.get('kind', boxes[indices[0]]['kind'])), indices))
        consumed.update(indices)
    loose = defaultdict(list)
    walls = []
    for index, box in enumerate(boxes):
        if index in consumed:
            continue
        kind = _class(box.get('kind', 'object'))
        if kind == 'wall':
            walls.append(index)
            continue
        key = (box.get('object_id') or index) if kind not in {'floor', 'ceiling'} else kind
        loose[kind, key].append(index)
    owners.extend((kind, members) for (kind, _), members in loose.items())
    owners.extend(('wall', indices) for indices in _wall_groups(boxes, walls, float(geometry['cell'])))
    numbers = Counter()
    groups = []
    for kind, indices in sorted(owners, key=lambda group: min(group[1])):
        numbers[kind] += 1
        parts = [boxes[i].get('fds_id', f"{boxes[i]['kind']}_{i + 1:05d}") for i in indices]
        groups.append({'id': f'{kind}_{min(indices) + 1:05d}', 'kind': kind,
                       'name': CLASSES[kind] + ' ' + str(numbers[kind]), 'parts': parts,
                       'part_indices': indices})
    return groups


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _envelope(parts):
    return [bound(p['xb'][i] for p in parts) for i, bound in enumerate((min, max) * 3)]


def _gap(a, b):
    return math.hypot(*(max(a[i] - b[i + 1], b[i] - a[i + 1], 0.) for i in (0, 2)))


class SceneReview:
    def __init__(self, stage, material_config, mode, heat_model, *, state_root=None):
        self.stage = Path(stage)
        self.source_deck = self.stage.read_text(encoding='ascii')
        self.report = json.loads(self.stage.with_suffix('.json').read_bytes())
        self.geometry = self.report['geometry']
        self.boxes = self.geometry['boxes']
        self.cell = float(self.geometry['cell'])
        self.domain = self.geometry['domain']
        self.groups = groups_for(self.geometry)
        self.by_id = {g['id']: g for g in self.groups}
        self.parts_by_group = {g['id']: [self.boxes[i] for i in g['part_indices']] for g in self.groups}
        self.bounds_by_group = {key: _envelope(parts) for key, parts in self.parts_by_group.items()}
        self.mode = mode
        self.heat_model = heat_model
        self.config, _ = materials._thermal_policy(json.loads(Path(material_config).read_bytes()))
        self.kinetics = (json.loads((ROOT / 'config' / 'fire.json').read_bytes())['materials']
                         if mode == 'pyrolysis' else {})
        self.state_root = Path(state_root) if state_root else ROOT / 'model' / 'review' / 'scenes'
        baseline = {'mesh': self.domain, 'cell': self.cell,
                    'groups': [(g['id'], [(self.boxes[i]['kind'], self.boxes[i].get('role'), self.boxes[i]['xb'])
                                         for i in g['part_indices']]) for g in self.groups],
                    'holes': [h['xb'] for h in self.geometry.get('holes', [])],
                    'labels': self.report['prediction']['prediction_labels_sha256']}
        self.baseline_hash = hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()
        source_hash = self.report['source']['sha256']
        self.scene_path = self.state_root / f'{source_hash[:16]}_{self.baseline_hash[:12]}.json'

    def load(self, *, restore=True):
        empty = {'labels': {}, 'chairs': [], 'issues': {}, 'rejected_learned': [], 'cabinet_specs': {}}
        if not restore or not self.scene_path.exists():
            return empty
        saved = json.loads(self.scene_path.read_bytes())
        if (saved.get('source_sha256') != self.report['source']['sha256']
                or saved.get('baseline_sha256') != self.baseline_hash):
            print('当前几何与之前的复核记录不同，已跳过自动恢复。', flush=True)
            return empty
        edits = {**empty, **saved['edits']}
        edits['chairs'] = [{'reason': 'unsure', **chair, **dimensions(chair)} for chair in edits['chairs']]
        return edits

    def saved_wall_edits(self):
        """Restore only wall removals confirmed on this exact scan and baseline."""
        saved = self.load()
        walls = {}
        for group in self.groups:
            if group['kind'] != 'wall':
                continue
            parts = {part for part, index in zip(group['parts'], group['part_indices'])
                     if self.boxes[index]['kind'] == 'wall'}
            if parts:
                walls[group['id']] = parts

        excluded = saved.get('excluded_walls', [])
        omitted = {key for key in excluded if isinstance(key, str) and key in walls} if isinstance(excluded, list) else set()
        confirmed = saved.get('open_boundaries', [])
        open_boundaries = ({key for key in confirmed if isinstance(key, str) and key in omitted}
                           if isinstance(confirmed, list) else set())
        available_parts = {part for key, parts in walls.items() if key not in omitted for part in parts}
        deletes = saved.get('block_edits', [])
        block_edits = []
        if isinstance(deletes, list):
            for row in deletes:
                key = row.get('id') if isinstance(row, dict) else None
                if isinstance(key, str) and key in available_parts and row.get('delete') is True:
                    block_edits.append(copy.deepcopy(row))
                    available_parts.remove(key)
        result = {'excluded_walls': sorted(omitted), 'open_boundaries': sorted(open_boundaries), 'block_edits': block_edits}
        return {key: value for key, value in result.items() if value}

    def save(self, edits):
        self.state_root.mkdir(parents=True, exist_ok=True)
        record = {'schema': 2, 'source_sha256': self.report['source']['sha256'],
                  'baseline_sha256': self.baseline_hash, 'edits': edits}
        materials._atomic_write(self.scene_path, (json.dumps(record, ensure_ascii=False, indent=2) + '\n').encode())

    def log_training(self, edits, receipts):
        directory = self.state_root.with_name('training') / self.scene_path.stem
        directory.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now(timezone.utc)
        record = {'utc': timestamp.isoformat(), 'source': self.report['source']['sha256'],
                  'baseline': self.baseline_hash, 'edits': edits, 'training': receipts}
        path = directory / (timestamp.strftime('%Y%m%d_%H%M%S') + '_' + uuid4().hex[:8] + '.json')
        materials._atomic_write(path, (json.dumps(record, ensure_ascii=False, indent=2) + '\n').encode())

    def material_info(self, items):
        seen = {}
        for index, box in items:
            kind = box['kind']
            obst_id = f'{kind}_{index + 1:05d}'
            assignment = materials._assignment(obst_id, box['xb'], 0, [box], self.config,
                                               'thermal' if self.mode == 'pyrolysis' else self.mode,
                                               self.heat_model, None, {})
            key = assignment['material'], assignment['status'], assignment['heat_model']
            if key not in seen:
                spec = self.config['materials'].get(key[0]) or self.config['materials']['UNKNOWN']
                ref = self.kinetics.get('MAT_' + key[0]) if key[0] and key[2] == 'ht3d' else None
                varies = key[0] == 'PINE' and ref is not None
                seen[key] = {'name': spec.get('name', key[0]), 'material': key[0], 'count': 0,
                             'density': spec['density'], 'specific_heat': '随温度变化' if varies else spec['specific_heat'],
                             'conductivity': '随温度变化' if varies else spec['conductivity'],
                             'pyrolysis': bool(ref)}
                if key[1] == 'unresolved':
                    seen[key]['name'] += '（保留几何占位）'
            seen[key]['count'] += 1
        return {'summary': '、'.join(p['name'] for p in seen.values()), 'parts': list(seen.values()),
                'sample_notes': ('材料按类别和部件套用参考值。松木的比热和导热率随温度变化。'
                                 if any(isinstance(p['specific_heat'], str) for p in seen.values()) else
                                 '材料按类别和部件套用参考值。')}

    def display_groups(self, suggestions=()):
        proposed = {s['id']: s['kind'] for s in suggestions if s['kind'] in CLASSES
                    and s.get('method') != 'confirmed_same_source_object'}
        output = []
        for group in self.groups:
            items = [(i, self.boxes[i]) for i in group['part_indices']]
            payload = {**group, 'material': self.material_info(items),
                           'materials_by_kind': {kind: self.material_info([(i, {**box, 'kind': kind}) for i, box in items])
                                                 for kind in CLASSES if kind != group['kind']},
                           'suggested_kind': proposed.get(group['id']), 'diagnostics': self.diagnostics(group)}
            if group['kind'] == 'chair':
                payload['edit_pose'] = self.edit_pose(group)
            if group['kind'] in materials.CABINET_KINDS:
                type_sources = {(box.get('cabinet_type', 'unknown'), box.get('cabinet_type_source', 'unresolved'))
                                for _, box in items}
                cabinet_type, type_source = next(iter(type_sources)) if len(type_sources) == 1 else ('unknown', 'unresolved')
                profiles = {box.get('cabinet_material_profile', 'auto') for _, box in items}
                payload['cabinet_spec'] = {
                    'type': cabinet_type if type_source == 'confirmed' else 'unknown',
                    'suggested_type': cabinet_type if type_source == 'predicted_class' and cabinet_type != 'unknown' else None,
                    'type_source': type_source,
                    'material': next(iter(profiles)) if len(profiles) == 1 else 'auto',
                }
            output.append(payload)
        return output

    def edit_pose(self, group):
        parts = self.parts_by_group[group['id']]
        bounds = self.bounds_by_group[group['id']]
        seats = [p['xb'] for p in parts if 'seat' in p.get('role', '')]
        if not seats:
            return None
        seat = max(seats, key=lambda b: (b[1] - b[0]) * (b[3] - b[2]))
        x, y = (sum(seat[i:i + 2]) / 2 for i in (0, 2))
        floors = [b['xb'][5] for b in self.boxes if b['kind'] == 'floor'
                  and b['xb'][0] <= x <= b['xb'][1] and b['xb'][2] <= y <= b['xb'][3]
                  and b['xb'][5] <= seat[4] + EPS]
        if not floors:
            return None
        z = max(floors)
        backs = [p for p in parts if 'back' in p.get('role', '')]
        yaw = 0
        if backs:
            back = _envelope(backs)
            dx, dy = sum(back[:2]) / 2 - x, sum(back[2:4]) / 2 - y
            yaw = (270 if dx > 0 else 90) if abs(dx) > abs(dy) else (0 if dy > 0 else 180)
        horizontal = (seat[1] - seat[0], seat[3] - seat[2])
        width, depth = horizontal[::-1] if yaw % 180 else horizontal
        confirmed_stool = any(p.get('seat_template') == 'stool' for p in parts)
        height = seat[5] - z
        total = bounds[5] - z
        if not backs and not confirmed_stool:
            total = height + DEFAULTS['chair']['total_height_m'] - DEFAULTS['chair']['seat_height_m']
        values = {'template': 'stool' if confirmed_stool else 'chair', 'width_m': round(width, 8),
                  'depth_m': round(depth, 8), 'seat_height_m': round(height, 8), 'total_height_m': round(total, 8)}
        try:
            return {'x': x, 'y': y, 'z': z, 'yaw_deg': yaw, **dimensions(values)}
        except ValueError:
            return None

    def diagnostics(self, group):
        identity = group['id']
        parts = self.parts_by_group[identity]
        xb = self.bounds_by_group[identity]
        dims = [xb[i + 1] - xb[i] for i in (0, 2, 4)]
        messages = [f'当前几何 X×Y×Z 为 {dims[0]:.2f} × {dims[1]:.2f} × {dims[2]:.2f} m。']
        if group['kind'] == 'chair':
            backs = [p for p in parts if 'back' in p.get('role', '')]
            if any(p.get('role') == 'completed_chair_back_template_slab' for p in backs):
                messages.append('靠背由局部点云和相近座椅补齐，请核对宽度和朝向。')
            elif not backs and not any(p.get('seat_template') == 'stool' for p in parts):
                messages.append('靠背待确认。编辑会提供靠背椅模板，确认是板凳时可以手动选择。')
        if group['kind'] == 'sofa':
            roles = {part.get('role', '') for part in parts}
            if len(parts) == 1:
                messages.append('目前只有一个包络块，请核对座面、靠背和扶手。')
            elif not any('arm' in str(role) for role in roles):
                messages.append('当前模板没有单独的扶手，请对照扫描核对。')
            fit = next((part['evidence'] for part in parts if part.get('role') == 'sofa_base'), {})
            styles = {'two_arms': '双扶手', 'one_arm': '单侧扶手', 'armless': '无扶手'}
            if fit.get('style') in styles:
                options = list(dict.fromkeys(styles[item['style']] for item in fit.get('available_styles', [])
                                             if item.get('style') in styles))
                messages.append('沙发款式为' + styles[fit['style']] + '。' +
                                ('本次可比较的简化样式有' + '、'.join(options) + '。' if len(options) > 1 else ''))
                if fit.get('arm_height_aligned'):
                    messages.append('两侧扶手已按同一网格标高重建。')
            if 'seat_height_m' in fit:
                side = '低' if fit.get('back_side') == 'min' else '高'
                messages.append(f"座面相对底座高 {fit['seat_height_m']:.2f} m，靠背在 {fit['back_axis']} {side}侧。")
                if fit.get('review_reasons'):
                    messages.append('靠背方向或座面高度有估计项，请对照点云核对。')
        if group['kind'] in FURNITURE:
            nearby = []
            for other in self.groups:
                if other['id'] == identity or other['kind'] not in FURNITURE:
                    continue
                other_bounds = self.bounds_by_group[other['id']]
                if (_gap(xb, other_bounds) > self.cell + EPS
                        or min(xb[5], other_bounds[5]) - max(xb[4], other_bounds[4]) <= EPS):
                    continue
                distances = [_gap(a['xb'], b['xb']) for a in parts for b in self.parts_by_group[other['id']]
                             if min(a['xb'][5], b['xb'][5]) - max(a['xb'][4], b['xb'][4]) > EPS]
                if distances and min(distances) <= self.cell + EPS:
                    nearby.append((min(distances), other['name']))
            if nearby:
                gap, name = min(nearby)
                messages.append(f'与{name}的最近水平间隙为 {gap:.2f} m，请核对实际摆放。')
        return messages

    def _replaced_indices(self, placement):
        target = placement.get('replaces')
        if target is None:
            return set()
        group = self.by_id.get(target) if isinstance(target, str) else None
        if not group or group['kind'] != 'chair':
            raise ValueError('只能调整当前识别出的椅凳。')
        overrides = self.config.get('overrides', {})
        if any(part in overrides for part in group['parts']):
            raise ValueError('这把椅凳的部件有专用材料，需要先在材料配置中处理。')
        return set(group['part_indices'])

    def _chair(self, placement, exclude=()):
        if not isinstance(placement, dict):
            raise ValueError('椅子应有位置和方向。')
        identity = placement.get('id')
        if not isinstance(identity, str) or re.fullmatch(r'chair_new_[0-9]{1,9}', identity) is None:
            raise ValueError('椅子编号无效。')
        x, y, z, yaw = (placement.get(key) for key in ('x', 'y', 'z', 'yaw_deg'))
        if not all(map(_finite, (x, y, z, yaw))) or yaw not in (0, 90, 180, 270):
            raise ValueError('请选择有效地面位置和 90° 的整数倍方向。')
        requested = dimensions(placement)
        stool = requested['template'] == 'stool'
        revised = placement.get('replaces') is not None
        origin = placement.get('origin')
        automatic = origin in ('learned', 'learned_miss')
        omitted = self._replaced_indices(placement) | set(exclude)
        cell, domain = self.cell, self.domain
        k = round((z - domain[4]) / cell)
        if abs(domain[4] + k * cell - z) > EPS:
            raise ValueError('请选择模型内的地面。')
        minimum = 2 if stool else 3
        width, depth = (max(minimum, round(requested[name] / cell)) for name in ('width_m', 'depth_m'))
        seat_top = max(2, round(requested['seat_height_m'] / cell))
        rotated_width, rotated_depth = (depth, width) if yaw % 180 else (width, depth)
        ix = round((x - domain[0]) / cell - rotated_width / 2)
        iy = round((y - domain[2]) / cell - rotated_depth / 2)

        def make(bounds, role):
            a, b, c, d, lo, hi = bounds
            if yaw == 90:
                a, b, c, d = depth - d, depth - c, a, b
            elif yaw == 180:
                a, b, c, d = width - b, width - a, depth - d, depth - c
            elif yaw == 270:
                a, b, c, d = c, d, width - b, width - a
            xb = [round(domain[axis] + cell * value, 8) for axis, value in
                  zip((0, 0, 2, 2, 4, 4), (ix + a, ix + b, iy + c, iy + d, k + lo, k + hi))]
            return {'xb': xb, 'kind': 'chair', 'rgb': seat_color(role), 'role': role,
                    'seat_template': requested['template'],
                    'object_id': identity, 'source': (f'{origin}_seat_template' if automatic else
                                                      ('user_revised_chair_template' if revised else 'user_placed_chair_template')),
                    'user_added': not revised and not automatic, 'user_revised': revised and not automatic}

        parts = [make((0, width, 0, depth, seat_top - 1, seat_top), 'manual_seat')]
        if not stool:
            back_top = max(seat_top + 1, round(requested['total_height_m'] / cell))
            parts.append(make((0, width, depth - 1, depth, seat_top, back_top), 'manual_back'))
        floors = [b['xb'] for b in self.boxes if b['kind'] == 'floor' and abs(b['xb'][5] - z) <= EPS]
        for a, b in leg_corner_cells(width, depth):
            leg = make((a, a + 1, b, b + 1, 0, seat_top - 1), 'chair_leg')
            xb = leg['xb']
            if not any(all(f[i] <= xb[i] + EPS and xb[i + 1] <= f[i + 1] + EPS for i in (0, 2)) for f in floors):
                raise ValueError('每个脚都需要落在模型地面上，请换位置或调整尺寸。')
            parts.append(leg)
        for part in parts:
            xb = part['xb']
            if any(xb[i] < domain[i] - EPS or xb[i + 1] > domain[i + 1] + EPS for i in (0, 2, 4)):
                raise ValueError('椅子超出计算域。')
            collision = next((b for i, b in enumerate(self.boxes) if i not in omitted and _intersects(xb, b['xb'])), None)
            if collision:
                raise ValueError('椅子与' + CLASSES[_class(collision['kind'])] + '相交，请移动或旋转。')
            if any(_intersects(xb, hole['xb']) for hole in self.geometry.get('holes', [])):
                raise ValueError('椅子挡住了模型中的开口，请换一个位置。')
        return parts

    def preview(self, placement):
        parts = self._chair(placement)
        return {'chair': {**placement, **dimensions(placement)},
                'boxes': [{**box, 'id': placement['id'] + '_' + str(index)}
                          for index, box in enumerate(parts, 1)],
                'actual': self._actual_seat_dimensions(placement, parts),
                'material': self.material_info(enumerate(parts, len(self.boxes)))}

    def _actual_seat_dimensions(self, placement, parts):
        seat = parts[0]['xb']
        a = [seat[1] - seat[0], seat[3] - seat[2]]
        width, depth = a[::-1] if placement['yaw_deg'] % 180 else a
        z = placement['z']
        return {'width_m': round(width, 8), 'depth_m': round(depth, 8),
                'seat_height_m': round(seat[5] - z, 8),
                'total_height_m': round(max(part['xb'][5] for part in parts) - z, 8),
                'leg_count': sum(part['role'] == 'chair_leg' for part in parts), 'cell_m': self.cell}

    def chair_material(self):
        return self.material_info([(len(self.boxes), {'kind': 'chair', 'xb': [0, 1, 0, 1, 0, 1], 'role': 'manual_seat'}),
                                   (len(self.boxes) + 1, {'kind': 'chair', 'xb': [0, 1, 0, 1, 0, 1], 'role': 'manual_back'}),
                                   *((len(self.boxes) + i, {'kind': 'chair', 'xb': [0, 1, 0, 1, 0, 1], 'role': 'chair_leg'})
                                     for i in range(2, 6))])

    def plan(self, edits, *, allow_conflicts_for=None):
        from fds_io import COLORS

        labels, chairs, issues = edits.get('labels', {}), edits.get('chairs', []), edits.get('issues', {})
        cabinet_specs = edits.get('cabinet_specs', {})
        if (not isinstance(labels, dict) or not isinstance(chairs, list)
                or not isinstance(issues, dict) or not isinstance(cabinet_specs, dict)):
            raise ValueError('几何复核结果格式无效。')
        clean_issues = {}
        for key, issue in issues.items():
            if key not in self.by_id or not isinstance(issue, dict):
                raise ValueError('问题记录必须对应当前模型的物体。')
            reasons, note = issue.get('reasons', []), issue.get('note', '')
            if (not isinstance(reasons, list) or any(not isinstance(reason, str) or reason not in ISSUE_REASONS
                                                     for reason in reasons)
                    or not isinstance(note, str) or len(note) > 300):
                raise ValueError('请选择有效的问题原因，备注最多 300 字。')
            clean_issues[key] = {'reasons': list(dict.fromkeys(reasons)) or ['unsure'], 'note': note.strip()}
        conflict = 'conflict' in clean_issues.get(allow_conflicts_for, {}).get('reasons', ())

        def check_draft(message, result, draft):
            if result['passed']:
                return
            pairs = result.get('positive_volume_overlap_pairs', ())
            if conflict and pairs and result['errors'] == [f'{len(pairs)} positive-volume OBST intersections']:
                from block_review import payload
                owners = payload(draft, self.groups)
                if all(allow_conflicts_for in (owners[pair['a']]['group_id'], owners[pair['b']]['group_id'])
                       for pair in pairs):
                    return
            raise ValueError(message + '；'.join(result['errors'][:4]))

        geometry = copy.deepcopy(self.geometry)
        output = geometry['boxes']
        changed = {}
        edited_index = {}
        for key, kind in labels.items():
            if key not in self.by_id or not isinstance(kind, str) or kind not in CLASSES:
                raise ValueError('收到未知物体或类别。')
            original = self.by_id[key]
            if kind == original['kind']:
                continue
            changed[key] = kind
            for index in original['part_indices']:
                rgb = seat_color(output[index].get('role', '')) if kind == 'chair' else list(COLORS.get(kind, COLORS['object']))
                output[index].update(kind=kind, rgb=rgb,
                                     reviewed_previous_kind=self.boxes[index]['kind'])
                if 'fds_id' in output[index]:
                    suffix = output[index]['fds_id'].rsplit('_', 1)[-1]
                    output[index]['fds_id'] = f'{kind}_{suffix}'
                output[index]['opacity'] = .4 if kind in ('floor', 'wall', 'ceiling') else 1.
                edited_index[index] = kind
        for obj in geometry.get('template_objects', []) + geometry.get('element_objects', []):
            indices = obj.get('box_indices', [])
            if indices and all(i in edited_index for i in indices):
                obj['kind'] = edited_index[indices[0]]
        clean_cabinet_specs = {}
        new_cabinet_specs = {}
        for key, spec in cabinet_specs.items():
            original = self.by_id.get(key)
            is_new = original is None and isinstance(key, str) and re.fullmatch(r'user_(group|obst)_\d{1,10}', key)
            if (not isinstance(spec, dict) or not (is_new or original)
                    or (original and changed.get(key, original['kind']) not in materials.CABINET_KINDS)):
                raise ValueError('柜体设置必须对应当前模型的柜子或书柜。')
            cabinet_type, material = spec.get('type'), spec.get('material')
            if (not isinstance(cabinet_type, str) or cabinet_type not in materials.CABINET_TYPES
                    or not isinstance(material, str) or material not in materials.CABINET_MATERIAL_CHOICES):
                raise ValueError('请选择有效的柜体用途和材料。')
            if material != 'auto' and material not in self.config['profiles']:
                raise ValueError('当前材料配置缺少预设 ' + material + '。')
            clean_cabinet_specs[key] = {'type': cabinet_type, 'material': material}
            if is_new:
                new_cabinet_specs[key] = clean_cabinet_specs[key]
                continue
            for index in original['part_indices']:
                _apply_cabinet_spec(output[index], clean_cabinet_specs[key])
        removed = set()
        for chair in chairs:
            if not isinstance(chair, dict):
                raise ValueError('椅凳修改必须包含位置、方向和尺寸。')
            indices = self._replaced_indices(chair)
            if removed.intersection(indices):
                raise ValueError('同一件椅凳只能保留一份修改。')
            if chair.get('replaces') in changed:
                raise ValueError('调整椅凳几何时，请保留椅凳类别。')
            removed.update(indices)

        if removed:
            kept = [i for i in range(len(output)) if i not in removed]
            index_map = {old: index for index, old in enumerate(kept)}
            output = geometry['boxes'] = [output[i] for i in kept]
            for old, box in zip(kept, output):
                box['fds_id'] = f"{box['kind']}_{old + 1:05d}"
            for key in ('template_objects', 'element_objects', 'holes'):
                entries = []
                for obj in geometry.get(key, []):
                    if 'box_indices' in obj:
                        obj['box_indices'] = [index_map[i] for i in obj['box_indices'] if i in index_map]
                        if not obj['box_indices']:
                            continue
                    if 'wall_indices' in obj:
                        obj['wall_indices'] = [index_map[i] for i in obj['wall_indices'] if i in index_map]
                    entries.append(obj)
                geometry[key] = entries

        identities = set()
        inserted = []
        next_id = len(self.boxes) + 1
        chair_records = []
        for chair in chairs:
            parts = self._chair(chair, exclude=removed)
            identity = chair['id']
            reason = chair.get('reason', 'unsure')
            target = chair.get('replaces')
            origin = chair.get('origin')
            if not isinstance(reason, str) or reason not in CHAIR_REASONS:
                raise ValueError('请选择有效的新增椅子原因。')
            if origin not in (None, 'learned', 'learned_miss') or (origin == 'learned' and target is None) or (origin == 'learned_miss' and target is not None):
                raise ValueError('学习建议的来源与当前椅凳不匹配。')
            confirmed = chair.get('confirmed_miss', False)
            if not isinstance(confirmed, bool) or (confirmed and (target or origin or reason not in ('missed_detection', 'count_low'))):
                raise ValueError('只有经人工确认的漏检补放椅凳可以作为学习样本。')
            if identity in identities:
                raise ValueError('出现重复的椅子编号。')
            identities.add(identity)
            if any(_intersects(p['xb'], b['xb']) for p in parts for b in inserted):
                raise ValueError('新摆放的椅子相交，请移动其中一把。')
            indices = list(range(len(output), len(output) + len(parts)))
            for box in parts:
                box['fds_id'] = f'chair_{next_id:05d}'
                box['review_group_id'] = target or identity
                next_id += 1
            inserted.extend(parts)
            output.extend(parts)
            placement = {**{k: chair[k] for k in ('id', 'x', 'y', 'z', 'yaw_deg')}, 'reason': reason,
                         **dimensions(chair)}
            if target is not None:
                placement['replaces'] = target
            if origin:
                placement['origin'] = origin
            if confirmed:
                placement['confirmed_miss'] = True
            chair_records.append(placement)
            geometry.setdefault('template_objects', []).append({'object_id': identity, 'kind': 'chair',
                'box_indices': indices, 'engineering_template': True, 'user_added': target is None and origin is None,
                'learning_origin': origin,
                'reviewed_group_id': target,
                'placement': placement, 'actual_dimensions': self._actual_seat_dimensions(placement, parts)})
        checked = quality.check(geometry) if changed or chairs else self.report['quality']
        if not checked['passed']:
            raise ValueError('更改后的几何无法通过检查。' + '；'.join(checked['errors'][:4]))
        canonical = {'labels': changed, 'chairs': chair_records, 'issues': clean_issues}
        if 'cabinet_specs' in edits:
            canonical['cabinet_specs'] = clean_cabinet_specs
        if 'block_edits' in edits:
            import block_review

            requests = edits['block_edits']
            confirmed = edits.get('open_boundaries', [])
            if (isinstance(requests, list) and isinstance(confirmed, list)
                    and all(isinstance(key, str) for key in confirmed)):
                # Replace older per-OBST deletions with the explicitly confirmed whole-wall operation.
                confirmed_parts = {part for key in confirmed for part in self.by_id.get(key, {}).get('parts', [])}
                requests = [row for row in requests if not (
                    isinstance(row, dict) and isinstance(row.get('id'), str)
                    and row['id'] in confirmed_parts and row.get('delete') is True)]
            geometry = block_review.apply(geometry, self.groups, requests)
            canonical['block_edits'] = copy.deepcopy(requests)
            checked = quality.check(geometry)
            check_draft('物块修改无法通过几何检查。', checked, geometry)
        for key, spec in new_cabinet_specs.items():
            members = [box for box in geometry['boxes']
                       if key == (box.get('block_group_id') or box.get('review_block_id'))]
            if not members or any(box['kind'] not in materials.CABINET_KINDS for box in members):
                raise ValueError('柜体设置必须对应当前新增的柜子或书柜。')
            for box in members:
                _apply_cabinet_spec(box, spec)
        if any(key in edits for key in ('openings', 'excluded_walls', 'open_boundaries')):
            import scan_review

            if not isinstance(edits.get('openings', []), list) or not isinstance(edits.get('excluded_walls', []), list):
                raise ValueError('门窗洞和移除的墙体需要使用列表。')
            for row in edits.get('openings', []):
                if isinstance(row, dict) and 'confirmed_wall' in row:
                    confirmed = row['confirmed_wall']
                    if type(confirmed) is not bool or (confirmed and (row.get('enabled') is not False or row.get('force'))):
                        raise ValueError('确认实墙时必须关闭开口及工况假设。')
            geometry, scan_edits = scan_review.apply_geometry(geometry, self.groups, edits)
            canonical['openings'] = copy.deepcopy(edits.get('openings', []))
            canonical['excluded_walls'] = copy.deepcopy(edits.get('excluded_walls', []))
            if 'open_boundaries' in edits:
                canonical['open_boundaries'] = scan_edits.get('open_boundaries', [])
            checked = quality.check(geometry)
            check_draft('开口修改无法通过几何检查。', checked, geometry)
        return geometry, checked, canonical

    def validate(self, edits):
        self.plan(edits)

    def write_geometry(self, destination, geometry, canonical):
        """Always render stage geometry from the original deck for every revision."""
        from fds_io import write_fds

        text = self.source_deck
        scan_edits = 'openings' in canonical or 'excluded_walls' in canonical
        if canonical['labels'] or canonical['chairs'] or canonical.get('block_edits') or scan_edits:
            ranges = [(a, b) for kind, a, b, _ in materials._records(text) if kind == 'OBST']
            if len(ranges) != len(self.boxes):
                raise ValueError('Review metadata is inconsistent with the stage deck')
            with tempfile.TemporaryDirectory(dir=self.stage.parent) as folder:
                candidate = Path(folder) / 'geometry.fds'
                write_fds(candidate, geometry)
                obs = [s for s in candidate.read_text(encoding='ascii').splitlines() if s.startswith('&OBST ')]
            for index, box in enumerate(geometry['boxes']):
                if 'fds_id' in box:
                    obs[index] = re.sub(r"ID='[^']+'", lambda _: "ID='" + box['fds_id'] + "'", obs[index], count=1)
            for index, (a, b) in reversed(list(enumerate(ranges))):
                text = text[:a] + ('\n'.join(obs) if index == 0 else '') + text[b:]
        if scan_edits:
            import scan_review

            holes = [(a, b) for kind, a, b, _ in materials._records(text) if kind == 'HOLE']
            for a, b in reversed(holes):
                text = text[:a] + text[b:]
            tail = next(a for kind, a, _, _ in materials._records(text) if kind == 'TAIL')
            text = text[:tail] + '\n'.join(scan_review.hole_lines(geometry)) + '\n' + text[tail:]
        materials._atomic_write(destination, text.encode('ascii'))

    def rebuilt_scene(self, destination, geometry, canonical):
        import fire_picker

        owners = {part: group['id'] for group in self.groups for part in group['parts']}
        # Reclassified parts retain their original numeric ID suffix.
        owners_by_suffix = {part.rsplit('_', 1)[-1]: owner for part, owner in owners.items()}
        manual = {box['fds_id']: box for box in geometry['boxes']
                  if 'block_group_id' in box or box.get('review_group_id')}
        self.write_geometry(destination, geometry, canonical)
        boxes = fire_picker.Scene(destination).payload(None)['boxes']
        for box in boxes:
            if box['id'] in manual:
                part = manual[box['id']]
                box.update(groupId=part.get('block_group_id', part.get('review_group_id')),
                           placementId=part.get('object_id'), reviewBlockId=part.get('review_block_id'))
            else:
                box['groupId'] = owners_by_suffix.get(box['id'].rsplit('_', 1)[-1])
        return {'boxes': boxes, 'obst_count': len(geometry['boxes'])}

    def apply(self, edits):
        import numpy as np
        from build_fds import summary

        geometry, checked, canonical = self.plan(edits)
        self.write_geometry(self.stage, geometry, canonical)
        self.report['geometry'] = geometry
        self.report['quality'] = checked
        self.report['summary'] = summary(geometry, np)
        self.report['export']['obst_count'] = checked['obst_count']
        return canonical

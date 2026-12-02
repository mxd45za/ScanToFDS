"""Review individual Cartesian OBSTs without renumbering unrelated solids."""
from __future__ import annotations

from collections import defaultdict
import re

import numpy as np


COLORS = {
    'floor': [164, 164, 164], 'ceiling': [170, 170, 170], 'wall': [175, 175, 175],
    'column': [170, 170, 170], 'beam': [168, 168, 168], 'door': [146, 110, 78],
    'window': [115, 181, 201], 'table': [138, 91, 57], 'chair': [166, 121, 83],
    'sofa': [171, 129, 94], 'cabinet': [128, 86, 60], 'bookcase': [148, 106, 77],
    'computer': [40, 43, 48], 'board': [176, 166, 125], 'support': [102, 84, 67],
    'clutter': [130, 127, 119], 'object': [142, 128, 115], 'bed': [158, 129, 102],
    'equipment': [119, 135, 148], 'machine': [119, 135, 148], 'platform': [138, 91, 57],
}
EPS = 1.e-7


def _id(box, index):
    return box.get('fds_id', f"{box['kind']}_{index + 1:05d}")


def _suffix(identity):
    return identity.rsplit('_', 1)[-1]


def payload(geometry, groups):
    ownership = {part: group['id'] for group in groups for part in group['parts']}
    aliases = {_suffix(part): owner for part, owner in ownership.items()}
    return [{'id': box.get('review_block_id', _id(box, i)), 'kind': box['kind'],
             'xb': box['xb'], 'group_id': box.get('block_group_id',
                box.get('review_group_id', ownership.get(_id(box, i), aliases.get(_suffix(_id(box, i))))))}
            for i, box in enumerate(geometry['boxes'])]


def _checked_xb(value, domain, cell):
    if (not isinstance(value, (list, tuple)) or len(value) != 6
            or any(isinstance(x, bool) or not isinstance(x, (float, int)) for x in value)):
        raise ValueError('物块需要六个数值坐标，按 X1/X2/Y1/Y2/Z1/Z2 输入。')
    bounds = np.asarray(value, dtype=float).reshape(3, 2)
    if not np.isfinite(bounds).all() or np.any(np.diff(bounds) <= 0.0):
        raise ValueError('物块上界需大于下界，坐标必须有限。')
    at = (bounds - domain[:, 0, None]) / cell
    fixed = (domain[:, 0, None] + cell * np.rint(at)).round(8)
    if np.any(np.diff(fixed) <= EPS):
        raise ValueError('物块网格化后无体积，请至少保留一格宽度。')
    if np.any(fixed[:, 0] < domain[:, 0] - EPS) or np.any(fixed[:, 1] > domain[:, 1] + EPS):
        raise ValueError('物块超出当前计算域。')
    return fixed.ravel().tolist()


def fit_group_records(geometry, records, ids):
    """Snap a whole-object transform while keeping thin parts at least one cell thick."""
    if (not isinstance(ids, list) or not ids or not all(isinstance(key, str) for key in ids)
            or not isinstance(records, list) or not all(isinstance(row, dict) for row in records)):
        raise ValueError('整件家具变换格式无效。')
    active = [row for row in records if row.get('id') in ids and not row.get('delete')]
    if len(active) != len(set(ids)):
        raise ValueError('整件家具的部件缺失或有重复。')
    raw = np.asarray([row['xb'] for row in active], float).reshape(-1, 3, 2)
    domain = np.asarray(geometry['domain'], float).reshape(3, 2)
    cell = float(geometry['cell'])
    if not np.isfinite(raw).all() or np.any(np.diff(raw, axis=2) <= EPS):
        raise ValueError('整件家具中有无效的部件尺寸。')
    snapped = np.empty_like(raw)
    for axis, (origin, end) in enumerate(domain):
        edges, mapping = np.unique(raw[:, axis, :].round(8), return_inverse=True)
        targets = np.rint((edges - origin) / cell).astype(int)
        predecessors = [set() for _ in edges]
        successors = [set() for _ in edges]
        for low, high in mapping.reshape(-1, 2):
            predecessors[high].add(low)
            successors[low].add(high)
        if targets[0] < 0 or targets[-1] > round((end - origin) / cell):
            raise ValueError('调整后的家具超出计算域。')
        ceilings = [int(targets[-1])] * len(edges)
        for i in range(len(edges) - 2, -1, -1):
            ceilings[i] = min([ceilings[i + 1], *(ceilings[j] - 1 for j in successors[i])])
        if ceilings[0] < targets[0] or any(i in past for i, past in enumerate(predecessors)):
            raise ValueError('目标尺寸不足以保留所有部件，请放大尺寸，或重新用更细的 --cell 建模。')
        aligned = [int(targets[0])]
        for i in range(1, len(edges)):
            floor = max([aligned[-1], *(aligned[j] + 1 for j in predecessors[i])])
            aligned.append(min(ceilings[i], max(floor, int(targets[i]))))
        snapped[:, axis, :] = (origin + cell * np.asarray(aligned)[mapping]).reshape(-1, 2)
    by_id = {row['id']: coordinates.round(8).ravel().tolist() for row, coordinates in zip(active, snapped)}
    return [{**row, 'xb': by_id[row['id']]} if row.get('id') in by_id else row for row in records]


def apply(geometry, groups, records):
    """Apply an entire draft from original IDs, validating bounds and ownership."""
    if not isinstance(records, list) or len(records) > 500:
        raise ValueError('物块修改需为列表，本次最多提交 500 项。')
    if not records:
        return geometry
    current = [box.copy() for box in geometry['boxes']]
    entries = payload(geometry, groups)
    indices = {_id(box, i): i for i, box in enumerate(current)}
    numeric = {_suffix(key): idx for key, idx in indices.items()}
    groups_by_id = {group['id']: group for group in groups}
    domain = np.asarray(geometry['domain'], float).reshape(3, 2)
    cell = float(geometry['cell'])
    next_index = max((int(n) for n in numeric), default=0) + 1
    known_kinds = set(COLORS) | {box['kind'] for box in current}
    removed, seen, changed_groups, added = set(), set(), {}, []
    for i, box in enumerate(current):
        box.setdefault('fds_id', _id(box, i))
    for req in records:
        if not isinstance(req, dict):
            raise ValueError('物块记录无效。')
        key = req.get('id')
        if not isinstance(key, str) or not re.fullmatch(r'[a-z][a-z_]*_[0-9]{1,10}', key):
            raise ValueError('物块编号无效。')
        new = key.startswith('user_obst_')
        idx = None if new else indices.get(key, numeric.get(_suffix(key)))
        if not new and idx is None:
            raise ValueError('这份几何里已没有所选物块。')
        unique = key if new else idx
        if unique in seen:
            raise ValueError('同一物块只能有一项修改。')
        seen.add(unique)
        delete = req.get('delete', False)
        if not isinstance(delete, bool):
            raise ValueError('物块删除状态无效。')
        if delete:
            if idx is not None:
                removed.add(idx)
            continue
        kind = req.get('kind')
        if not isinstance(kind, str) or kind not in known_kinds:
            raise ValueError('请选择已知的 FDS 物块类型。')
        group = req.get('group_id', entries[idx]['group_id'] if idx is not None else None)
        if group == '':
            group = None
        if group is not None:
            if not isinstance(group, str):
                raise ValueError('物块所属对象无效。')
            if re.fullmatch(r'user_group_[0-9]{1,10}', group):
                kind_hint = req.get('group_kind', groups_by_id.get(group, {}).get('kind', kind))
                if not isinstance(kind_hint, str) or kind_hint not in known_kinds:
                    raise ValueError('新组合的类型无效。')
                owner = groups_by_id.setdefault(group, {'id': group, 'kind': kind_hint})
                if owner['kind'] != kind_hint:
                    raise ValueError('同一新组合只能设置一种对象类型。')
            elif group not in groups_by_id:
                raise ValueError('物块所属对象不存在。')
        bounds = _checked_xb(req.get('xb'), domain, cell)
        if idx is None:
            item = {'kind': kind, 'role': 'manual_cartesian_block', 'xb': bounds,
                    'source': 'manual_obst_edit', 'rgb': COLORS.get(kind, COLORS['object']),
                    'opacity': .4 if kind in ('floor', 'wall', 'ceiling') else 1.,
                    'fds_id': f'{kind}_{next_index:05d}', 'review_block_id': key,
                    'block_group_id': group, 'user_added': True}
            added.append(item)
            next_index += 1
        else:
            box = current[idx]
            if kind != box['kind']:
                box.update(kind=kind, rgb=COLORS.get(kind, box.get('rgb', COLORS['object'])),
                           fds_id=f"{kind}_{_suffix(box['fds_id'])}")
            box.update(xb=bounds, manual_block_edit=True)
            if group != entries[idx]['group_id']:
                changed_groups[idx] = group
                box['block_group_id'] = group
    retained = [i for i in range(len(current)) if i not in removed]
    remap = {i: new for new, i in enumerate(retained)}
    geometry['boxes'] = [current[i] for i in retained] + added
    owner_records = {}
    for collection in ('template_objects', 'element_objects', 'holes'):
        updated = []
        for row in geometry.get(collection, []):
            if 'wall_indices' in row:
                row['wall_indices'] = [remap[i] for i in row['wall_indices'] if i in remap]
            if 'box_indices' in row:
                old = row['box_indices']
                surviving = [remap[i] for i in old if i in remap and i not in changed_groups]
                row['box_indices'] = surviving
                suggested = [entries[i]['group_id'] for i in old if 0 <= i < len(entries) and entries[i]['group_id']]
                if suggested and surviving:
                    owner_records.setdefault(suggested[0], row)
                if not surviving:
                    continue
            updated.append(row)
        geometry[collection] = updated
    attach = defaultdict(list)
    for old, key in changed_groups.items():
        if key is not None:
            attach[key].append(remap[old])
    for i, box in enumerate(added, len(retained)):
        if box['block_group_id'] is not None:
            attach[box['block_group_id']].append(i)
    for key, changed in attach.items():
        row = owner_records.get(key)
        if row is None:
            old_members = [remap[i] for i in retained if entries[i]['group_id'] == key and i not in changed_groups]
            row = {'kind': groups_by_id[key]['kind'], 'object_id': key, 'box_indices': old_members,
                   'source': 'manual_obst_edit'}
            if key.startswith('user_group_'):
                row['review_group_id'] = key
            geometry.setdefault('template_objects', []).append(row)
        row['box_indices'].extend(i for i in changed if i not in row['box_indices'])
    return geometry

"""Save and place reusable, manually reviewed Cartesian object shapes."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import secrets
import tempfile
from uuid import uuid4

import numpy as np

import block_review


PRESETS = Path(__file__).resolve().parents[1] / 'model' / 'review' / 'presets.json'


def _load(path):
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('presets'), list):
        raise ValueError('自定义预设库格式无效。')
    return data['presets']


@contextmanager
def _edit_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(path.suffix + '.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt

            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _write(path, rows):
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as file:
            json.dump({'version': 1, 'presets': rows}, file, ensure_ascii=False, indent=2)
            file.write('\n')
            file.flush()
            os.fsync(file.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def list_presets(path=None):
    return _load(Path(path) if path is not None else PRESETS)


def _selection(geometry, groups, group_id, block_ids):
    rows = block_review.payload(geometry, groups)
    if group_id is not None:
        if not isinstance(group_id, str) or not group_id:
            raise ValueError('请选择要保存的对象。')
        selected = [row for row in rows if row.get('group_id') == group_id]
        if selected:
            return selected
    if (not isinstance(block_ids, list) or not 1 <= len(block_ids) <= 100
            or any(not isinstance(value, str) for value in block_ids)):
        raise ValueError('请先选择一个对象或至少一块有效物块。')
    requested = set(block_ids)
    selected = [row for row in rows if row['id'] in requested]
    if len(selected) != len(requested):
        raise ValueError('一项选中的物块已从当前预览移除。')
    return selected


def save_preset(geometry, groups, group_id=None, name=None, path=None, *, block_ids=None, preset_id=None):
    """Create or explicitly replace a preset with the selected reviewed OBSTs."""
    selected = _selection(geometry, groups, group_id, block_ids)
    if len(selected) > 100:
        raise ValueError('每个自定义预设最多 100 个物块。')
    if any(row['kind'] not in block_review.COLORS for row in selected):
        raise ValueError('所选对象含未知的物块类型，请先修正分类。')
    domain = np.asarray(geometry['domain'], float).reshape(3, 2)
    cell = float(geometry['cell'])
    boxes = np.asarray([block_review._checked_xb(row['xb'], domain, cell) for row in selected]).reshape(-1, 3, 2)
    low, high = boxes[:, :, 0].min(axis=0), boxes[:, :, 1].max(axis=0)
    size = high - low
    relative = ((boxes - low[None, :, None]) / size[None, :, None]).reshape(-1, 6)
    blocks = [{'kind': row['kind'], 'xb': coordinates.round(12).tolist()}
              for row, coordinates in zip(selected, relative)]
    kinds = Counter(row['kind'] for row in selected)
    group_kind = next((g['kind'] for g in groups if g['id'] == group_id), None)
    kind = group_kind if group_kind in kinds else kinds.most_common(1)[0][0]

    destination = Path(path) if path is not None else PRESETS
    with _edit_lock(destination):
        rows = _load(destination)
        existing = next((i for i, row in enumerate(rows) if row['id'] == preset_id), None)
        if preset_id is not None and existing is None:
            raise ValueError('这条预设已不存在。')
        if name is None and existing is not None:
            name = rows[existing]['name']
        if not isinstance(name, str) or not 1 <= len(name.strip()) <= 64 or any(ord(c) < 32 for c in name):
            raise ValueError('预设名称需填写 1 至 64 个可见字符。')
        row = {'id': preset_id or uuid4().hex, 'name': name.strip(), 'kind': kind,
               'size': size.round(8).tolist(), 'blocks': blocks}
        if existing is None:
            rows.append(row)
        else:
            rows[existing] = row
        _write(destination, rows)
    return row


def _vector(values, label, *, positive=False):
    if (not isinstance(values, (list, tuple)) or len(values) != 3 or
            any(isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in values)):
        raise ValueError(label + '需要三个有限数值。')
    if positive and min(values) <= 0:
        raise ValueError(label + '需要为正数。')
    return np.asarray(values, float)


def instantiate(preset_id, xyz, geometry, size=None, yaw=0, path=None, *, block_edits=None):
    """Return review-edit records at an XY center and bottom Z on the active grid."""
    preset = next((row for row in list_presets(path) if row['id'] == preset_id), None)
    if preset is None:
        raise ValueError('找不到选中的自定义预设。')
    placement = _vector(xyz, '摆放坐标')
    scale = _vector(preset['size'] if size is None else size, '宽、深、高', positive=True)
    if isinstance(yaw, bool) or not isinstance(yaw, (int, float)) or yaw not in (0, 90, 180, 270):
        raise ValueError('旋转角度请选择 0°、90°、180° 或 270°。')
    orientation = {0: ((0, 1), (1, 1)), 90: ((1, -1), (0, 1)),
                   180: ((0, -1), (1, -1)), 270: ((1, 1), (0, -1))}[yaw]
    domain = np.asarray(geometry['domain'], float).reshape(3, 2)
    cell = float(geometry['cell'])
    occupied = {row.get('review_block_id') for row in geometry['boxes']}
    occupied.update(row.get('id') for row in (block_edits or []) if isinstance(row, dict))
    count = len(preset['blocks'])
    first = 10**9 + secrets.randbelow(9 * 10**9 - count)
    while any(f'user_obst_{first + i}' in occupied for i in range(count)):
        first = 10**9 + secrets.randbelow(9 * 10**9 - count)
    group = f'user_group_{first}'
    edits = []
    for index, block in enumerate(preset['blocks']):
        relative = np.asarray(block['xb'], float).reshape(3, 2)
        relative[:2] -= .5
        scaled = relative * scale[:, None]
        rotated = np.asarray([scaled[old] if sign > 0 else -scaled[old, ::-1]
                              for old, sign in orientation] + [scaled[2]])
        moved = rotated + placement[:, None]
        if (np.any(moved[:, 0] < domain[:, 0] - block_review.EPS)
                or np.any(moved[:, 1] > domain[:, 1] + block_review.EPS)):
            raise ValueError('预设超出当前计算域，请调整摆放坐标或尺寸。')
        bounds = block_review._checked_xb(moved.ravel().tolist(), domain, cell)
        edits.append({'id': f'user_obst_{first + index}', 'kind': block['kind'], 'xb': bounds,
                      'group_id': group, 'group_kind': preset['kind']})
    return edits

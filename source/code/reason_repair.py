"""Generate reviewable, point-backed repairs for explicit object issues."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from itertools import product

import numpy as np

import block_review
import shape_learning as shape
from review_learning import POINT_CLASSES, _normalize, _surface_distance


PRIORITY = ('incorrect_detection', 'duplicate', 'class', 'conflict', 'angle', 'position', 'size')
NON_FURNITURE = {'ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door'}
PANELS = {'window', 'door'}
ROOM_SHELL = {'floor', 'wall', 'ceiling'}
RULES = {
    'incorrect_detection': ('误检', '试移除选中的物体'),
    'duplicate': ('重复识别', '比较同类物体的重叠和共有点'),
    'class': ('类别不对', '比较原始点的类别分布'),
    'conflict': ('物体冲突', '检查相交体积并试移、转向或缩边'),
    'angle': ('朝向不对', '比较直角转向后的点云贴合'),
    'position': ('位置不对', '比较网格内的移动候选'),
    'size': ('尺寸或形状不对', '用实测点调整物块边界'),
}
# A recognition alias is insufficient to distinguish a solid cabinet from shelving.
SEMANTIC_FAMILY = {'cabinet': 'bookcase', 'computer': 'clutter', 'equipment': 'clutter'}


def apply_proposal(edits, proposal):
    """Merge one proposal into a draft, preserving edits on unrelated objects."""
    result = dict(edits)
    identity = proposal['id']
    old_parts = set(proposal.get('replace_part_ids', ()))
    updates = proposal.get('block_edits', ())
    keys = {row['id'] for row in updates}
    result['labels'] = {**edits.get('labels', {}), **proposal.get('labels', {})}
    if updates or old_parts:
        remaining = [row for row in edits.get('block_edits', ()) if
                     row['id'] not in old_parts | keys and row.get('group_id') != identity]
        result['block_edits'] = [*remaining, *updates]
    if identity in proposal.get('labels', {}) and 'block_edits' in result:
        group_parts = set(proposal.get('group_part_ids', ()))
        kind = proposal['labels'][identity]
        result['block_edits'] = [{**row, 'kind': kind} if not row.get('delete') and
                                 (row['id'] in group_parts or row.get('group_id') == identity) else row
                                 for row in result['block_edits']]
    if proposal.get('replace_chair'):
        result['chairs'] = [pose for pose in edits.get('chairs', ()) if pose.get('replaces') != identity]
    return result


def _repair(group, reasons, reason, action, method, summary, metrics, *, blocks=(), labels=None):
    return {'id': group['id'], 'reason': reason, 'reasons': list(reasons), 'action': action,
            'method': method, 'summary': summary, 'metrics': metrics,
            'block_edits': list(blocks), 'labels': labels or {},
            'group_part_ids': list(group['parts']),
            'replace_part_ids': list(group['parts']) if blocks else [],
            'replace_chair': bool(blocks or labels)}


def _metric(points, boxes, tolerance):
    distance = _surface_distance(points, boxes, tolerance)
    return float(np.mean(np.maximum(0., 1. - distance / tolerance)))


def _remove(group, reasons, reason, method, text, metrics):
    blocks = [{'id': key, 'delete': True} for key in group['parts']]
    return _repair(group, reasons, reason, 'remove', method, text, metrics, blocks=blocks)


def _overlap(a, b):
    return np.maximum(0., np.minimum(a[..., 1], b[..., 1]) - np.maximum(a[..., 0], b[..., 0]))


def _duplicate(group, groups, context, reasons, current, geometry):
    boxes = shape._boxes(current)
    target = shape._span(boxes)
    layout = sorted(tuple(row.ravel()) for row in boxes.round(7))
    same_kind = []
    for other in groups:
        if other['id'] == group['id'] or _normalize(other['kind']) != _normalize(group['kind']):
            continue
        parts = shape._boxes(_parts_in(geometry, other))
        if not parts.size:
            continue
        if sorted(tuple(row.ravel()) for row in parts.round(7)) == layout:
            return [_remove(group, reasons, 'duplicate', 'identical_solid', '试移除坐标完全重复的物块，保留另一件。请核对。',
                            {'neighbor_id': other['id']})]
        same_kind.append((other, parts))
    if context is None or not same_kind:
        return []
    tolerance = max(.12, context[-1] * 1.25)
    points = context[0]
    local = points[((points >= target[:, 0] - tolerance) & (points <= target[:, 1] + tolerance)).all(axis=1)]
    local = local[local[:, 2] > target[2, 0] + .03]
    owned = local[_surface_distance(local, boxes, tolerance) <= tolerance]
    if len(owned) < 24:
        return []
    nearby = []
    for other, parts in same_kind:
        span = shape._span(parts)
        planar = float(np.prod(_overlap(target, span)[:2]))
        if planar < .35 * min(np.prod(shape._size(target)[:2]), np.prod(shape._size(span)[:2])):
            continue
        if _overlap(target, span)[2] < .40 * min(shape._size(target)[2], shape._size(span)[2]):
            continue
        fraction = shape._support(owned, parts, tolerance)
        if fraction >= .58:
            nearby.append((fraction, other['id']))
    if not nearby:
        return []
    shared, kept = max(nearby)
    return [_remove(group, reasons, 'duplicate', 'observed_duplicate', '试移除这件重复候选，保留覆盖同一区域的另一件物体。',
                    {'source_points': len(owned), 'neighbor_id': kept, 'shared_point_fraction': round(shared, 5)})]


def _class(group, reasons, evidence, current_kind, classification, *, explicit=False):
    if evidence is None:
        return []
    histogram = dict(zip(POINT_CLASSES, evidence['descriptor']['label_histogram']))
    if current_kind in PANELS:
        allowed = PANELS - {current_kind}
    elif current_kind in {'column', 'beam'}:
        allowed = {'column', 'beam'} - {current_kind}
    else:
        allowed = set(POINT_CLASSES) - NON_FURNITURE - {'clutter'}
    ranked = sorted(((weight, kind) for kind, weight in histogram.items() if kind in allowed), reverse=True)
    if not ranked:
        return []
    weight, alternative = ranked[0]
    margin = weight - max(histogram.get(SEMANTIC_FAMILY.get(current_kind, current_kind), 0.),
                          ranked[1][0] if len(ranked) > 1 else 0.)
    learned = classification.get(group['id'])
    if not learned and (weight < (.57 if explicit else .65) or margin < (.19 if explicit else .24)):
        return []
    if learned and weight >= .50:
        # Historical examples help choose between materializations of the same
        # semantic class, never against contrary current point votes.
        if SEMANTIC_FAMILY.get(learned, learned) == alternative:
            alternative = learned
    if alternative == current_kind or SEMANTIC_FAMILY.get(current_kind) == alternative or margin < .18:
        return []
    return [_repair(group, reasons, 'class', 'class:' + alternative, 'observed_class_votes',
                    '根据归属到此物体的原始点及 PointNeXt 类别分布，试用另一个分类。',
                    {'source_points': evidence['points'], 'candidate_kind': alternative,
                     'predicted_share': round(weight, 5), 'class_margin': round(margin, 5)},
                    labels={group['id']: alternative})]


def _variants(boxes, cell, reason, quantiles, *, explicit=False):
    span = shape._span(boxes)
    pivot = np.asarray([*span[:2].mean(axis=1), span[2, 0]])
    if reason in {'angle', 'conflict'}:
        rotated = boxes.copy()
        for angle in (90, 180, 270):
            offsets = rotated - pivot[None, :, None]
            rotated[:, 0] = pivot[0] - offsets[:, 1, ::-1]
            rotated[:, 1] = pivot[1] + offsets[:, 0]
            if not np.allclose(rotated, boxes, atol=1e-7):
                yield 'rotate' + str(angle), rotated.copy(), '试转向 ' + str(angle) + '°'
    if reason in {'position', 'conflict'}:
        # Move in the scan plane, or in height alone. Fit cannot invent a
        # diagonal non-Cartesian wall or a sub-grid support.
        shifts = [(*xy, 0) for xy in product((-1, 0, 1), repeat=2) if any(xy)] + [(0, 0, -1), (0, 0, 1)]
        for delta in shifts:
            yield 'translate', boxes + cell * np.asarray(delta)[None, :, None], '试移动至点云贴合更好的位置'
        estimate = np.clip(np.rint((quantiles.mean(axis=0) - span.mean(axis=1)) / cell), -3, 3)
        if explicit:
            for axis in range(3):
                for step in sorted({2, 3, -2, -3, int(estimate[axis])}):
                    offset = np.zeros(3)
                    offset[axis] = step * cell
                    yield 'translate', boxes + offset[None, :, None], '试沿测点分布调整位置'
    if reason == 'size':
        for axis, delta in product(range(3), (-1, 1)):
            length = shape._size(span)[axis]
            if length + delta * cell < cell:
                continue
            scaled = boxes.copy()
            scaled[:, axis] = pivot[axis] + (boxes[:, axis] - pivot[axis]) * (1 + delta * cell / length)
            yield 'resize', scaled, '试调整整件尺寸'
        if explicit:
            for axis, side in product(range(3), range(2)):
                edge = span[axis, side]
                delta = cell * np.clip(np.rint((quantiles[side, axis] - edge) / cell), -3, 3)
                if not delta or shape._size(span)[axis] + delta * (2 * side - 1) < cell:
                    continue
                adjusted = boxes.copy()
                fraction = (boxes[:, axis, :] - span[axis, 1 - side]) / (edge - span[axis, 1 - side])
                adjusted[:, axis, :] += delta * fraction
                yield 'resize', adjusted, '试把物体边界对齐到实测点范围'
        for part, axis, side, step in product(range(min(14, len(boxes))), range(3), range(2), (-1, 1)):
            resized = boxes.copy()
            resized[part, axis, side] += cell * step
            if resized[part, axis, 1] - resized[part, axis, 0] >= cell - 1.e-8:
                yield 'resize', resized, '试按点云调整部件尺寸'


def _records(report, group, current, boxes, *, preserve_existing=False):
    original = report['geometry']
    # Preserve FDS component IDs, roles, material behavior and names where
    # the object still has its original parts.
    by_original = {key.rsplit('_', 1)[-1]: key for key in group['parts']}
    current_ids = [part.get('fds_id', '').rsplit('_', 1)[-1] for part in current]
    if not any(current_ids) and len(current_ids) == len(by_original):
        current_ids = list(by_original)
    if len(current_ids) == len(by_original) and set(current_ids) == set(by_original):
        rows = [{'id': by_original[key], 'group_id': group['id'], 'kind': part['kind'],
                 'xb': value.ravel().tolist()} for key, part, value in zip(current_ids, current, boxes)]
        try:
            return block_review.fit_group_records(original, rows, [row['id'] for row in rows])
        except ValueError:
            return None
    if preserve_existing:
        return None
    parts = [{'kind': part['kind'], 'xb': value.ravel().tolist()} for part, value in zip(current, boxes)]
    result = shape._records(report, group, parts, method='reason_repair')
    return result[0] if result else None


def _side_contact(parts, rivals, cell):
    a, b = parts[:, None], rivals[None, :]
    width = np.minimum(a[..., 1], b[..., 1]) - np.maximum(a[..., 0], b[..., 0])
    contact = 0.
    for axis, along in ((0, 1), (1, 0)):
        near = (np.abs(width[..., axis]) <= 1.e-7) & (width[..., along] >= cell / 2) & (width[..., 2] >= cell / 2)
        contact += float((width[..., along][near] * width[..., 2][near]).sum())
    return contact


def _geometry(report, group, current, reasons, reason, evidence, rivals, *, explicit=False):
    if evidence is None:
        return []
    cell = float(report['geometry']['cell'])
    tolerance = max(.105, 1.35 * cell)
    xyz = evidence['xyz']
    points = xyz[::max(1, len(xyz) // 1800)]
    quantiles = np.quantile(points, [.02, .98], axis=0)
    original = shape._boxes(current)
    baseline = _metric(points, original, tolerance)
    domain = np.asarray(report['geometry']['domain']).reshape(3, 2)
    proposals = []
    seen = set()
    supports = rivals[rivals[:, 2, 1] <= np.min(original[:, 2, 0]) + 1.e-7]
    def attached(parts):
        a, b = parts[:, None], supports[None, :]
        return bool(np.any((np.abs(a[..., 2, 0] - b[..., 2, 1]) <= 1.e-7) &
                           np.all(_overlap(a, b)[..., :2] > 1.e-7, axis=2)))
    initially_attached = attached(original)
    rivals = rivals[np.all((rivals[:,:,1] >= quantiles[0] - 2 * cell) &
                           (rivals[:,:,0] <= quantiles[1] + 2 * cell), axis=1)]
    volume = float(np.prod(_overlap(original[:,None], rivals[None,:]), axis=2).sum())
    original_contact = _side_contact(original, rivals, cell) if reason == 'conflict' else 0.
    old_shape = sorted(tuple(row.ravel()) for row in original.round(7))
    variants = list(_variants(original, cell, reason, quantiles, explicit=explicit))
    if explicit and reason == 'conflict' and volume > 1.e-10 and len(original) == 1:
        blocked = rivals[np.all(_overlap(original[0], rivals) > 1.e-7, axis=1)]
        minimum = .60 * float(np.prod(shape._size(original[0])))
        variants.extend(('resize', box[None], '试收短相交的一侧') for box in
                        _panel_cuts(original[0], blocked, [0, 1, 2], cell)
                        if np.prod(shape._size(box)) >= minimum)
    for action, raw, label in variants:
        bounds = (domain[:, :1] + cell * np.rint((raw - domain[:, :1]) / cell)).round(7)
        layout = tuple(sorted(tuple(row.ravel()) for row in bounds))
        if list(layout) == old_shape or layout in seen or np.any(np.diff(bounds, axis=2) <= 1.e-8):
            continue
        seen.add(layout)
        if np.any(np.prod(_overlap(bounds[:,None], rivals[None,:]), axis=2) > 1.e-10):
            continue
        if initially_attached and not attached(bounds):
            continue
        after = _metric(points, bounds, tolerance)
        cleared = original_contact - _side_contact(bounds, rivals, cell) if original_contact else 0.
        conflict_improved = reason == 'conflict' and (volume > 1.e-10 or cleared > cell**2) and after >= baseline - .015
        if after < .27 or (after - baseline < (.012 if explicit else .024) and not conflict_improved):
            continue
        rows = _records(report, group, current, bounds)
        if rows is None:
            continue
        signature = hashlib.blake2s(np.asarray(layout, dtype='<f8').tobytes(), digest_size=6).hexdigest()
        proposals.append(_repair(group, reasons, reason, action, 'observed_cartesian_fit:' + signature,
                                 f'{label}。局部点云表面贴合比分数 {baseline:.0%} 调整到 {after:.0%}，请复核。',
                                 {'source_points': evidence['points'], 'before_score': round(baseline, 5),
                                  'after_score': round(after, 5), 'improvement': round(after - baseline, 5),
                                  'removed_overlap_m3': round(volume, 6),
                                  'reduced_contact_m2': round(cleared, 6)}, blocks=rows))
    return sorted(proposals, key=lambda row: row['metrics']['improvement'], reverse=True)[:8]


def _parts_in(geometry, group):
    return [box for row, box in zip(block_review.payload(geometry, (group,)), geometry['boxes'])
            if row['group_id'] == group['id']]


def _touches_opening(parts, geometry):
    holes = shape._boxes(geometry.get('holes', []))
    return bool(np.any(np.all(_overlap(shape._boxes(parts)[:, None], holes[None, :]) > 1.e-7, axis=2)))


def _opening_protected(parts, geometry):
    box_ids = {id(part) for part in parts}
    wall_indices = {i for hole in geometry.get('holes', []) for i in hole.get('wall_indices', [])}
    return any(i in wall_indices and id(box) in box_ids for i, box in enumerate(geometry['boxes'])) or _touches_opening(parts, geometry)


def _nearby_votes(current, context):
    points, _, labels, _, _, cell = context
    bounds = shape._boxes(current)
    span = shape._span(bounds)
    tolerance = min(.15, cell)
    indices = np.flatnonzero(((points >= span[:, 0] - tolerance) & (points <= span[:, 1] + tolerance)).all(axis=1))
    indices = indices[_surface_distance(points[indices], bounds, tolerance) <= tolerance]
    if len(indices) < shape.MIN_POINTS:
        return None
    votes = np.bincount(labels[indices], minlength=len(POINT_CLASSES)) / len(indices)
    return {'points': len(indices), 'descriptor': {'label_histogram': votes.tolist()}}


def _local_shape_points(current, rivals, context, kind):
    points, _, labels, _, _, cell = context
    semantic = SEMANTIC_FAMILY.get(kind, kind)
    if semantic not in POINT_CLASSES or semantic == 'clutter':
        return None
    target = shape._boxes(current)
    span = shape._span(target)
    margin = 3 * cell
    near = ((points >= span[:, 0] - margin) & (points <= span[:, 1] + margin)).all(axis=1)
    local = points[near & (labels == POINT_CLASSES.index(semantic))]
    distance = _surface_distance(local, target, margin)
    other = _surface_distance(local, rivals, margin)
    local = local[(distance <= margin) & (other > distance + .015)]
    if len(local) < shape.MIN_POINTS or np.count_nonzero(np.ptp(local, axis=0) >= cell) < 2:
        return None
    return {'points': len(local), 'xyz': local}


def _panel_cuts(original, blockers, plane, cell):
    """Keep a single grid-aligned rectangle inside the original panel."""
    options = [original]
    for blocker in blockers:
        remaining = {}
        for bounds in options:
            if np.all(_overlap(bounds, blocker)[plane] > 1.e-7):
                candidates = []
                for axis in plane:
                    for side in (0, 1):
                        cut = bounds.copy()
                        cut[axis, side] = blocker[axis, 1 - side]
                        if np.all(np.diff(cut, axis=1) >= cell - 1.e-7):
                            candidates.append(cut)
            else:
                candidates = [bounds]
            for candidate in candidates:
                remaining[tuple(candidate.ravel())] = candidate
        options = sorted(remaining.values(), key=lambda b: -float(np.prod(np.diff(b, axis=1))))[:12]
    return options


def _panel_conflict(report, geometry, group, current, rival_parts, context, reasons, allow_projected):
    kind = group['kind']
    if any(box['kind'] != kind for box in current):
        return [], '所选构件包含不同类别的物块，请先核对其类别和归属。'
    points, _, labels, _, _, cell = context
    points = points[labels == POINT_CLASSES.index(kind)]
    original = shape._boxes(current)
    rivals = shape._boxes(rival_parts)
    holes = shape._boxes(geometry.get('holes', []))
    panel_options = []
    affected = 0
    intersections = 0.
    projected_area = 0.
    door = np.array([part['kind'] == 'door' for part in rival_parts], dtype=bool)
    for bounds in original:
        span = shape._size(bounds)
        normal = int(np.argmin(span[:2]))
        plane = [1 - normal, 2]
        widths = _overlap(bounds, rivals)
        colliding = np.all(widths > 1.e-7, axis=1)
        if colliding.any():
            blockers = rivals[colliding]
            intersections += float(np.prod(widths[colliding], axis=1).sum())
        elif kind == 'window' and allow_projected:
            rival_spans = np.diff(rivals, axis=2).squeeze(axis=2)
            parallel = rival_spans[:, normal] < rival_spans[:, 1 - normal] - 1.e-7
            depth_gap = np.maximum(bounds[normal, 0] - rivals[:, normal, 1],
                                   rivals[:, normal, 0] - bounds[normal, 1])
            projected = door & parallel & (depth_gap <= cell + 1.e-7) & np.all(widths[:, plane] > 1.e-7, axis=1)
            blockers = rivals[projected]
            projected_area += float(np.prod(widths[projected][:, plane], axis=1).sum())
        else:
            blockers = rivals[:0]
        if not len(blockers):
            panel_options.append([(bounds, 0, 0)])
            continue
        affected += 1
        if span[normal] >= span[1 - normal] - 1.e-7:
            return [], '门窗的厚度方向无法确定，请核对点云后手动调整。'
        if np.any(np.all(_overlap(bounds, holes) > 1.e-7, axis=1)):
            return [], '冲突的门窗还涉及已建开口，请先核对开口位置。'
        local = ((points[:, plane] >= bounds[plane, 0] - 1.e-7)
                 & (points[:, plane] <= bounds[plane, 1] + 1.e-7)).all(axis=1)
        local &= ((points[:, normal] >= bounds[normal, 0] - .75 * cell)
                  & (points[:, normal] <= bounds[normal, 1] + .75 * cell))
        samples = points[local][:, plane]
        if len(samples) < 12 or np.any(np.ptp(samples, axis=0) < .5 * cell):
            return [], '检测到结构冲突，但门窗有效点不足，无法可靠判断该裁掉哪一边。'
        supported = []
        for trial in _panel_cuts(bounds, blockers, plane, cell):
            kept = int(np.count_nonzero(((samples >= trial[plane, 0] - 1.e-7)
                                         & (samples <= trial[plane, 1] + 1.e-7)).all(axis=1)))
            if kept >= max(12, .65 * len(samples)):
                supported.append((trial, kept, len(samples)))
        if not supported:
            return [], '检测到结构冲突，但可行的裁剪会移除过多同类点，请核对门窗边界后手动调整。'
        panel_options.append(sorted(supported, key=lambda row: -row[1]))
    if not affected:
        return [], '没有检测到门窗实体相交或与附近门扇占用同一墙面区域。边缘贴合和透视叠影会保留。'

    best = [options[0] for options in panel_options]
    trials = [best]
    for i, options in enumerate(panel_options):
        trials.extend([*best[:i], alternative, *best[i + 1:]] for alternative in options[1:])
    proposals = []
    for trial in trials:
        extent, kept, total = zip(*trial)
        bounds = np.asarray(extent)
        rows = _records(report, group, current, bounds, preserve_existing=True)
        if rows is None:
            continue
        signature = hashlib.blake2s(bounds.astype('<f8').tobytes(), digest_size=6).hexdigest()
        detail = (f'实际重叠 {intersections:.3g} m³' if intersections else f'与门扇投影重叠 {projected_area:.3g} m²')
        summary = f'沿原门窗平面缩边以消除{detail}，保留 {sum(kept) / sum(total):.0%} 的局部同类点。请对照点云确认。'
        proposals.append(_repair(group, reasons, 'conflict', 'resize', 'panel_conflict:' + signature,
                                 summary, {'source_points': sum(total), 'retained_points': sum(kept),
                                           'retained_point_fraction': round(sum(kept) / sum(total), 5),
                                           'removed_overlap_m3': round(intersections, 6),
                                           'removed_projected_door_overlap_m2': round(projected_area, 6)}, blocks=rows))
    return proposals[:8], '未找到能保留原门窗部件的裁剪方案，请核对后手动调整。'


def _is_new_geometry(proposal, previous, current, revised, group):
    if proposal['labels']:
        return any(previous.get('labels', {}).get(key, group['kind']) != kind for key, kind in proposal['labels'].items())
    if revised is not None:
        actual = _parts_in(revised, group)
        layout = lambda boxes: sorted((box['kind'], tuple(np.round(box['xb'], 7))) for box in boxes)
        return layout(actual) != layout(current)
    by_id = {row['id']: row for row in previous.get('block_edits', ())}
    return any(by_id.get(row['id'], {}).get('xb') != row.get('xb') or
               by_id.get(row['id'], {}).get('delete') != row.get('delete') for row in proposal['block_edits'])


def suggest(report, groups, edits, validate=None, *, learned=None, classification=None, rank_actions=None, rejected=(),
            active_geometry=None, allow_projected_conflict=False, explicit=False):
    """Return one validated, actionable preview per marked group with sufficient evidence."""
    proposals, unresolved, diagnostics = [], {}, {}
    issues = edits.get('issues', {})
    if not issues:
        return {'proposals': proposals, 'unresolved': unresolved, 'diagnostics': diagnostics}
    try:
        context = shape._context(report)
    except (OSError, KeyError, ValueError, IndexError, TypeError):
        context = None
    base = report['geometry']
    active = base if active_geometry is None else active_geometry
    if active_geometry is None and validate:
        try:
            checked = validate(edits)
            if isinstance(checked, tuple):
                active = checked[0]
        except ValueError:
            # A user may explicitly report a conflict in the pending edits.
            # Preserve the raw draft boxes long enough to search for repairs.
            try:
                active = block_review.apply(deepcopy(base), groups, edits.get('block_edits', []))
            except ValueError:
                pass
    learned_rows = {}
    for row in learned or ():
        learned_rows.setdefault(row['id'], []).append(row)
    classification = classification or {}
    rejected = set(rejected)
    by_id = {group['id']: group for group in groups}
    for identity, issue in issues.items():
        group = by_id.get(identity)
        reasons = [reason for reason in PRIORITY if reason in issue.get('reasons', ())]
        if group is None:
            unresolved[identity] = '请先在模型中选中需要修正的物体。'
            continue
        current = _parts_in(active, group)
        if not current:
            unresolved[identity] = '当前稿件已移除这个物体。'
            continue
        kind = _normalize(edits.get('labels', {}).get(identity, group['kind']))
        panel = kind in PANELS
        room_shell = kind in ROOM_SHELL
        ev = shape._instance(group, context) if context is not None and not panel and not room_shell else None
        protected = _opening_protected(current, active) if kind in NON_FURNITURE else False
        current_ids = {id(row) for row in current}
        rival_parts = [row for row in active['boxes'] if id(row) not in current_ids]
        rivals = shape._boxes(rival_parts)
        fit_evidence = ev
        if explicit and context is not None and not panel and not room_shell and any(
                reason in ('angle', 'position', 'size', 'conflict') for reason in reasons):
            fit_evidence = _local_shape_points(current, rivals, context, kind) or ev
        found = None
        checks = diagnostics.setdefault(identity, {})
        for reason in reasons:
            options = []
            failure = None
            if protected:
                failure = '该构件关联已建开口，请先核对开口再编辑物块。'
            elif reason == 'incorrect_detection':
                evidence = ev or (_nearby_votes(current, context) if context is not None else None)
                votes = evidence['descriptor']['label_histogram'] if evidence else []
                semantic_kind = SEMANTIC_FAMILY.get(group['kind'], kind)
                share = votes[POINT_CLASSES.index(semantic_kind)] if votes and semantic_kind in POINT_CLASSES else 0.
                text = '根据你选择的「这里没有这个物体」试移除整件物体。请对照原点云确认。'
                if panel or room_shell:
                    text += ' 移除会留下空区，请核对这处边界。'
                if share >= .60:
                    text += f' 局部原始点中有 {share:.0%} 被识别为同类，请检查这些点是否应保留。'
                options.append(_remove(group, reasons, reason, 'reported_absence', text,
                                       {'source_points': evidence['points'] if evidence else 0, 'same_class_share': share}))
            elif reason == 'duplicate':
                options = _duplicate(group, groups, context, reasons, current, active)
                failure = '未找到坐标重合或共享足够实测点的同类物体，正常相邻的构件予以保留。'
            elif context is None:
                failure = '原始点云无法与当前模型可靠对齐，请在编辑器中核对。'
            elif room_shell:
                failure = '这是房间边界。自动改动会影响相邻墙面或楼板，请在物块编辑器核对共面边界。'
            elif reason == 'class':
                evidence = ev or _nearby_votes(current, context)
                options = _class(group, reasons, evidence, kind, classification, explicit=explicit)
                failure = '原始点没有一致支持另一个类别，可从类别下拉框指定正确类别。'
            elif panel and reason == 'conflict':
                options, failure = _panel_conflict(report, active, {**group, 'kind': kind}, current, rival_parts,
                                                   context, reasons, allow_projected_conflict)
            elif panel:
                import panel_review

                alternatives, failure = panel_review.candidates(kind, current, context, reason)
                for action, bounds, summary, metrics in alternatives:
                    records = _records(report, group, current, bounds, preserve_existing=True)
                    if records:
                        signature = hashlib.blake2s(bounds.astype('<f8').tobytes(), digest_size=6).hexdigest()
                        options.append(_repair(group, reasons, reason, action, 'panel_fit:' + signature,
                                               summary, metrics, blocks=records))
            else:
                for fitted in learned_rows.get(identity, ()):
                    if fitted['method'] == 'ridge_geometry':
                        action = fitted['metrics'].get('geometry_action', 'resize')
                        if (reason, action) not in {('size', 'resize'), ('position', 'translate')}:
                            continue
                    elif reason == 'size' and fitted['method'] in {'observed_l_tabletop', 'learned_furniture_shape'}:
                        action = 'refit'
                    else:
                        continue
                    options.append(_repair(group, reasons, reason, action, fitted['method'], fitted['summary'],
                                           dict(fitted['metrics']), blocks=fitted['block_edits']))
                options.extend(_geometry(report, group, current, reasons, reason, fit_evidence, rivals, explicit=explicit))
                failure = {'conflict': '没有找到能解开重叠同时保持点云贴合的移位、转向或缩边。',
                           'angle': '各个可行直角朝向与当前一样或贴合更差，建议核对物体正面。',
                           'position': '附近网格上的移动没有改善点云贴合，可手动微调坐标。',
                           'size': '测点不足以支持更合适的边界，可手动调整尺寸或部件。'}[reason]
            if rank_actions and options:
                rankings = rank_actions(identity, sorted({row['action'] for row in options}), reasons)
                for row in options:
                    row['metrics'].update(rankings.get(row['action'], {}))
                options.sort(key=lambda row: (row['action'] == 'refit',
                             row['metrics'].get('improvement', 0.) + .12 * row['metrics'].get('feedback_score', 0.)),
                             reverse=True)
            attempted = 0
            blocked = 0
            for proposal in options:
                if (proposal['reason'], proposal['method']) in rejected:
                    blocked += 1
                    continue
                discrete = proposal['action'] == 'remove' or proposal['action'].startswith(('rotate', 'class:'))
                if discrete and proposal['metrics'].get('feedback_exact_rejection'):
                    continue
                attempted += 1
                result = None
                if validate:
                    try:
                        checked = validate(apply_proposal(edits, proposal))
                        if isinstance(checked, tuple):
                            result = checked[0]
                    except ValueError:
                        continue
                    if result is not None and kind in NON_FURNITURE and _touches_opening(_parts_in(result, group), result):
                        continue
                if not _is_new_geometry(proposal, edits, current, result, group):
                    continue
                found = proposal
                break
            if found:
                checks[reason] = {'status': 'preview', 'message': found['summary']}
                proposals.append(found)
                break
            if attempted:
                failure = '生成了候选，但未通过网格、开口、重叠检查或与当前模型一致。'
            elif blocked:
                failure = '可用候选已被你拒绝，可在对应编辑器中核对。'
            name, rule = RULES[reason]
            checks[reason] = {'status': 'no_change', 'message': f'{name} · {rule}。{failure or "暂无可靠候选。"}',
                              'candidate_count': len(options)}
        if not found:
            unresolved[identity] = (checks[reasons[0]]['message'] if reasons else '先选择具体原因，程序才能尝试修正。')
    return {'proposals': proposals, 'unresolved': unresolved, 'diagnostics': diagnostics}

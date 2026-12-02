"""Propose grid-aligned edits to doors and glazing using points on their wall."""
from __future__ import annotations

from itertools import product

import numpy as np

from review_learning import POINT_CLASSES


EPS = 1.e-7
MESSAGES = {
    'size': '原墙面内的同类点不足以确定更可靠的门窗边界，请核对后手动调整尺寸。',
    'position': '原墙面内未找到明显更贴合点云的位置。需要换墙时，请手动调整。',
    'angle': '点云未明确支持在原墙面内转 90°。换墙或斜向摆放需要手动核对。',
}


def _extent(boxes):
    return np.column_stack((boxes[:, :, 0].min(axis=0), boxes[:, :, 1].max(axis=0)))


def _fit(samples, observed, boxes, plane, cell):
    sections = boxes[:, plane]
    covered = ((samples[:, None] >= sections[None, :, :, 0] - .15 * cell)
               & (samples[:, None] <= sections[None, :, :, 1] + .15 * cell)).all(axis=2).any(axis=1)
    coverage = float(covered.mean())
    error = float(np.abs(_extent(boxes)[plane] - observed).mean())
    score = .72 * coverage + .28 / (1. + error / cell)
    return score, coverage, error


def _variants(boxes, span, plane, cell, kind, reason, observed):
    if reason == 'position':
        dz = (0,) if kind == 'door' else range(-2, 3)
        for horizontal, vertical in product(range(-2, 3), dz):
            if horizontal or vertical:
                moved = boxes.copy()
                moved[:, plane, :] += cell * np.array([horizontal, vertical])[None, :, None]
                yield 'translate', moved, '沿原墙面移动门窗'
    elif reason == 'size':
        adjustments = np.clip(np.rint((observed - span[plane]) / cell), -2, 2)
        if kind == 'door':
            adjustments[1, 0] = 0
        fitted = boxes.copy()
        for axis, pair in zip(plane, adjustments):
            if pair[0] == pair[1]:
                continue
            for side, step in enumerate(pair):
                outer_parts = np.abs(boxes[:, axis, side] - span[axis, side]) <= EPS
                fitted[outer_parts, axis, side] += step * cell
        yield 'resize', fitted, '在原墙面内按实测范围调整门窗尺寸'
        for axis, side, step in product(plane, (0, 1), (-2, -1, 1, 2)):
            if kind == 'door' and axis == 2 and side == 0:
                continue
            outer_parts = np.abs(boxes[:, axis, side] - span[axis, side]) <= EPS
            resized = boxes.copy()
            resized[outer_parts, axis, side] += step * cell
            yield 'resize', resized, '在原墙面内调整门窗边界'
    else:
        rotated = boxes.copy()
        dimensions = np.ptp(span[plane], axis=1)[::-1]
        low = span[plane].mean(axis=1) - dimensions / 2.
        low = span[plane, 0] + cell * np.rint((low - span[plane, 0]) / cell)
        if kind == 'door':
            low[1] = span[2, 0]
        rotated[0, plane] = np.column_stack((low, low + dimensions))
        yield 'rotate90', rotated, '按点云的正交展宽方向在原墙面内转 90°'


def _supports_rotation(samples, span, plane, observed):
    measured = np.ptp(observed, axis=1)
    original_long = int(np.argmax(np.ptp(span[plane], axis=1)))
    measured_long = int(np.argmax(measured))
    if measured_long == original_long or measured[measured_long] < 1.45 * measured[1 - measured_long]:
        return False
    eigenvalues, directions = np.linalg.eigh(np.cov(samples, rowvar=False))
    return eigenvalues[1] >= 1.8 * eigenvalues[0] and abs(directions[measured_long, 1]) >= .94


def candidates(kind, current, context, reason):
    """Return proposals for the unchanged host plane and the failure explanation."""
    failure = MESSAGES.get(reason, '当前问题需要核对门窗的类别、位置和所属墙面。')
    if (kind not in ('door', 'window') or reason not in MESSAGES
            or not current or any(part.get('kind') != kind for part in current)):
        return [], failure
    points, _, labels, _, _, cell = context
    boxes = np.asarray([part['xb'] for part in current], dtype=float).reshape(-1, 3, 2)
    span = _extent(boxes)
    widths = np.ptp(boxes[:, :2], axis=2)
    normal = int(np.argmin(widths[0]))
    plane = [1 - normal, 2]
    if (np.any(widths[:, normal] >= widths[:, 1 - normal] - EPS)
            or not np.allclose(boxes[:, normal], boxes[0, normal], atol=EPS, rtol=0)):
        return [], '所选门窗没有一个明确的共同墙面，请先核对其位置和归属。'
    if reason == 'angle' and len(boxes) != 1:
        return [], '这组门窗由多个部件组成，当前无法可靠判断整体转向，请逐个核对。'
    margin = 2.5 * cell
    if reason == 'angle':
        margin += .5 * np.ptp(span[plane], axis=1).max()
    bounds = span.copy()
    bounds[plane] += np.array([-margin, margin])
    bounds[normal] += .75 * cell * np.array([-1., 1.])
    nearby = ((labels == POINT_CLASSES.index(kind))
              & ((points >= bounds[:, 0]) & (points <= bounds[:, 1])).all(axis=1))
    samples = points[nearby][:, plane]
    if len(samples) < 16:
        return [], failure
    observed = np.quantile(samples, [.02, .98], axis=0).T
    if np.any(np.ptp(observed, axis=1) < 1.25 * cell):
        return [], failure
    if reason == 'angle' and not _supports_rotation(samples, span, plane, observed):
        return [], failure
    before, before_coverage, before_error = _fit(samples, observed, boxes, plane, cell)
    proposals = []
    seen = set()
    for action, candidate, note in _variants(boxes, span, plane, cell, kind, reason, observed):
        candidate = candidate.round(8)
        signature = candidate.tobytes()
        if signature in seen or np.any(np.ptp(candidate, axis=2) < cell - EPS) or np.array_equal(candidate, boxes):
            continue
        seen.add(signature)
        score, coverage, error = _fit(samples, observed, candidate, plane, cell)
        if coverage < max(.75, before_coverage - .025):
            continue
        if error > before_error - .20 * cell or score < before + .035:
            continue
        proposals.append((action, candidate, note, {
            'source_points': int(len(samples)), 'before_score': round(before, 5),
            'after_score': round(score, 5), 'improvement': round(score - before, 5),
            'before_edge_error_m': round(before_error, 5), 'after_edge_error_m': round(error, 5),
            'retained_point_fraction': round(coverage, 5),
        }))
    proposals.sort(key=lambda row: -row[3]['improvement'])
    return proposals[:8], failure

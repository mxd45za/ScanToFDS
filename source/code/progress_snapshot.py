"""Read-only previews of actual point and FDS geometry data for the progress page."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from plyfile import PlyData

XYZ = ('x', 'y', 'z')
RGB = ('red', 'green', 'blue')
PREVIEW_PREFIX = '@GFDS_PREVIEW@'
CLASS_NAMES = {
    'chair': '椅子', 'table': '桌子', 'wall': '墙面', 'door': '门',
    'window': '窗', 'column': '柱子', 'beam': '梁', 'floor': '地面',
    'ceiling': '天花板', 'sofa': '沙发', 'bookcase': '书架',
    'board': '板面', 'clutter': '杂物',
}


def emit_preview(label, snapshot):
    """Send one optional data frame through the existing child output pipe."""
    try:
        event = json.dumps({'label': label, 'snapshot': snapshot}, ensure_ascii=False,
                           allow_nan=False, separators=(',', ':'))
        print(PREVIEW_PREFIX + event, file=sys.stdout, flush=True)
    except (OSError, TypeError, ValueError):
        return


def _mapped_labels(source, prediction, count, source_sha256):
    from predict_next import sha256

    prediction = Path(prediction)
    report = json.loads((prediction / 'report.json').read_bytes())
    identity = report['input']
    if (report['status'] != 'complete' or identity['point_count'] != count
            or identity['sha256'] != (source_sha256 or sha256(source))):
        raise ValueError('Prediction report does not identify the original point cloud.')
    with np.load(prediction / 'labels.npz', allow_pickle=False) as data:
        source_index, labels, classes = data['source_index'], data['labels'], data['class_names']
    if (source_index.shape != (count,) or labels.shape != (count,)
            or source_index.dtype.kind not in 'iu'):
        raise ValueError('Prediction labels are not aligned to the original point cloud.')
    for start in range(0, count, 250_000):
        stop = min(start + 250_000, count)
        if not np.array_equal(source_index[start:stop], np.arange(start, stop)):
            raise ValueError('Prediction changed the original point order.')
    return labels, classes


def _class_display(labels, classes, max_points):
    from predict_next import PALETTE

    labels, classes = np.asarray(labels), np.asarray(classes)
    if (labels.ndim != 1 or classes.ndim != 1 or not len(labels) or max_points < 1
            or labels.dtype.kind not in 'iu' or labels.min() < 0 or labels.max() >= len(classes)):
        raise ValueError('Preview needs aligned semantic class labels.')
    labels = labels.astype(np.intp, copy=False)
    counts = np.bincount(labels, minlength=len(classes))
    active = np.flatnonzero(counts)
    budget = min(len(labels), max_points)
    reserve = min(200, max(1, budget // (3 * len(active)))) if budget >= len(active) else 0
    per_class = np.minimum(counts, reserve)
    available = counts - per_class
    remaining = budget - int(per_class.sum())
    if remaining:
        quotas = available * (remaining / int(available.sum()))
        whole = np.floor(quotas).astype(int)
        per_class += whole
        remainder = remaining - int(whole.sum())
        if remainder:
            priority = np.argsort(-(quotas - whole), kind='stable')
            per_class[priority[:remainder]] += 1

    sampled = []
    for index in np.flatnonzero(per_class):
        rows = np.flatnonzero(labels == index)
        offsets = np.linspace(0, len(rows) - 1, int(per_class[index]), dtype=np.int64)
        sampled.append(rows[offsets])
    indices = np.sort(np.concatenate(sampled))
    palette = [list(PALETTE[str(name)]) for name in classes]
    by_name = {str(classes[index]): int(index) for index in active}
    ordered = [name for name in CLASS_NAMES if name in by_name]
    ordered.extend(name for name in by_name if name not in CLASS_NAMES)
    metadata = [{'id': by_name[name], 'key': name, 'label': CLASS_NAMES.get(name, name),
                 'count': int(counts[by_name[name]]), 'rgb': palette[by_name[name]]} for name in ordered]
    return indices, labels[indices], palette, metadata


def _class_frame(xyz, count, ids, palette, metadata, scope):
    if not np.isfinite(xyz).all():
        raise ValueError('Point-cloud preview contains invalid coordinates.')
    points = [position + palette[index] + [index]
              for position, index in zip(xyz.round(5).tolist(), ids.tolist())]
    return {'kind': 'labels', 'count': count, 'points': points,
            'classes': metadata, 'semanticScope': scope}


def classified_points_snapshot(positions, labels, classes, max_points=4500):
    """Preview the semantic labels on the actual network representative points."""
    positions = np.asarray(positions)
    if positions.ndim != 2 or positions.shape != (len(labels), 3):
        raise ValueError('Preview requires one coordinate per semantic label.')
    indices, ids, palette, metadata = _class_display(labels, classes, max_points)
    return _class_frame(positions[indices].astype(float), len(positions), ids, palette, metadata, 'representatives')


def cloud_snapshot(source, prediction=None, max_points=4500, *, source_sha256=None):
    """Show deterministic original rows, optionally colored by mapped point labels."""
    source = Path(source)
    vertices = PlyData.read(source, mmap='r')['vertex'].data
    count = len(vertices)
    if count == 0 or max_points < 1:
        raise ValueError('Cannot sample an empty point-cloud preview.')
    if prediction is not None:
        labels, classes = _mapped_labels(source, prediction, count, source_sha256)
        indices, ids, palette, metadata = _class_display(labels, classes, max_points)
        xyz = np.column_stack([vertices[field][indices] for field in XYZ]).astype(float)
        return _class_frame(xyz, count, ids, palette, metadata, 'source')

    indices = np.linspace(0, count - 1, min(max_points, count), dtype=np.int64)
    xyz = np.column_stack([vertices[field][indices] for field in XYZ]).astype(np.float64)
    if not np.isfinite(xyz).all():
        raise ValueError('Point-cloud preview contains invalid coordinates.')
    original_colors = np.column_stack([vertices[field][indices] for field in RGB])
    rgb = original_colors.astype(np.float64)
    if np.issubdtype(original_colors.dtype, np.floating) and all(vertices[field].max() <= 1 for field in RGB):
        rgb *= 255
    if not np.isfinite(rgb).all() or np.any((rgb < 0) | (rgb > 255)):
        raise ValueError('Point-cloud preview contains invalid RGB values.')
    rgb = np.rint(rgb).astype(np.uint8)
    points = [position + color for position, color in zip(xyz.round(5).tolist(), rgb.tolist())]
    return {'kind': 'raw', 'count': count, 'points': points}


def points_snapshot(kind, positions, colors, max_points=4500):
    """Pack bounded display samples from arrays already produced by a stage."""
    positions, colors = np.asarray(positions), np.asarray(colors)
    if (positions.ndim != 2 or positions.shape[1] != 3 or positions.shape != colors.shape
            or len(positions) == 0 or max_points < 1):
        raise ValueError('Preview requires nonempty XYZ and RGB arrays.')
    count = len(positions)
    indices = np.linspace(0, count - 1, min(max_points, count), dtype=np.int64)
    xyz, rgb = positions[indices].astype(float), colors[indices].astype(float)
    if (not np.isfinite(xyz).all() or not np.isfinite(rgb).all()
            or np.any((rgb < 0) | (rgb > 255))):
        raise ValueError('Preview contains invalid coordinates or color values.')
    points = [position + color for position, color in zip(xyz.round(5).tolist(), np.rint(rgb).astype(int).tolist())]
    return {'kind': kind, 'count': count, 'points': points}


def geometry_snapshot(geometry):
    """Show OBST and HOLE envelopes in the original PLY coordinate frame."""
    if not isinstance(geometry, dict):
        geometry = json.loads(Path(geometry).read_bytes())
    geometry = geometry.get('geometry', geometry)
    transform = geometry['transform']
    rotation = np.asarray(transform['rotation_world_to_aligned'], dtype=np.float64)
    origin = np.asarray(transform['origin_aligned'], dtype=np.float64)
    if (rotation.shape != (3, 3) or origin.shape != (3,) or not np.isfinite(origin).all()
            or not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-7, rtol=0)):
        raise ValueError('Geometry preview is missing its original point-cloud transform.')

    def world_box(xb):
        bounds = np.asarray(xb, dtype=np.float64).reshape(3, 2)
        if not np.isfinite(bounds).all() or np.any(bounds[:, 0] >= bounds[:, 1]):
            raise ValueError('Geometry preview contains invalid box bounds.')
        # The wire renderer uses binary corner indices with Z varying fastest.
        local = np.asarray(list(product(*bounds)), dtype=np.float64)
        world = (local + origin) @ rotation.T
        return world.round(5).tolist()

    boxes = [{'corners': world_box(box['xb']), 'rgb': box.get('rgb', [175, 175, 175]),
              'kind': box['kind']} for box in geometry['boxes']]
    holes = [{'corners': world_box(hole['xb']), 'kind': hole.get('kind', 'hole')}
             for hole in geometry.get('holes', ())]
    return {'kind': 'geometry', 'count': len(boxes), 'boxes': boxes, 'holes': holes}

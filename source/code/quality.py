"""Geometry acceptance checks on the exact structured solids written to FDS."""
from __future__ import annotations
from collections import Counter
import numpy as np


def check(geometry):
    cell = float(geometry['cell'])
    domain = np.asarray(geometry['domain'], float).reshape(3, 2)
    ijk = np.asarray(geometry['mesh_ijk'], int)
    errors, warnings = [], []
    if not np.isfinite(domain).all() or not np.isfinite(cell) or cell <= 0:
        raise ValueError('Nonfinite domain/cell')
    if np.any(np.diff(domain, axis=1) <= 0) or np.any(ijk <= 0):
        raise ValueError('Nonpositive computational domain')
    if not np.allclose(np.diff(domain, axis=1).ravel() / cell, ijk, atol=1e-6):
        errors.append('MESH dimensions do not match IJK and cell')
    bounds = []
    for i, box in enumerate(geometry['boxes']):
        b = np.asarray(box['xb'], float).reshape(3, 2)
        bounds.append(b)
        if not np.isfinite(b).all() or np.any(np.diff(b, axis=1) <= 1e-8):
            errors.append(f'OBST {i}: nonpositive/nonfinite box')
        if np.any(b[:, 0] < domain[:, 0] - 1e-7) or np.any(b[:, 1] > domain[:, 1] + 1e-7):
            errors.append(f'OBST {i}: outside MESH')
        grid = (b - domain[:, 0, None]) / cell
        if not np.allclose(grid, np.rint(grid), atol=1e-5):
            errors.append(f'OBST {i}: not grid aligned')
    overlaps = []
    for i, a in enumerate(bounds):
        for j in range(i):
            width = np.minimum(a[:, 1], bounds[j][:, 1]) - np.maximum(a[:, 0], bounds[j][:, 0])
            if np.all(width > 1e-7):
                overlaps.append({'a': j, 'b': i, 'volume_m3': float(np.prod(width)),
                                 'kinds': [geometry['boxes'][j]['kind'], geometry['boxes'][i]['kind']]})
    if overlaps:
        errors.append(f'{len(overlaps)} positive-volume OBST intersections')
    for i, hole in enumerate(geometry.get('holes', [])):
        b = np.asarray(hole['xb'], float).reshape(3, 2)
        if not np.isfinite(b).all() or np.any(np.diff(b, axis=1) <= 0):
            errors.append(f'HOLE {i}: nonpositive/nonfinite')
        grid = (b - domain[:, 0, None]) / cell
        if not np.allclose(grid, np.rint(grid), atol=1e-5):
            errors.append(f'HOLE {i}: not grid aligned')
        for j, box in enumerate(geometry['boxes']):
            if box['kind'] in {'wall', 'window', 'door', 'floor', 'ceiling', 'beam'}:
                continue
            width = np.minimum(b[:, 1], bounds[j][:, 1]) - np.maximum(b[:, 0], bounds[j][:, 0])
            if np.all(width > 1e-7):
                errors.append(f'HOLE {i} cuts furniture/column OBST {j}')
    if int(np.prod(ijk, dtype=np.int64)) > 5_000_000:
        warnings.append('More than five million cells: this CPU run may be expensive')
    kinds = Counter(b['kind'] for b in geometry['boxes'])
    for kind in ('floor', 'wall', 'ceiling'):
        if not kinds.get(kind):
            errors.append(f'Missing required room structure: {kind}')
    objects = geometry.get('template_objects', [])
    counts = Counter(o.get('kind', 'unknown') for o in objects)
    if kinds.get('bookcase') and not counts.get('bookcase'):
        warnings.append('Bookcase solids have no template object entry')
    return {'status': 'passed' if not errors else 'failed', 'passed': not errors,
            'scope': 'finite/grid-aligned positive solids, no pair intersections, safe HOLE extents; does not certify semantic truth',
            'errors': errors, 'warnings': warnings, 'mesh_cells': int(np.prod(ijk)),
            'obst_count': len(bounds), 'obst_by_kind': dict(kinds),
            'candidate_objects_by_kind': dict(counts), 'hole_count': len(geometry.get('holes', [])),
            'positive_volume_overlap_pairs': overlaps,
            'gt_read': False}

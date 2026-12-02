"""Evidence views and reversible, grid-aligned aperture edits for scene review."""
from __future__ import annotations

import re

import numpy as np

from review_learning import POINT_CLASSES, ROOT, _verified_points


EPS = 1.e-7
MARKERS = {'door': '门洞', 'window': '窗洞'}
FILL_COLOR = [230, 150, 54]


def _kind(value):
    if 'door' in str(value).lower():
        return 'door'
    if 'window' in str(value).lower():
        return 'window'
    return None


def _bounds(value):
    try:
        matrix = np.asarray(value, dtype=float).reshape(3, 2)
    except (TypeError, ValueError) as exc:
        raise ValueError('几何范围需要六个数值。') from exc
    if not np.isfinite(matrix).all() or np.any(matrix[:, 1] <= matrix[:, 0] + EPS):
        raise ValueError('洞口需要有限且非零的三维范围。')
    return matrix


def _intersects(a, b):
    return bool(np.all(np.minimum(a[:, 1], b[:, 1]) - np.maximum(a[:, 0], b[:, 0]) > EPS))


def _contains(a, b):
    return bool(np.all(a[:, 0] <= b[:, 0] + EPS) and np.all(a[:, 1] >= b[:, 1] - EPS))


def _box_id(box, index):
    return box.get('fds_id', f"{box['kind']}_{index + 1:05d}")


def _boxes_by_wall(geometry, groups):
    boxes = geometry['boxes']
    by_id = {_box_id(box, i): i for i, box in enumerate(boxes)}
    walls = {}
    for group in groups:
        if group['kind'] != 'wall':
            continue
        parts = [by_id[key] for key in group['parts'] if key in by_id and boxes[by_id[key]]['kind'] == 'wall']
        if not parts:
            continue
        spans = np.array([_bounds(boxes[i]['xb']) for i in parts])
        bounds = np.column_stack((spans[:, :, 0].min(axis=0), spans[:, :, 1].max(axis=0)))
        axis = int(np.argmin(bounds[:2, 1] - bounds[:2, 0]))
        walls[group['id']] = {'id': group['id'], 'name': group['name'], 'xb': bounds.ravel().tolist(),
                              'axis': axis, 'indices': parts}
    return walls


def _wall_for(bounds, walls, cell, preferred=()):
    if not walls:
        return None
    choices = []
    normal = int(np.argmin(bounds[:2, 1] - bounds[:2, 0]))
    for wall in walls.values():
        axis = wall['axis']
        shell = _bounds(wall['xb'])
        along = 1 - axis
        if axis != normal or not _contains(shell[[along, 2]], bounds[[along, 2]]):
            continue
        gap = abs(shell[axis].mean() - bounds[axis].mean())
        if gap > max(cell, np.ptp(shell[axis])):
            continue
        choices.append((-len(set(wall['indices']) & set(preferred)), gap, wall['id']))
    return walls[min(choices)[2]] if choices else None


def _opening_options(geometry, groups):
    cell = float(geometry['cell'])
    walls = _boxes_by_wall(geometry, groups)
    openings = []
    for i, hole in enumerate(geometry.get('holes', []), 1):
        bounds = _bounds(hole['xb'])
        wall = _wall_for(bounds, walls, cell, hole.get('wall_indices', []))
        kind = _kind(hole.get('kind')) or 'door'
        openings.append({'id': hole.get('review_id', f'aperture_{i:03d}'), 'kind': kind,
                         'name': f'{MARKERS[kind]} {i}', 'xb': bounds.ravel().tolist(),
                         'axis': wall['axis'] if wall else int(np.argmin(np.ptp(bounds[:2], axis=1))),
                         'wall_id': wall['id'] if wall else None, 'status': 'existing', 'enabled': True,
                         'detail': '当前 FDS 中的几何开口。开敞状况需要核对。'})
    for i, element in enumerate(geometry.get('element_objects', []), 1):
        kind = _kind(element.get('kind'))
        if not kind or 'xb' not in element:
            continue
        # The old rectangular annotation can cover a new door after clipping.
        # Its remaining geometry is already visible in the model.
        if any(element.get(field) for field in ('replaced_by_photo_door', 'partially_replaced_by_photo_door',
                                                 'replaced_by_confirmed_door', 'partially_replaced_by_confirmed_door')):
            continue
        bounds = _bounds(element['xb'])
        if any(row['kind'] == kind and _intersects(bounds, _bounds(row['xb'])) for row in openings if row['enabled']):
            continue
        wall = _wall_for(bounds, walls, cell, element.get('wall_indices', []))
        if wall:
            status = 'glazing' if element.get('kind') == 'window' and element.get('accepted') else 'evidence_candidate'
            name = f'实体窗面 {i}' if status == 'glazing' else f'{MARKERS[kind]}候选 {i}'
            openings.append({'id': f'element_{i:03d}', 'kind': kind, 'name': name,
                             'axis': wall['axis'], 'wall_id': wall['id'], 'xb': bounds.ravel().tolist(),
                             'status': status, 'solid_glazing': status == 'glazing', 'enabled': False,
                             'detail': '这里是玻璃实体，气流不能穿过。玻璃与周围墙体采用不同材质。' if status == 'glazing'
                             else '当前仍为实体，需核对实际开敞状况。'})
    return walls, openings


def _snap(xb, origin, cell):
    return np.round(origin[:, None] + np.rint((xb - origin[:, None]) / cell) * cell, 8)


def _floor_evidence(geometry, points):
    from scipy import ndimage

    floors = [_bounds(box['xb']) for box in geometry['boxes'] if box['kind'] == 'floor']
    if not floors:
        return [], None, 0, 0
    domain = _bounds(geometry['domain'])
    cell = float(geometry['cell'])
    step = max(2 * cell, .20, np.sqrt(np.prod(np.ptp(domain[:2], axis=1)) / 4500.))
    shape = np.ceil(np.ptp(domain[:2], axis=1) / step).astype(int)
    x, y = np.meshgrid(*(domain[i, 0] + (np.arange(shape[i]) + .5) * step for i in (0, 1)), indexing='ij')
    fills, occupied, observed = [], 0, 0
    region_number = 0
    for height in sorted({f[2, 1] for f in floors}):
        level = [f for f in floors if f[2, 1] == height]
        mask = np.zeros(x.shape, dtype=bool)
        for f in level:
            mask |= (x >= f[0, 0]) & (x < f[0, 1]) & (y >= f[1, 0]) & (y < f[1, 1])
        near = points[np.abs(points[:, 2] - height) <= max(.06, min(.14, .8 * cell))]
        xy = np.floor((near[:, :2] - domain[:2, 0]) / step).astype(int)
        xy = xy[np.all((xy >= 0) & (xy < shape), axis=1)]
        sampled = np.zeros(x.shape, dtype=bool)
        sampled[xy[:, 0], xy[:, 1]] = True
        occupied += int(mask.sum())
        observed += int(np.count_nonzero(mask & sampled))
        unsupported = mask & ~sampled
        connected, count = ndimage.label(unsupported)
        for row, dense in enumerate(unsupported):
            edges = np.flatnonzero(np.diff(np.r_[False, dense, False]))
            for left, right in edges.reshape(-1, 2):
                strip = domain[:2, 0, None] + step * np.array([[row, row + 1], [left, right]])
                for f in level:
                    low = np.maximum(f[:2, 0], strip[:, 0])
                    high = np.minimum(f[:2, 1], strip[:, 1])
                    if np.all(high - low > EPS):
                        xb = np.c_[low, high].ravel().tolist() + [height + .005, height + .014]
                        fills.append({'xb': [round(q, 5) for q in xb], 'kind': 'unsupported_floor',
                                      'rgb': FILL_COLOR, 'region': region_number + int(connected[row, left]),
                                      'detail': '已生成地面，附近未采样到地面高度的点。'})
        region_number += count
    return fills, step, occupied, observed


def _fill_surface(fills):
    """Make a flat colored surface over contiguous gaps instead of outlining each strip."""
    xyz, triangles, vertices, regions = [], [], {}, {}
    for patch in fills:
        x0, x1, y0, y1, _, z = patch['xb']
        shape = [(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)]
        indices = []
        for point in shape:
            if point not in vertices:
                vertices[point] = len(xyz)
                xyz.append(list(point))
            indices.append(vertices[point])
        a, b, c, d = indices
        triangles.extend(((a, b, c), (a, c, d)))
        key = patch['region']
        info = regions.setdefault(key, {'id': key, 'area_m2': 0., 'patch_count': 0})
        info['area_m2'] += (x1 - x0) * (y1 - y0)
        info['patch_count'] += 1
    for region in regions.values():
        region['area_m2'] = round(region['area_m2'], 4)
    return {'xyz': xyz, 'triangles': triangles, 'rgb': FILL_COLOR, 'count': len(regions)}, list(regions.values())


def _recorded_slab_fills(geometry):
    metrics = geometry.get('metrics', {})
    receipts = (metrics.get('structural_repair', {}).get('slab_completion', {}),
                metrics.get('confirmed_slab_completion', {}))
    fills = []
    region = 0
    for receipt in receipts:
        for item in receipt.get('filled_components', []):
            region += 1
            kind = item['kind']
            for a, b, c, d, bottom, top in item['added_rectangles_xb']:
                height = top + .008 if kind == 'floor' else bottom - .008
                fills.append({'xb': [a, b, c, d, height - .005, height], 'kind': kind,
                              'rgb': FILL_COLOR, 'region': region, 'basis': item['basis']})
    return fills


def _slab_evidence(bounds, axis, cell, points, labels):
    """Measure how densely actual returns populate the would-be opening's plane."""
    along = 1 - axis
    width, height = np.ptp(bounds[[along, 2]], axis=1)
    margin = max(.05, min(.10, cell))
    limits = bounds.copy()
    limits[axis] += (-margin, margin)
    matching = ((points >= limits[:, 0]) & (points <= limits[:, 1])).all(axis=1)
    samples = points[matching][:, [along, 2]]
    # Grade the rectangle on an approximately 10 cm raster. Cells are spread
    # evenly so a boundary sliver cannot count as an unoccupied full cell.
    target = max(.10, float(cell), np.sqrt(width * height / 12_000))
    tiles = np.maximum(1, np.ceil([width / target - EPS, height / target - EPS]).astype(int))
    tiling = np.clip(np.floor((samples - bounds[[along, 2], 0]) / [width, height] * tiles).astype(int), 0, tiles - 1)
    hist = np.zeros(tuple(tiles), dtype=np.int32)
    np.add.at(hist, tuple(tiling.T), 1)
    interior = hist[tuple(slice(1, -1) if n >= 5 else slice(None) for n in tiles)]
    dense = float(np.mean(interior >= 3))
    solid = bool(interior.size >= 4 and dense >= .60 and int(interior.sum()) >= 32)
    by_label = np.bincount(labels[matching], minlength=len(POINT_CLASSES))
    return {'samples': int(len(samples)), 'interior_samples': int(interior.sum()),
            'dense_fraction': round(dense, 3), 'occupied_fraction': round(float(np.mean(hist > 0)), 3),
            'slab_band_m': margin, 'projected_grid_m': [round(width / tiles[0], 4), round(height / tiles[1], 4)],
            'width_m': round(float(width), 4), 'height_m': round(float(height), 4),
            'label_counts': {name: int(n) for name, n in zip(POINT_CLASSES, by_label) if n},
            'requires_override': solid}


def _attach_opening_evidence(geometry, openings, points, labels):
    for opening in openings:
        evidence = _slab_evidence(_bounds(opening['xb']), opening['axis'], geometry['cell'], points, labels)
        opening['evidence'] = evidence
        width, height = evidence['width_m'], evidence['height_m']
        opening['detail'] += (f' 范围 {width:g} × {height:g} m，墙厚及附近有 {evidence["samples"]} 个扫描样点，'
                              f'内部密集网格占 {evidence["dense_fraction"]:.0%}。')
        if evidence['requires_override']:
            if opening['status'] == 'evidence_candidate':
                opening['status'] = 'surface_candidate'
                opening['name'] = '窗面候选' if opening['kind'] == 'window' else '门扇候选'
            opening['detail'] += ' 扫描支持实体表面，建议保留。若按工况主动假设开口，请明确确认。'
        else:
            opening['detail'] += ' 稀疏回波也可能来自遮挡，开敞状态待复核。'


def _reject_semantic_wall_spots(openings, walls, cell, points, labels):
    """Drop raised door-label patches with continuous wall returns below them."""
    rejected = []
    for opening in openings:
        if (opening['kind'] != 'door' or not opening['id'].startswith('point_')
                or not opening['evidence']['requires_override']):
            continue
        wall = walls[opening['wall_id']]
        bounds = _bounds(opening['xb'])
        base = wall['xb'][4]
        if bounds[2, 0] - base < max(.35, 3 * cell):
            continue
        bounds[2] = [base, bounds[2, 0]]
        below = _slab_evidence(bounds, opening['axis'], cell, points, labels)
        counts = below['label_counts']
        if (below['requires_override'] and counts.get('wall', 0) >= .30 * below['samples']
                and counts.get('door', 0) <= .10 * below['samples']):
            opening['rejection'] = {'reason': 'raised_door_labels_above_continuous_wall', 'below': below}
            rejected.append(opening)
    if rejected:
        rejected_ids = {row['id'] for row in rejected}
        openings[:] = [row for row in openings if row['id'] not in rejected_ids]
    return rejected


def _boundary_evidence(geometry, wall, points, labels):
    cell = float(geometry['cell'])
    bounds = _bounds(wall['xb'])
    axis = wall['axis']
    along = 1 - axis
    width, height = np.ptp(bounds[[along, 2]], axis=1)
    level = bounds[2, 0]
    vertical_tolerance = max(.18, 2 * cell)
    floors = [_bounds(box['xb']) for box in geometry['boxes']
              if box['kind'] == 'floor' and abs(box['xb'][5] - level) <= vertical_tolerance]
    ceilings = [box['xb'][4] for box in geometry['boxes'] if box['kind'] == 'ceiling'
                and abs(box['xb'][4] - bounds[2, 1]) <= vertical_tolerance]
    plane = _slab_evidence(bounds, axis, cell, points, labels)
    at_plane = bool(plane['requires_override'] or plane['occupied_fraction'] >= .63)
    nearby_solid = False
    if not at_plane and width >= .45 and height >= 1.8:
        # A snapped or thickened draft wall can be offset from its observed surface.
        shifted = bounds.copy()
        for offset in (-.45, -.30, -.15, .15, .30, .45):
            shifted[axis] = bounds[axis] + offset
            adjacent = _slab_evidence(shifted, axis, cell, points, labels)
            if (adjacent['occupied_fraction'] >= .82
                    or (adjacent['occupied_fraction'] >= .64 and adjacent['dense_fraction'] >= .35)):
                nearby_solid = True
                break
    plane_solid = at_plane or nearby_solid
    mean_normal = float(bounds[axis].mean())
    infill = False
    for box in geometry['boxes']:
        if box['kind'] not in ('window', 'door'):
            continue
        window = _bounds(box['xb'])
        if int(np.argmin(np.ptp(window[:2], axis=1))) != axis:
            continue
        if abs(window[axis].mean() - mean_normal) > max(.18, 2 * cell, np.ptp(bounds[axis])):
            continue
        overlap = np.minimum(window[[along, 2], 1], bounds[[along, 2], 1]) - np.maximum(
            window[[along, 2], 0], bounds[[along, 2], 0])
        if np.all(overlap > .12):
            infill = True
            break

    span_ratio = height_ratio = inside = beyond = crossing = vertical = 0.
    edge_gap = None
    at_floor = near_edge = covers_room = False
    if floors:
        lo = np.min([floor[:, 0] for floor in floors], axis=0)
        hi = np.max([floor[:, 1] for floor in floors], axis=0)
        floor_z = float(np.median([floor[2, 1] for floor in floors]))
        wall_side = int(abs(hi[axis] - mean_normal) < abs(lo[axis] - mean_normal))
        edge = (hi if wall_side else lo)[axis]
        edge_gap = float(abs(edge - mean_normal))
        side_span = max(0., min(bounds[along, 1], hi[along]) - max(bounds[along, 0], lo[along]))
        span_ratio = min(1., side_span / max(EPS, hi[along] - lo[along]))
        wall_top = float(np.median(ceilings)) if ceilings else float(bounds[2, 1])
        height_ratio = min(1., height / max(EPS, wall_top - floor_z))
        at_floor = bool(abs(floor_z - level) <= vertical_tolerance)
        near_edge = bool(at_floor and height >= 1.8 and height_ratio >= .75
                         and edge_gap <= max(.26, 2.5 * cell, np.ptp(bounds[axis])))
        covers_room = bool(near_edge and width >= 2.4 and span_ratio >= .60)
        if near_edge:
            half_width = np.ptp(bounds[axis]) / 2
            across = (points[:, axis] - mean_normal) * (1 if wall_side else -1)
            start = float(bounds[along, 0] + min(.28, .08 * width))
            stop = float(bounds[along, 1] - min(.28, .08 * width))
            span = (points[:, along] >= start) & (points[:, along] < stop)
            bins = max(1, int(np.ceil((stop - start) / max(.25, 2 * cell))))
            tile = np.clip(np.floor((points[:, along] - start) * bins / (stop - start)).astype(int), 0, bins - 1)
            near_floor = span & (abs(points[:, 2] - floor_z) <= max(.08, .65 * cell))
            limit = half_width + max(.70, 4 * cell)
            inner = half_width + max(.12, cell)

            def supported(mask):
                return np.bincount(tile[near_floor & mask], minlength=bins) >= 2

            inner_bins = supported((-limit <= across) & (across <= -inner))
            outer_bins = supported((inner <= across) & (across <= limit))
            crossing_bins = supported(abs(across) <= half_width + .08)
            inside, beyond, crossing = map(float, (np.mean(inner_bins), np.mean(outer_bins),
                                                    np.mean(inner_bins & outer_bins & crossing_bins)))
            far = span & (across >= inner) & (across <= limit + .6)
            heights = (points[:, 2] - floor_z - .24) / max(.1, height - .48)
            standing = heights[far & (heights >= 0.) & (heights < 1.)]
            height_bins = np.bincount((standing * 8).astype(int), minlength=8)
            vertical = float(np.mean(height_bins >= 4))

    strong_open = bool(covers_room and ceilings and not plane_solid and not infill
                       and plane['dense_fraction'] <= .16 and inside >= .55 and beyond >= .55
                       and crossing >= .45 and vertical >= .375)
    features = [span_ratio, height_ratio, plane['occupied_fraction'], plane['dense_fraction'],
                inside, beyond, vertical]
    return {'features': [round(value, 4) for value in features], 'eligible': bool(near_edge and not plane_solid and not infill),
            'strong_open': strong_open, 'solid_surface': plane_solid, 'nearby_solid_surface': nearby_solid,
            'has_glass_or_door': infill,
            'width_m': round(float(width), 3), 'height_m': round(float(height), 3),
            'edge_gap_m': round(edge_gap, 4) if edge_gap is not None else None, 'covers_room_side': covers_room,
            'at_floor': at_floor, 'plane_occupied_fraction': plane['occupied_fraction'],
            'plane_dense_fraction': plane['dense_fraction'], 'floor_interior_coverage': round(inside, 4),
            'floor_exterior_coverage': round(beyond, 4), 'floor_crossing_coverage': round(crossing, 4),
            'through_height_coverage': round(vertical, 4)}


def wall_evidence(report, groups, verified_points=None):
    """Measure wall returns and continuous floor on each side of the wall plane."""
    if verified_points is None:
        verified_points = _verified_points(report)
    points, _, labels, _ = verified_points
    geometry = report['geometry']
    return {key: _boundary_evidence(geometry, wall, points, labels)
            for key, wall in _boxes_by_wall(geometry, groups).items()}

def _semantic_openings(geometry, walls, openings, points, labels):
    # Semantic spots produce review hints. They cannot certify a physical void.
    from scipy import ndimage

    cell = float(geometry['cell'])
    origin = _bounds(geometry['domain'])[:, 0]
    step = max(.15, cell)
    solid_doors = [_bounds(box['xb']) for box in geometry['boxes'] if box['kind'] == 'door']
    for wall in walls.values():
        bounds = _bounds(wall['xb'])
        axis, along = wall['axis'], 1 - wall['axis']
        planar = [along, 2]
        shape = np.ceil(np.ptp(bounds[planar], axis=1) / step).astype(int)
        if np.prod(shape) > 12_000:
            continue
        for kind in ('door', 'window'):
            m = labels == POINT_CLASSES.index(kind)
            near = points[m]
            nearby = near[(near[:, axis] >= bounds[axis, 0] - .12) & (near[:, axis] <= bounds[axis, 1] + .12)]
            grid = np.floor((nearby[:, planar] - bounds[planar, 0]) / step).astype(int)
            good = np.all((grid >= 0) & (grid < shape), axis=1)
            grid, nearby = grid[good], nearby[good]
            if len(grid) < 20:
                continue
            occupied = np.zeros(shape, dtype=bool)
            occupied[grid[:, 0], grid[:, 1]] = True
            connected, num = ndimage.label(ndimage.binary_dilation(occupied))
            memberships = connected[grid[:, 0], grid[:, 1]]
            for part in range(1, num + 1):
                pts = nearby[memberships == part]
                if len(pts) < 20:
                    continue
                limits = np.quantile(pts[:, planar], [.05, .95], axis=0).T
                width, height = np.ptp(limits, axis=1)
                if width < .45 or width > 3.5 or height < (.9 if kind == 'door' else .45) or height > 3.5:
                    continue
                proposal = bounds.copy()
                proposal[planar] = limits
                proposal = _snap(proposal, origin, cell)
                if np.any(np.ptp(proposal[planar], axis=1) <= EPS) or any(_intersects(proposal, _bounds(row['xb'])) for row in openings):
                    continue
                if any(_intersects(proposal, door) for door in solid_doors):
                    continue
                key = f'point_{len(openings) + 1:03d}'
                openings.append({'id': key, 'kind': kind, 'name': f'{MARKERS[kind]}点云候选',
                                 'xb': proposal.ravel().tolist(), 'axis': axis, 'wall_id': wall['id'],
                                 'status': 'evidence_candidate', 'enabled': False,
                                 'detail': f'{len(pts)} 个采样点被初始模型归到同类，是否开敞需人工确认。'})


def _score_payload(geometry, groups, points, labels, openings, occupied, observed):
    domain = _bounds(geometry['domain'])
    widths = np.ptp(domain, axis=1)
    contains = ((points >= domain[:, 0]) & (points <= domain[:, 1])).all(axis=1)
    scores = [
        {'id': 'domain', 'label': '计算域覆盖', 'value': round(100 * float(contains.mean()), 1),
         'detail': '域内采样点比例。域大小 ' + ' × '.join(f'{length:.2f}' for length in widths) + ' m，尺寸误差需现场测量。'},
        {'id': 'floor', 'label': '地面点云支撑', 'value': round(100 * observed / occupied, 1) if occupied else None,
         'detail': f'地面分区中 {observed}/{occupied} 有近地高度点，缺点也可能由遮挡造成。'},
        {'id': 'fill', 'label': '地面待复核', 'value': round(100 * (1 - observed / occupied), 1) if occupied else None,
         'detail': '缺少近地高度点的地面分区比例。遮挡也可能造成该区域缺点。'},
        {'id': 'aperture', 'label': '门窗复核', 'value': None,
         'detail': f'{sum(row["enabled"] for row in openings)} 个已建洞口，{sum(not row["enabled"] for row in openings)} 个候选，真实状态待人工确认。'},
    ]
    rows = ([g for g in groups if g['kind'] in ('wall', 'column')],
            [g for g in groups if g['kind'] in ('chair', 'table', 'sofa', 'bookcase', 'cabinet', 'computer', 'board')])
    boxes = geometry['boxes']
    for ident, label, group_set in zip(('walls', 'furniture'), ('墙柱同类点支撑', '家具同类点支撑'), rows):
        inspected, supported = 0, 0
        for group in group_set:
            if group['kind'] not in POINT_CLASSES:
                continue
            inspected += 1
            same = points[labels == POINT_CLASSES.index(group['kind'])]
            match = np.zeros(len(same), bool)
            for idx in group['part_indices']:
                if idx >= len(boxes):
                    continue
                limits = _bounds(boxes[idx]['xb'])
                match |= ((same >= limits[:, 0] - .12) & (same <= limits[:, 1] + .12)).all(axis=1)
            supported += int(np.count_nonzero(match) >= 12)
        scores.append({'id': ident, 'label': label, 'value': round(100 * supported / inspected, 1) if inspected else None,
                       'detail': f'{supported}/{inspected} 个可评组有附近同类语义点，反映证据一致性。'})
    return scores


def scan_payload(report, groups, point_limit=32000):
    """Return aligned original sampled points, scan-gap overlay and review hints."""
    geometry = report['geometry']
    walls, openings = _opening_options(geometry, groups)
    shell = {'wall_ids': [{k: v for k, v in row.items() if k != 'indices'} for row in walls.values()],
             'openings': openings}
    recorded_fills = _recorded_slab_fills(geometry)
    fill_mode = 'completed_slabs' if recorded_fills else 'inferred_floor'
    try:
        verified = _verified_points(report)
        points, _, labels, _ = verified
        fit_dir = ROOT / '.cache' / 'fit' / ('ready_' + report['source']['sha256'][:12])
        stride = max(1, int(np.ceil(len(points) / point_limit)))
        with np.load(fit_dir / 'cloud.npz', allow_pickle=False) as cloud:
            rgb = cloud['rgb'][::stride]
        if rgb.shape != points[::stride].shape:
            raise ValueError('Point cloud colors are not aligned to verified source coordinates')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        fill_mesh, fill_regions = _fill_surface(recorded_fills)
        return {**shell, 'points': {'xyz': [], 'rgb': []}, 'fills': recorded_fills, 'scores': [],
                'fill_mesh': fill_mesh, 'fill_regions': fill_regions, 'fill_mode': fill_mode,
                'evidence_error': str(exc)}
    inferred_fills, tile_size, total_floor, observed_floor = _floor_evidence(geometry, points)
    _semantic_openings(geometry, walls, openings, points, labels)
    _attach_opening_evidence(geometry, openings, points, labels)
    rejected = _reject_semantic_wall_spots(openings, walls, float(geometry['cell']), points, labels)
    boundary_evidence = wall_evidence(report, groups, verified_points=verified)
    for row in shell['wall_ids']:
        row['evidence'] = boundary_evidence[row['id']]
    fills = recorded_fills or inferred_fills
    fill_mesh, fill_regions = _fill_surface(fills)
    return {**shell, 'rejected_openings': rejected,
            'points': {'xyz': points[::stride].round(4).tolist(), 'rgb': rgb.tolist(),
                                'count': len(points), 'displayed': len(rgb)},
            'fills': fills, 'floor_tile_m': tile_size, 'fill_mesh': fill_mesh, 'fill_regions': fill_regions,
            'fill_mode': fill_mode,
            'scores': _score_payload(geometry, groups, points, labels, openings, total_floor, observed_floor),
            'scope': '点云证据诊断，无人工真值时不评识别准确率。'}


def guard_opening_edits(report, groups, edits):
    """Require an explicit engineering assumption when an edited cut erases a dense surface."""
    proposals = edits.get('openings', [])
    if not proposals:
        return
    if not isinstance(proposals, list) or any(not isinstance(row, dict) for row in proposals):
        raise ValueError('洞口记录格式无效。')
    geometry = report['geometry']
    walls, _ = _opening_options(geometry, groups)
    glazing = [_bounds(box['xb']) for box in geometry['boxes'] if box['kind'] == 'window']
    originals = {h.get('review_id', f'aperture_{i:03d}'): h for i, h in enumerate(geometry.get('holes', []), 1)}
    cell = float(geometry['cell'])
    origin = _bounds(geometry['domain'])[:, 0]
    candidates = []
    for proposed in proposals:
        if not proposed.get('enabled', True) or proposed.get('force') is True:
            continue
        previous = originals.get(proposed.get('id'))
        bounds = _snap(_bounds(proposed.get('xb')), origin, cell)
        key = proposed.get('wall_id')
        if key is not None and not isinstance(key, str):
            raise ValueError('洞口所属墙面标识无效。')
        owner = walls.get(key) or _wall_for(bounds, walls, cell, (previous or {}).get('wall_indices', []))
        if not owner or owner['id'] in edits.get('excluded_walls', []):
            continue
        axis = owner['axis']
        bounds[axis] = _bounds(owner['xb'])[axis]
        if previous and np.allclose(bounds.ravel(), previous['xb'], atol=EPS, rtol=0):
            continue
        if np.any(np.ptp(bounds, axis=1) <= EPS):
            continue
        if any(_intersects(bounds, glass) for glass in glazing):
            raise ValueError('洞口切到了已建模的玻璃实体。请保留玻璃；若模拟打开或破裂后形成开口，请勾选「按工况假设开口」。')
        candidates.append((proposed, bounds, axis))
    if not candidates:
        return
    try:
        points, _, labels, _ = _verified_points(report)
    except (OSError, ValueError, KeyError, TypeError):
        return  # A missing scan is already reported by the evidence view.
    for proposed, bounds, axis in candidates:
        evidence = _slab_evidence(bounds, axis, cell, points, labels)
        if evidence['requires_override']:
            kind = MARKERS.get(proposed.get('kind'), '洞口')
            raise ValueError(f'{kind}范围内有 {evidence["samples"]} 个扫描样点，内部 {evidence["dense_fraction"]:.0%} 网格密集，'
                             '扫描支持实体表面。请保留实体、改选范围，或勾选「按工况假设开口」。')


def _erase_walls(geometry, walls, omitted):
    removed = {idx for key in omitted for idx in walls[key]['indices']}
    boxes = geometry['boxes']
    cell = float(geometry['cell'])
    # Remove infill owned by an excluded wall, while keeping separately placed
    # equipment and all remaining wall geometry.
    for i, box in enumerate(boxes):
        if box['kind'] in ('window', 'door'):
            owner = _wall_for(_bounds(box['xb']), walls, cell)
            if owner and owner['id'] in omitted:
                removed.add(i)
    for key in ('holes', 'element_objects'):
        result = []
        for item in geometry.get(key, []):
            bounds = item.get('xb')
            owner = _wall_for(_bounds(bounds), walls, cell, item.get('wall_indices', [])) if bounds else None
            if owner and owner['id'] in omitted:
                continue
            result.append(item)
        geometry[key] = result
    order = [i for i in range(len(boxes)) if i not in removed]
    remap = {idx: new for new, idx in enumerate(order)}
    geometry['boxes'] = [boxes[i] for i in order]
    for key in ('template_objects', 'element_objects', 'holes'):
        retained = []
        for item in geometry.get(key, []):
            if 'box_indices' in item:
                item['box_indices'] = [remap[i] for i in item['box_indices'] if i in remap]
                if not item['box_indices']:
                    continue
            if 'wall_indices' in item:
                item['wall_indices'] = [remap[i] for i in item['wall_indices'] if i in remap]
            retained.append(item)
        geometry[key] = retained
    return sorted(removed)


def apply_geometry(geometry, groups, edits):
    """Apply requested structural edits to a private real FDS geometry draft.

    A manually enabled aperture cuts the wall and associated glazing through an
    actual FDS HOLE. Automatic openings already removed from the source wall
    can be closed or resized by restoring their former footprint first.
    """
    requests = edits.get('openings', [])
    excluded = edits.get('excluded_walls', [])
    confirmed = edits.get('open_boundaries', [])
    if (not isinstance(requests, list) or not isinstance(excluded, list)
            or not isinstance(confirmed, list) or any(not isinstance(key, str) for key in confirmed)):
        raise ValueError('洞口和待移除墙面必须为列表。')
    if any(key not in excluded for key in confirmed):
        raise ValueError('确认开敞的墙面必须同时从模型移除。')
    empty = {'openings': [], 'excluded_walls': []}
    if not requests and not excluded:
        return geometry, empty
    if len(requests) > 200 or len(excluded) > len(groups):
        raise ValueError('本次提交的洞口或墙面过多。')
    walls, _ = _opening_options(geometry, groups)
    if any(not isinstance(key, str) or key not in walls for key in excluded):
        raise ValueError('只可移除当前复核列表里的墙面。')
    omitted = set(excluded)
    for index, box in enumerate(geometry['boxes']):
        box.setdefault('fds_id', _box_id(box, index))
    original = {hole.get('review_id', f'aperture_{i:03d}'): hole
                for i, hole in enumerate(geometry.get('holes', []), 1)}
    result = dict(original)
    domain = _bounds(geometry['domain'])
    origin, cell = domain[:, 0], float(geometry['cell'])
    seen = set()
    canonical = []
    next_obst = max((int(box['fds_id'].rsplit('_', 1)[-1]) for box in geometry['boxes']), default=0) + 1
    for req in requests:
        if not isinstance(req, dict):
            raise ValueError('洞口记录格式无效。')
        identity, kind = req.get('id'), req.get('kind')
        if not isinstance(identity, str) or not re.fullmatch(r'(?:aperture|element|new|point)_[0-9]{1,8}', identity):
            raise ValueError('洞口标识无效。')
        if identity in seen or not isinstance(kind, str) or kind not in MARKERS:
            raise ValueError('洞口编号重复，或不是有效的门窗类型。')
        seen.add(identity)
        old = original.get(identity)
        enabled = req.get('enabled', True)
        if not isinstance(enabled, bool):
            raise ValueError('洞口状态格式无效。')
        force = req.get('force', False)
        if not isinstance(force, bool):
            raise ValueError('工况开口确认状态格式无效。')
        if not enabled and old is None:
            continue
        bounds = _bounds(req.get('xb'))
        key = req.get('wall_id')
        if key is not None and not isinstance(key, str):
            raise ValueError('洞口所属墙面标识无效。')
        owner = walls.get(key)
        if owner is None:
            owner = _wall_for(bounds, walls, cell, (old or {}).get('wall_indices', []))
        if not owner:
            raise ValueError('请先选择洞口所属墙面。')
        axis = owner['axis']
        wall = _bounds(owner['xb'])
        if owner['id'] in omitted:
            # A wall's deleted openings have no surface left to cut.
            continue
        bounds = _snap(bounds, origin, cell)
        bounds[axis] = wall[axis]
        if (np.any(np.ptp(bounds, axis=1) <= EPS) or not _contains(wall, bounds)
                or not _contains(domain, bounds)):
            raise ValueError('洞口需至少跨一个网格，并且位于选定墙面范围内。')
        if old and enabled and np.allclose(bounds.ravel(), old['xb'], atol=EPS, rtol=0):
            # Keep a verified original cut-out untouched when only its label is changed.
            if kind != _kind(old.get('kind')):
                old.update(kind=kind + '_opening')
            old['review_id'] = identity
        elif old:
            former = _bounds(old['xb'])
            if old.get('effective_wall_cells_already_subtracted'):
                if any(_intersects(former, _bounds(box['xb'])) for box in geometry['boxes']):
                    raise ValueError('这个原洞口内已有其他物体，无法安全复原墙体。')
                nearby = geometry['boxes'][owner['indices'][0]]
                geometry['boxes'].append({'kind': 'wall', 'role': 'restored_previous_aperture',
                                          'source': 'manual_aperture_edit', 'xb': former.ravel().tolist(),
                                          'rgb': nearby.get('rgb', [175, 175, 175]),
                                          'opacity': nearby.get('opacity', .4),
                                          'fds_id': f'wall_{next_obst:05d}'})
                next_obst += 1
            del result[identity]
        if enabled:
            if not old or identity not in result:
                existing_parts = set(owner['indices'])
                overlaps = [(i, box) for i, box in enumerate(geometry['boxes']) if _intersects(bounds, _bounds(box['xb']))]
                for i, box in overlaps:
                    shell = box['kind'] in ('door', 'window') or box.get('role') == 'restored_previous_aperture'
                    if i not in existing_parts and not shell:
                        raise ValueError(f"洞口切到了 {box['kind']} 或另一面墙。请缩小范围。")
                if not overlaps:
                    raise ValueError('选定位置已经是空的，请调整范围或保留现状。')
                result[identity] = {'kind': kind + '_opening', 'role': 'user_confirmed_grid_aperture',
                                    'source': 'manual_aperture_edit', 'xb': bounds.ravel().tolist(),
                                    'review_id': identity, 'wall_id': owner['id'],
                                    'wall_indices': sorted(existing_parts), 'accepted': True,
                                    'engineering_assumption': force,
                                    'effective_wall_cells_already_subtracted': False}
        canonical.append({'id': identity, 'kind': kind, 'wall_id': owner['id'], 'xb': bounds.ravel().tolist(),
                          'enabled': enabled, **({'force': True} if force else {})})
    geometry['holes'] = list(result.values())
    if omitted:
        _erase_walls(geometry, walls, omitted)
        geometry['reviewed_wall_exclusion'] = sorted(omitted)
        if confirmed:
            geometry['reviewed_open_boundaries'] = sorted(set(confirmed))
    for i, hole in enumerate(geometry['holes']):
        bounds = _bounds(hole['xb'])
        if any(_intersects(bounds, _bounds(other['xb'])) for other in geometry['holes'][i + 1:]):
            raise ValueError('两个洞口互相重叠，请合并或缩小。')
    return geometry, {'openings': canonical, 'excluded_walls': sorted(omitted),
                      'open_boundaries': sorted(set(confirmed))}


def hole_lines(geometry):
    """Encode reviewed geometry apertures as native FDS &HOLE lines."""
    lines = []
    for i, hole in enumerate(geometry.get('holes', []), 1):
        identity = hole.get('review_id', f'aperture_{i:03d}')
        if not re.fullmatch(r'[A-Za-z0-9_]{1,32}', identity):
            raise ValueError('Invalid FDS HOLE identifier')
        bounds = _bounds(hole['xb']).ravel()
        lines.append(f"&HOLE ID='{identity}', XB=" + ','.join(f'{v:.6f}' for v in bounds) + ' /')
    return lines

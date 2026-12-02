"""Point-supported semantic and geometric proposals for unmodelled seats."""
from __future__ import annotations

import hashlib
import math

import numpy as np
from scipy.spatial import cKDTree

from miss_learning import (CHAIR, STRUCTURAL, _components, _coverage, _local_xy, _measure,
                           _scene, _seat_box, _standing_on_floor)
from review_learning import POINT_CLASSES, ROOT, _parts, _same_chair_seat, _surface_distance
from seat_spec import dimensions


# Width/height ranges cover ordinary indoor seats, including taller stools.
SEAT_HEIGHTS = np.arange(.24, .831, .055)
SEED_NORMAL = .67
OPENING_CLASSES = {POINT_CLASSES.index(name) for name in ('window', 'door')}


def _normals(report, vertex):
    path = ROOT / '.cache' / 'fit' / ('ready_' + report['source']['sha256'][:12]) / 'cloud.npz'
    with np.load(path, allow_pickle=False) as cached:
        normals = cached['normal']
        if normals.shape != (len(vertex), 3) or not np.array_equal(vertex, cached['source_index']):
            raise ValueError('Seat normals are not aligned with verified PLY vertices')
    if not np.isfinite(normals).all():
        raise ValueError('Invalid cached seat normals')
    rotation = np.asarray(report['geometry']['transform']['rotation_world_to_aligned'])
    size = np.linalg.norm(normals, axis=1)
    return np.abs(normals @ rotation[:, 2]) / np.maximum(size, 1.e-10)


def _focus(scene, tree, pose):
    radius = .5 * math.hypot(pose['width_m'], pose['depth_m']) + .11
    center = [pose['x'], pose['y']]
    ids = np.sort(np.asarray(tree.query_ball_point(center, radius), dtype=np.intp))
    boxes, floors, claimed, cell = scene[4:]
    if claimed:
        # _measure only needs potential neighbour solids for this local cohort.
        reach = np.asarray([*center, pose['z'] + pose['total_height_m'] / 2])
        extent = np.asarray([radius, radius, pose['total_height_m'] / 2 + .17])
        nearby = np.asarray(claimed)
        mask = ((nearby[:, :, 0] < reach + extent) & (nearby[:, :, 1] > reach - extent)).all(axis=1)
        claimed = list(nearby[mask])
    return (*(array[ids] for array in scene[:4]), boxes, floors, claimed, cell)


def _trace(vertex):
    ids = np.sort(vertex).astype('<i8')
    keep = np.linspace(0, len(ids)-1, min(192, len(ids)), dtype=int)
    return {'source_index_sha256': hashlib.sha256(ids.tobytes()).hexdigest(),
            'source_index_sample': ids[keep].tolist()}


def _partly_visible(scene, pose):
    """Offer an occluded chair for review when its seat and planar back are visible."""
    if pose['template'] != 'chair':
        return None
    xyz, vertex, labels, confidence, _, _, claimed, cell = scene
    local_xy = _local_xy(xyz[:, :2], pose)
    size = np.array([pose['width_m'], pose['depth_m']])
    height = xyz[:, 2] - pose['z']
    top = pose['seat_height_m']
    valid = ((np.abs(local_xy) <= size / 2 + .04).all(axis=1)
             & ~np.isin(labels, tuple(STRUCTURAL))
             & (_surface_distance(xyz, claimed, .06) > .04))
    seat = valid & (abs(height - top) <= .042)
    seat_cells = _coverage(local_xy[seat], size)
    if seat.sum() < 35 or seat_cells < 5:
        return None
    back_region = valid & (local_xy[:, 1] >= size[1] * .22) & (height >= top + .075)
    if back_region.sum() < 16:
        return None
    back_pos = np.median(local_xy[back_region, 1])
    back = back_region & (abs(local_xy[:, 1] - back_pos) <= .05) & (height <= pose['total_height_m'] + .045)
    if back.sum() < 16 or np.ptp(height[back]) < .14 or np.ptp(local_xy[back, 0]) < max(.15, size[0] * .40):
        return None
    # Each optional support statistic describes only actually observed points.
    below = valid & (height >= .06) & (height <= top - .09)
    leg_span = float(np.ptp(height[below])) if below.any() else 0.
    leg_cells = _coverage(local_xy[below], size)
    seat_fraction = ((labels[seat] == CHAIR) & (confidence[seat] >= .30)).mean()
    return {'seat_points': int(seat.sum()), 'seat_cells': seat_cells,
            'stand_points': int(below.sum()), 'stand_cells': leg_cells,
            'stand_height_span_m': round(leg_span, 6), 'back_points': int(back.sum()),
            'back_height_p98_m': round(float(np.quantile(height[back], .98)), 6),
            'seat_chair_fraction': round(float(seat_fraction), 6),
            'descriptor': [round(v, 5) for v in (seat_cells / 9, leg_cells / 9, min(1., leg_span / top),
                            seat_fraction, min(1., back.sum() / max(12, seat.sum())))],
            'seat_indices': vertex[seat], **_trace(vertex[seat | below | back])}


def _candidate(report, groups, scene, tree, normals, pose, provenance, *, check_duplicate):
    if not _standing_on_floor(pose, scene[5], pose):
        return None
    # Different z strips can cross the same seat, cushion, and chair frame.
    # Compare a short vertical neighbourhood as well as footprint overlap.
    if check_duplicate and _same_chair_seat(_seat_box(pose, pose), groups, scene[4], max(.19, scene[7])):
        return None
    local = _focus(scene, tree, pose)
    strict = _measure(local, pose, pose, return_seat_indices=True)
    evidence = strict or _partly_visible(local, pose)
    if evidence is None:
        return None
    partial = strict is None
    indices = np.searchsorted(scene[1], evidence.pop('seat_indices'))
    horizontal = float(np.mean(normals[indices] >= SEED_NORMAL))
    residual = float(np.quantile(abs(scene[0][indices, 2] - pose['z'] - pose['seat_height_m']), .90))
    # Upholstery can have unstable normals in a narrow scan strip. A strong
    # chair vote can replace the normal test only in the semantic channel and
    # only after the seat and remaining body parts pass measurement.
    semantic_support = (('semantic' in provenance or not provenance) and evidence['seat_chair_fraction'] >= .75
                        and evidence['seat_points'] >= 40 and evidence['seat_cells'] >= 5)
    if (horizontal < .42 and not semantic_support) or residual > .06:
        return None
    features = {'horizontal_fraction': round(horizontal, 6), 'seat_planarity_p90_m': round(residual, 6),
                'seat_area_m2': round(pose['width_m'] * pose['depth_m'], 6),
                'seat_aspect': round(min(pose['width_m'],pose['depth_m']) / max(pose['width_m'],pose['depth_m']), 6),
                'partial_visibility': int(partial)}
    identity = ':'.join([report['source']['sha256'], evidence['source_index_sha256'], pose['template'],
                         *(f'{pose[name]:.3f}' for name in ('x','y','z'))])
    return {'candidate_id': hashlib.sha256(identity.encode('ascii')).hexdigest()[:20],
            'placement': pose, 'evidence': evidence, 'features': features,
            'provenance': sorted(provenance), 'partial_visibility': partial}


def _measure_edited_pose(report, groups, scene, tree, normals, pose):
    requested = {**pose, **dimensions(pose)}
    xyz, _, labels, confidence, *_ = _focus(scene, tree, requested)
    xy = _local_xy(xyz[:, :2], requested)
    top = requested['seat_height_m']
    heights = xyz[:, 2] - requested['z']
    size = np.array([requested['width_m'], requested['depth_m']])
    around = ((np.abs(xy) <= size * .52).all(axis=1) & (np.abs(heights-top) <= .13)
              & ~np.isin(labels, tuple(STRUCTURAL)))
    labelled = around & (labels == CHAIR) & (confidence >= .30)
    pool = heights[labelled] if np.count_nonzero(labelled) >= 24 else heights[around]
    options = [requested]
    if len(pool) >= 24:
        levels, counts = np.unique(np.floor(pool / .025), return_counts=True)
        for index in np.argsort(-counts, kind='stable')[:4]:
            sample = pool[np.abs(pool-(levels[index]+.5)*.025) <= .035]
            height = float(np.median(sample))
            if not .20 <= height <= 1.20 or abs(height-top) < .01:
                continue
            total = height if requested['template'] == 'stool' else max(requested['total_height_m'], height+.13)
            options.append({**requested, 'seat_height_m': height, 'total_height_m': total})
    rows = (_candidate(report, groups, scene, tree, normals, option, (), check_duplicate=False)
            for option in options)
    return max((row for row in rows if row), key=_quality, default=None)


def measure_pose(report, groups, pose):
    """Measure a user-selected candidate in the original cloud."""
    scene = _scene(report, groups)
    return _measure_edited_pose(report, groups, scene, cKDTree(scene[0][:, :2]), _normals(report, scene[1]), pose)


def existing_candidates(report, groups, named_poses):
    """Read every labelled pose from the same verified snapshot."""
    if not named_poses:
        return {}
    scene = _scene(report, groups)
    tree = cKDTree(scene[0][:, :2])
    normals = _normals(report, scene[1])
    claimed_by_group = {group['id']: list(_parts(group, scene[4])) for group in groups}
    result = {}
    for identity, pose in named_poses.items():
        if identity not in claimed_by_group:
            continue
        # Leave the target chair's own original points available for measuring.
        others = [part for key, parts in claimed_by_group.items() if key != identity for part in parts]
        original = (*scene[:6], others, scene[7])
        row = _measure_edited_pose(report, groups, original, tree, normals, pose)
        if row:
            result[identity] = row
    return result


def _seed_regions(scene, normals):
    xyz, _, labels, confidence, boxes, floors, claimed, cell = scene
    if not floors:
        return []
    z = xyz[:, 2]
    levels = sorted({round(float(f[2, 1]), 6) for f in floors})
    at_height = np.zeros(len(xyz), dtype=bool)
    for floor in levels:
        at_height |= (z >= floor + SEAT_HEIGHTS[0] - .04) & (z <= floor + SEAT_HEIGHTS[-1] + .04)
    possible = at_height & (normals >= SEED_NORMAL) & ~np.isin(labels, tuple(STRUCTURAL | OPENING_CLASSES))
    ids = np.flatnonzero(possible)
    geom = xyz[ids[_surface_distance(xyz[ids], claimed, .058) > .037]]
    sem = xyz[at_height & (labels == CHAIR) & (confidence >= .32)]
    margin = np.array([.025, .025, .08])
    for box in boxes:
        if box['kind'] == 'chair' and 'seat' in box.get('role', ''):
            lo, hi = np.asarray(box['xb']).reshape(3, 2).T
            sem = sem[~((sem >= lo - margin) & (sem <= hi + margin)).all(axis=1)]
    step = max(.055, min(.075, cell * .65))
    found = []
    for floor in levels:
        for band in SEAT_HEIGHTS:
            for channel, seeds in (('semantic', sem), ('geometry', geom)):
                window = abs(seeds[:, 2]-floor-band) <= .044
                for points in _components(seeds[window], step):
                    low, high = np.quantile(points[:, :2], [.045, .955], axis=0)
                    measured = high - low
                    # Vertical edge strips and the exposed halves of full
                    # tables do not provide compact 2-D seat support.
                    if min(measured) < .15 or max(measured) > .75 or min(measured) / max(measured) < .34:
                        continue
                    top = float(np.median(points[:, 2]) - floor)
                    error = np.quantile(abs(points[:, 2] - floor - top), .90)
                    footprint = np.unique(np.floor(points[:, :2] / step).astype(int), axis=0)
                    fill = min(1., len(footprint) * step**2 / np.prod(measured))
                    if error > .053 or fill < (.33 if channel == 'geometry' else .25):
                        continue
                    center, size = (low + high) / 2, np.maximum(.22, measured + .035)
                    rank = fill + min(.4, len(points) / 550) - 6 * error
                    found.append((rank, floor, top, center, size, channel))
    return found


def _fit_region(report, groups, scene, tree, normals, region):
    rank, floor, top, center, size, channel = region
    base = {'x': round(float(center[0]), 5), 'y': round(float(center[1]), 5), 'z': floor,
            'reason': 'missed_detection', 'origin': 'learned_miss', 'seat_height_m': round(top, 5)}
    options = []
    for yaw in (0,90,180,270):
        width, depth = np.roll(size, yaw % 180 // 90)
        pose = {**base, 'template':'chair', 'yaw_deg':yaw, 'width_m':round(float(width), 5),
                'depth_m':round(float(depth), 5), 'total_height_m':round(min(1.6, top + .60), 5)}
        result = _candidate(report, groups, scene, tree, normals, pose, (channel,), check_duplicate=True)
        if result:
            ev = result['evidence']
            score = (not result['partial_visibility'], ev['seat_cells'], min(1., ev['back_points']/max(20, ev['seat_points'])))
            options.append((score, result))
    if options:
        _, best = max(options, key=lambda item: item[0])
        pose = best['placement']
        height = best['evidence']['back_height_p98_m']
        if height and height >= pose['seat_height_m']+.08:
            final = {**pose, 'total_height_m':round(float(height), 5)}
            measured = _candidate(report, groups, scene, tree, normals, final, (channel,), check_duplicate=True)
            if measured:
                return measured
        return best

    # A backless seat needs strong lower support and few higher returns in its
    # footprint. A cropped seat with a broken back remains unresolved.
    pose = {**base, 'template':'stool', 'yaw_deg':0, 'width_m':round(float(size[0]), 5),
            'depth_m':round(float(size[1]), 5), 'total_height_m':round(top, 5)}
    result = _candidate(report, groups, scene, tree, normals, pose, (channel,), check_duplicate=True)
    if not result:
        return None
    evidence = result['evidence']
    local = _focus(scene, tree, {**pose, 'total_height_m':top+.35})
    p = local[0]
    overhead = (((abs(p[:, :2] - center) <= size / 2).all(axis=1))
                & (p[:, 2] >= floor+top+.095) & (p[:, 2] <= floor+top+.35)).sum()
    if evidence['seat_cells'] < 6 or evidence['stand_points'] < 15 or overhead > max(12, .26*evidence['seat_points']):
        return None
    return result


def _same(first, second):
    _, fz, fh, fc, fs, _ = first
    _, sz, sh, sc, ss, _ = second
    return abs(fz-sz) < .11 and abs(fh-sh) < .085 and np.linalg.norm(fc-sc) < min(.25, .55 * max(np.min(fs),np.min(ss)))


def _same_footprint(first, second):
    """Different height strips through the same furniture are one candidate."""
    a, b = (row['placement'] for row in (first, second))
    if abs(a['z'] - b['z']) >= .10:
        return False
    ext_a, ext_b = (_seat_box(pose, pose)[:2] for pose in (a, b))
    areas = [np.prod(np.diff(box, axis=1)) for box in (ext_a, ext_b)]
    overlap = np.prod(np.maximum(0., np.minimum(ext_a[:, 1], ext_b[:, 1])
                                   - np.maximum(ext_a[:, 0], ext_b[:, 0])))
    return overlap >= .52 * min(areas) and overlap >= .22 * max(areas)


def _quality(row):
    ev = row['evidence']
    return (row['placement']['template']=='chair', not row['partial_visibility'],
            ev['seat_cells'], min(1., ev['back_points'] / max(20,ev['seat_points'])),
            row['features']['horizontal_fraction'])


def propose(report, groups, *, max_candidates=32):
    """Find locally measured seat poses without a donor shape or ground truth."""
    if max_candidates < 1:
        return []
    scene = _scene(report, groups)
    normals = _normals(report, scene[1])
    tree = cKDTree(scene[0][:, :2])
    regions = sorted(_seed_regions(scene, normals), key=lambda row: -row[0])
    selected = []
    for region in regions:
        if any(_same(region, past) and region[-1] == past[-1] for past in selected):
            continue
        selected.append(region)
    result = []
    for region in selected:
        measured = _fit_region(report, groups, scene, tree, normals, region)
        if measured is None:
            continue
        dupe = next((i for i, pair in enumerate(result)
                     if _same(region, pair[0]) or _same_footprint(measured, pair[1])), None)
        if dupe is None:
            result.append((region, measured))
            continue
        old_region, old = result[dupe]
        chosen_region, chosen = (region, measured) if _quality(measured) > _quality(old) else (old_region, old)
        if abs(measured['placement']['seat_height_m'] - old['placement']['seat_height_m']) < .085:
            chosen['provenance'] = sorted(set(old['provenance'] + measured['provenance']))
        result[dupe] = (chosen_region, chosen)
    rows = [candidate for _, candidate in result]
    return rows[:max_candidates]

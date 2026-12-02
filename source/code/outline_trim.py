"""Tighten observed oblique boundaries of an existing structured room shell."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks


def _indices(xb, domain, cell):
    ij = np.rint((np.asarray(xb).reshape(3, 2) - domain[:, 0, None]) / cell).astype(int)
    return tuple(slice(a, b) for a, b in ij)


def _plane_options(points, normals, labels, names, floor, height, cell):
    structural_ids = [names.index(name) for name in ('wall', 'door', 'window') if name in names]
    eligible = (np.isin(labels, structural_ids) & (np.abs(normals[:, 2]) <= .32)
                & (points[:, 2] > floor + .06) & (points[:, 2] < floor + height - .06))
    q = points[eligible]
    if len(q) < 100:
        return []
    directions = (np.degrees(np.arctan2(normals[eligible, 1], normals[eligible, 0])) + 180.) % 180.
    frequencies = np.bincount(np.floor(directions).astype(int), minlength=180).astype(float)
    smooth = ndimage.gaussian_filter1d(frequencies, 1.5, mode='wrap')
    peaks, _ = find_peaks(np.r_[smooth[-6:], smooth, smooth[:6]], distance=6, prominence=8.)
    orientations = sorted(set(((peaks - 6) % 180).tolist()), key=lambda a: -smooth[a])
    options = []
    for angle in orientations[:10]:
        if min(angle, abs(angle - 90), 180 - angle) < 10:
            continue  # The established Cartesian plane fitter handles these planes.
        near = np.abs((directions - angle + 90.) % 180. - 90.) <= 8.
        if near.sum() < 100:
            continue
        direction = np.deg2rad(angle + .5)
        normal = np.asarray((np.cos(direction), np.sin(direction)))
        tangent = np.asarray((-normal[1], normal[0]))
        base = q[near]
        distance = base[:, :2] @ normal
        histogram_step = .04
        bins = np.floor(distance / histogram_step).astype(int)
        if bins.max() - bins.min() > 40_000:
            continue
        first = bins.min()
        counts = np.bincount(bins - first)
        heights = ndimage.gaussian_filter1d(counts.astype(float), 1.)
        candidates, _ = find_peaks(np.r_[0., heights, 0.], distance=4, prominence=7.)
        for peak in sorted(candidates - 1, key=lambda r: -heights[r])[:5]:
            seed = (first + peak + .5) * histogram_step
            hit = np.abs(distance - seed) <= .075
            if hit.sum() < 85:
                continue
            xyz = base[hit]
            coordinate = float(np.median(distance[hit]))
            p90 = float(np.quantile(np.abs(distance[hit] - coordinate), .9))
            u = np.quantile(xyz[:, :2] @ tangent, [.025, .975])
            z = np.quantile(xyz[:, 2], [.025, .975])
            if (np.ptp(u) < max(1., 7 * cell) or np.ptp(z) < .65 * height
                    or z[0] > floor + .26 * height or z[1] < floor + .78 * height
                    or p90 > .045):
                continue
            plan_bins = np.unique(np.floor((xyz[:, :2] @ tangent - u[0]) / .20).astype(int))
            if np.count_nonzero((plan_bins >= 0) & (plan_bins < np.ptp(u) / .20)) < .75 * np.ptp(u) / .20:
                continue
            options.append({'angle_deg': float(angle + .5), 'normal_xy': normal.tolist(), 'tangent_xy': tangent.tolist(),
                            'plane_m': coordinate, 'along_bounds_m': u.tolist(), 'observed_z_m': z.tolist(),
                            'support_points': int(hit.sum()), 'residual_p90_m': p90})
    return sorted(options, key=lambda row: -row['support_points'])


def _horizontal(points, normals, level, cell):
    tolerance = max(.075, min(.12, 1.2 * cell))
    selected = (np.abs(points[:, 2] - level) <= tolerance) & (np.abs(normals[:, 2]) >= .70)
    step = max(.10, min(.16, cell))
    return np.unique(np.floor(points[selected, :2] / step).astype(int), axis=0) * step + .5 * step


def _side_evidence(projected, along, span, plane, cell):
    """Count equally weighted near-boundary support on both sides of a fitted plane."""
    local = (along >= span[0]) & (along <= span[1])
    delta = projected - plane
    clear = max(.10, cell)
    near = min(1., max(.6, 8 * cell))
    negative = local & (delta < -clear) & (delta >= -near)
    positive = local & (delta > clear) & (delta <= near)
    coverage_ids = np.clip(np.floor((along - span[0]) / np.ptp(span) * 5).astype(int), 0, 4)
    return np.array((negative.sum(), positive.sum())), [len(np.unique(coverage_ids[m])) for m in (negative, positive)]


def _capture(pos, mask, lo, cell):
    ind = np.floor((pos - lo) / cell).astype(int)
    valid = ((ind >= 0) & (ind < mask.shape)).all(axis=1)
    captured = np.zeros(len(ind), dtype=bool)
    captured[valid] = mask[tuple(ind[valid].T)]
    return captured


def _outside(blocked):
    air = ~np.pad(blocked, 1, constant_values=False)
    flood, _ = ndimage.label(air)
    return flood[1:-1, 1:-1] == flood[0, 0]


def refine(g, p, n, labels, names, domain, shape, cell, retained, wall_mask, floor, height):
    """Return conservative adjusted occupancy masks and a reproducible evidence report."""
    note = {'mode': 'observed_oblique_exterior_plane',
            'accepted': False, 'planes': [], 'rejection_reasons': [],
            'wall_thickness_normal_m': 2 * cell,
            'projection_measurement': 'cell_centers_in_full_observed_span',
            'ground_truth_read': False, 'assumed_openings_preserved': True}
    shell = g.get('metrics', {}).get('shell', {})
    if (g.get('metrics', {}).get('outline') is None or
            shell.get('explicit_open_cut') or shell.get('opening_axis') is not None or
            shell.get('tail_cut', {}).get('applied')):
        note['rejection_reasons'].append('explicitly_open_or_missing_nonconvex_outline')
        return None, note

    floor_returns = _horizontal(p, n, floor, cell)
    ceiling_returns = _horizontal(p, n, floor + height, cell)
    if min(len(floor_returns), len(ceiling_returns)) < 50:
        note['rejection_reasons'].append('insufficient_floor_or_ceiling_support')
        return None, note
    planes = _plane_options(p, n, labels, names, floor, height, cell)
    if not planes:
        note['rejection_reasons'].append('no_independently_supported_oblique_plane')
        return None, note

    masks = {name: np.zeros(tuple(shape), dtype=bool) for name in ('floor', 'ceiling')}
    solids, panels, holes = (np.zeros(tuple(shape), dtype=bool) for _ in range(3))
    for box in retained:
        target = masks.get(box['kind'])
        if target is None and box['kind'] != 'wall':
            target = panels if box['kind'] in ('window', 'door', 'board') else solids
        if target is not None:
            target[_indices(box['xb'], domain, cell)] = True
    for box in g.get('holes', []):
        holes[_indices(box['xb'], domain, cell)] = True
    floor_before, ceiling_before = (masks[k].any(axis=2) for k in ('floor', 'ceiling'))
    if not floor_before.any() or not ceiling_before.any():
        note['rejection_reasons'].append('missing_existing_structural_slab')
        return None, note

    grid = np.meshgrid(*(domain[i, 0] + (np.arange(shape[i]) + .5) * cell for i in (0, 1)), indexing='ij')
    structural = floor_before | ceiling_before | wall_mask.any(axis=2)
    cut_any = np.zeros(tuple(shape[:2]), bool)
    band_any = np.zeros_like(cut_any)
    for plane in planes:
        normal, tangent = np.asarray(plane['normal_xy']), np.asarray(plane['tangent_xy'])
        span, coord = plane['along_bounds_m'], plane['plane_m']
        counts, coverage = zip(*(_side_evidence(returns @ normal, returns @ tangent, span, coord, cell)
                                 for returns in (floor_returns, ceiling_returns)))
        inward = int(np.argmax(np.asarray(counts).sum(axis=0)))
        sign = 1 if inward == 0 else -1
        valid_side = all(c[inward] >= 12 and c[1-inward] <= max(3, .04 * c[inward]) and k[inward] >= 2
                         for c, k in zip(counts, coverage))
        plane.update(floor_side_cells=counts[0].tolist(), ceiling_side_cells=counts[1].tolist(),
                     outward_sign=sign, accepted=False)
        note['planes'].append(plane)
        if not valid_side:
            plane['reason'] = 'floor_and_ceiling_do_not_support_same_single_interior_side'
            continue
        signed = sign * (normal[0] * grid[0] + normal[1] * grid[1] - coord)
        along = tangent[0] * grid[0] + tangent[1] * grid[1]
        edge_distance = np.minimum(along - span[0], span[1] - along)
        # At a measured segment's ends blend into the untouched shell within
        # three cells. The center stays tied to the scanned wall plane.
        taper = np.clip(1. + edge_distance / (3 * cell), 0., 1.)
        fringe = taper > 0
        full = edge_distance >= 0
        limit = 2 * cell + (1. - taper) * 6 * cell
        cut = fringe & (signed > limit) & structural
        central = structural & full & (signed >= -cell)
        if np.count_nonzero(cut & floor_before & full) < max(5, int(np.ptp(span)/cell * .2)):
            plane['reason'] = 'no_substantial_outside_slabs_to_trim'
            continue
        band = fringe & structural & (signed >= -.25 * cell) & (signed <= limit) & (taper >= .65)
        # Only wall-associated geometry participates. Leave all stand-alone
        # furniture and previously designated access regions untouched.
        if (cut[..., None] & (solids | panels | holes)).any():
            plane['reason'] = 'would_touch_existing_objects_or_apertures'
            continue
        before = signed[central].max() if central.any() else 0.
        after = signed[central & ~cut].max() if (central & ~cut).any() else 0.
        cut_any |= cut
        band_any |= band
        plane.update(accepted=True,
                     signed_outer_before_m=float(before), signed_outer_after_m=float(after),
                     old_slab_removed_cells=int(np.count_nonzero(cut & floor_before)),
                     protected_solid_cells_at_wall_contact=int(np.count_nonzero(band[..., None] & solids)))
    if not cut_any.any():
        note['rejection_reasons'].append('no_plane_passed_exterior_and_protection_tests')
        return None, note

    floor_after, ceiling_after = floor_before & ~cut_any, ceiling_before & ~cut_any
    for name, points, before, after in (('floor', floor_returns, floor_before, floor_after),
                                       ('ceiling', ceiling_returns, ceiling_before, ceiling_after)):
        lost = (_capture(points, before, domain[:2, 0], cell) &
                ~_capture(points, after, domain[:2, 0], cell))
        removed = np.count_nonzero(before & ~after)
        note[name + '_removed_observed_cells'] = int(lost.sum())
        note[name + '_removed_slab_area_m2'] = float(removed * cell**2)
        if lost.sum() > max(3, .02 * len(points)):
            note['rejection_reasons'].append('would_remove_substantial_observed_' + name)
        if removed > .20 * before.sum() or not after.any():
            note['rejection_reasons'].append('would_remove_more_than_twenty_percent_of_' + name)
        elif np.max(np.abs(np.ptp(np.argwhere(before), axis=0) - np.ptp(np.argwhere(after), axis=0))) * cell > max(.5, 5 * cell):
            note['rejection_reasons'].append('would_change_room_dimensions_substantially')
        elif ndimage.label(after, structure=np.ones((3,3), bool))[1] > ndimage.label(before, structure=np.ones((3,3), bool))[1]:
            note['rejection_reasons'].append('would_split_contiguous_' + name)
    if note['rejection_reasons']:
        return None, note
    z0, z1 = np.rint((np.asarray([floor, floor + height]) - domain[2, 0]) / cell).astype(int)
    walls = wall_mask & ~cut_any[..., None]
    band = band_any & floor_after & ceiling_after
    protected = solids[:, :, z0:z1] | panels[:, :, z0:z1] | holes[:, :, z0:z1]
    walls[:, :, z0:z1] |= band[..., None] & ~protected
    transitions = []
    for index in sorted({z0 + int(ratio * (z1 - z0)) for ratio in (.20, .50, .80)}):
        occupants = solids[:, :, index] | panels[:, :, index]
        old, new = wall_mask[:, :, index] | occupants, walls[:, :, index] | occupants
        demonstrated_enclosure = floor_after & ~old & ~new & ~_outside(old)
        opened = int(np.count_nonzero(demonstrated_enclosure & _outside(new)))
        transitions.append({'height_m': float(domain[2, 0] + (index + .5) * cell), 'new_exterior_air_cells': opened})
        if opened > max(2, .01 * int(demonstrated_enclosure.sum())):
            note['rejection_reasons'].append('would_connect_previously_enclosed_cells_to_exterior')
    note['sectional_enclosure_checks'] = transitions
    if note['rejection_reasons']:
        return None, note
    masks['wall'] = walls
    for name in ('floor', 'ceiling'):
        masks[name] &= ~cut_any[..., None]
    inside = floor_after & ~walls.any(axis=2)
    if not inside.any():
        note['rejection_reasons'].append('would_remove_room_interior')
        return None, note
    locations = np.argwhere(inside)
    lo = domain[:2, 0] + locations.min(axis=0) * cell
    hi = domain[:2, 0] + (locations.max(axis=0) + 1) * cell
    note.update(accepted=True, inner_bounds_xy_m=np.column_stack((lo, hi)).round(8).ravel().tolist(),
                interior_area_m2=float(inside.sum() * cell**2), floor_cells_trimmed=int((floor_before & ~floor_after).sum()),
                wall_added_cells=int((walls & ~wall_mask).sum()), wall_removed_cells=int((~walls & wall_mask).sum()))
    return masks, note

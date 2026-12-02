"""Re-layout assumed table legs as continuous, collision-free Cartesian posts.

Observed tabletops, walls, columns, chair parts and measured supports stay fixed.
The conservative volume from the floor through each fitted chair's XY envelope
is excluded from support placement, so a leg cannot cross an unoccupied gap
above/below that chair's seat.  This is an explicit engineering assumption,
not support-shape recognition, neural completion or a statics calculation.

``reconcile(geometry) -> (new_geometry, audit)`` accepts the inner geometry dict.
Ownership comes from template_objects.box_indices and source_surface_id.  No
files, GT instances, case names, object-count targets or hand coordinates are
read.  Only this module's --self-test writes its requested audit directory.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

EPS = 1e-7
POLICY = {
    'version': 'continuous_assumed_table_supports_v4_raw_evidence',
    'corner_post_width_cells': 1,
    'opposite_side_minimum_span_fraction': .35,
    'max_table_footprint_cells': 20000,
    'central_support_max_table_span_m': 1.50,
    'central_support_width_cells': 2,
    'central_support_allow_one_cell_slender_fallback': True,
    'central_support_narrow_table_threshold_m': .60,
    'central_support_max_offset_fraction': .20,
    'chair_body': 'entire fitted chair XY envelope, from ground to fitted top',
    'chair_body_xy_clearance_cells': 1,
    'chair_body_clearance_metric': 'axis_aligned_rectangle_L_infinity_separation',
    'global_search': 'fewest feasible posts first, then deterministic minimum corner displacement',
    'unresolved_support_policy': 'retain observed tabletop and declare missing support',
    'ground_truth_or_manual_roi_read': False,
    'training_performed': False,
    'statics_validation_performed': False,
    'raw_evidence': {
        'equal_voxel_m': .03,
        'endpoint_contact_band_m': .06,
        'endpoint_contact_horizontal_abs_nz_min': .60,
        'dense_occupied_cells_min': 5,
        'trusted_semantic_confidence_min': .55,
        'chair_veto_cells_min': 1,
        'support_table_fraction_min': .65,
        'support_vertical_abs_nz_max': .50,
        'support_vertical_fraction_min': .60,
        'support_height_bin_m': .10,
        'support_height_occupied_fraction_min': .70,
        'support_height_span_fraction_min': .65,
        'support_max_endpoint_gap_m': .15,
        'support_cells_min': 5,
        'sparse_unknown_occupancy_policy': 'reject_unresolved_not_proven_empty',
        'small_table_central_observed_support_preferred': True,
    },
}

TABLE_NAMES = frozenset({'table', 'desk', 'coffee table', 'dining table',
    'end table', 'side table', 'console table', 'computer desk', 'diningtable',
    'writing table'})
CHAIR_NAMES = frozenset({'chair', 'office chair', 'armchair', 'seat', 'stool',
    'folded chair', 'sofa chair'})


def _b(value):
    return np.asarray(value['xb'] if isinstance(value, dict) else value,
                      dtype=float).reshape(3, 2)


def _intersection(a, b):
    a, b = _b(a), _b(b)
    lo, hi = np.maximum(a[:, 0], b[:, 0]), np.minimum(a[:, 1], b[:, 1])
    return None if np.any(hi - lo <= EPS) else np.column_stack([lo, hi])


def eligible_assumed_support(box):
    """Only explicit table-support assumptions may be removed/re-positioned.

    Central fallback posts have the same lower priority as corner templates;
    neither becomes an observed structural column in a later fitting pass.
    """
    return (box.get('kind') in {'support', 'table'}
            and box.get('role') in {'assumed_corner_leg', 'assumed_central_support'}
            and box.get('support_is_assumed') is True)


def _tabletop(box):
    return (box.get('kind') in {'platform', 'table'}
            and box.get('role') == 'observed_tabletop'
            and not box.get('support_is_assumed', False))


def _validate_boxes(boxes, cell):
    for box in boxes:
        b = _b(box)
        if not np.isfinite(b).all() or np.any(b[:, 1] - b[:, 0] < cell - EPS):
            raise ValueError('all parts must be finite, positive, at least one grid cell')
        if np.max(abs(b / cell - np.round(b / cell))) > 1e-5:
            raise ValueError('table-support reconciliation requires grid-aligned input')


class _RawEvidence:
    """Bounded neighbourhood queries in source points; never a GT lookup."""
    def __init__(self, evidence):
        def take(*keys):
            for key in keys:
                if key in evidence:
                    return evidence[key]
            raise KeyError(f'raw evidence requires one of {keys}')
        self.p = np.asarray(take('p', 'xyz'), dtype=float)
        self.n = np.asarray(take('n', 'normal'), dtype=float)
        self.label = np.asarray(take('label'), dtype=int)
        self.c = np.asarray(take('confidence'), dtype=float)
        self.names = [str(v).lower().replace('_', ' ').replace('-', ' ').strip()
                      for v in take('names', 'class_names')]
        if (self.p.ndim != 2 or self.p.shape[1:] != (3,) or self.n.shape != self.p.shape
                or self.label.shape != (len(self.p),) or self.c.shape != (len(self.p),)):
            raise ValueError('evidence p/n must be Nx3 and label/confidence length N')
        if (not np.isfinite(self.p).all() or not np.isfinite(self.n).all()
                or not np.isfinite(self.c).all()):
            raise ValueError('raw evidence must be finite in the geometry frame')
        if len(self.label) and (self.label.min() < 0 or self.label.max() >= len(self.names)):
            raise ValueError('raw evidence semantic label outside names')
        length = np.linalg.norm(self.n, axis=1)
        self.n = np.divide(self.n, length[:, None], out=np.zeros_like(self.n),
                           where=length[:, None] > 1e-8)
        self.tree = cKDTree(self.p[:, :2])
        self.table_ids = [i for i, name in enumerate(self.names) if name in TABLE_NAMES]
        self.chair_ids = [i for i, name in enumerate(self.names) if name in CHAIR_NAMES]
        self.floor_ids = [i for i, name in enumerate(self.names) if name in {'floor', 'ground'}]
        self.cache = {}
        digest = hashlib.sha256()
        for value in (self.p, self.n, self.label, self.c):
            digest.update(np.ascontiguousarray(value).tobytes())
        digest.update(json.dumps(self.names, ensure_ascii=False).encode('utf-8'))
        self.summary = {'available': True, 'geometry_frame_input_points': len(self.p),
            'input_arrays_sha256': digest.hexdigest(), 'source_class_names': self.names,
            'query': 'XY_cKDTree_ball_then_exact_full_column_and_contact_band_filter',
            'voxel_counts_are_not_raw_density_or_accuracy': True,
            'ground_truth_or_scene_identity_read': False}

    def evaluate(self, candidate):
        b = _b(candidate); key = tuple(np.round(b.ravel(), 8))
        if key in self.cache:
            return self.cache[key]
        policy = POLICY['raw_evidence']
        center = b[:2].mean(1)
        radius = float(np.linalg.norm((b[:2, 1] - b[:2, 0]) / 2.)) + EPS
        rows = np.asarray(self.tree.query_ball_point(center, radius), dtype=int)
        if len(rows):
            q = self.p[rows]
            keep = ((q > b[:, 0] + EPS) & (q < b[:, 1] - EPS)).all(1)
            rows = rows[keep]
        raw_count = len(rows)
        if len(rows):
            cells = np.floor(self.p[rows] / policy['equal_voxel_m']).astype(np.int64)
            _, unique = np.unique(cells, axis=0, return_index=True)
            rows = rows[np.sort(unique)]
        full_count = len(rows)
        contact = min(policy['endpoint_contact_band_m'], (b[2, 1]-b[2, 0]) / 5.)
        trusted_contact = self.c[rows] >= policy['trusted_semantic_confidence_min']
        horizontal_contact = abs(self.n[rows, 2]) >= policy['endpoint_contact_horizontal_abs_nz_min']
        bottom_contact = ((self.p[rows, 2] <= b[2, 0] + contact)
                          & np.isin(self.label[rows], self.floor_ids))
        top_contact = ((self.p[rows, 2] >= b[2, 1] - contact)
                       & np.isin(self.label[rows], self.table_ids))
        # Unknown/chair material near an endpoint is still an obstacle. Only
        # semantically supported horizontal floor/table contact may be ignored.
        rows = rows[~(trusted_contact & horizontal_contact & (bottom_contact | top_contact))]
        q, n, label, confidence = self.p[rows], self.n[rows], self.label[rows], self.c[rows]
        trusted = confidence >= policy['trusted_semantic_confidence_min']
        chairs = trusted & np.isin(label, self.chair_ids)
        tables = trusted & np.isin(label, self.table_ids)
        vertical = ((abs(n[:, 2]) <= policy['support_vertical_abs_nz_max'])
                    & (np.linalg.norm(n, axis=1) > .5))
        measured = tables & vertical
        record = {
            'xb': list(key), 'allowed': False, 'observed_support_location_supported': False,
            'raw_points_inside_complete_post': raw_count,
            'equal_3cm_cells_inside_complete_post': full_count,
            'contact_band_excluded_cells': full_count - len(rows),
            'endpoint_contact_band_m': contact,
            'endpoint_contact_requires_trusted_horizontal_floor_or_table': True,
            'interior_equal_3cm_cells': len(rows),
            'dense_raw_occupancy': len(rows) >= policy['dense_occupied_cells_min'],
            'trusted_chair_cells': int(chairs.sum()),
            'trusted_table_cells': int(tables.sum()),
            'trusted_table_fraction': float(tables.mean()) if len(rows) else 0.,
            'trusted_table_vertical_cells': int(measured.sum()),
            'trusted_table_vertical_fraction': float(measured.sum()/max(1,tables.sum())),
            'not_a_pointwise_ground_truth_check': True,
        }
        if chairs.sum() >= policy['chair_veto_cells_min']:
            record['reason'] = 'reject_predicted_chair_points_inside_post'
        elif not len(rows):
            record.update(allowed=True, reason='allow_empty_interior_explicit_assumption')
        elif len(rows) < policy['dense_occupied_cells_min']:
            record['reason'] = 'reject_sparse_unknown_occupied_interior'
        elif measured.sum() < policy['support_cells_min']:
            record['reason'] = 'reject_dense_occupancy_without_trusted_vertical_table_support'
        else:
            h = float(b[2, 1] - b[2, 0]); z = q[measured, 2]
            bins = max(4, int(np.ceil(h / policy['support_height_bin_m'])))
            height_ids = np.minimum(bins - 1, np.maximum(0, np.floor((z-b[2,0])/h*bins).astype(int)))
            occupied = sorted(map(int, np.unique(height_ids)))
            record.update(support_height_bins=bins, support_occupied_height_bins=occupied,
                support_height_occupied_fraction=len(occupied)/bins,
                support_height_span_fraction=float((z.max()-z.min())/h),
                support_bottom_gap_m=float(z.min()-b[2,0]),
                support_top_gap_m=float(b[2,1]-z.max()))
            checks = {
                'table_fraction': record['trusted_table_fraction'] >= policy['support_table_fraction_min'],
                'vertical_fraction': record['trusted_table_vertical_fraction'] >= policy['support_vertical_fraction_min'],
                'height_coverage': record['support_height_occupied_fraction'] >= policy['support_height_occupied_fraction_min'],
                'height_span': record['support_height_span_fraction'] >= policy['support_height_span_fraction_min'],
                'near_ground': record['support_bottom_gap_m'] <= policy['support_max_endpoint_gap_m'],
                'near_table_underside': record['support_top_gap_m'] <= policy['support_max_endpoint_gap_m'],
            }
            record['support_checks'] = checks
            if all(checks.values()):
                record.update(allowed=True, observed_support_location_supported=True,
                    reason='allow_measured_vertical_table_support_location_grid_template')
            else:
                record['reason'] = 'reject_occupied_interior_support_checks_failed'
        self.cache[key] = record
        return record


def _raw_check(evidence, candidate):
    if evidence is None:
        return {'xb': np.round(_b(candidate).ravel(), 8).tolist(), 'allowed': True,
                'observed_support_location_supported': False,
                'reason': 'not_checked_no_raw_evidence_supplied'}
    return evidence.evaluate(candidate)


def _xy_clearance(a, b):
    """L-infinity separation of two closed XY rectangles (zero if touching).

    A value >= cell means at least one separating XY axis has a full-cell
    gap. This exactly matches intersection testing against a body expanded
    by cell on both XY axes; diagonal near-corner gaps are conservative.
    """
    a, b = _b(a), _b(b)
    gaps = np.maximum(0., np.maximum(a[:2, 0] - b[:2, 1], b[:2, 0] - a[:2, 1]))
    return float(np.max(gaps))


def _chair_bodies(boxes, objects, ground, clearance):
    """Group existing chair geometry by explicit ownership, with orphan safety."""
    output, claimed = [], set()
    for oi, obj in enumerate(objects):
        if obj.get('kind') != 'chair':
            continue
        inds = [int(i) for i in obj.get('box_indices', [])
                if 0 <= int(i) < len(boxes) and boxes[int(i)].get('kind') == 'chair']
        if not inds:
            continue
        claimed.update(inds)
        values = np.array([_b(boxes[i]) for i in inds])
        body = np.column_stack([values[:, :, 0].min(0), values[:, :, 1].max(0)])
        body[2, 0] = ground
        output.append({'xb': np.round(body.ravel(), 8).tolist(),
                       'chair_owner_index': oi, 'chair_object_id': obj.get('object_id'),
                       'source_box_indices': inds,
                       'body_is_conservative_assumption': True})
    # Unowned chair parts still forbid posts; never let broken bookkeeping
    # silently permit a post through known chair geometry.
    unowned = {}
    for i, box in enumerate(boxes):
        if box.get('kind') == 'chair' and i not in claimed:
            unowned.setdefault(box.get('object_id', f'unowned_box_{i}'), []).append(i)
    for oid, inds in unowned.items():
        values = np.array([_b(boxes[i]) for i in inds])
        body = np.column_stack([values[:, :, 0].min(0), values[:, :, 1].max(0)])
        body[2, 0] = ground
        output.append({'xb': np.round(body.ravel(), 8).tolist(),
                       'chair_owner_index': None, 'chair_object_id': oid,
                       'source_box_indices': inds, 'body_is_conservative_assumption': True,
                       'ownership_unresolved': True})
    for record in output:
        body = _b(record).copy()
        record['fitted_body_xb'] = np.round(body.ravel(), 8).tolist()
        body[:2, 0] -= clearance; body[:2, 1] += clearance
        record['xb'] = np.round(body.ravel(), 8).tolist()
        record['inflated_exclusion_xb'] = list(record['xb'])
        record['xy_clearance_m'] = clearance
        record['clearance_metric'] = POLICY['chair_body_clearance_metric']
        record['full_cell_spacing_is_engineering_assumption'] = True
    return output


def _collision_free(candidates, blockers):
    """Evaluate complete columns, with bounded temporary array size."""
    if not candidates:
        return np.zeros(0, bool)
    if not blockers:
        return np.ones(len(candidates), bool)
    solids = np.array([_b(v) for v in blockers])
    result = np.ones(len(candidates), bool)
    for start in range(0, len(candidates), 256):
        b = np.array(candidates[start:start+256])
        intersects = ((b[:, None, :, 1] - solids[None, :, :, 0] > EPS)
                      & (solids[None, :, :, 1] - b[:, None, :, 0] > EPS)).all(2)
        result[start:start+len(b)] = ~intersects.any(1)
    return result


def _grid_columns(top, ground, cell, width_cells=1):
    b = _b(top)
    lower, upper = np.rint(b[:2] / cell).astype(int).T
    shape = upper - lower - width_cells + 1
    if np.any(shape < 1) or int(np.prod(np.maximum(shape, 0))) > POLICY['max_table_footprint_cells']:
        return []
    if b[2, 0] - ground < cell - EPS:
        return []
    return [np.array([[x * cell, (x + width_cells) * cell],
                      [y * cell, (y + width_cells) * cell],
                      [ground, b[2, 0]]], float)
            for x in range(lower[0], upper[0] - width_cells + 1)
            for y in range(lower[1], upper[1] - width_cells + 1)]


def _four_posts(top, legal):
    b = _b(top); mid = b[:2].mean(1); span = b[:2, 1] - b[:2, 0]
    min_offset = span * POLICY['opposite_side_minimum_span_fraction'] / 2.
    chosen, offsets = [], []
    for cx, cy in ((0, 0), (0, 1), (1, 0), (1, 1)):
        side = np.array([cx, cy]); sign = side * 2. - 1.
        target = b[:2, side].diagonal()
        available = []
        for candidate in legal:
            center = candidate[:2].mean(1)
            if np.any(sign * (center - mid) < min_offset - EPS):
                continue
            # Target is the actual tabletop corner. Every legal full-width post
            # stays inside that tabletop; minimizing center-to-corner distance
            # gives the least necessary inward movement for that quadrant.
            score = float(np.sum((center - target) ** 2))
            available.append((score, float(center[0]), float(center[1]), candidate))
        if not available:
            return None, None
        available.sort(key=lambda v: v[:3])
        value = available[0][3]
        chosen.append(value); offsets.append(float(np.sqrt(available[0][0])))
    if any(_intersection(a, old) is not None for i, a in enumerate(chosen) for old in chosen[:i]):
        raise AssertionError('four-side post search produced an overlap')
    return chosen, offsets


def _central_post(top, ground, cell, blockers, evidence=None, observed_only=False):
    b = _b(top); span = b[:2, 1] - b[:2, 0]; mid = b[:2].mean(1)
    audit = {'width_trials': [], 'chosen_width_cells': None,
             'one_cell_post_is_slender_grid_resolution_assumption': False,
             'central_offset_window_unchanged': True,
             'requires_measured_support_evidence': observed_only}
    if max(span) > POLICY['central_support_max_table_span_m'] + EPS:
        audit['unresolved_reason'] = 'table_span_exceeds_central_support_policy'
        return None, audit
    preferred = POLICY['central_support_width_cells'] if min(span) >= POLICY['central_support_narrow_table_threshold_m'] - EPS else 1
    widths = [preferred]
    if preferred > 1 and POLICY['central_support_allow_one_cell_slender_fallback']:
        widths.append(1)
    for width in widths:
        possible = _grid_columns(top, ground, cell, width)
        permitted = []
        for candidate in possible:
            delta = abs(candidate[:2].mean(1) - mid)
            if np.all(delta <= span * POLICY['central_support_max_offset_fraction'] + EPS):
                permitted.append(candidate)
        geometry_legal = [p for p, ok in zip(permitted, _collision_free(permitted, blockers)) if ok]
        raw_checks = [_raw_check(evidence, p) for p in geometry_legal]
        legal = [p for p, raw in zip(geometry_legal, raw_checks)
                 if raw['allowed'] and (not observed_only or raw['observed_support_location_supported'])]
        audit['width_trials'].append({'width_cells': width,
            'central_window_candidates': len(permitted),
            'geometry_legal_complete_posts': len(geometry_legal),
            'raw_candidate_checks': copy.deepcopy(raw_checks),
            'legal_complete_posts': len(legal)})
        if not legal:
            continue
        legal.sort(key=lambda p: (float(np.sum((p[:2].mean(1) - mid) ** 2)),
                                  float(p[0, 0]), float(p[1, 0])))
        audit['chosen_width_cells'] = width
        audit['one_cell_post_is_slender_grid_resolution_assumption'] = width == 1
        return legal[0], audit
    audit['unresolved_reason'] = 'no_full_height_collision_free_post_in_unchanged_central_window'
    return None, audit


def _touch_face(a, b):
    a, b = _b(a), _b(b)
    overlap = np.minimum(a[:, 1], b[:, 1]) - np.maximum(a[:, 0], b[:, 0])
    return (np.all(overlap >= -EPS) and np.count_nonzero(overlap > EPS) >= 2)


def _floor_connected(parts, ground):
    reached = {i for i, p in enumerate(parts) if _b(p)[2, 0] <= ground + EPS}
    pending = list(reached)
    while pending:
        i = pending.pop()
        for j in range(len(parts)):
            if j not in reached and _touch_face(parts[i], parts[j]):
                reached.add(j); pending.append(j)
    return len(reached)


def _new_support(top, source, owner, owner_index, b, number, method, ground, cell,
                 central_search=None, raw_evidence=None):
    sid = top.get('source_surface_id') or top.get('object_id')
    role = 'assumed_corner_leg' if method == 'four_inset_continuous_posts' else 'assumed_central_support'
    out = {
        'kind': 'support', 'role': role, 'xb': np.round(b.ravel(), 8).tolist(),
        'object_id': owner.get('object_id'), 'source_surface_id': sid,
        'part_id': f"{owner.get('object_id', 'station')}_{sid}_continuous_{number:02d}",
        'rgb': copy.deepcopy(source.get('rgb', top.get('rgb', [140, 90, 45]))),
        'opacity': source.get('opacity', top.get('opacity', 1.)),
        'source': 'collision_free_continuous_table_support_assumption',
        'support_is_assumed': True, 'observed_support_required': False,
        'verified': False, 'semantic_identity_verified': False,
        'evidence': {
            'method': method, 'policy': POLICY['version'],
            'explicit_owner_object_index': owner_index,
            'explicit_owner_object_id': owner.get('object_id'),
            'source_surface_id': sid,
            'leg_bottom_m': ground, 'leg_top_m': float(_b(top)[2, 0]),
            'post_width_m': float(b[0, 1] - b[0, 0]),
            'continuous_single_cuboid': True,
            'under_unchanged_observed_tabletop': True,
            'chair_body_envelopes_avoided': True,
            'post_position_is_engineering_assumption': True,
            'training_or_neural_completion_used': False,
            'statics_validation_performed': False,
            'raw_point_evidence': copy.deepcopy(raw_evidence),
            'observed_support_location_supported': bool(raw_evidence
                and raw_evidence.get('observed_support_location_supported')),
        },
    }
    if method == 'four_inset_continuous_posts':
        out['corner'] = [[0, 0], [0, 1], [1, 0], [1, 1]][number]
    else:
        out['evidence']['central_support_search'] = copy.deepcopy(central_search)
        out['evidence']['slender_grid_resolution_assumption'] = (
            bool(central_search and central_search.get('chosen_width_cells') == 1))
    return out


def reconcile(geometry, evidence=None):
    """Return a copy with coherent support ownership and a full geometric audit.

    This is a deterministic geometric search over the *existing* table grids.
    It does not guarantee a global optimum or physical bearing capacity.  It
    does guarantee that every added assumed support is one uninterrupted prism
    from model ground to the unchanged tabletop underside and avoids all chair
    body envelopes and retained solids.  When impossible, support is omitted.
    """
    g = copy.deepcopy(geometry); boxes = g['boxes']; objects = g.get('template_objects', [])
    raw_index = _RawEvidence(evidence) if evidence is not None else None
    cell = float(g['cell'])
    if not np.isfinite(cell) or cell <= 0:
        raise ValueError('positive finite cell required')
    _validate_boxes(boxes, cell)
    room = np.asarray(g['transform']['crop_bounds'], float).reshape(3, 2)
    ground = float(room[2, 0])
    if abs(ground / cell - round(ground / cell)) > 1e-5:
        raise ValueError('model ground must align with its grid')
    owners = {}
    for oi, obj in enumerate(objects):
        for value in obj.get('box_indices', []):
            i = int(value)
            if i < 0 or i >= len(boxes):
                raise IndexError('object box index outside supplied geometry')
            owners.setdefault(i, []).append(oi)
    replace = {i for i, box in enumerate(boxes) if eligible_assumed_support(box)}
    audit = {
        'policy': copy.deepcopy(POLICY), 'tables': [], 'unresolved_old_supports': [],
        'input_box_count': len(boxes), 'old_assumed_leg_part_count': len(replace),
        'old_assumed_support_part_count': len(replace),
        'observed_coordinates_moved': False, 'chair_coordinates_moved': False,
        'source_point_cloud_or_weights_read': False,
        'raw_evidence': copy.deepcopy(raw_index.summary) if raw_index is not None
                        else {'available': False, 'raw_occupancy_checks_performed': False},
    }
    clearance = cell * POLICY['chair_body_xy_clearance_cells']
    bodies = _chair_bodies(boxes, objects, ground, clearance)
    audit['chair_body_envelopes'] = bodies

    table_groups = {}
    for ti, top in enumerate(boxes):
        if not _tabletop(top):
            continue
        claimants = owners.get(ti, [])
        if len(claimants) != 1:
            continue
        oi = claimants[0]; owner = objects[oi]
        sid = top.get('source_surface_id') or top.get('object_id')
        # Explicit indices own the surface even when its object_id names the
        # child table while the grouping object's id names a station/unit.
        table_groups[(oi, str(sid))] = {'top_index': ti, 'owner_index': oi,
                                       'source_surface_id': sid, 'old_indices': []}
    for i in sorted(replace):
        box = boxes[i]; claimants = owners.get(i, [])
        options = []
        if len(claimants) == 1:
            oi = claimants[0]
            options = [group for (owner_index, sid), group in table_groups.items()
                       if owner_index == oi and (box.get('source_surface_id') is None
                           or str(box.get('source_surface_id')) == sid)]
        if len(options) == 1:
            options[0]['old_indices'].append(i)
        else:
            audit['unresolved_old_supports'].append({
                'old_box_index': i, 'owner_indices': claimants,
                'source_surface_id': box.get('source_surface_id'),
                'action': 'remove_unassigned_assumed_support_without_guessing_owner',
                'reason': 'no_unique_explicit_owner_and_observed_surface',
            })
    targets = []
    for group in table_groups.values():
        owner = objects[group['owner_index']]
        # A completely clipped old leg may have no remaining box; the explicit
        # owner still declares its former four-leg engineering template.
        declared_template = (owner.get('support_is_assumed') is True
                             and (int(owner.get('assumed_corner_legs', 0)) > 0
                                  or int(owner.get('assumed_central_supports', 0)) > 0
                                  or owner.get('support_layout_pending') is True))
        if group['old_indices'] or declared_template:
            targets.append(group)
    base_indices = [i for i in range(len(boxes)) if i not in replace]
    current = [copy.deepcopy(boxes[i]) for i in base_indices]
    old_to_new = {old: new for new, old in enumerate(base_indices)}
    for obj in objects:
        obj['box_indices'] = [old_to_new[int(i)] for i in obj.get('box_indices', [])
                              if int(i) in old_to_new]
    fixed_blockers = current + bodies
    for group in targets:
        top = boxes[group['top_index']]
        candidates = _grid_columns(top, ground, cell)
        mask = _collision_free(candidates, fixed_blockers)
        initial_legal = [p for p, ok in zip(candidates, mask) if ok]
        group['initial_feasible_columns'] = sum(_raw_check(raw_index, p)['allowed'] for p in initial_legal)
        group['footprint_grid_columns'] = len(candidates)
    targets.sort(key=lambda v: (v['initial_feasible_columns'], v['footprint_grid_columns'],
                                v['top_index']))
    owner_outcomes = {}
    for group in targets:
        ti, oi = group['top_index'], group['owner_index']
        top = boxes[ti]; owner = objects[oi]
        blockers = current + bodies
        possible = _grid_columns(top, ground, cell)
        geometry_legal = [p for p, ok in zip(possible, _collision_free(possible, blockers)) if ok]
        raw_checks = [_raw_check(raw_index, p) for p in geometry_legal]
        legal = [p for p, raw in zip(geometry_legal, raw_checks) if raw['allowed']]
        method = 'four_inset_continuous_posts'; central_search = None
        central_preference_search = None; central_preferred = False
        # Shape evidence is evaluated before the engineering four-leg default.
        # A measured central vertical support in a small table takes priority.
        if raw_index is not None and POLICY['raw_evidence']['small_table_central_observed_support_preferred']:
            central, central_preference_search = _central_post(top, ground, cell, blockers,
                raw_index, observed_only=True)
            if central is not None:
                chosen, offsets = [central], None
                method = 'single_continuous_central_post'
                central_search = central_preference_search; central_preferred = True
            else:
                chosen, offsets = _four_posts(top, legal)
        else:
            chosen, offsets = _four_posts(top, legal)
        if chosen is None:
            central, central_search = _central_post(top, ground, cell, blockers, raw_index)
            chosen = [] if central is None else [central]
            method = 'support_missing_no_collision_free_layout' if central is None else 'single_continuous_central_post'
        source = boxes[group['old_indices'][0]] if group['old_indices'] else top
        added = []
        for number, b in enumerate(chosen):
            new = _new_support(top, source, owner, oi, b, number, method, ground, cell,
                               central_search, _raw_check(raw_index, b))
            added.append(len(current)); current.append(new); owner['box_indices'].append(added[-1])
        owner_outcomes.setdefault(oi, []).append(method)
        source_footprints = sorted({tuple(np.round(_b(boxes[i])[:2].ravel(), 8))
                                    for i in group['old_indices']})
        record = {
            'owner_object_index': oi, 'owner_object_id': owner.get('object_id'),
            'source_surface_id': group['source_surface_id'],
            'observed_tabletop_input_index': ti, 'observed_tabletop_xb': top['xb'],
            'removed_assumed_support_indices': group['old_indices'],
            'old_assumed_support_xy': [list(v) for v in source_footprints],
            'method': method, 'new_support_indices': added,
            'new_support_xb': [current[i]['xb'] for i in added],
            'legal_complete_one_cell_posts': len(legal),
            'footprint_grid_columns': len(possible),
            'distance_from_table_corner_m': offsets,
            'continuous_from_ground_to_table_underside': bool(chosen),
            'support_is_missing': not bool(chosen),
            'physical_support_not_verified': True,
            'all_positions_are_engineering_assumptions': True,
            'observed_tabletop_unchanged': True,
            'pending_layout_requested': owner.get('support_layout_pending') is True,
            'central_support_search': central_search,
            'central_support_preference_search': central_preference_search,
            'central_preferred_from_observed_support_evidence': central_preferred,
            'geometry_legal_complete_one_cell_posts': len(geometry_legal),
            'raw_candidate_checks': copy.deepcopy(raw_checks),
            'raw_candidate_reason_counts': dict(Counter(v['reason'] for v in raw_checks)),
            'slender_grid_resolution_assumption': bool(central_search
                and central_search.get('chosen_width_cells') == 1),
            'chair_body_clearance_m': clearance,
            'minimum_chair_body_xy_Linf_clearance_m': min(
                (_xy_clearance(b, body['fitted_body_xb']) for b in chosen for body in bodies),
                default=None),
        }
        audit['tables'].append(record)
    # Index ownership is rebuilt from explicit old membership plus new parts.
    # Do not infer owners from child part object_id strings.
    for oi, obj in enumerate(objects):
        inds = list(dict.fromkeys(obj.get('box_indices', [])))
        obj['box_indices'] = inds
        obj['parts'] = len(inds)
        obj['selected_parts'] = [copy.deepcopy(current[i]) for i in inds]
        if oi in owner_outcomes:
            methods = owner_outcomes[oi]
            obj['assumed_corner_legs'] = sum(current[i].get('role') == 'assumed_corner_leg'
                                              and current[i].get('support_is_assumed') is True
                                              for i in inds)
            obj['assumed_central_supports'] = sum(current[i].get('role') == 'assumed_central_support'
                                                   for i in inds)
            obj['assumed_support_relayout'] = {
                'policy': POLICY['version'], 'methods': methods,
                'old_disconnected_leg_fragments_removed': True,
                'observed_supports_changed': False,
            }
            obj['support_missing'] = any(s == 'support_missing_no_collision_free_layout' for s in methods)
            obj['support_layout_pending'] = False
            obj['simplified_template_complete'] = not obj['support_missing']
            obj['complete_physical_object'] = False
            obj['floor_connected_parts'] = _floor_connected(obj['selected_parts'], ground)
            obj['floor_connected_fraction'] = obj['floor_connected_parts'] / max(1, len(inds))
            obj['completion_rule'] = ('Observed tabletop unchanged; collision-free uninterrupted support posts are engineering assumptions. '
                                      'Fitted chair body envelopes remain free; missing support is explicitly unresolved.')
    # All retained old boxes must be byte-equivalent dictionaries. New posts
    # are checked against complete retained geometry and conservative bodies.
    for old_index, new_index in old_to_new.items():
        if current[new_index] != boxes[old_index]:
            raise AssertionError('an observed/retained part changed')
    _validate_boxes(current, cell)
    new_indices = [i for record in audit['tables'] for i in record['new_support_indices']]
    for i in new_indices:
        b = _b(current[i])
        if abs(b[2, 0] - ground) > EPS:
            raise AssertionError('new support does not start at model ground')
        if any(_intersection(current[i], old) is not None
               for j, old in enumerate(current) if j != i):
            raise AssertionError('new continuous support overlaps retained geometry')
        if any(_intersection(current[i], body) is not None for body in bodies):
            raise AssertionError('new support crosses conservative chair body')
        if any(_xy_clearance(current[i], body['fitted_body_xb']) < clearance - EPS for body in bodies):
            raise AssertionError('new support lacks the declared full-cell XY chair clearance')
        if not _raw_check(raw_index, current[i])['allowed']:
            raise AssertionError('new support failed the fixed raw evidence rule')
    for obj in objects:
        if obj['parts'] != len(obj['box_indices']) or obj['selected_parts'] != [current[i] for i in obj['box_indices']]:
            raise AssertionError('object indices/selected_parts are stale')
    audit.update(output_box_count=len(current),
                 reconciled_table_surfaces=len(audit['tables']),
                 support_layout_counts=dict(Counter(r['method'] for r in audit['tables'])),
                 new_continuous_support_count=len(new_indices),
                 new_support_positive_volume_conflicts=0,
                 new_observed_support_location_count=sum(
                     bool(current[i]['evidence']['observed_support_location_supported']) for i in new_indices),
                 new_unobserved_template_support_count=sum(
                     not current[i]['evidence']['observed_support_location_supported'] for i in new_indices),
                 raw_occupancy_checks_performed=raw_index is not None,
                 full_cell_chair_xy_clearance_verified=True,
                 retained_observed_parts_unchanged=True,
                 old_to_new_box_indices={str(k): v for k, v in old_to_new.items()})
    g['boxes'] = current; g['template_objects'] = objects
    g.setdefault('metrics', {})['table_supports'] = copy.deepcopy(audit)
    g.setdefault('assumptions', []).extend([
        'Table support posts are engineering assumptions fitted within unchanged observed tabletop footprints, not scanned legs or trained completion.',
        'Each new assumed table support is one uninterrupted floor-to-underside cuboid; no upper/lower fragments are retained.',
        'The floor-to-chair-top XY envelope of every fitted chair is expanded by one Cartesian cell on both XY axes as a table-support exclusion volume; L-infinity XY rectangle separation is at least one cell.',
        'Four distributed inset posts are preferred. A small-table central post is a declared fallback; infeasible support remains missing.',
        'A one-cell-wide central post is used only after a preferred wider central post is infeasible (or the table is narrow); it is a slender grid-resolution assumption, not a recovered physical support or a bearing-capacity claim.',
        'This collision-free geometric layout is not a load-bearing or mechanical stability calculation.',
        'Raw interior point occupancy is checked with geometry-frame predicted semantics and normals when supplied; unverified occupied material is not overwritten by support assumptions.',
        'Measured vertical table support evidence supports a location/shape choice, but the Cartesian post width and full solid envelope remain engineering approximations.',
    ])
    return g, audit


def _box(xb, kind, role, oid, **extra):
    return {'xb': xb, 'kind': kind, 'role': role, 'object_id': oid, **extra}


def _fixture(chair_boxes=None, observed_support=False, fragmented=False):
    top = _box([0, 1, 0, 1, .7, .8], 'platform', 'observed_tabletop', 'table_child',
               source_surface_id='table_child', support_is_assumed=False)
    boxes = [_box([-.1, 1.1, -.1, 1.1, -.1, 0], 'floor', 'floor', 'floor'), top]
    for x, y in ((0., 0.), (0., .9), (.9, 0.), (.9, .9)):
        z_spans = [(0, .3), (.4, .7)] if fragmented and x == y == 0 else [(0, .7)]
        for low, high in z_spans:
            boxes.append(_box([x, x+.1, y, y+.1, low, high], 'support',
                'assumed_corner_leg', 'station_parent', support_is_assumed=True,
                source_surface_id='table_child'))
    if observed_support:
        boxes.append(_box([.4, .5, .4, .5, 0, .7], 'support', 'observed_leg',
                          'real_support', support_is_assumed=False))
    indices = list(range(1, len(boxes)))
    objects = [{'object_id': 'station_parent', 'kind': 'station',
                'box_indices': indices, 'support_is_assumed': True,
                'assumed_corner_legs': 4, 'child_surface_ids': ['table_child']}]
    for i, values in enumerate(chair_boxes or []):
        index = len(boxes)
        boxes.append(_box(values, 'chair', 'observed_seat_template_slab', f'chair_{i}'))
        objects.append({'object_id': f'chair_{i}', 'kind': 'chair', 'box_indices': [index]})
    for obj in objects:
        obj['parts'] = len(obj['box_indices']);obj['selected_parts'] = [copy.deepcopy(boxes[i]) for i in obj['box_indices']]
    return {'boxes': boxes, 'template_objects': objects, 'cell': .1,
            'transform': {'crop_bounds': [0, 1, 0, 1, 0, 1.5]}}


def run_fixtures(out):
    tests = {}
    # A chair body excludes the corner even where the seat itself has no solid.
    original = _fixture([[0, .1, 0, .1, .3, .4]], fragmented=True)
    result, audit = reconcile(original)
    posts = [p for p in result['boxes'] if p.get('source') == 'collision_free_continuous_table_support_assumption']
    assert len(posts) == 4 and all(_b(p)[2].tolist() == [0., .7] for p in posts)
    assert all(_intersection(p, [-.1, .2, -.1, .2, 0, .7]) is None for p in posts)
    assert all(_xy_clearance(p, [0, .1, 0, .1, 0, .4]) >= .1 - EPS for p in posts)
    assert any(_b(p)[0, 0] > 0 or _b(p)[1, 0] > 0 for p in posts[:1])
    assert result['boxes'][1] == original['boxes'][1]
    assert audit['old_assumed_leg_part_count'] == 5
    tests['four_corner_inset_continuous_and_chair_gap_excluded'] = audit
    # Four corner envelopes leave a central two-cell square, suitable only for
    # a declared central post; no disconnected legs or arbitrary relocation.
    chairs = [[x, x+.2, y, y+.2, .3, .4] for x, y in ((0, 0), (0, .8), (.8, 0), (.8, .8))]
    result, audit = reconcile(_fixture(chairs))
    assert audit['support_layout_counts'] == {'single_continuous_central_post': 1}
    support = [p for p in result['boxes'] if p.get('role') == 'assumed_central_support']
    assert len(support) == 1 and support[0]['xb'] == [.4, .6, .4, .6, 0., .7]
    tests['four_corner_infeasible_central_continuous_fallback'] = audit
    result, audit = reconcile(_fixture([[0, 1, 0, 1, .3, .4]]))
    assert audit['new_continuous_support_count'] == 0
    assert result['template_objects'][0]['support_missing']
    assert not result['template_objects'][0]['simplified_template_complete']
    tests['no_solution_retains_tabletop_and_declares_missing_support'] = audit
    original = _fixture(observed_support=True)
    actual = next(p for p in original['boxes'] if p.get('role') == 'observed_leg')
    result, audit = reconcile(original)
    assert actual in result['boxes']
    assert audit['retained_observed_parts_unchanged']
    assert result['template_objects'][0]['object_id'] == 'station_parent'
    assert result['boxes'][1]['object_id'] == 'table_child'
    for obj in result['template_objects']:
        assert obj['selected_parts'] == [result['boxes'][i] for i in obj['box_indices']]
    tests['observed_support_unchanged_explicit_owner_distinct_from_table_id'] = audit
    result2, audit2 = reconcile(result)
    assert sorted(p['xb'] for p in result2['boxes']) == sorted(p['xb'] for p in result['boxes'])
    tests['repeat_layout_coordinate_idempotence'] = audit2
    # A central fallback remains a removable assumption on a second pass. It
    # must not become a false frozen structural column, including when new
    # fitted chairs need the same old central footprint.
    chairs = [[x, x+.2, y, y+.2, .3, .4] for x, y in ((0, 0), (0, .8), (.8, 0), (.8, .8))]
    original = _fixture(chairs)
    centered, centered_audit = reconcile(original)
    assert centered_audit['support_layout_counts'] == {'single_continuous_central_post': 1}
    repeated, repeated_audit = reconcile(centered)
    assert sorted(p['xb'] for p in repeated['boxes']) == sorted(p['xb'] for p in centered['boxes'])
    assert repeated_audit['old_assumed_support_part_count'] == 1
    tests['central_support_second_pass_coordinate_idempotence'] = repeated_audit
    old_central = next(p['xb'] for p in centered['boxes'] if p.get('role') == 'assumed_central_support')
    new_chair_index = len(centered['boxes'])
    centered['boxes'].append(_box([.3, .4, .4, .5, .3, .4], 'chair',
                                 'observed_seat_template_slab', 'new_chair'))
    centered['template_objects'].append({'object_id': 'new_chair', 'kind': 'chair',
        'box_indices': [new_chair_index], 'parts': 1,
        'selected_parts': [copy.deepcopy(centered['boxes'][new_chair_index])]})
    actual_index = len(centered['boxes'])
    actual_support = _box([.3, .4, .6, .7, 0, .7], 'support', 'observed_leg',
                          'measured_support', support_is_assumed=False)
    centered['boxes'].append(actual_support)
    centered['template_objects'][0]['box_indices'].append(actual_index)
    centered['template_objects'][0]['support_layout_pending'] = True
    moved, moved_audit = reconcile(centered)
    new_central = next(p['xb'] for p in moved['boxes'] if p.get('role') == 'assumed_central_support')
    assert new_central != old_central and actual_support in moved['boxes']
    assert moved_audit['new_support_positive_volume_conflicts'] == 0
    assert not moved['template_objects'][0]['support_layout_pending']
    tests['previous_central_support_moves_for_new_chair_measured_support_unchanged'] = moved_audit
    # A caller may temporarily remove all assumed posts before fitting chairs.
    # Its explicit owner declaration is sufficient to schedule this final pass.
    original = _fixture()
    pending = copy.deepcopy(original)
    pending['boxes'] = pending['boxes'][:2]
    pending['template_objects'][0].update(box_indices=[1], parts=1,
        selected_parts=[copy.deepcopy(pending['boxes'][1])],
        assumed_corner_legs=0, assumed_central_supports=0,
        support_layout_pending=True, support_is_assumed=True)
    result, audit = reconcile(pending)
    assert audit['new_continuous_support_count'] == 4
    assert not result['template_objects'][0]['support_layout_pending']
    assert result['template_objects'][0]['assumed_corner_legs'] == 4
    tests['pending_layout_with_all_old_assumed_supports_temporarily_removed'] = audit
    # A narrow central passage can admit one full-height cell while all 2x2
    # posts are impossible. The search must keep the same central window and
    # chair clearance, and must not let observed panel supports move instead.
    chairs = [[x, x+.2, y, y+.2, .3, .4] for x, y in ((0, 0), (0, .8), (.8, 0), (.8, .8))]
    narrow = _fixture(chairs)
    actual_parts = [
        _box([.3, .5, .3, .7, 0, .7], 'support', 'observed_panel', 'real_left', support_is_assumed=False),
        _box([.6, .7, .3, .7, 0, .7], 'support', 'observed_panel', 'real_right', support_is_assumed=False),
    ]
    for part in actual_parts:
        narrow['template_objects'][0]['box_indices'].append(len(narrow['boxes']))
        narrow['boxes'].append(part)
    result, audit = reconcile(narrow)
    search = audit['tables'][0]['central_support_search']
    assert search['width_trials'][0]['width_cells'] == 2
    assert search['width_trials'][0]['legal_complete_posts'] == 0
    assert search['width_trials'][1]['width_cells'] == 1
    assert search['width_trials'][1]['legal_complete_posts'] > 0
    assert search['chosen_width_cells'] == 1
    assert audit['tables'][0]['slender_grid_resolution_assumption']
    support = next(p for p in result['boxes'] if p.get('role') == 'assumed_central_support')
    assert support['evidence']['slender_grid_resolution_assumption']
    assert _b(support)[2].tolist() == [0., .7]
    assert all(part in result['boxes'] for part in actual_parts)
    assert audit['new_support_positive_volume_conflicts'] == 0
    tests['two_cell_central_infeasible_one_cell_only_when_legal'] = audit
    original = _fixture(); original['template_objects'][0]['box_indices'] = [1]
    original['template_objects'][0]['support_is_assumed'] = False
    original['template_objects'][0]['assumed_corner_legs'] = 0
    result, audit = reconcile(original)
    assert len(audit['unresolved_old_supports']) == 4
    assert audit['new_continuous_support_count'] == 0
    tests['unowned_assumed_legs_removed_no_implicit_id_guess'] = audit
    # Fixed raw-evidence fixtures. All geometry/semantics below is synthetic;
    # these rules are not selected from any source room or instance count.
    def raw(points, labels=0, normal=(1., 0., 0.), confidence=.95):
        points = np.asarray(points, float).reshape(-1, 3)
        return {'p': points, 'n': np.broadcast_to(np.asarray(normal, float), points.shape).copy(),
                'label': np.broadcast_to(np.asarray(labels, int), (len(points),)).copy(),
                'confidence': np.full(len(points), confidence),
                'names': ['table', 'chair', 'unknown object', 'floor']}
    post = [.0, .1, .0, .1, .0, .7]
    unknown = np.array([[x, y, .35] for x in (.02, .05, .08) for y in (.02, .05, .08)])
    check = _RawEvidence(raw(unknown, 2)).evaluate(post)
    assert not check['allowed'] and check['dense_raw_occupancy']
    tests['raw_dense_unknown_points_block_post_without_chair_semantics'] = check
    check = _RawEvidence(raw(unknown[:3], 2)).evaluate(post)
    assert not check['allowed'] and check['reason'] == 'reject_sparse_unknown_occupied_interior'
    tests['raw_sparse_unknown_not_claimed_empty'] = check
    check = _RawEvidence(raw([[.05, .05, .35]], 1)).evaluate(post)
    assert not check['allowed'] and check['reason'] == 'reject_predicted_chair_points_inside_post'
    tests['raw_chair_point_veto_without_fitted_chair_body'] = check
    check = _RawEvidence(raw(unknown, 0, normal=(0., 0., 1.))).evaluate(post)
    assert not check['allowed']
    tests['raw_horizontal_table_surface_is_not_vertical_support'] = check
    pole_points = np.array([[x, y, z] for z in np.arange(.08, .641, .03)
                            for x, y in ((.475, .485), (.525, .515))])
    check = _RawEvidence(raw(pole_points)).evaluate([.4, .6, .4, .6, 0, .7])
    assert check['allowed'] and check['observed_support_location_supported']
    tests['raw_trusted_table_vertical_span_supported'] = check
    short = pole_points[(pole_points[:, 2] >= .23) & (pole_points[:, 2] <= .45)]
    check = _RawEvidence(raw(short)).evaluate([.4, .6, .4, .6, 0, .7])
    assert not check['allowed'] and not check['observed_support_location_supported']
    tests['raw_occluded_or_short_support_unresolved_not_falsely_observed'] = check
    # Known horizontal contact can be ignored, but an unknown endpoint point
    # and a chair point must not be hidden by a geometric contact-band rule.
    contacts = raw([[.05, .05, .02], [.05, .05, .68]], [3, 0], normal=(0., 0., 1.))
    check = _RawEvidence(contacts).evaluate(post)
    assert check['allowed'] and check['contact_band_excluded_cells'] == 2
    tests['raw_only_trusted_horizontal_floor_table_contact_excluded'] = check
    check = _RawEvidence(raw([[.05, .05, .68]], 2, normal=(0., 0., 1.))).evaluate(post)
    assert not check['allowed'] and check['contact_band_excluded_cells'] == 0
    tests['raw_unknown_endpoint_material_is_still_blocked'] = check
    result, audit = reconcile(_fixture(), raw(pole_points))
    assert audit['support_layout_counts'] == {'single_continuous_central_post': 1}
    assert audit['tables'][0]['central_preferred_from_observed_support_evidence']
    assert audit['new_observed_support_location_count'] == 1
    assert result['boxes'][1] == _fixture()['boxes'][1]
    tests['raw_small_table_measured_central_post_precedes_four_leg_assumption'] = audit
    result, audit = reconcile(_fixture(), raw(np.empty((0, 3))))
    assert audit['support_layout_counts'] == {'four_inset_continuous_posts': 1}
    assert audit['new_observed_support_location_count'] == 0
    assert audit['new_unobserved_template_support_count'] == 4
    tests['raw_empty_interior_allows_only_explicit_unobserved_assumptions'] = audit
    # A missed broad object has no chair label and no fitted chair envelope.
    # Its raw occupied surface still prevents every generated support from
    # punching through it. Conservative unresolved output is intentional.
    occupied = np.array([[x, y, .35] for x in np.arange(.015, 1., .03)
                          for y in np.arange(.015, 1., .03)])
    result, audit = reconcile(_fixture(), raw(occupied, 2))
    assert audit['new_continuous_support_count'] == 0
    assert result['template_objects'][0]['support_missing']
    tests['raw_unmodelled_occupied_object_can_leave_support_unresolved'] = audit
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    report = {'status': 'passed', 'fixture_count': len(tests),
              'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'policy': POLICY, 'tests': tests,
              'limitations': ['Engineering support layout, not recognized physical legs or a statics proof.',
                              'Conservative chair envelopes may omit feasible real legs or leave missing support.',
                              'Greedy table ordering is deterministic, not a global optimality guarantee.',
                              'Coordinates and sizes of observed surfaces/chairs are never changed.']}
    (out / 'fixtures.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = run_fixtures(args.out)
    print(json.dumps({'status': report['status'], 'fixture_count': report['fixture_count'],
                      'code_sha256': report['code_sha256']}))

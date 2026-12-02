"""Resolve Cartesian chair/template conflicts without moving observed geometry.

Only an explicitly assumed corner leg can yield to a measured chair seat/back.
An actual tabletop, wall or column is never edited here.  A chair seat colliding
with such a solid is rejected.  Optional backs and assumed chair legs may be
locally clipped, with the missing template material recorded in an audit.

The caller owns object/index bookkeeping: ``frozen_replacements`` refers to
indices in its input list; ``apply_frozen_replacements`` supplies the index map.
No labels, ROI files, case names, source files or neural weights are read.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import numpy as np

EPS = 1e-7
POLICY = {
    'version': 'observed_chair_priority_over_assumed_legs_v1',
    'seat_true_solid_policy': 'reject_candidate_without_editing_solids',
    'assumed_table_support_policy': 'exact_difference_for_observed_seat_or_back',
    'assumed_chair_leg_policy': 'exact_difference_against_all_retained_solids',
    'back_removed_volume_fraction_max': .20,
    'back_supported_points_retained_min_fraction': .80,
    'back_supported_points_min': 18,
    'back_source_point_neighbourhood_m': .08,
    'back_source_point_above_seat_top_min_m': .08,
    'max_parts_per_source_part': 12,
    'back_without_points_policy': 'omit_conflicting_optional_back',
    'coordinates_are_never_translated': True,
}


def bounds(value):
    return np.asarray(value['xb'] if isinstance(value, dict) else value,
                      dtype=float).reshape(3, 2)


def volume(value):
    b = bounds(value)
    return float(np.prod(b[:, 1] - b[:, 0]))


def intersection(a, b):
    a, b = bounds(a), bounds(b)
    lo, hi = np.maximum(a[:, 0], b[:, 0]), np.minimum(a[:, 1], b[:, 1])
    return None if np.any(hi - lo <= EPS) else np.column_stack([lo, hi])


def subtract_box(value, cutter):
    """Exact half-open cuboid difference, at most six disjoint cuboids."""
    b = bounds(value).copy()
    cut = intersection(b, cutter)
    if cut is None:
        return [b]
    remaining, result = b.copy(), []
    for axis in range(3):
        if cut[axis, 0] - remaining[axis, 0] > EPS:
            part = remaining.copy(); part[axis, 1] = cut[axis, 0]
            result.append(part); remaining[axis, 0] = cut[axis, 0]
        if remaining[axis, 1] - cut[axis, 1] > EPS:
            part = remaining.copy(); part[axis, 0] = cut[axis, 1]
            result.append(part); remaining[axis, 1] = cut[axis, 1]
    return result


def _valid_boxes(boxes, cell):
    if not np.isfinite(cell) or cell <= 0:
        raise ValueError('cell must be finite and positive')
    for box in boxes:
        b = bounds(box)
        if not np.isfinite(b).all() or np.any(b[:, 1] - b[:, 0] < cell - EPS):
            raise ValueError('nonfinite or sub-cell Cartesian part')
        if np.max(np.abs(b / cell - np.round(b / cell))) > 1e-5:
            raise ValueError('parts must already align with the declared grid')


def _self_overlap(parts):
    return any(intersection(a, b) is not None
               for i, a in enumerate(parts) for b in parts[:i])


def _assumed_leg(box):
    return (box.get('role') == 'assumed_corner_leg'
            and box.get('support_is_assumed') is True
            and box.get('kind') in {'support', 'table', 'chair'})


def _assumed_table_leg(box):
    return _assumed_leg(box) and box.get('kind') in {'support', 'table'}


def _seat(box):
    return (box.get('kind') == 'chair'
            and box.get('role') == 'observed_seat_template_slab'
            and not box.get('support_is_assumed', False))


def _back(box):
    return (box.get('kind') == 'chair'
            and box.get('role') == 'observed_back_direction_template_slab'
            and not box.get('support_is_assumed', False))


def _contains(points, box, tolerance=0.):
    b = bounds(box)
    return ((points >= b[:, 0] - tolerance)
            & (points <= b[:, 1] + tolerance)).all(1)


def _copy_fragments(source, pieces, action):
    result = []
    for i, piece in enumerate(pieces):
        out = copy.deepcopy(source)
        out['xb'] = np.round(piece.ravel(), 8).tolist()
        out['conflict_resolution'] = {
            'policy': POLICY['version'], 'action': action,
            'source_xb': list(source['xb']), 'fragment_index': i,
            'coordinates_moved': False,
        }
        if 'part_id' in out:
            out['part_id'] = f"{source['part_id']}_clip_{i:02d}"
        result.append(out)
    return result


def apply_frozen_replacements(boxes, replacements):
    """Return copied boxes and old-index -> new-indices, preserving all metadata.

    The caller must apply this map to every object's ``box_indices`` and refresh
    its ``selected_parts``.  No new object identity is inferred from strings.
    """
    replacements = {int(k): v for k, v in replacements.items()}
    if any(i < 0 or i >= len(boxes) for i in replacements):
        raise IndexError('replacement index outside input frozen boxes')
    output, index_map = [], {}
    for i, box in enumerate(boxes):
        start = len(output)
        output.extend(copy.deepcopy(replacements.get(i, [box])))
        index_map[i] = list(range(start, len(output)))
    return output, index_map


def resolve_chair(parts, frozen_boxes, cell, chair_points=None):
    """Resolve one seat-supported chair; never changes the supplied lists.

    ``chair_points`` is optional finite same-family predicted-chair evidence in
    the exact geometry frame, before this resolver.  It is used only to check
    support retained by a clipped back, never to manufacture chair coordinates.
    With no such evidence a conflicting optional back is omitted.  Callers must
    not pass GT points or evaluate different evidence to maximize instance count.

    A rejection has empty ``frozen_replacements`` (the operation is atomic).
    A success can replace assumed table legs only.  Observed seat slabs and all
    actual frozen solids keep their exact input coordinates.
    """
    original = copy.deepcopy(list(parts)); frozen = copy.deepcopy(list(frozen_boxes))
    _valid_boxes(original + frozen, float(cell))
    audit = {
        'policy': copy.deepcopy(POLICY), 'accepted': False, 'reason': None,
        'input_part_count': len(original), 'actions': [],
        'ground_truth_or_roi_read': False, 'neural_weights_changed': False,
        'input_coordinates_moved': False,
    }

    def reject(reason, **extra):
        audit.update(accepted=False, reason=reason, **extra)
        return {'accepted': False, 'parts': [], 'frozen_replacements': {}, 'audit': audit}

    if not original or sum(_seat(v) for v in original) != 1:
        return reject('requires_exactly_one_observed_seat_slab')
    if _self_overlap(original):
        return reject('candidate_parts_overlap_before_resolution')
    if any(not (_seat(v) or _back(v) or (_assumed_leg(v) and v.get('kind') == 'chair'))
           for v in original):
        return reject('unsupported_chair_part_role')
    if chair_points is not None:
        chair_points = np.asarray(chair_points, dtype=float)
        if chair_points.ndim != 2 or chair_points.shape[1] != 3 or not np.isfinite(chair_points).all():
            raise ValueError('chair_points must be finite Nx3 geometry-frame points')

    # First protect the actual seat. A template table leg may yield; no other
    # frozen material can.  Accumulate edits locally until the chair is accepted.
    replacements = {}
    observed = [v for v in original if _seat(v) or _back(v)]
    seat = next(v for v in original if _seat(v))
    for i, old in enumerate(frozen):
        hits = [v for v in observed if intersection(old, v) is not None]
        if not hits:
            continue
        if _assumed_table_leg(old):
            pieces = [bounds(old)]
            for hit in hits:
                pieces = [part for p in pieces for part in subtract_box(p, hit)]
            if len(pieces) > POLICY['max_parts_per_source_part']:
                return reject('assumed_frozen_leg_difference_too_fragmented')
            replacements[i] = _copy_fragments(old, pieces, 'assumed_table_leg_yields_to_observed_chair')
            audit['actions'].append({
                'action': 'subtract_observed_chair_from_assumed_table_leg',
                'frozen_input_index': i, 'frozen_object_id': old.get('object_id'),
                'source_xb': old['xb'], 'replacement_xb': [p['xb'] for p in replacements[i]],
                'removed_volume_m3': volume(old) - sum(volume(p) for p in pieces),
                'assumed_support_may_be_incomplete': True,
            })
        elif intersection(old, seat) is not None:
            return reject('observed_seat_conflicts_with_actual_frozen_solid',
                          conflicting_frozen_index=i,
                          conflicting_kind=old.get('kind'),
                          conflicting_role=old.get('role'),
                          conflicting_xb=old['xb'])
    retained_frozen, _ = apply_frozen_replacements(frozen, replacements)

    # The snapped attachment of a measured back is a template approximation.
    # Small conflict may be removed if enough of its measured evidence remains.
    output = [copy.deepcopy(seat)]
    for back in [v for v in original if _back(v)]:
        cuts = [old for old in retained_frozen if intersection(back, old) is not None]
        if not cuts:
            output.append(copy.deepcopy(back)); continue
        pieces = [bounds(back)]
        for cut in cuts:
            pieces = [piece for p in pieces for piece in subtract_box(p, cut)]
        fraction = 1. - sum(volume(p) for p in pieces) / volume(back)
        evidence = None
        if chair_points is not None:
            neighbourhood = chair_points[_contains(chair_points, back,
                POLICY['back_source_point_neighbourhood_m'])]
            # The producer searches back evidence at least 0.08m above the
            # seat top.  Do not let the observed seat itself "support" a back.
            neighbourhood = neighbourhood[neighbourhood[:, 2] >=
                bounds(back)[2, 0] + POLICY['back_source_point_above_seat_top_min_m'] - EPS]
            valid = np.ones(len(neighbourhood), bool)
            for old in cuts:
                valid &= ~_contains(neighbourhood, old, -EPS)
            evidence = {'source_points': len(neighbourhood),
                        'retained_points': int(valid.sum()),
                        'retained_fraction': float(valid.mean()) if len(valid) else 0.}
        good = (pieces and fraction <= POLICY['back_removed_volume_fraction_max'] + EPS
                and len(pieces) <= POLICY['max_parts_per_source_part']
                and evidence is not None
                and evidence['retained_points'] >= POLICY['back_supported_points_min']
                and evidence['retained_fraction'] >= POLICY['back_supported_points_retained_min_fraction'])
        action = 'clip_optional_back' if good else 'omit_conflicting_optional_back_keep_observed_seat'
        if good:
            output.extend(_copy_fragments(back, pieces, action))
        audit['actions'].append({'action': action, 'source_xb': back['xb'],
            'proposed_removed_volume_fraction': fraction,
            'support_point_audit': evidence,
            'replacement_xb': [np.round(p.ravel(), 8).tolist() for p in pieces] if good else [],
            'observed_seat_preserved': True,
            'back_omitted_is_uncertainty_not_evidence_of_no_back': not bool(good)})

    # Hypothesized chair legs have no measured priority. Subtract all occupied
    # frozen and chair cells exactly; a leg can disappear without deleting seat.
    for leg in [v for v in original if _assumed_leg(v) and v.get('kind') == 'chair']:
        pieces = [bounds(leg)]
        for old in retained_frozen + output:
            pieces = [part for p in pieces for part in subtract_box(p, old)]
        if len(pieces) > POLICY['max_parts_per_source_part']:
            pieces = []
        removed = volume(leg) - sum(volume(p) for p in pieces)
        if removed > EPS:
            output.extend(_copy_fragments(leg, pieces, 'clip_assumed_chair_leg'))
            audit['actions'].append({'action': 'clip_or_omit_assumed_chair_leg',
                'source_xb': leg['xb'], 'removed_volume_m3': removed,
                'replacement_xb': [np.round(p.ravel(), 8).tolist() for p in pieces],
                'assumed_support_may_be_incomplete': True,
                'observed_seat_preserved': True})
        else:
            output.append(copy.deepcopy(leg))
    _valid_boxes(output + retained_frozen, float(cell))
    if _self_overlap(output):
        raise AssertionError('resolver created chair self overlap')
    if any(intersection(a, b) is not None for a in output for b in retained_frozen):
        raise AssertionError('resolver left a chair/frozen overlap')
    if output[0]['xb'] != seat['xb']:
        raise AssertionError('observed seat was moved or trimmed')
    for i, old in enumerate(frozen):
        if i in replacements and not _assumed_table_leg(old):
            raise AssertionError('actual frozen solid was modified')
    audit.update(accepted=True, reason='observed_seat_retained',
                 output_part_count=len(output), assumed_frozen_legs_modified=len(replacements),
                 actual_frozen_solids_unchanged=True,
                 observed_seat_xb_unchanged=True,
                 new_positive_volume_overlaps=0)
    return {'accepted': True, 'parts': output,
            'frozen_replacements': replacements, 'audit': audit}


def _fixture_part(xb, role, kind='chair', assumed=False):
    return {'xb': xb, 'kind': kind, 'role': role,
            'object_id': 'fixture', 'support_is_assumed': assumed}


def run_fixtures(out):
    """Meaningful local geometry fixtures; deliberately contain no source data."""
    seat = _fixture_part([0, .5, 0, .5, .4, .5], 'observed_seat_template_slab')
    chairleg = _fixture_part([0, .1, 0, .1, 0, .4], 'assumed_corner_leg', assumed=True)
    tableleg = _fixture_part([0, .1, 0, .1, 0, .7], 'assumed_corner_leg', 'support', True)
    tabletop = _fixture_part([0, .5, 0, .5, .4, .5], 'observed_tabletop', 'platform')
    tests = {}
    # Chair points take priority over only the explicit table-leg assumption.
    v = resolve_chair([seat, chairleg], [tableleg], .1)
    after, mapping = apply_frozen_replacements([tableleg], v['frozen_replacements'])
    assert v['accepted'] and v['parts'][0]['xb'] == seat['xb']
    assert mapping == {0: [0, 1]} and len(after) == 2
    assert abs(sum(volume(p) for p in after) - .006) < EPS
    assert len(v['parts']) == 1  # the assumed chair leg is fully inside table leg
    tests['assumed_table_leg_yields_and_conflicting_chair_leg_is_omitted'] = v['audit']
    # Actual wall/tabletop material must never be edited to raise chair count.
    v = resolve_chair([seat], [tabletop], .1)
    assert not v['accepted'] and not v['frozen_replacements']
    tests['real_seat_conflict_rejected_atomically'] = v['audit']
    # Partial leg obstruction is removed locally, preserving source seat.
    obstruction = _fixture_part([0, .1, 0, .1, .1, .2], 'observed_base', 'support')
    v = resolve_chair([seat, chairleg], [obstruction], .1)
    assert v['accepted'] and len(v['parts']) == 3
    assert v['parts'][0]['xb'] == seat['xb']
    tests['partial_assumed_chair_leg_clipped_without_deleting_seat'] = v['audit']
    # Back edge may be cut only when actual same-family evidence survives.
    back = _fixture_part([0, .1, 0, .5, .5, .8], 'observed_back_direction_template_slab')
    edge = _fixture_part([0, .1, 0, .1, .7, .8], 'observed_tabletop', 'platform')
    pts = np.array([[.05, y, z] for y in np.linspace(.15, .45, 7)
                   for z in np.linspace(.52, .78, 7)])
    v = resolve_chair([seat, back], [edge], .1, chair_points=pts)
    assert v['accepted'] and len(v['parts']) == 3
    assert any(a['action'] == 'clip_optional_back' for a in v['audit']['actions'])
    tests['supported_optional_back_small_exact_difference'] = v['audit']
    v = resolve_chair([seat, back], [edge], .1)
    assert v['accepted'] and len(v['parts']) == 1
    tests['uncheckable_optional_back_omitted_seat_retained'] = v['audit']
    v = resolve_chair([seat, copy.deepcopy(seat)], [], .1)
    assert not v['accepted']
    tests['invalid_candidate_self_overlap_rejected'] = v['audit']
    try:
        bad = copy.deepcopy(seat); bad['xb'][0] = .01
        resolve_chair([bad], [], .1)
        raise AssertionError('nonaligned box was accepted')
    except ValueError:
        tests['nonaligned_input_rejected'] = True
    # A staged table-leg edit cannot leak if another real solid rejects seat.
    v = resolve_chair([seat], [tableleg, tabletop], .1)
    assert not v['accepted'] and v['frozen_replacements'] == {}
    tests['rejection_does_not_commit_staged_assumption_changes'] = v['audit']
    payload = {'status': 'passed', 'fixture_count': len(tests), 'policy': POLICY,
               'code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'tests': tests,
               'limitations': [
                   'This resolver fixes representation collisions, not missed neural semantics or merged instances.',
                   'A genuine observed seat conflict is rejected even if it reduces recall.',
                   'Missing back evidence omits the conflicting back, not the observed chair seat.',
                   'Trimmed assumed support can be incomplete or disconnected; no complete physical support is asserted.',
                   'All original point clouds and network weights are untouched.',
               ]}
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    (out / 'fixtures.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return payload


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = run_fixtures(args.out)
    print(json.dumps({'status': report['status'], 'fixture_count': report['fixture_count'],
                      'code_sha256': report['code_sha256']}, ensure_ascii=False))

"""Train a CPU ridge model for point-backed furniture boundary corrections."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

import block_review
import quality
import shape_learning as shapes
from reason_feedback import _feature, _similarity
from reason_repair import _overlap, _parts_in, _records
from review_learning import ROOT, _exclusive, _normalize, _publish, _sha, _surface_distance


MODEL = ROOT / 'model' / 'review' / 'shape_ridge.json'
SCHEMA = 'point_bound_furniture_ridge_v1'
REGULARIZATION = .06
MIN_POINT_GAIN = .035
MIN_SIMILARITY = .62
MAX_RESIDUAL = .30
EDGE_NAMES = ('x_min', 'x_max', 'y_min', 'y_max', 'z_min', 'z_max')
AXES = ('x', 'y', 'z')
FEATURE_NAMES = ('bias', *(f'{axis}_log_extent' for axis in AXES),
                 *(f'{axis}_q{q}' for q in (5, 25, 50, 75, 95) for axis in AXES),
                 *(f'{axis}_bin{i}' for axis in AXES for i in range(shapes.BINS)))
UNIT = np.asarray(((0., 1.),) * 3)


def _load(path):
    if not path.is_file():
        return {'schema': SCHEMA, 'samples': [], 'models': {}}
    model = json.loads(path.read_bytes())
    if (model.get('schema') != SCHEMA or not isinstance(model.get('samples'), list)
            or not isinstance(model.get('models'), dict)):
        raise ValueError('无法读取家具尺寸回归模型。')
    return model


def _feature_vector(relative, size):
    quantiles = np.quantile(relative, [.05, .25, .50, .75, .95], axis=0)
    quantiles -= np.asarray([.05, .25, .50, .75, .95])[:, None]
    grid = shapes._occupancy(relative, UNIT)
    density = [grid.mean(axis=tuple(other for other in range(3) if axis != other)) for axis in range(3)]
    data = np.r_[1., np.log(np.clip(size, .05, 8.)) * .25,
                 np.clip(quantiles, -.50, .50).ravel(), np.concatenate(density) - .20]
    return data.round(8)


def _train(samples):
    """Solve weighted least squares with an L2 penalty on every coefficient."""
    by_kind = {}
    for sample in samples:
        by_kind.setdefault(sample['kind'], []).append(sample)
    result = {}
    for kind, rows in by_kind.items():
        by_source = Counter(row['source'] for row in rows)
        features = np.concatenate([row['features'] for row in rows], axis=0)
        targets = np.concatenate([row['targets'] for row in rows], axis=0)
        weights = np.repeat([1. / (4 * by_source[row['source']]) for row in rows], 4)
        total = float(weights.sum())
        features_w, targets_w = (array * np.sqrt(weights)[:, None] for array in (features, targets))
        normal = features_w.T @ features_w + REGULARIZATION * np.eye(features.shape[1])
        coefficients = np.linalg.solve(normal, features_w.T @ targets_w)
        loss = np.average(np.mean((features @ coefficients - targets) ** 2, axis=1), weights=weights)
        initial_loss = np.average(np.mean(targets ** 2, axis=1), weights=weights)
        objective = loss + REGULARIZATION * float(np.sum(coefficients ** 2)) / (total * targets.shape[1])
        result[kind] = {'coefficients': coefficients.round(10).tolist(),
                        'examples': len(rows), 'independent_scans': len(by_source),
                        'initial_mse': round(float(initial_loss), 10), 'training_mse': round(float(loss), 10),
                        'ridge_objective': round(float(objective), 10)}
    return result


def _point_metrics(evidence, before, after):
    tolerance = evidence['tolerance']
    old, new = (_surface_distance(evidence['xyz'], boxes, tolerance) for boxes in (before, after))
    scores = [float(np.mean(np.maximum(0., 1. - values / tolerance))) for values in (old, new)]
    return {'source_points': evidence['points'], 'before_score': round(scores[0], 6),
            'after_score': round(scores[1], 6), 'improvement': round(scores[1] - scores[0], 6),
            'observed_match': round(float(np.mean(new <= tolerance)), 6),
            'previous_match': round(float(np.mean(old <= tolerance)), 6)}


def _passes(metrics, gain=MIN_POINT_GAIN):
    return (metrics['improvement'] >= gain and metrics['observed_match'] >= .68
            and metrics['observed_match'] >= metrics['previous_match'] - .04)


def _example(report, group, evidence, previous, revised):
    if not len(previous) or len(previous) != len(revised):
        return None, '回归需要同一件家具前后的部件布局。'
    before, after = map(shapes._span, (previous, revised))
    size = shapes._size(before)
    residual = (after - before) / size[:, None]
    if np.max(np.abs(residual)) < 1.e-6 or np.max(np.abs(residual)) > MAX_RESIDUAL:
        return None, '家具外边界没有实质变化，或修正超出局部回归范围。'
    topology = [shapes._correction_signature(shapes._relative(parts, span))
                for parts, span in ((previous, before), (revised, after))]
    if shapes._iou(*topology) < .70:
        return None, '部件布局发生较大变化，请用结构修正。'
    metrics = _point_metrics(evidence, previous, revised)
    if not _passes(metrics):
        return None, '原始点云没有充分支持边界修正，不纳入尺寸训练。'
    relative = (evidence['xyz'] - before[:, 0]) / size
    relative_size = size.copy()
    targets, features = [], []
    # The same scan supplies four rotations in its local frame; weighted
    # fitting treats the scan as one observation, not four independent cases.
    for turns in range(4):
        features.append(_feature_vector(relative, relative_size).tolist())
        rotated = shapes._rotate((UNIT + residual)[None], turns)[0]
        targets.append((rotated - UNIT).round(8).ravel().tolist())
        relative = np.column_stack((1. - relative[:, 1], relative[:, 0], relative[:, 2]))
        relative_size = relative_size[[1, 0, 2]]
    prediction = report['prediction']
    row = {'source': report['source']['sha256'], 'group': group['id'], 'kind': _normalize(group['kind']),
           'prediction': prediction['prediction_labels_sha256'], 'checkpoint': prediction['checkpoint_sha256'],
           'source_index_sha256': evidence['point_ids'], 'fingerprint': _feature(evidence),
           'features': features, 'targets': targets, 'bounds_before': before.ravel().tolist(),
           'bounds_after': after.ravel().tolist(), 'metrics': metrics}
    return row, None


def _edited_groups(groups, geometry, edits):
    chairs = {pose['replaces'] for pose in edits.get('chairs', ()) if pose.get('replaces') and not pose.get('origin')}
    return shapes._touched(groups, geometry, edits) | chairs


def update(report, groups, geometry, edits, *, previous=None, before_by_id=None, model_path=None):
    """Fit from a submitted correction paired with its actual prior geometry."""
    path = Path(model_path) if model_path is not None else MODEL
    receipt = {'accepted': [], 'reverted': [], 'skipped': {}, 'model_updated': False,
               'method': 'L2-regularized furniture boundary regression', 'model_path': str(path),
               'backbone_retrained': False}
    base = report['geometry']
    snapshots = before_by_id or {}
    current = _edited_groups(groups, base, edits) | set(snapshots)
    removed = _edited_groups(groups, base, previous or {}) - current
    if not current and not (removed and path.is_file()):
        return receipt
    source = report['source']['sha256']
    prediction = report['prediction']['prediction_labels_sha256']
    checkpoint = report['prediction']['checkpoint_sha256']
    try:
        prepared = {}
        context = shapes._context(report) if current else None
        for group in groups:
            identity, kind = group['id'], _normalize(group['kind'])
            if identity not in current or kind not in shapes.FURNITURE:
                continue
            # Label changes, explicit removals, and auto-generated drafts do
            # not provide a physical boundary target for this model.
            if _normalize(edits.get('labels', {}).get(identity, kind)) != kind:
                removed.add(identity)
                continue
            current_parts = _parts_in(geometry, group)
            if not current_parts:
                removed.add(identity)
                continue
            evidence = shapes._instance(group, context)
            if evidence is None:
                receipt['skipped'][identity] = '缺少可归属的实测点。'
                continue
            previous_geometry = snapshots.get(identity, base)
            old = shapes._boxes(_parts_in(previous_geometry, group))
            new = shapes._boxes(current_parts)
            sample, error = _example(report, group, evidence, old, new)
            if sample is None:
                receipt['skipped'][identity] = error
                continue
            prepared[identity] = sample
        if not prepared and not (removed and path.is_file()):
            return receipt
        with _exclusive(path):
            old_model = _load(path)
            # Checkpoints have different semantic projections and must not
            # share trained coefficients without a new evidence evaluation.
            history = {(s['source'], s['prediction'], s['group']): s for s in old_model['samples']
                       if s['checkpoint'] == checkpoint}
            for identity in sorted(removed):
                if history.pop((source, prediction, identity), None) is not None:
                    receipt['reverted'].append(identity)
            for identity, sample in prepared.items():
                key = (source, prediction, identity)
                prior = history.get(key)
                if prior and prior['bounds_after'] == sample['bounds_after'] and identity not in snapshots:
                    continue
                if prior and all(prior.get(field) == value for field, value in sample.items()):
                    continue
                history[key] = {**sample, 'confirmed_utc': datetime.now(timezone.utc).isoformat()}
                receipt['accepted'].append({'id': identity, **sample['metrics']})
            if receipt['accepted'] or receipt['reverted']:
                samples = [history[key] for key in sorted(history)]
                models = _train(samples)
                trained = {'schema': SCHEMA, 'checkpoint': checkpoint, 'regularization': REGULARIZATION,
                           'feature_names': list(FEATURE_NAMES), 'target_edges': list(EDGE_NAMES),
                           'samples': samples, 'models': models}
                _publish(path, trained)
                receipt.update(model_updated=True, model_sha256=_sha(path), sample_count=len(samples),
                               losses={kind: {k: v for k, v in stats.items() if k != 'coefficients'}
                                       for kind, stats in models.items()})
    except (OSError, KeyError, ValueError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
        receipt['error'] = str(exc)
    return receipt


def _new_bounds(report, geometry, group, parts, ev, trained):
    boxes = shapes._boxes(parts)
    span = shapes._span(boxes)
    relative = shapes._relative(boxes, span)
    features = _feature_vector((ev['xyz'] - span[:, 0]) / shapes._size(span), shapes._size(span))
    weights = np.asarray(trained['coefficients'], float)
    if weights.shape != (len(FEATURE_NAMES), 6) or not np.isfinite(weights).all():
        return None
    residual = np.clip(features @ weights, -MAX_RESIDUAL, MAX_RESIDUAL).reshape(3, 2)
    new_span = span + residual * shapes._size(span)[:, None]
    others = shapes._boxes([box for box in geometry['boxes'] if all(box is not row for row in parts)])
    bases = others[np.abs(others[:, 2, 1] - span[2, 0]) < 1.e-7]
    contacted = np.any(np.all(_overlap(span, bases)[..., :2] > 1.e-7, axis=1))
    if contacted:
        new_span[2, 0] = span[2, 0]
    if np.any(shapes._size(new_span) <= 1.e-8) or np.any(np.diff(new_span, axis=1) <= 1.e-8):
        return None
    fitted = relative * shapes._size(new_span)[:, None] + new_span[:, :1]
    records = _records(report, group, parts, fitted)
    if not records:
        return None
    snapped = shapes._boxes([row for row in records if not row.get('delete')])
    if not len(snapped) or np.array_equal(snapped, boxes):
        return None
    if contacted:
        low = snapped[np.abs(snapped[:, 2, 0] - span[2, 0]) < 1.e-7]
        if not np.any(np.all(_overlap(low[:, None], bases[None, :])[..., :2] > 1.e-7, axis=2)):
            return None
    metrics = _point_metrics(ev, boxes, snapped)
    metrics['geometry_action'] = ('translate' if np.allclose(shapes._size(shapes._span(snapped)),
                                                               shapes._size(span), rtol=0., atol=1.e-7) else 'resize')
    return (records, metrics, residual.ravel().round(6).tolist()) if _passes(metrics) else None


def suggest(report, groups, *, model_path=None, geometry=None, only=None, validate=None,
            include_confirmed_source=False):
    """Predict on different scans and check each proposal against new observations."""
    path = Path(model_path) if model_path is not None else MODEL
    result = {'suggestions': [], 'model_path': str(path), 'models': {}, 'backbone_retrained': False}
    base = report['geometry'] if geometry is None else geometry
    try:
        model = _load(path)
        checkpoint = report['prediction']['checkpoint_sha256']
        source = report['source']['sha256']
        if model.get('checkpoint') != checkpoint or not model['samples']:
            return result
        # Fit without observations from this source. It remains a held-out
        # scan even if a new run opens a room with older training receipts.
        available = [sample for sample in model['samples']
                     if include_confirmed_source or sample['source'] != source]
        if not available:
            return result
        trained = model['models'] if len(available) == len(model['samples']) else _train(available)
        result['models'] = {kind: {key: value for key, value in stats.items() if key != 'coefficients'}
                            for kind, stats in trained.items()}
        context = shapes._context(report)
        for group in groups:
            kind, identity = _normalize(group['kind']), group['id']
            if kind not in trained or (only is not None and identity not in only):
                continue
            ev = shapes._instance(group, context)
            parts = _parts_in(base, group)
            if ev is None or not parts:
                continue
            target = _feature(ev)
            peers = [(similarity, row['source']) for row in available if row['kind'] == kind
                     and (row['source'] != source or (
                         row['group'] == identity and row['source_index_sha256'] == ev['point_ids']
                         and row['prediction'] == report['prediction']['prediction_labels_sha256']))
                     if (similarity := _similarity(target, row['fingerprint'])) is not None
                     and similarity >= MIN_SIMILARITY]
            if not peers:
                continue
            fit = _new_bounds(report, base, group, parts, ev, trained[kind])
            if fit is None:
                continue
            records, metrics, residual = fit
            try:
                if validate:
                    validate({'labels': {}, 'issues': {}, 'chairs': [], 'block_edits': records})
                elif not quality.check(block_review.apply(deepcopy(base), groups, records))['passed']:
                    continue
            except ValueError:
                continue
            result['suggestions'].append({
                'id': identity, 'kind': kind, 'method': 'ridge_geometry', 'block_edits': records,
                'summary': f'回归模型给出家具边界修正，局部点云贴合分数由 {metrics["before_score"]:.0%} 提升到 {metrics["after_score"]:.0%}。',
                'metrics': {**metrics, 'similarity': max(row[0] for row in peers),
                            'independent_training_scans': len({row[1] for row in peers}),
                            'training_source_seen': any(row[1] == source for row in peers),
                            'predicted_normalized_residual': residual,
                            'regularization': REGULARIZATION, 'training_mse': trained[kind]['training_mse']}})
    except (OSError, ValueError, KeyError, IndexError, TypeError, np.linalg.LinAlgError) as exc:
        result['error'] = str(exc)
    return result

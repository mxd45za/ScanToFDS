"""Small, regularized CPU classifier for confirmed geometry-repair outcomes."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from math import log

import numpy as np

from review_learning import POINT_CLASSES
from shape_learning import BINS


SCHEMA = 'repair_logistic_v2'
ALGORITHM = 'balanced_binary_cross_entropy_logistic_regression'
PENALTY = .08
MAX_STEPS = 400
MIN_GAIN = 1.e-7
REASONS = ('class', 'size', 'angle', 'position', 'conflict', 'duplicate', 'incorrect_detection')
KINDS = tuple(dict.fromkeys((*POINT_CLASSES, 'cabinet', 'computer', 'support', 'bed', 'equipment', 'object')))
KEEP_ORIGINAL = 'keep_original'
ACTIONS = ('remove', 'rotate90', 'rotate180', 'rotate270', 'resize', 'translate', 'refit',
           *('class:' + kind for kind in KINDS), KEEP_ORIGINAL)
LABELS = {'accepted': 1, 'manual': 1, 'rejected': 0}


def _vector(feature, kind, action, reasons):
    """Use local shape and semantics, repair action, and action/reason pairs."""
    if action not in ACTIONS:
        return None
    evidence = feature['descriptor']
    dims = np.asarray(feature['size'], dtype=float)
    size = np.asarray(evidence['size'], dtype=float)
    histogram = np.asarray(evidence['label_histogram'], dtype=float)
    if dims.shape != (3,) or (dims <= 0).any() or size.shape != (3,) or histogram.shape != (len(POINT_CLASSES),):
        raise ValueError('Invalid repair feature shape')
    occupancy = np.asarray(feature['signature'], bool).reshape((BINS,) * 3)
    # Height occupancy stays meaningful at any room heading. Sorted
    # horizontal projections tolerate rotations by a quarter turn.
    height = occupancy.mean(axis=(0, 1))
    horizontal = np.sort(np.r_[occupancy.mean(axis=(1, 2)), occupancy.mean(axis=(0, 2))])
    h_and_ratio = [log(max(dims[:2]) / min(dims[:2])) / 4, evidence['mean_point_confidence'],
                   float(feature.get('scope', 'instance') == 'instance')]
    actions = np.array([action == item for item in ACTIONS], dtype=float)
    flags = np.array([item in reasons for item in REASONS], dtype=float)
    kinds = np.array([kind == item for item in KINDS], dtype=float)
    output = np.r_[size, histogram, height, horizontal, h_and_ratio, kinds, actions, flags,
                   np.outer(actions, flags).ravel(), 1.]
    if not np.isfinite(output).all():
        raise ValueError('Non-finite repair feedback features')
    return output


def _data(samples):
    sets = defaultdict(dict)
    for row in samples:
        outcome, action = row.get('outcome'), row.get('action')
        if outcome not in LABELS or action not in ACTIONS or action == KEEP_ORIGINAL:
            continue  # Reported issues and ambiguous manual actions have no binary truth label.
        feature = row['feature']
        key = (row['source'], row['prediction'], row['group'], feature['point_ids'], action, LABELS[outcome])
        example = sets[row['checkpoint']].setdefault(key, {
            'source': row['source'], 'feature': feature, 'kind': row['kind'],
            'action': action, 'label': LABELS[outcome], 'reasons': set()
        })
        example['reasons'].add(row['reason'])
    for checkpoint, examples in sets.items():
        observed, baseline = [], {}
        for key in sorted(examples):
            sample = {**examples[key], 'reasons': sorted(examples[key]['reasons'])}
            observed.append(sample)
            if sample['label'] == 1:
                case = (*key[:4], tuple(sample['reasons']))
                # An accepted correction provides a direct comparison with the
                # original for this object. Keep one alternative per context,
                # even when the same context has several accepted repairs.
                baseline.setdefault(case, {**sample, 'action': KEEP_ORIGINAL, 'label': 0})
        yield checkpoint, [*observed, *[baseline[key] for key in sorted(baseline)]]


def _loss(logit, label, weights):
    return float(weights @ (np.logaddexp(0., logit) - label * logit))


def _prior_weights(previous, length):
    if previous.get('active') and previous.get('weights') is not None:
        weights = np.asarray(previous['weights'], dtype=float)
        if weights.shape == (length,) and np.isfinite(weights).all():
            return weights
    return np.zeros(length)


def _fit(examples, previous):
    source_counts = Counter(row['source'] for row in examples)
    labels = np.array([row['label'] for row in examples], dtype=float)
    alternatives = sum(row['action'] == KEEP_ORIGINAL for row in examples)
    negatives = int((1 - labels).sum())
    counts = {'positive': int(labels.sum()), 'negative': negatives,
              'observed_negative': negatives - alternatives, 'baseline_alternatives': alternatives,
              'source_scans': len(source_counts)}
    digest = hashlib.sha256(json.dumps(examples, ensure_ascii=False, sort_keys=True, separators=(',', ':'),
                                      allow_nan=False).encode()).hexdigest()
    if previous.get('dataset_sha256') == digest:
        return previous, {**counts, 'trained': False, 'active': previous['active'],
                          'status': 'unchanged', 'dataset_sha256': digest, 'algorithm': ALGORITHM}
    base = {**counts, 'active': False, 'dataset_sha256': digest, 'algorithm': ALGORITHM}
    if not counts['positive'] or not counts['negative']:
        return base, {**base, 'trained': False, 'status': 'need_positive_and_negative'}

    vectors = np.vstack([_vector(row['feature'], row['kind'], row['action'], row['reasons']) for row in examples])
    weights = np.array([1. / source_counts[row['source']] for row in examples])
    for label in (0., 1.):
        selected = labels == label
        weights[selected] *= .5 / weights[selected].sum()
    parameters = _prior_weights(previous, vectors.shape[1])
    before = _loss(vectors @ parameters, labels, weights)
    before_objective = before + PENALTY * float(parameters[:-1] @ parameters[:-1]) / 2
    # The sigmoid's derivative is at most 1/4. This conservative bound on
    # the Hessian permits deterministic gradient descent without line searches.
    step_size = 1. / (.25 * float(weights @ np.einsum('ij,ij->i', vectors, vectors)) + PENALTY)
    steps = 0
    for steps in range(1, MAX_STEPS + 1):
        logit = np.clip(vectors @ parameters, -60., 60.)
        error = (1. / (1. + np.exp(-logit)) - labels) * weights
        gradient = error @ vectors
        gradient[:-1] += PENALTY * parameters[:-1]
        if np.max(np.abs(gradient)) <= 1.e-6:
            break
        parameters -= step_size * gradient
    after = _loss(vectors @ parameters, labels, weights)
    after_objective = after + PENALTY * float(parameters[:-1] @ parameters[:-1]) / 2
    trained = before_objective - after_objective > MIN_GAIN
    audit = {'loss_before': round(before, 8), 'loss_after': round(after, 8),
             'objective_before': round(before_objective, 8), 'objective_after': round(after_objective, 8),
             'steps': steps, 'regularization': PENALTY, 'feature_count': vectors.shape[1]}
    # A newly fitted dataset with indistinguishable labels carries no
    # information. A valid previously trained solution may already be optimal.
    active = trained or bool(previous.get('active') and np.max(np.abs(parameters)) > 1.e-6)
    fitted = {**base, **audit, 'active': active}
    if active:
        fitted.update(weights=parameters.round(10).tolist(), actions=sorted({row['action'] for row in examples}))
    return fitted, {**base, **audit, 'active': active, 'trained': trained,
                    'status': 'trained' if trained else 'no_measurable_gain'}


def fit(samples, previous=None):
    """Fit each compatible PointNeXt checkpoint independently and audit changes."""
    previous = previous if previous and previous.get('schema') == SCHEMA else {}
    models, receipts = {}, {}
    for checkpoint, examples in _data(samples):
        models[checkpoint], receipts[checkpoint] = _fit(examples, previous.get('models', {}).get(checkpoint, {}))
    return {'schema': SCHEMA, 'models': models}, receipts


def predict(model, feature, kind, action, reasons):
    """Return probability only for a trained model and observed action type."""
    if not model.get('active') or action not in model.get('actions', ()):
        return None
    vector = _vector(feature, kind, action, reasons)
    weights = np.asarray(model['weights'], dtype=float)
    if vector is None or weights.shape != vector.shape or not np.isfinite(weights).all():
        return None
    return float(1. / (1. + np.exp(-np.clip(vector @ weights, -60., 60.))))

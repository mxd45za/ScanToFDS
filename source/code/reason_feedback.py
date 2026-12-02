"""Learn which evidence-checked repairs help on similar scanned objects."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from itertools import groupby
import hashlib
import json

import numpy as np

import block_review
import repair_ml
from review_learning import ROOT, _descriptor, _distance, _exclusive, _normalize, _publish, _sha, _surface_distance
from shape_learning import (BINS, MIN_POINTS, _boxes, _context, _correction_signature, _instance,
                            _iou, _occupancy, _relative, _rotate, _size, _span)


MODEL = ROOT / 'model' / 'review' / 'repairs.json'
SCHEMA = 'point_bound_repair_feedback_v1'
REASONS = frozenset(('class', 'size', 'angle', 'position', 'conflict', 'duplicate', 'incorrect_detection'))
OUTCOMES = frozenset(('accepted', 'rejected', 'manual'))
MAX_SIZE_RATIO = 1.45
MAX_DESCRIPTOR_DISTANCE = .14
MIN_OCCUPANCY_MATCH = .26
MIN_SIMILARITY = .48


def _load(path):
    if not path.is_file():
        return {'schema': SCHEMA, 'samples': []}
    data = json.loads(path.read_bytes())
    if data.get('schema') != SCHEMA or not isinstance(data.get('samples'), list):
        raise ValueError('无法读取物体修正训练记录。')
    return data


def _key(sample):
    return (sample['source'], sample['prediction'], sample['group'], sample['reason'], sample['action'])


def _reasons(issue):
    if isinstance(issue, dict):
        issue = issue.get('reasons', ())
    return {reason for reason in (issue or ()) if reason in REASONS}


def _feature(evidence):
    return {'descriptor': evidence['descriptor'], 'size': _size(evidence['span']).round(6).tolist(),
            'signature': evidence['signature'].astype(int).ravel().tolist(),
            'points': evidence['points'], 'point_ids': evidence['point_ids'], 'scope': 'instance'}


def _scene_feature(group, context):
    evidence = _instance(group, context)
    if evidence is not None:
        return _feature(evidence)
    points, source_index, labels, confidence, bounds, spacing = context
    span = _span(bounds[group['part_indices']])
    pad = max(.08, spacing * .8)
    nearby = ((points >= span[:, 0] - pad) & (points <= span[:, 1] + pad)).all(axis=1)
    if np.count_nonzero(nearby) < MIN_POINTS:
        return None
    xyz = points[nearby]
    if np.count_nonzero(np.ptp(xyz, axis=0) >= max(.08, spacing)) < 2:
        return None
    # An unsupported prediction can still be linked to real neighbouring
    # returns.  Compare those only with other unsupported neighbourhoods.
    return {'descriptor': _descriptor(xyz, labels[nearby], confidence[nearby]),
            'size': _size(span).round(6).tolist(),
            'signature': _occupancy(xyz, span).astype(int).ravel().tolist(),
            'points': len(xyz),
            'point_ids': hashlib.sha256(source_index[nearby].astype('<i8').tobytes()).hexdigest(),
            'scope': 'neighbourhood'}


def record(report, groups, issues, *, outcomes=(), model_path=None, previous=None):
    """Record explicit feedback on the original point-linked object and repair action."""
    path = Path(model_path) if model_path is not None else MODEL
    receipt = {'recorded': [], 'accepted': [], 'skipped': {}, 'model_updated': False,
               'backbone_retrained': False, 'model_path': str(path)}
    confirmed = {identity: _reasons(issue) for identity, issue in issues.items()}
    requested = {(identity, reason, 'baseline'): 'flagged'
                 for identity, reasons in confirmed.items() for reason in reasons}
    for row in outcomes:
        identity, action, outcome = row.get('id'), row.get('action'), row.get('outcome')
        if (not isinstance(action, str) or not action or action in ('baseline', repair_ml.KEEP_ORIGINAL)
                or len(action) > 80 or outcome not in OUTCOMES):
            continue
        reasons = _reasons(row.get('reasons')) or confirmed.get(identity, ())
        for reason in reasons:
            requested[identity, reason, action] = outcome
    cleared = {(identity, reason, 'baseline') for identity, issue in (previous or {}).items()
               for reason in _reasons(issue) - confirmed.get(identity, set())}
    if not requested and not (cleared and path.is_file()):
        return receipt

    source = report['source']['sha256']
    prediction = report['prediction']['prediction_labels_sha256']
    checkpoint = report['prediction']['checkpoint_sha256']
    items = {group['id']: group for group in groups}
    prepared = {}
    try:
        if requested:
            context = _context(report)
            features = {}
            for identity in {key[0] for key in requested}:
                if identity not in items:
                    receipt['skipped'][identity] = '当前对象没有可追溯的初始点云实例。'
                    continue
                feature = _scene_feature(items[identity], context)
                if feature is None:
                    receipt['skipped'][identity] = '该物体附近缺少可归属的实测点，保留本场景标记。'
                    continue
                features[identity] = feature
            for (identity, reason, action), outcome in requested.items():
                if identity not in features:
                    continue
                row = {'source': source, 'prediction': prediction, 'checkpoint': checkpoint,
                       'group': identity, 'kind': _normalize(items[identity]['kind']),
                       'reason': reason, 'action': action, 'outcome': outcome,
                       'feature': features[identity]}
                prepared[_key(row)] = row
        if not prepared and not (cleared and path.is_file()):
            return receipt
        with _exclusive(path):
            model = _load(path)
            prior = {_key(row): row for row in model['samples']}
            for identity, reason, action in cleared:
                if prior.pop((source, prediction, identity, reason, action), None) is not None:
                    receipt.setdefault('cleared', []).append({'id': identity, 'reason': reason})
            for key, row in prepared.items():
                if row == prior.get(key):
                    continue
                prior[key] = row
                entry = {'id': row['group'], 'reason': row['reason'], 'action': row['action'],
                         'outcome': row['outcome'], 'points': row['feature']['points'],
                         'evidence_scope': row['feature']['scope']}
                receipt['recorded'].append(entry)
                if row['outcome'] in ('accepted', 'manual'):
                    receipt['accepted'].append(entry)
            samples = [prior[k] for k in sorted(prior)]
            classifier = model.get('classifier', {})
            supervised = {action for action in repair_ml.ACTIONS if action != repair_ml.KEEP_ORIGINAL}
            new_outcome = any(row['action'] in supervised for row in receipt['recorded'])
            migrate = (classifier.get('schema') != repair_ml.SCHEMA
                       and any(row['action'] in supervised for row in prepared.values()))
            if new_outcome or migrate:
                classifier, fits = repair_ml.fit(samples, classifier)
                receipt['fit'] = fits[checkpoint]
            else:
                current = (classifier.get('models', {}).get(checkpoint, {})
                           if classifier.get('schema') == repair_ml.SCHEMA else {})
                counts = {name: current.get(name, 0) for name in
                          ('positive', 'negative', 'observed_negative', 'baseline_alternatives', 'source_scans')}
                receipt['fit'] = {**counts, 'trained': False, 'active': current.get('active', False),
                                  'status': 'unchanged' if current else 'no_confirmed_outcomes'}
            classifier_changed = classifier != model.get('classifier', {})
            if receipt['recorded'] or receipt.get('cleared') or classifier_changed:
                revised = {**model, 'samples': samples}
                if classifier or 'classifier' in model:
                    revised['classifier'] = classifier
                _publish(path, revised)
                receipt.update(model_updated=True, model_sha256=_sha(path))
            receipt['sample_count'] = len(prior)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        receipt['error'] = str(exc)
    return receipt


def _group_boxes(geometry, group):
    return _boxes([row for row in block_review.payload(geometry, (group,)) if row['group_id'] == group['id']])


def manual_evidence(report, group, before_geometry, after_geometry):
    """Verify a corrected draft against the same original point cohort."""
    result = {'accepted': False, 'source_points': 0}
    try:
        previous = _group_boxes(before_geometry, group)
        current = _group_boxes(after_geometry, group)
        if not previous.size or not current.size:
            return result  # Class changes and explicit removals have separate evidence.
        evidence = _instance(group, _context(report))
        if evidence is None:
            return result
        points, tolerance = evidence['xyz'], evidence['tolerance']
        old_distance = _surface_distance(points, previous, tolerance)
        new_distance = _surface_distance(points, current, tolerance)
        before = float(np.mean(np.maximum(0., 1. - old_distance / tolerance)))
        after = float(np.mean(np.maximum(0., 1. - new_distance / tolerance)))
        old_coverage = float(np.mean(old_distance <= tolerance))
        new_coverage = float(np.mean(new_distance <= tolerance))
        result.update(source_points=evidence['points'], source_index_sha256=evidence['point_ids'],
                      before_score=round(before, 6), after_score=round(after, 6),
                      improvement=round(after - before, 6), observed_match=round(new_coverage, 6),
                      accepted=bool(after - before >= .035 and new_coverage >= .68
                                    and new_coverage >= old_coverage - .04))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return result
    return result


def manual_action(report, group, geometry, edits, reasons, *, before_geometry=None):
    """Infer which repair a verified manual edit performed, when unambiguous."""
    reason_set = _reasons(reasons)
    identity = group['id']
    kind = _normalize(group['kind'])
    label = _normalize(edits.get('labels', {}).get(identity, kind))
    if label != kind:
        return 'class:' + label
    before = report['geometry'] if before_geometry is None else before_geometry
    old, new = _group_boxes(before, group), _group_boxes(geometry, group)
    if not new.size:
        return 'remove' if reason_set & {'duplicate', 'incorrect_detection'} else None
    if not old.size:
        return None
    if old.shape == new.shape and np.allclose(old, new, atol=1e-7, rtol=0.):
        return None
    old_span, new_span = _span(old), _span(new)
    if 'angle' in reason_set:
        # Compare component layout in the object's frame so a simultaneous
        # translation or dimensional change does not look like a rotation.
        normalized = _relative(old, old_span)
        target = _correction_signature(_relative(new, new_span))
        candidates = [_iou(target, _correction_signature(_rotate(normalized, turns))) for turns in range(4)]
        ordered = sorted(range(4), key=lambda turns: -candidates[turns])
        best, other = ordered[:2]
        if best and candidates[best] >= .48 and candidates[best] - candidates[other] >= .10:
            return f'rotate{90 * best}'
    spacing = float(before['cell'])
    if reason_set & {'position', 'conflict'} and np.abs(new_span.mean(axis=1) - old_span.mean(axis=1)).max() >= .45 * spacing:
        return 'translate'
    if 'size' in reason_set:
        return 'resize' if old.shape == new.shape else 'refit'
    return None


def _similarity(first, second):
    """Restrict transfer to similar size, PointNeXt evidence and local point shape."""
    if first.get('scope', 'instance') != second.get('scope', 'instance'):
        return None
    distance = _distance(first['descriptor'], second['descriptor'])
    if distance > MAX_DESCRIPTOR_DISTANCE:
        return None
    dims = np.asarray(first['size'])
    first_grid = np.asarray(first['signature'], bool).reshape((BINS,) * 3)
    second_grid = np.asarray(second['signature'], bool).reshape((BINS,) * 3)
    candidates = []
    for turns in range(4):
        other_dims = np.asarray(second['size'])[[1, 0, 2] if turns % 2 else [0, 1, 2]]
        ratio = np.max(np.abs(np.log(other_dims / dims)))
        if ratio > np.log(MAX_SIZE_RATIO):
            continue
        shape = _iou(first_grid, np.rot90(second_grid, turns, axes=(0, 1)))
        if shape >= MIN_OCCUPANCY_MATCH:
            score = .58 * (1. - distance / MAX_DESCRIPTOR_DISTANCE) + .42 * shape
            if score >= MIN_SIMILARITY:
                candidates.append(round(float(score), 6))
    return max(candidates, default=None)


class _Feedback:
    def __init__(self, report, groups, path, *, exclude_source=False):
        self.report = report
        self.groups = {group['id']: group for group in groups}
        self.source = report['source']['sha256']
        self.prediction = report['prediction']['prediction_labels_sha256']
        checkpoint = report['prediction']['checkpoint_sha256']
        self.samples = defaultdict(list)
        model = _load(path)
        for sample in model['samples']:
            if sample['checkpoint'] == checkpoint and (not exclude_source or sample['source'] != self.source):
                self.samples[sample['kind']].append(sample)
        classifier = model.get('classifier', {})
        if exclude_source or classifier.get('schema') != repair_ml.SCHEMA:
            # Fit only the eligible records and start from zero. Stored weights
            # could depend on the held-out scan even if its exemplars are filtered.
            classifier, _ = repair_ml.fit([sample for rows in self.samples.values() for sample in rows])
        self.classifier = classifier['models'].get(checkpoint, {})
        self._context = None
        self._features = {}
        self._matches = {}

    def matches(self, identity):
        if identity in self._matches:
            return self._matches[identity]
        group = self.groups.get(identity)
        examples = self.samples.get(_normalize(group['kind'])) if group else None
        if not examples:
            self._matches[identity] = []
            return []
        if self._context is None:
            self._context = _context(self.report)
        feature = _scene_feature(group, self._context)
        if feature is None:
            self._matches[identity] = []
            return []
        self._features[identity] = feature
        matches = []
        for sample in examples:
            exact = sample['source'] == self.source
            if exact:
                if (sample['group'], sample['prediction'], sample['feature']['point_ids']) != (identity, self.prediction, feature['point_ids']):
                    continue
                match = 1.
            else:
                match = _similarity(feature, sample['feature'])
            if match is not None:
                matches.append((match, sample['action'], exact, sample))
        self._matches[identity] = matches
        return matches

    def score(self, identity, actions, reasons=None):
        reason_set = _reasons(reasons)
        return {action: self._score_action(identity, action, reason_set) for action in actions}

    def _score_action(self, identity, action, reasons):
        votes = {}
        for match in self.matches(identity):
            similarity, candidate, exact, sample = match
            if action != candidate or sample['outcome'] not in OUTCOMES or reasons and sample['reason'] not in reasons:
                continue
            source = sample['source']
            past = votes.get(source)
            if past is None or similarity > past[0] or (
                    similarity == past[0] and sample['outcome'] == 'rejected' and past[3]['outcome'] != 'rejected'):
                votes[source] = match
        positive, negative = [], []
        for similarity, _, exact, sample in votes.values():
            (negative if sample['outcome'] == 'rejected' else positive).append(similarity * (1.8 if exact else 1.))
        evidence = (sum(positive) - sum(negative)) / max(1., len(votes))
        nearest = .30 * evidence
        similarity = max((row[0] for row in votes.values()), default=0.)
        probability = None
        if votes and self.classifier.get('active'):
            effective_reasons = reasons or {row[3]['reason'] for row in votes.values()}
            probability = repair_ml.predict(self.classifier, self._features[identity],
                                            _normalize(self.groups[identity]['kind']), action, effective_reasons)
        ml_score = .16 * similarity * (2. * probability - 1.) if probability is not None else 0.
        return {'feedback_score': round(nearest + ml_score, 6), 'nearest_feedback_score': round(nearest, 6),
                'feedback_accepted': len(positive), 'feedback_rejected': len(negative),
                'feedback_sources': sorted(votes),
                'feedback_similarity': round(similarity, 6),
                'ml_trained': bool(self.classifier.get('active')), 'ml_support': len(votes) if probability is not None else 0,
                'ml_probability': round(probability, 6) if probability is not None else None, 'ml_score': round(ml_score, 6),
                'feedback_exact_rejection': any(row[2] and row[3]['outcome'] == 'rejected' for row in votes.values())}

    def suggest(self, *, include_confirmed_source=False):
        result = []
        for identity in self.groups:
            matches = self.matches(identity)
            if include_confirmed_source:
                actions = defaultdict(set)
                for _, action, exact, sample in matches:
                    if (exact and action in repair_ml.ACTIONS and action != repair_ml.KEEP_ORIGINAL
                            and sample['outcome'] in ('accepted', 'manual')):
                        actions[action].add(sample['reason'])
                if actions:
                    contexts = {action: self._score_action(identity, action, reasons)
                                for action, reasons in actions.items()}
                    best = max(contexts, key=lambda action: (contexts[action]['feedback_score'], action))
                    result.append({'id': identity, 'reasons': sorted(actions[best]),
                                   'feedback_sources': [self.source], 'feedback_similarity': 1.,
                                   'preferred_action': best, 'context': contexts[best],
                                   'exact_confirmed': True, 'review_only': True})
            other = [row for row in matches if not row[2]]
            warned = [row for row in other if row[3]['outcome'] == 'flagged']
            if not warned:
                continue
            reasons = sorted({row[3]['reason'] for row in warned})
            actions = {row[1] for row in other if row[3]['outcome'] in ('accepted', 'manual') and row[1]}
            preferred = {action: self._score_action(identity, action, reasons) for action in actions}
            best = max(preferred, key=lambda action: (preferred[action]['feedback_score'], action), default=None)
            if best and preferred[best]['feedback_score'] <= 0:
                best = None
            result.append({'id': identity, 'reasons': reasons,
                           'feedback_sources': sorted({row[3]['source'] for row in warned}),
                           'feedback_similarity': max(row[0] for row in warned),
                           'preferred_action': best,
                           'context': preferred.get(best),
                           'exact_confirmed': False, 'review_only': True})
        return sorted(result, key=lambda row: (not row['exact_confirmed'], -row['feedback_similarity'], row['id']))


def _empty_scores(actions):
    return {action: {'feedback_score': 0., 'nearest_feedback_score': 0., 'feedback_accepted': 0, 'feedback_rejected': 0,
                     'feedback_sources': [], 'feedback_similarity': 0., 'feedback_exact_rejection': False,
                     'ml_trained': False, 'ml_support': 0, 'ml_probability': None, 'ml_score': 0.}
            for action in actions}


def scorer(report, groups, *, model_path=None, exclude_source=False):
    path = Path(model_path) if model_path is not None else MODEL
    try:
        feedback = _Feedback(report, groups, path, exclude_source=exclude_source)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return lambda _, actions, reasons=None: _empty_scores(actions)

    def score(identity, actions, reasons=None):
        try:
            return feedback.score(identity, actions, reasons)
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            return _empty_scores(actions)

    return score


def rank(report, groups, proposals, *, model_path=None, exclude_source=False):
    """Annotate candidate order with learned preferences from similar observations."""
    score = scorer(report, groups, model_path=model_path, exclude_source=exclude_source)
    annotated = []
    for proposal in proposals:
        action = proposal.get('action', proposal.get('method'))
        details = score(proposal['id'], [action], proposal.get('reasons'))[action]
        annotated.append({**proposal, **details})
    # Keep the room/object ordering chosen by the caller and compare only
    # alternatives for the same ranked object.
    result = []
    for _, rows in groupby(annotated, key=lambda row: row['id']):
        result.extend(sorted(rows, key=lambda row: -row['feedback_score']))
    return result


def suggest(report, groups, *, model_path=None, include_confirmed_source=False, exclude_source=False):
    """Surface related hints and, on request, explicitly confirmed same-scan actions."""
    path = Path(model_path) if model_path is not None else MODEL
    try:
        feedback = _Feedback(report, groups, path, exclude_source=exclude_source)
        return feedback.suggest(include_confirmed_source=include_confirmed_source)
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return []

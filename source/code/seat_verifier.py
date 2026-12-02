"""CPU classifier for point-supported seat proposals."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import hashlib
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from review_learning import ROOT, _exclusive, _publish, _verified_points


MODEL = ROOT / 'model' / 'review' / 'seat_verifier.json'
FEEDBACK = ROOT / 'model' / 'review' / 'seat_labels.json'
SCHEMA = 'seat_candidate_logistic_v1'
LABELS = ('chair', 'stool', 'false_positive')
FEATURES = (
    'short_side', 'long_side', 'seat_height', 'back_rise', 'seat_count',
    'seat_coverage', 'support_to_seat', 'support_coverage', 'support_span',
    'back_to_seat', 'chair_votes', 'has_measured_support', 'has_measured_back',
)


def features(candidate):
    pose, evidence = candidate['placement'], candidate['evidence']
    short, long = sorted((float(pose['width_m']), float(pose['depth_m'])))
    count = float(evidence['seat_points'])
    stand = float(evidence['stand_points'])
    back = float(evidence['back_points'])
    seat_height = float(pose['seat_height_m'])
    rows = np.array((short, long, seat_height, float(pose['total_height_m']) - seat_height,
                     np.log1p(count), float(evidence['seat_cells']) / 9,
                     np.log1p(stand / max(count, 1)), float(evidence['stand_cells']) / 9,
                     float(evidence['stand_height_span_m']) / max(seat_height, .1),
                     np.log1p(back / max(count, 1)), float(evidence['seat_chair_fraction']),
                     float(stand >= 10), float(back >= 9)), dtype=float)
    if not np.isfinite(rows).all() or short <= 0 or seat_height <= 0 or count <= 0:
        raise ValueError('座椅候选特征无效。')
    return rows


def candidate_id(candidate):
    values = json.dumps([candidate['evidence']['source_index_sha256'], candidate['placement']['template']],
                        separators=(',', ':')).encode()
    return hashlib.sha256(values).hexdigest()[:20]


def _clean_rows(source):
    rows = {}
    for row in source:
        if row['label'] not in LABELS:
            continue
        identity = (row['source_sha256'], row.get('candidate_id') or candidate_id(row['candidate']))
        known = rows.get(identity)
        if known is not None and known['label'] != row['label']:
            raise ValueError('同一场景的同一候选同时存在相互冲突的训练标签。')
        rows[identity] = row
    return [rows[key] for key in sorted(rows)]


def _target(rows):
    return np.array([r['label'] != 'false_positive' for r in rows], dtype=float)


def _calibrate(model, rows):
    scores = score(model, [r['candidate'] for r in rows])
    truth = _target(rows).astype(bool)
    subtype_ok = np.array([not r.get('subtype_verified') or r['label'] == r['candidate']['placement']['template']
                           for r in rows], dtype=bool)
    selectable = np.array([not r['candidate'].get('partial_visibility') and not r['candidate'].get('existing_geometry')
                           for r in rows], dtype=bool)
    evaluated = []
    for cutoff in sorted(set(scores.tolist())):
        accepted = (scores >= cutoff) & selectable
        correct = int(np.sum(accepted & truth & subtype_ok))
        wrong = int(np.sum(accepted & ~(truth & subtype_ok)))
        rooms = {row['source_sha256'] for row, good in zip(rows, accepted & truth & subtype_ok) if good}
        if wrong == 0 and len(rooms) >= 2 and np.any(~truth):
            evaluated.append((correct, -cutoff))
    threshold = -max(evaluated)[1] if evaluated else None
    accepted = (scores >= threshold) & selectable if threshold is not None else np.zeros(len(scores), dtype=bool)
    return threshold, {'candidates': len(rows), 'positives': int(truth.sum()),
                       'negatives': int((~truth).sum()), 'rooms': len({r['source_sha256'] for r in rows}),
                       'accepted_true': int(np.sum(accepted & truth & subtype_ok)),
                       'accepted_false': int(np.sum(accepted & ~(truth & subtype_ok))),
                       'positive_scores': [round(float(v), 6) for v in scores[truth]],
                       'negative_scores': [round(float(v), 6) for v in scores[~truth]]}


def fit(train, validation):
    """Fit supervised log loss and select a cutoff using disjoint validation rooms."""
    train, validation = _clean_rows(train), _clean_rows(validation)
    train_rooms = {row['source_sha256'] for row in train}
    validation_rooms = {row['source_sha256'] for row in validation}
    if train_rooms.intersection(validation_rooms):
        raise ValueError('训练和阈值验证不能包含同一个点云场景。')
    y = _target(train)
    if len(y) == 0 or min(int(y.sum()), int(len(y) - y.sum())) == 0:
        raise ValueError('候选验证器需要已确认的真实座椅和误检两类样本。')
    x = np.vstack([features(r['candidate']) for r in train])
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .08)
    x = np.column_stack(((x - mean) / scale, np.ones(len(x))))
    frequency = Counter((r['source_sha256'], label) for r, label in zip(train, y))
    weights = np.array([1. / frequency[r['source_sha256'], label] for r, label in zip(train, y)])
    for label in (0., 1.):
        mask = y == label
        weights[mask] *= .5 / weights[mask].sum()
    penalty = .12

    def objective(coef):
        logits = x @ coef
        loss = weights @ (np.logaddexp(0., logits) - y * logits)
        gradient = x.T @ (weights * (expit(logits) - y))
        gradient[:-1] += penalty * coef[:-1]
        return loss + penalty / 2 * (coef[:-1] @ coef[:-1]), gradient

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError(f'候选验证器训练未收敛：{result.message}')
    logits = x @ result.x
    model = {'schema': SCHEMA, 'features': list(FEATURES), 'mean': mean.tolist(), 'scale': scale.tolist(),
             'weights': result.x.tolist(), 'train_sources': sorted(train_rooms),
             'validation_sources': sorted(validation_rooms), 'threshold': None,
             'training': {'rows': len(train), 'positives': int(y.sum()), 'negatives': int(len(y) - y.sum()),
                          'iterations': int(result.nit), 'loss_before': float(np.log(2)),
                          'loss_after': float(weights @ (np.logaddexp(0., logits) - y * logits))}}
    model['threshold'], model['validation'] = _calibrate(model, validation)
    return model


def score(model, rows):
    if not rows:
        return np.empty(0)
    values = np.vstack([features(candidate) for candidate in rows])
    weights = np.asarray(model['weights'], dtype=float)
    return expit(((values - model['mean']) / model['scale']) @ weights[:-1] + weights[-1])


def load(path=None):
    model_path = Path(path) if path is not None else MODEL
    if not model_path.is_file():
        return None
    model = json.loads(model_path.read_bytes())
    if model.get('schema') != SCHEMA or tuple(model.get('features', ())) != FEATURES:
        raise ValueError('座椅验证器文件版本不匹配。')
    return model


def classify(candidates, model):
    scores = score(model, candidates).tolist() if model is not None else [None] * len(candidates)
    cutoff = model['threshold'] if model is not None else None
    evaluated = []
    for row, probability in zip(candidates, scores):
        if cutoff is None:
            decision = 'review'
        elif probability < cutoff:
            decision = 'reject'
        elif row.get('partial_visibility') or row.get('existing_geometry'):
            decision = 'review'
        else:
            decision = 'auto'
        evaluated.append({**row, 'id': candidate_id(row), 'score': probability, 'decision': decision})
    return evaluated


def review_proposals(previous, generated, model):
    """Combine the established semantic proposals with new geometric candidates."""
    rows = [{**row, 'provenance': ['semantic'], 'legacy': True} for row in previous] + generated
    candidates = classify(rows, model)
    cutoff = model['threshold'] if model is not None else None
    for row in candidates:
        if row.get('legacy'):
            row['eligible_auto'] = row.get('eligible_auto', False) and (cutoff is None or row['decision'] != 'reject')
        else:
            row['eligible_auto'] = row['decision'] == 'auto'
    ordered = sorted(candidates, key=lambda row: (
        not row['eligible_auto'], -(row['score'] or 0), not row.get('legacy', False)
    ))
    kept = []
    for row in ordered:
        pose = row['placement']
        if any(np.hypot(pose['x'] - nearby['placement']['x'], pose['y'] - nearby['placement']['y']) < .23
               and abs(pose['z'] + pose['seat_height_m'] - nearby['placement']['z'] -
                       nearby['placement']['seat_height_m']) < .14 for nearby in kept):
            continue
        kept.append(row)
    return kept


def source_points(report, candidate):
    xyz, index, _, _ = _verified_points(report)
    evidence = candidate['evidence']
    wanted = np.asarray(evidence['source_index_sample'], dtype=np.int64)
    pos = np.searchsorted(index, wanted)
    if (not wanted.size or (pos >= len(index)).any() or not np.array_equal(index[pos], wanted)):
        raise ValueError('候选证据点与原始扫描无法对应。')
    return {'xyz': np.round(xyz[pos], 6).tolist(), 'vertex_count': int(len(wanted)),
            'index_sha256': evidence['source_index_sha256']}


def labels(source, *, path=None):
    target = Path(path) if path is not None else FEEDBACK
    if not target.is_file():
        return {}
    current = json.loads(target.read_bytes())
    if current.get('schema') != SCHEMA:
        raise ValueError('座椅训练标签文件版本不匹配。')
    return {row['candidate_id']: row['label'] for row in current['samples'] if row['source_sha256'] == source}


def record(report, candidate, label, *, path=None):
    if label not in (*LABELS, 'uncertain'):
        raise ValueError('请选择椅子、凳子、误检，或暂不确定。')
    target = Path(path) if path is not None else FEEDBACK
    source = report['source']['sha256']
    identity = candidate_id(candidate)
    if label == 'uncertain' and not target.is_file():
        return {'recorded': False, 'label': label}
    if label != 'uncertain':
        source_points(report, candidate)
    row = {'source_sha256': source, 'candidate_id': identity, 'label': label, 'candidate': candidate,
           'prediction_sha256': report['prediction']['prediction_labels_sha256']}
    with _exclusive(target):
        current = json.loads(target.read_bytes()) if target.is_file() else {'schema': SCHEMA, 'samples': []}
        if current.get('schema') != SCHEMA:
            raise ValueError('座椅训练标签文件版本不匹配。')
        known = {(old['source_sha256'], old['candidate_id']): old for old in current['samples']}
        if label == 'uncertain':
            known.pop((source, identity), None)
        else:
            known[source, identity] = row
        _publish(target, {**current, 'samples': [known[key] for key in sorted(known)]})
    return {'id': identity, 'recorded': label != 'uncertain', 'label': label}


def _feedback_split(rows, reserved):
    """Choose room roles using labels and visibility before any model is fitted."""
    rooms = {row['source_sha256'] for row in rows}
    positives = {row['source_sha256'] for row in rows if row['label'] != 'false_positive'}
    negatives = {row['source_sha256'] for row in rows if row['label'] == 'false_positive'}
    selectable_positives = {
        row['source_sha256'] for row in rows
        if row['label'] != 'false_positive' and not row['candidate'].get('partial_visibility')
        and not row['candidate'].get('existing_geometry')
        and (not row.get('subtype_verified') or row['label'] == row['candidate']['placement']['template'])
    }
    if len(positives) < 4 or len(negatives) < 3 or len(selectable_positives) < 3:
        return None
    fresh = rooms - reserved
    heldouts = [(room,) for room in sorted(fresh & selectable_positives & negatives)]
    heldouts.extend((p, n) for p in sorted(fresh & selectable_positives)
                    for n in sorted(fresh & negatives) if p != n)
    for heldout in heldouts:
        remaining = rooms - set(heldout)
        for pair in combinations(sorted(remaining & selectable_positives), 2):
            pair_set = set(pair)
            options = [pair_set] if pair_set & negatives else [
                pair_set | {room} for room in sorted(remaining & negatives)
            ]
            for validation in options:
                train = remaining - validation
                if train & positives and train & negatives:
                    return tuple([row for row in rows if row['source_sha256'] in subset]
                                 for subset in (train, validation, heldout))
    return None


def _heldout_result(model, rows):
    accepted = classify([row['candidate'] for row in rows], model)
    correct = wrong = 0
    for decision, row in zip(accepted, rows):
        if decision['decision'] != 'auto':
            continue
        if (row['label'] != 'false_positive' and
                (not row.get('subtype_verified') or row['label'] == row['candidate']['placement']['template'])):
            correct += 1
        else:
            wrong += 1
    return {'accepted_true': correct, 'accepted_false': wrong, 'candidates': len(rows),
            'rooms': len({row['source_sha256'] for row in rows})}


def _feedback_status(feedback, target):
    try:
        raw = feedback.read_bytes()
    except FileNotFoundError:
        raw = b''
    document = json.loads(raw) if raw else {'schema': SCHEMA, 'samples': []}
    if document.get('schema') != SCHEMA or not isinstance(document.get('samples'), list):
        raise ValueError('座椅训练标签文件版本不匹配。')
    rows = _clean_rows(document['samples'])
    positives = sum(row['label'] != 'false_positive' for row in rows)
    counts = {'samples': len(rows), 'rooms': len({row['source_sha256'] for row in rows}),
              'positives': positives, 'negatives': len(rows) - positives}
    receipt = {'counts': counts, 'model_updated': False}
    summary = f'真实椅凳 {positives} 条，误检 {counts["negatives"]} 条，来自 {counts["rooms"]} 个点云。'
    if not positives or not counts['negatives']:
        return {**receipt, 'status': 'insufficient_labels', 'message': summary + '需同时有真实椅凳和误检标注才能训练。'}, None
    incumbent = load(target) or {}
    digest = hashlib.sha256(raw).hexdigest()
    if incumbent.get('feedback_sha256') == digest:
        return {**receipt, **incumbent.get('holdout_comparison', {}), 'status': 'already_current',
                'message': summary + '当前验证模型已使用这版标注。'}, None
    reserved = set(incumbent.get('train_sources', ())) | set(incumbent.get('validation_sources', ()))
    reserved.update(incumbent.get('holdout_sources', ()))
    split = _feedback_split(rows, reserved)
    if split is None:
        return {**receipt, 'status': 'insufficient_rooms',
                'message': summary + '需有足够不同的点云分别用于训练、阈值校准和独立验证。'}, None
    return {**receipt, 'status': 'ready', 'message': summary + '具备跨点云训练和独立验证条件。'}, (incumbent, digest, split, summary)


def feedback_summary(*, feedback_path=None, model_path=None):
    """Report current label coverage and whether a new comparison is available."""
    return _feedback_status(Path(feedback_path) if feedback_path is not None else FEEDBACK,
                            Path(model_path) if model_path is not None else MODEL)[0]


def refresh_from_feedback(*, feedback_path=None, model_path=None):
    """Train only from confirmed labels and compare on independent, unused rooms."""
    feedback = (Path(feedback_path) if feedback_path is not None else FEEDBACK).resolve()
    target = (Path(model_path) if model_path is not None else MODEL).resolve()
    if feedback.with_suffix('.lock') == target.with_suffix('.lock'):
        raise ValueError('座椅标注和验证模型须使用不同的文件路径。')
    with ExitStack() as locks:
        for path in sorted((feedback, target), key=str):
            locks.enter_context(_exclusive(path))
        receipt, ready = _feedback_status(feedback, target)
        if ready is None:
            return receipt
        incumbent, digest, split, summary = ready
        train, validation, heldout = split
        try:
            candidate = fit(train, validation)
        except ValueError as error:
            return {**receipt, 'status': 'fit_failed', 'message': summary + str(error)}
        before = _heldout_result(incumbent or None, heldout)
        after = _heldout_result(candidate, heldout)
        comparison = {'baseline': before, 'candidate': after}
        detail = f'独立验证正确采用 {before["accepted_true"]}→{after["accepted_true"]}，误检 {before["accepted_false"]}→{after["accepted_false"]}。'
        improved = (after['accepted_true'] >= before['accepted_true'] and
                    (after['accepted_true'] > before['accepted_true'] or
                     after['accepted_false'] < before['accepted_false']))
        if after['accepted_false'] or not after['accepted_true'] or not improved:
            return {**receipt, **comparison, 'status': 'not_adopted',
                    'message': summary + detail + '继续使用当前模型。'}
        candidate.update(feedback_sha256=digest, holdout_sources=sorted({row['source_sha256'] for row in heldout}),
                         holdout_comparison=comparison)
        _publish(target, candidate)
        return {**receipt, **comparison, 'model_updated': True, 'status': 'adopted',
                'message': summary + detail + '已启用通过验证的新模型。'}

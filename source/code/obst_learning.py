"""Learn supported Cartesian OBST fits from paired scans and confirmed edits."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree

import materials
from review_learning import ROOT, _exclusive, _publish, _sha, _verified_points


MODEL = ROOT / 'model' / 'review' / 'obst_learning.json'
SCHEMA = 'paired_obst_learning_v1'
MIN_POINTS = 32
MAX_DISTANCE = .24
MARGIN = .055
KINDS = frozenset({'cabinet', 'bookcase', 'equipment', 'computer', 'support', 'table', 'chair',
                   'sofa', 'bed', 'board', 'column', 'beam'})
ALIASES = {
    'storage': 'cabinet', 'electrical_cabinet': 'cabinet', 'server_rack': 'cabinet', 'rack': 'cabinet',
    'platform': 'table', 'desk': 'table', 'workbench': 'table', 'machine': 'equipment', 'pillar': 'column',
    '柜子': 'cabinet', '配电柜': 'cabinet', '书架': 'bookcase', '设备': 'equipment',
    '机械设备': 'equipment', '电脑': 'computer', '桌子': 'table', '桌面': 'table', '工作台': 'table',
    '椅子': 'chair', '凳子': 'chair', '沙发': 'sofa', '床': 'bed', '柱子': 'column', '梁': 'beam',
}


def _kind(identity):
    normalized = re.sub(r'[\s-]+', '_', identity.casefold())
    stem = re.sub(r'_?\d+$', '', normalized).rstrip('_')
    return ALIASES.get(stem, stem if stem in KINDS else None)


def _load(path):
    if not path.exists():
        return {'schema': SCHEMA, 'samples': []}
    model = json.loads(path.read_bytes())
    if model.get('schema') != SCHEMA or not isinstance(model.get('samples'), list):
        raise ValueError('OBST 训练库格式无效。')
    return model


def _publish_examples(path, examples, replace):
    with _exclusive(path):
        model = _load(path)
        before = model['samples']
        samples = [sample for sample in before if not replace(sample)]
        samples.extend(examples)
        samples.sort(key=lambda sample: (sample['source'], sample['origin'], sample['id']))
        changed = samples != before
        if changed:
            _publish(path, {'schema': SCHEMA, 'samples': samples})
        return changed, len(samples)


def _bounds(values):
    box = np.asarray(values, dtype=float).reshape(3, 2)
    if not np.isfinite(box).all() or np.any(box[:, 1] <= box[:, 0]):
        raise ValueError('需要有正体积且坐标有限的矩形 OBST。')
    return box


def _coordinates(path, reference, source_hash, fds_hash, transform):
    from plyfile import PlyData

    with path.open('rb') as stream:
        vertex = PlyData.read(stream)['vertex'].data
    if not {'x', 'y', 'z'} <= set(vertex.dtype.names or ()):
        raise ValueError('PLY 缺少 x、y、z 顶点字段。')
    xyz = np.column_stack([vertex[axis] for axis in 'xyz']).astype(float)
    if len(xyz) < MIN_POINTS or not np.isfinite(xyz).all():
        raise ValueError('PLY 顶点不足或有无效坐标。')
    alignment = '假定 PLY 和 FDS 已处于同一坐标系'
    if transform is None and reference.with_suffix('.json').is_file():
        try:
            receipt = json.loads(reference.with_suffix('.json').read_bytes())
            if (receipt.get('source', {}).get('sha256') == source_hash
                    and receipt.get('export', {}).get('sha256') == fds_hash):
                transform = receipt.get('geometry', {}).get('transform')
                if transform:
                    alignment = '采用同源且通过 FDS 哈希校验的坐标变换'
        except (OSError, ValueError):
            pass
    elif transform:
        alignment = '采用指定的点云到 FDS 坐标变换'
    if transform:
        if not isinstance(transform, dict):
            raise ValueError('点云到 FDS 的坐标变换无效。')
        rotation = np.asarray(transform.get('rotation_world_to_aligned'), dtype=float)
        origin = np.asarray(transform.get('origin_aligned'), dtype=float)
        if (rotation.shape != (3, 3) or origin.shape != (3,) or not np.isfinite(origin).all()
                or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1.e-6)):
            raise ValueError('点云到 FDS 的坐标变换无效。')
        xyz = xyz @ rotation - origin
    return xyz, alignment


def _sample_points(xyz, size=.03):
    voxels = np.floor((xyz - xyz.min(axis=0)) / size).astype(np.int64)
    _, selected = np.unique(voxels, axis=0, return_index=True)
    return xyz[np.sort(selected)]


def _neighborhood(points, tree, box, tolerance):
    center = box.mean(axis=1)
    radius = (box[:, 1] - box[:, 0]) * .5 + tolerance
    local = points[tree.query_ball_point(center, np.linalg.norm(radius))]
    return local[(np.abs(local - center) <= radius).all(axis=1)]


def _surface_support(points, box, tolerance):
    inside = ((points >= box[:, 0] - tolerance) & (points <= box[:, 1] + tolerance)).all(axis=1)
    # Points near an expected boundary are stronger evidence than arbitrary points
    # that happened to fall inside a large bounding box.
    distances = np.minimum(np.abs(points-box[:, 0]), np.abs(points-box[:, 1])).min(axis=1)
    return float(np.mean(inside)), int(np.sum(inside & (distances <= tolerance)))


def _descriptor(points):
    if len(points) < MIN_POINTS:
        return None
    lo, hi = np.quantile(points, [.04, .96], axis=0)
    spans = hi - lo
    if np.count_nonzero(spans >= .065) < 2 or np.any(spans > 6.):
        return None
    spans = np.maximum(spans, .04)
    axes = [*np.argsort(spans[:2], kind='stable'), 2]
    center = (hi + lo) * .5
    normalized = np.clip(((points-center)/spans + .5)[:, axes], 0, .999999)
    index = (normalized*4).astype(int)
    bins = np.bincount(np.ravel_multi_index(index.T, (4,4,4)), minlength=64).reshape(4,4,4)
    # Average horizontal reflections so the observed object may face either way.
    bins = bins + bins[::-1] + bins[:, ::-1] + bins[::-1, ::-1]
    feature = {'spans':spans[axes].round(6).tolist(),
               'histogram':(bins / bins.sum()).ravel().round(7).tolist()}
    return feature, center, spans, axes


def _example(kind, identity, origin, source, points, tree, box, provenance=None):
    tolerance = .075
    local = _neighborhood(points, tree, box, tolerance)
    observation = _descriptor(local)
    if observation is None:
        return None
    fraction, near = _surface_support(local, box, tolerance)
    if fraction < .85 or near < max(MIN_POINTS, .45*len(local)):
        return None
    feature, center, spans, axes = observation
    ratio = ((box[:, 1] - box[:, 0]) / spans)[axes]
    offset = ((box.mean(axis=1) - center) / spans)[axes]
    if (np.any((ratio < .55) | (ratio > 2.25)) or np.any(np.abs(offset) > .45)):
        return None
    return {'id':identity, 'source':source, 'origin':origin, 'kind':kind, 'points':len(local),
            'feature':feature, 'extent_ratio':ratio.round(6).tolist(),
            'center_offset':offset.round(6).tolist(), 'reference':provenance}


def train_pair(ply_path, fds_path, *, transform=None, model_path=None):
    """Pair named, evidence-supported FDS boxes with meter-scale PLY points."""
    ply_path, fds_path = Path(ply_path), Path(fds_path)
    if ply_path.suffix.lower() != '.ply' or fds_path.suffix.lower() != '.fds':
        raise ValueError('请提供一份 PLY 点云和一份 FDS 配置文件。')
    source, provenance = _sha(ply_path), _sha(fds_path)
    records = list(materials._records(fds_path.read_text(encoding='utf-8-sig')))
    if any(name == 'MULT' for name, *_ in records):
        raise ValueError('请先展开 FDS 中的 MULT 重复几何，再提交实际 OBST。')
    xyz, alignment = _coordinates(ply_path, fds_path, source, provenance, transform)
    points = _sample_points(xyz)
    tree = cKDTree(points)
    examples, skipped, names = [], {}, set()
    for _, _, _, row in (entry for entry in records if entry[0] == 'OBST'):
        identity, _ = materials._string_field(row, 'ID')
        identity = identity or f'OBST未命名{len(skipped)+1}'
        if identity in names:
            skipped[identity] = 'OBST 名称重复，训练时只取首次出现的记录'
            continue
        names.add(identity)
        kind = _kind(identity)
        if not kind:
            skipped[identity] = '缺少可识别的物品类别，或属于外壳等此训练未支持的类别'
            continue
        try:
            box = _bounds(materials._coords(row))
        except (ValueError, TypeError):
            skipped[identity] = '需要显式、有效且有体积的 XB'
            continue
        sample = _example(kind, identity, 'pair', source, points, tree, box, provenance)
        if sample:
            examples.append(sample)
        else:
            skipped[identity] = '实测点不足，或 OBST 与对应点的几何范围不一致'
    if not examples:
        raise ValueError('没有采纳的 OBST。请核对点云与 FDS 的坐标和单位，并使用如 cabinet_001 的类别 ID。')
    path = Path(model_path) if model_path is not None else MODEL
    changed, total = _publish_examples(path, examples, lambda row: row['source'] == source and row['origin'] == 'pair')
    counts = {}
    for sample in examples:
        counts[sample['kind']] = counts.get(sample['kind'], 0) + 1
    return {'model_updated':changed, 'total_samples':total, 'model_path':str(path),
            'source_sha256':source, 'fds_sha256':provenance,
            'alignment':alignment, 'accepted':[sample['id'] for sample in examples], 'categories':counts,
            'skipped':skipped, 'backbone_retrained':False}


def _distance(a, b):
    size = np.linalg.norm(np.log(np.asarray(a['spans']) / b['spans'])) / np.sqrt(3)
    shape = np.abs(np.asarray(a['histogram']) - b['histogram']).sum() * .5
    return float(.63*size + .37*shape)


def _match(feature, samples):
    by_class = {}
    for sample in samples:
        distance = _distance(feature, sample['feature'])
        if distance > MAX_DISTANCE + MARGIN:
            continue
        votes = by_class.setdefault(sample['kind'], {})
        source = sample['source']
        if source not in votes or votes[source][0] > distance:
            votes[source] = distance, sample
    ranked = sorted((min(vote[0] for vote in votes.values()), kind, votes)
                    for kind, votes in by_class.items())
    if not ranked or ranked[0][0] > MAX_DISTANCE:
        return None
    distance, kind, votes = ranked[0]
    if len(ranked) > 1 and ranked[1][0] - distance < MARGIN:
        return None
    near = sorted((vote for vote in votes.values() if vote[0] <= min(MAX_DISTANCE, distance+.10)),
                  key=lambda vote: vote[0])[:4]
    return distance, kind, [sample for _, sample in near]


def _snap_fit(observation, matches, domain, cell):
    _, center, span, axes = observation
    ratio = np.median([row['extent_ratio'] for row in matches], axis=0)
    shift = np.median([row['center_offset'] for row in matches], axis=0)
    extent = np.empty(3)
    offset = np.empty(3)
    extent[axes] = ratio
    offset[axes] = shift
    midpoint = center + span*offset
    half = span*extent*.5
    start = domain[:, 0, None]
    box = np.column_stack((midpoint-half, midpoint+half))
    snapped = (start + np.rint((box-start)/cell) * cell).round(8)
    if (np.any(snapped[:, 1] - snapped[:, 0] < cell*.99)
            or np.any(snapped[:, 0] < domain[:, 0] - 1e-6) or np.any(snapped[:, 1] > domain[:, 1] + 1e-6)):
        return None
    return snapped


def _orphan_regions(points, boxes, cell, floor):
    # Bound graph size with coarser representatives. Existing blocks, including
    # structural panels, never supply evidence to add a new overlapping box.
    remaining = np.ones(len(points), dtype=bool)
    tree = cKDTree(points)
    for box in boxes:
        center = box.mean(axis=1)
        margin = (box[:, 1]-box[:, 0])*.5 + cell*.5
        local = np.asarray(tree.query_ball_point(center, np.linalg.norm(margin)), dtype=int)
        remaining[local[(np.abs(points[local]-center) <= margin).all(axis=1)]] = False
    residual = points[remaining & (points[:, 2] >= floor+cell*.55)]
    if len(residual) < MIN_POINTS:
        return []
    coarse = _sample_points(residual, max(.055, cell*.58))
    if len(coarse) > 120_000:
        return []
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    pairs = cKDTree(coarse).query_pairs(max(.082, cell*.98), output_type='ndarray')
    graph = coo_matrix((np.ones(len(pairs), dtype=np.uint8), pairs.T), shape=(len(coarse), len(coarse)))
    _, groups = connected_components(graph, directed=False)
    indexed = cKDTree(residual)
    regions = []
    for group in np.flatnonzero(np.bincount(groups) >= 16):
        if len(regions) == 36:
            break
        region = coarse[groups == group]
        box = np.column_stack((region.min(0)-.01, region.max(0)+.01))
        if (box[:, 1] - box[:, 0]).max() > 3.5:
            continue
        local = _neighborhood(residual, indexed, box, .025)
        if len(local) >= MIN_POINTS:
            regions.append(local)
    return regions


def suggest(report, groups, *, model_path=None, evidence_xyz=None, detect_missing=True):
    """Fit a local region with examples from other source scans only."""
    path = Path(model_path) if model_path is not None else MODEL
    source = report['source']['sha256']
    samples = [sample for sample in _load(path)['samples'] if sample['source'] != source]
    result = {'suggestions':[], 'independent_training_scans':len({row['source'] for row in samples}),
              'training_samples':len(samples), 'backbone_retrained':False}
    if not samples:
        return result
    try:
        points = np.asarray(_verified_points(report)[0] if evidence_xyz is None else evidence_xyz, dtype=float)
    except (OSError, ValueError, KeyError) as exc:
        return {**result, 'error':str(exc)}
    if len(points) < MIN_POINTS:
        return result
    geometry = report['geometry']
    domain = _bounds(geometry['domain'])
    cell = float(geometry['cell'])
    all_boxes = geometry['boxes']
    bounds = {i:_bounds(box['xb']) for i, box in enumerate(all_boxes)
              if all(box['xb'][axis+1] > box['xb'][axis] for axis in (0,2,4))}
    tree = cKDTree(points)
    fitted = []

    def propose(local, group=None, index=None, ordinal=None):
        observation = _descriptor(local)
        match = _match(observation[0], samples) if observation else None
        if not match:
            return
        distance, kind, neighbors = match
        box = _snap_fit(observation, neighbors, domain, cell)
        if box is None:
            return
        covered, near = _surface_support(local, box, max(cell*.55,.06))
        if covered < .78 or near < max(MIN_POINTS, .40*len(local)):
            return
        blockers = [other for i, other in bounds.items() if i != index] + fitted
        if any(np.all(np.minimum(box[:, 1], other[:, 1])-np.maximum(box[:, 0], other[:, 0]) > .005) for other in blockers):
            return
        old = bounds.get(index)
        same_kind = group is not None and group['kind'] == kind
        if old is not None:
            old_covered, old_near = _surface_support(local, old, max(cell*.55,.06))
            if covered+.05 < old_covered or near+.06*len(local) < old_near:
                return
            if same_kind and (np.max(np.abs(old-box)) < cell*.9 or near < old_near+.035*len(local)):
                return
        identity = group['id'] if group else f'paired_region_{ordinal:03d}'
        block = group['parts'][0] if group else f'user_obst_{8_000_000_000+ordinal}'
        labels = {identity:kind} if group and not same_kind else {}
        proposal = {'id':identity, 'kind':kind, 'distance':round(distance, 5), 'matched_sources':len(neighbors),
                    'support_points':near, 'support_fraction':round(covered, 4), 'automatic':len(neighbors)>=2,
                    'labels':labels, 'block_edits':[{'id':block, 'kind':kind, 'xb':box.ravel().tolist(),
                                                   'paired_learning':True}]}
        result['suggestions'].append(proposal)
        fitted.append(box)

    for group in groups:
        indices = group.get('part_indices', [])
        if len(indices) != 1 or len(group.get('parts', [])) != 1:
            continue
        index = indices[0]
        if index not in bounds or group['kind'] not in KINDS | {'object','clutter'}:
            continue
        local = _neighborhood(points, tree, bounds[index], max(.075, .75*cell))
        propose(local, group, index)
    if detect_missing:
        floor = min((box['xb'][5] for box in all_boxes if box['kind'] == 'floor'), default=domain[2,0])
        for ordinal, local in enumerate(_orphan_regions(points, list(bounds.values()), cell, floor), 1):
            propose(local, ordinal=ordinal)
    return result


def update_review(report, groups, geometry, edits, *, model_path=None):
    """Use explicitly corrected one-block objects whose fitted surface has scan support."""
    path = Path(model_path) if model_path is not None else MODEL
    source = report['source']['sha256']
    labels = edits.get('labels', {})
    requests = {row['id']:row for row in edits.get('block_edits', [])
                if not row.get('auto_fit') and not row.get('paired_learning')}
    if not labels and not requests:
        return {'accepted':[], 'skipped':{}, 'model_updated':False}
    try:
        points = _verified_points(report)[0]
    except (OSError, ValueError, KeyError) as exc:
        return {'accepted':[], 'skipped':{}, 'model_updated':False, 'error':str(exc)}
    tree = cKDTree(points)
    blocks = {box['fds_id'].rsplit('_',1)[-1]:box for box in geometry['boxes'] if 'fds_id' in box}
    added = {box['review_block_id']:box for box in geometry['boxes'] if box.get('review_block_id')}
    wanted = {}
    for group in groups:
        if len(group['parts']) == 1 and (group['id'] in labels or group['parts'][0] in requests):
            identity = group['parts'][0]
            wanted[identity] = blocks.get(identity.rsplit('_',1)[-1])
    wanted.update({identity:added.get(identity) for identity in requests if identity.startswith('user_obst_')})
    samples, skipped = [], {}
    for identity, box in wanted.items():
        if box is None or box['kind'] not in KINDS:
            continue
        sample = _example(box['kind'], identity, 'review', source, points, tree, _bounds(box['xb']))
        if sample:
            samples.append(sample)
        else:
            skipped[identity] = '修改后的 OBST 缺少可用实测点证据'
    changed = False
    if wanted:
        changed, _ = _publish_examples(
            path, samples, lambda row: row['source']==source and row['origin']=='review' and row['id'] in wanted)
    return {'accepted':[sample['id'] for sample in samples], 'skipped':skipped, 'model_updated':changed}

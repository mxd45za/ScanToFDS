"""CPU semantic labels -> evidence-backed structured FDS, without annotation inputs."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
GEOM = ROOT / 'code' / 'geom'
NAMES = ('ceiling', 'floor', 'wall', 'beam', 'column', 'window', 'door',
         'table', 'chair', 'sofa', 'bookcase', 'board', 'clutter')
GEOMETRY_SAMPLE_METRES = .03
NORMAL_NEIGHBORS = 30
NORMAL_THREADS = 4


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    temporary = Path(path).with_suffix(Path(path).suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def configure():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "4"
    sys.dont_write_bytecode = True
    sys.pycache_prefix = str(ROOT / ".cache" / "pycache")


def verify_engine():
    manifest = json.loads((GEOM / "source.json").read_text(encoding="utf-8"))
    for row in manifest["modules"]:
        path = GEOM / (row["module"] + ".py")
        if sha(path) != row["target_sha256"]:
            raise ValueError(f"Frozen fitting module changed: {path.name}")
    for row in manifest["fixed_auxiliary_support_model"]:
        path = ROOT / "model" / "fit" / Path(row["target"].replace("\\", "/")).name
        if sha(path) != row["sha256"]:
            raise ValueError(f"Fixed support model/metadata changed: {path.name}")
    return manifest


def load_source(source, np):
    from plyfile import PlyData
    v = PlyData.read(str(source))["vertex"]
    required = {"x", "y", "z", "red", "green", "blue"}
    if not required.issubset(set(v.data.dtype.names or ())):
        raise ValueError("Source requires XYZRGB vertex properties")
    xyz = np.column_stack([v[name] for name in ("x", "y", "z")]).astype(np.float64)
    rgb = np.column_stack([v[name] for name in ("red", "green", "blue")])
    if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(rgb).all():
        raise ValueError("Empty/nonfinite source")
    if float(rgb.min()) < 0 or float(rgb.max()) > 255:
        raise ValueError("RGB outside 0..255")
    if np.issubdtype(rgb.dtype, np.floating) and rgb.max() <= 1:
        rgb = rgb * 255.
    return xyz, rgb.astype(np.float32)


def normals_pca(xyz, np):
    from scipy.spatial import cKDTree
    k = min(NORMAL_NEIGHBORS, len(xyz))
    if k < 4:
        raise ValueError("At least four geometry points required for PCA")
    tree = cKDTree(xyz)
    center = (xyz.min(0) + xyz.max(0)) * .5
    normals = np.empty(xyz.shape, dtype=np.float32)
    for start in range(0, len(xyz), 8192):
        stop = min(start + 8192, len(xyz))
        _, indices = tree.query(xyz[start:stop], k=k, workers=NORMAL_THREADS)
        nearby = xyz[indices]
        nearby -= nearby.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", nearby, nearby) / k
        _, vectors = np.linalg.eigh(covariance)
        n = vectors[:, :, 0]
        flip = np.einsum("ij,ij->i", n, center - xyz[start:stop]) < 0
        n[flip] *= -1
        normals[start:stop] = n
    return normals


def common_cloud(scene, source, source_hash, np):
    directory = ROOT / ".cache" / "fit" / scene
    directory.mkdir(parents=True, exist_ok=True)
    cache, receipt = directory / "cloud.npz", directory / "cache.json"
    signature = {"source_sha256": source_hash, "sampling_m": GEOMETRY_SAMPLE_METRES,
        "sampling_anchor": "raw_xyz.min(axis=0)", "representative": "first_source_vertex",
        "normal_neighbors": NORMAL_NEIGHBORS, "normal_threads": NORMAL_THREADS, "normal_algorithm": "local_pca_bbox_oriented_v1"}
    if cache.is_file() and receipt.is_file():
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if record["signature"] != signature or record["cache_sha256"] != sha(cache):
            raise ValueError("Shared geometry cloud cache differs; do not mix protocols")
        with np.load(cache, allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in ("xyz", "rgb", "normal", "source_index")}
        return arrays, record
    if cache.exists() or receipt.exists():
        raise ValueError("Incomplete shared geometry cache; inspect before reusing")
    xyz, rgb = load_source(source, np)
    voxels = np.floor((xyz - xyz.min(0)) / GEOMETRY_SAMPLE_METRES).astype(np.int64)
    _, selected = np.unique(voxels, axis=0, return_index=True)
    selected.sort()  # stable original source order
    sampled = xyz[selected]
    arrays = {"xyz": sampled, "rgb": rgb[selected], "source_index": selected.astype(np.int64),
        "normal": normals_pca(sampled, np)}
    np.savez_compressed(cache, **arrays)
    record = {"signature": signature, "cache_sha256": sha(cache), "original_point_count": len(xyz),
        "geometry_point_count": len(selected), "source_index_sha256": hashlib.sha256(selected.astype(np.int64).tobytes()).hexdigest(),
        "normal_sha256": hashlib.sha256(arrays["normal"].tobytes()).hexdigest(),
        "shared_by_all_models": True, "ground_truth_used": False}
    save(receipt, record)
    return arrays, record


def make_bridge(scene, source, source_hash, arrays, common, labels, score, original_report, identity, np):
    directory = ROOT / ".cache" / "fit" / f"next_{scene}" / "prediction"
    directory.mkdir(parents=True, exist_ok=True)
    selected = arrays["source_index"]
    pred = directory / "pred.npz"
    np.savez_compressed(pred, xyz=arrays["xyz"], rgb=arrays["rgb"], normal=arrays["normal"],
        source_index=selected, label=labels[selected], confidence=np.ones(len(selected), dtype=np.float32),
        model_confidence=score[selected], class_names=np.asarray(NAMES, dtype="U16"))
    record = {"schema": "hard_label_only_geometry_bridge_v1", "status": "success",
        "input": str(source), "input_sha256": source_hash, "point_count": len(selected),
        "original_input_point_count": common["original_point_count"],
        "checkpoint_sha256": identity["checkpoint_sha256"],
        "model": {"name": "PointNeXt-S", "strict_state_load": True},
        "original_prediction": identity, "original_prediction_status": original_report["status"],
        "confidence_definition": "Uniform geometry label weight=1; NOT model confidence; actual scores stored in model_confidence",
        "shared_geometry_cache": common,
        "ground_truth_used": False, "training_performed": False}
    save(directory / "report.json", record)
    return directory


def rename_evidence(value):
    """Internal fitter field names are historical; exported weights are explicit."""
    if isinstance(value, dict):
        return {key.replace("confidence", "label_weight"): rename_evidence(item) for key, item in value.items()}
    if isinstance(value, list):
        return [rename_evidence(item) for item in value]
    if isinstance(value, tuple):
        return [rename_evidence(item) for item in value]
    if isinstance(value, str):
        return value.replace("neural confidence", "uniform geometry label weight")
    return value


def display_styles(geometry):
    from seat_spec import seat_color

    for box in geometry["boxes"]:
        kind = box.get("kind")
        if kind in {"wall", "floor", "ceiling", "column", "beam"}:
            box["rgb"] = [175, 175, 175]
        elif kind in {"table", "platform", "support"}:
            box["rgb"] = [140, 90, 45]
        elif kind == "chair":
            box["rgb"] = seat_color(box.get('role', ''))
        box["opacity"] = .4 if kind in {"wall", "floor", "ceiling"} else 1.


def summary(geometry, np):
    boxes = geometry["boxes"]
    bounds = np.asarray([box["xb"] for box in boxes], dtype=float).reshape(-1, 3, 2)
    lengths = bounds[:, :, 1] - bounds[:, :, 0]
    overlap_count, examples = 0, []
    for index in range(len(bounds)):
        extent = np.minimum(bounds[index, :, 1], bounds[index + 1:, :, 1]) - np.maximum(bounds[index, :, 0], bounds[index + 1:, :, 0])
        bad = np.flatnonzero((extent > 1e-8).all(axis=1))
        overlap_count += len(bad)
        for other in bad[:max(0, 50 - len(examples))]:
            examples.append([index, index + 1 + int(other)])
    return {"obst_count": len(boxes), "obst_by_kind": dict(Counter(box.get("kind", "unknown") for box in boxes)),
        "candidate_objects_by_kind": dict(Counter(obj.get("kind", "unknown") for obj in geometry.get("template_objects", []))),
        "hole_count": len(geometry.get("holes", [])),
        "fragmentation": {"small_obst_all_dimensions_le_0_3m": int((lengths.max(1) <= .300001).sum()),
            "small_box_definition": "all three dimensions <=0.30 m; counts parts, not incorrect detections"},
        "positive_volume_overlap_pairs": overlap_count, "overlap_pair_examples_zero_based": examples,
        "accuracy_measured": False, "candidate_count_is_not_verified_object_count": True}


def verify(source, prediction, count, np):
    report = json.loads((prediction / 'report.json').read_text(encoding='utf-8'))
    digest = sha(source)
    if (report.get('status') != 'complete' or not report.get('cpu_pretrained_forward_performed')
        or report['input']['sha256'] != digest or report['input']['point_count'] != count):
        raise ValueError('A complete, source-matched actual neural prediction is required')
    if report.get('training_performed') or report.get('ground_truth_used'):
        raise ValueError('This pipeline expects the fixed pretrained inference, not annotation-based labels')
    model = report['implementation']
    state = model.get('checkpoint_load', model)
    if state.get('missing_keys') or state.get('unexpected_keys'):
        raise ValueError('Incomplete neural checkpoint')
    if model['checkpoint_sha256'] != sha(ROOT / 'model' / 'next' / 'model.pth'):
        raise ValueError('This repaired pipeline is fixed to the verified PointNeXt-S checkpoint')
    path = prediction / 'labels.npz'
    with np.load(path, allow_pickle=False) as d:
        labels, scores, ids = d['labels'].copy(), d['confidence'].copy(), d['source_index']
        if tuple(map(str, d['class_names'])) != NAMES:
            raise ValueError('Prediction class names/order differ from training labels')
        if labels.shape != (count,) or scores.shape != (count,) or not np.array_equal(ids, np.arange(count)):
            raise ValueError('Prediction does not preserve every original point index')
        if not np.issubdtype(labels.dtype, np.integer) or np.any((labels < 0) | (labels >= 13)):
            raise ValueError('Invalid/partial semantic labels')
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError('Invalid model scores')
    identity = {'prediction_report_sha256': sha(prediction / 'report.json'),
                'prediction_labels_sha256': sha(path), 'report_path': str(prediction / 'report.json'),
                'labels_path': str(path), 'checkpoint_sha256': model['checkpoint_sha256']}
    return labels, scores, report, identity


def execute(args):
    configure()
    import numpy as np
    start = time.perf_counter()
    source, prediction, out = args.input.resolve(), args.prediction.resolve(), args.out.resolve()
    if out.exists() or out.with_suffix('.json').exists():
        raise FileExistsError('Choose a new output path; existing results are never overwritten')
    if not source.is_file() or not 0.05 <= args.cell <= .2 or not 0 < args.seconds <= 60:
        raise ValueError('Input missing, cell outside 0.05..0.20m or T_END outside 0..60s')
    verify_engine()
    digest = sha(source)
    cache_key = 'ready_' + digest[:12]
    arrays, cloud = common_cloud(cache_key, source, digest, np)
    labels, scores, inference, identity = verify(source, prediction, cloud['original_point_count'], np)
    bridge = make_bridge(cache_key, source, digest, arrays, cloud,
                                labels, scores, inference, identity, np)
    sys.path.insert(0, str(GEOM))
    work = ROOT / '.cache' / 'ready' / cache_key
    work.mkdir(parents=True, exist_ok=True)
    columns = importlib.import_module('columns')
    furniture = importlib.import_module('furniture')
    elements = importlib.import_module('elements')

    last_preview = playback = None
    group_preview = True

    def preview_stage(label, current):
        nonlocal last_preview, playback, group_preview
        if not getattr(args, 'stream_preview', False):
            return
        try:
            from progress_snapshot import emit_preview, geometry_snapshot

            snapshot = geometry_snapshot(current)
        except (ImportError, KeyError, OSError, TypeError, ValueError):
            return
        if snapshot == last_preview:
            return
        steps = None
        if group_preview:
            try:
                from progress_objects import GeometryPlayback

                if playback is None:
                    playback = GeometryPlayback()
                steps = playback.steps(current, snapshot)
            except (AttributeError, ImportError, IndexError, KeyError, OSError, TypeError, ValueError) as error:
                group_preview = False
                print(f'物体回放分组暂不可用，将继续展示阶段总览：{error}', flush=True)
        emit_preview(label, snapshot if steps is None else {**snapshot, 'object_steps': steps})
        last_preview = snapshot

    original = columns.build_from_prediction(bridge, work / 'base', cell=args.cell,
        source_backend='s3dis13', check=False, chid='ready_base', review=None,
        support_model=ROOT / 'model' / 'fit' / 'support.npz', room_mode='closed')
    preview_stage('初始房间与工作台', original)
    original = furniture.augment(original, bridge, work / 'furniture')
    preview_stage('加入家具与室内物块', original)
    original = elements.build(original, bridge, work / 'elements', check=False,
                              chid='ready_base', opening_policy='evidence', extra_prediction_dir=None)
    preview_stage('建立门窗与开口', original)
    geometry = original['geometry']
    base = {'method': 'unchanged verified geometry engine', 'manifest_sha256': sha(GEOM / 'source.json')}
    before = summary(geometry, np)
    stages = {}
    import seats
    for module, label in (('structure', '校正房间结构'), ('cabinet', '校正柜体'), ('seats', '校正座具'),
                          ('backs', '校正椅背'), ('sofa', '校正沙发')):
        if module == 'cabinet':
            geometry, restoration = seats.restore_tabletops(geometry, bridge, cell=args.cell)
            stages['tabletop_restoration'] = restoration
            preview_stage('校正桌面', geometry)
        implementation = importlib.import_module(module)
        geometry, evidence = implementation.refine(geometry, bridge, cell=args.cell)
        stages[module] = evidence
        print(json.dumps({'stage': module, 'obst': len(geometry['boxes'])}), flush=True)
        preview_stage(label, geometry)
    display_styles(geometry)
    # Empty exterior buffer gives openings access to numerical exterior air.
    # OPEN faces are computational boundaries, not an inferred real door state.
    domain = np.asarray(geometry['domain'], float).reshape(3, 2)
    padding = np.ceil(np.array([.3, .3, .2]) / args.cell) * args.cell
    domain[:, 0] -= padding
    domain[:, 1] += padding
    geometry['domain'] = domain.ravel().round(8).tolist()
    geometry['mesh_ijk'] = np.rint(np.diff(domain, axis=1).ravel() / args.cell).astype(int).tolist()
    geometry['assumptions'].append('Empty exterior buffer and six numerical OPEN faces; this is not evidence of real exterior/door connectivity.')
    import quality
    acceptance = quality.check(geometry)
    connection = stages['seats'].get('support_completion', {})
    if connection and not connection.get('quality_pass', False):
        acceptance['passed'] = False
        acceptance['status'] = 'failed'
        acceptance['errors'].append('One or more tabletops have no continuous floor support')
    record = {'schema': 'structured_ready_fds_v1', 'status': 'built' if acceptance['passed'] else 'geometry_rejected',
              'ready': False, 'source': {'path': str(source), 'sha256': digest, 'raw_points': cloud['original_point_count']},
              'prediction': identity, 'model': 'PointNeXt-S author S3DIS full checkpoint; local CPU operator bridge',
              'inference': inference, 'base': base, 'before': before, 'stages': rename_evidence(stages),
              'quality': acceptance, 'summary': summary(geometry, np), 'geometry': rename_evidence(geometry),
              'ground_truth_read': False, 'training_performed': False,
              'assumed_units': 'metres', 'assumed_up_axis': 'Z',
              'physical_scope': 'Runnable inert ambient geometry case; measured material/fire/ventilation inputs remain scenario-specific',
              'code_sha256': {name: sha(ROOT / 'code' / (name + '.py')) for name in ['build_fds', 'structure', 'outline_trim', 'cabinet', 'seats', 'backs', 'sofa', 'quality']},
              'elapsed_seconds': time.perf_counter() - start}
    if not acceptance['passed']:
        save(work / 'rejected.json', record)
        raise ValueError('Geometry rejected: ' + '; '.join(acceptance['errors'][:8]))
    out.parent.mkdir(parents=True, exist_ok=True)
    from fds_io import write_fds
    import elements
    export = write_fds(out, geometry, title='PointNeXt structured room and furniture', case=out.parent.name + '_model')
    elements.append_holes(out, geometry)
    text = out.read_text(encoding='ascii').replace('&TIME T_END=0. /', f'&TIME T_END={args.seconds:.6f} /')
    text = text.replace('! Geometry-only initialization: no fire, combustion, HVAC, or measured materials.',
                        '! Runnable inert ambient geometry case: no fire, combustion, HVAC, or measured materials.')
    out.write_text(text, encoding='ascii')
    record['export'] = {**export, 'sha256': sha(out), 'geometry_only': False, 't_end_seconds': args.seconds,
                        'external_open_faces': 6, 'geometry_initialization_only': False}
    cloud_copy = out.parent / 'cloud.ply'
    if cloud_copy.exists() and sha(cloud_copy) != digest:
        raise ValueError('Existing output cloud differs; choose a separate case folder')
    if not cloud_copy.exists():
        shutil.copyfile(source, cloud_copy)
    if sha(source) != digest or sha(prediction / 'labels.npz') != identity['prediction_labels_sha256']:
        raise RuntimeError('Immutable source/prediction changed')
    record['source']['display_copy'] = str(cloud_copy)
    save(out.with_suffix('.json'), record)
    print(json.dumps({'fds': str(out), 'quality': acceptance['status'], 'summary': record['summary']}, ensure_ascii=False), flush=True)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--prediction', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cell', type=float, default=.1)
    p.add_argument('--seconds', type=float, default=1.)
    p.add_argument('--stream-preview', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args()
    execute(args)


if __name__ == '__main__':
    main()

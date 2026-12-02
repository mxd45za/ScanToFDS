#!/usr/bin/env python3
"""One-pass CPU PointNeXt-S semantic segmentation of XYZRGB PLY.

One deterministic original representative per occupied voxel (4 cm by default) is forwarded
as a WHOLE ROOM. Every raw vertex receives its SAME-VOXEL prediction. This is
not the author's multi-voxel benchmark evaluation and is not per-raw-point
network inference.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOXEL_METRES = .04
PALETTE = {
    "ceiling": (0, 255, 0), "floor": (0, 0, 255), "wall": (0, 255, 255),
    "beam": (255, 255, 0), "column": (255, 0, 255), "window": (100, 100, 255),
    "door": (200, 200, 100), "table": (170, 120, 200), "chair": (255, 0, 0),
    "sofa": (200, 100, 100), "bookcase": (10, 200, 100), "board": (200, 200, 200),
    "clutter": (50, 50, 50),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, report):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def read_input(path, np):
    from plyfile import PlyData
    v = PlyData.read(str(path))["vertex"]
    required = ("x", "y", "z", "red", "green", "blue")
    if not set(required).issubset(v.data.dtype.names or ()):
        raise ValueError("Input must have XYZ and red/green/blue; labels are never read")
    xyz = np.column_stack([v[k] for k in required[:3]]).astype(np.float64)
    raw_colors = np.column_stack([v[k] for k in required[3:]])
    rgb = raw_colors.astype(np.float32)
    if not len(xyz) or not np.isfinite(xyz).all() or not np.isfinite(rgb).all():
        raise ValueError("Input is empty or nonfinite")
    if rgb.min() < 0 or rgb.max() > 255:
        raise ValueError("RGB must be in 0..255 or floating 0..1")
    scaled = np.issubdtype(raw_colors.dtype, np.floating) and rgb.max() <= 1
    if scaled:
        rgb *= 255
    return xyz, rgb, bool(scaled)


def voxel_representatives(xyz, np, voxel_metres=DEFAULT_VOXEL_METRES):
    # Author loads room XYZ as float32 BEFORE subtracting the room minimum.
    # Keep this order: at exact voxel boundaries cast/translate order matters.
    local = xyz.astype(np.float32)
    shift = local.min(axis=0)
    local = local - shift
    cell = np.floor(local / np.float32(voxel_metres)).astype(np.int64)
    _, representatives, inverse = np.unique(cell, axis=0, return_index=True, return_inverse=True)
    # Fixed input ordering matters because author's ball query takes first K
    # in input order. Shuffle once with a documented fixed seed, not GT.
    permutation = np.random.RandomState(0).permutation(len(representatives))
    inverse_permutation = np.empty(len(permutation), dtype=np.int64)
    inverse_permutation[permutation] = np.arange(len(permutation))
    return local, representatives[permutation], inverse_permutation[inverse], shift


def _forward_heartbeat(stop, start):
    while not stop.wait(10):
        elapsed = time.perf_counter() - start
        print(f"CPU 模型前向仍在进行，已用 {elapsed:.0f} 秒。", flush=True)


def _preview_points(emit, np, label, kind, xyz, rgb):
    try:
        from progress_snapshot import points_snapshot

        emit(label, points_snapshot(kind, xyz, np.broadcast_to(rgb, (len(xyz), 3))))
    except (OSError, ValueError, TypeError, IndexError, ImportError):
        pass


def _encoder_preview(model, data, first_world_point, emit, np):
    """Preview the first downsampling stage of the existing encoder."""
    encoder = model.encoder
    layer = next((stage for stage, stride in zip(encoder.encoder, encoder.strides) if stride > 1), None)
    if layer is None:
        return None
    input_count = data['pos'].shape[1]
    offset = first_world_point - data['pos'][0, 0].detach().numpy()

    def observe(_module, _inputs, output):
        try:
            xyz = output[0][0].detach().numpy()
            if len(xyz) < input_count:
                _preview_points(emit, np, '网络降采样', 'sampled', xyz + offset, (118, 210, 193))
        except (AttributeError, RuntimeError, TypeError, ValueError, IndexError):
            pass

    return layer.register_forward_hook(observe)


def run(args, report):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    cache = ROOT / ".cache"
    for key, sub in {"TORCH_HOME": "torch", "XDG_CACHE_HOME": "xdg", "TMPDIR": "tmp", "PYTHONPYCACHEPREFIX": "pycache"}.items():
        target = cache / sub
        target.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(target)
    sys.pycache_prefix = str(cache / "pycache")
    print("正在加载 CPU 推理依赖。", flush=True)
    import numpy as np
    import torch
    from plyfile import PlyData, PlyElement
    import pointnext_cpu as bridge

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    start = time.perf_counter()
    report["stage"] = "read_input"
    print(f"正在读取 PLY 坐标和颜色，进行 {args.voxel_m * 100:g} cm 体素采样。", flush=True)
    raw_xyz, rgb, colors_scaled = read_input(args.input, np)
    source_hash = sha256(args.input)
    local, representative, voxel_to_network, shift = voxel_representatives(raw_xyz, np, args.voxel_m)
    print(f"采样完成：原点云 {len(raw_xyz):,} 点，代表点 {len(representative):,} 个。", flush=True)
    emit = None
    if args.stream_preview:
        from progress_snapshot import emit_preview
        emit = emit_preview
        _preview_points(emit, np, '体素代表点', 'sampled', raw_xyz[representative], rgb[representative])
    print("正在校验 CPU 算子并加载 PointNeXt-S 权重。", flush=True)
    fixtures = bridge.operator_fixtures()
    report["stage"] = "strict_load"
    model, model_info = bridge.build_model(args.checkpoint)
    data = bridge.preprocess(local[representative], rgb[representative])
    observer = _encoder_preview(model, data, raw_xyz[representative[0]], emit, np) if emit else None
    forwarded = len(representative)
    report["stage"] = "cpu_forward"
    print(f"开始 CPU 模型前向，输入 {forwarded:,} 个代表点，使用 {args.threads} 线程。", flush=True)
    forward_start = time.perf_counter()
    stop = threading.Event()
    heartbeat = threading.Thread(target=_forward_heartbeat, args=(stop, forward_start), daemon=True)
    heartbeat.start()
    try:
        with torch.inference_mode():
            logits = model(data)
            if tuple(logits.shape) != (1, 13, forwarded) or not bool(torch.isfinite(logits).all()):
                raise RuntimeError(f"Nonfinite or invalid logits: {tuple(logits.shape)}")
            probabilities = logits.softmax(dim=1)
            confidence_t, label_t = probabilities.max(dim=1)
    finally:
        if observer is not None:
            observer.remove()
        stop.set()
        heartbeat.join()
    forward_seconds = time.perf_counter() - forward_start
    print(f"Forward complete: {forwarded:,} points, shape {tuple(logits.shape)}, {forward_seconds:.3f}s", flush=True)
    voxel_labels = label_t[0].numpy().astype(np.int16)
    if emit:
        try:
            from progress_snapshot import classified_points_snapshot

            emit('代表点分类总览', classified_points_snapshot(raw_xyz[representative], voxel_labels, bridge.CLASSES))
        except (OSError, ValueError, TypeError, IndexError, ImportError):
            pass
    voxel_confidence = confidence_t[0].numpy().astype(np.float32)
    report.update({
        "schema": "pointnext_s_cpu_one_voxel_pass_v1", "status": "complete",
        "stage": "complete", "cpu_pretrained_forward_performed": True, "gpu_inference_performed": False,
        "training_performed": False, "ground_truth_used": False, "fds_generated": False,
        "input": {"path": str(args.input), "sha256": source_hash, "point_count": len(raw_xyz), "properties_read": ["x", "y", "z", "red", "green", "blue"], "rgb_float01_scaled": colors_scaled},
        "implementation": model_info,
        "operator_fixtures": fixtures,
        "preprocessing": {"voxel_metres": args.voxel_m, "voxel_occupied": len(representative), "representative": "first original vertex per exact integer voxel; shuffled with numpy RandomState(0)",
            "room_minimum_subtracted": shift.tolist(), "alignment": "XY mean centered; Z minimum shifted to zero; metres assumed", "feature_channels": ["normalized_red", "normalized_green", "normalized_blue", "height_metres"],
            "color_mean": bridge.COLOR_MEAN, "color_std": bridge.COLOR_STD,
            "network_points_actually_forwarded": forwarded, "room_cropped": False, "multi_voxel_passes": 1,
            "official_benchmark_protocol_reproduced": False, "difference_from_author_evaluation": "Single deterministic representative per occupied voxel; no multi-voxel passes, no extra votes or augmentation. Exact voxel grouping replaces FNV hash ordering."},
        "execution": {"device": "cpu", "platform": sys.platform, "python": sys.executable,
                      "threads": args.threads, "torch": torch.__version__, "forward_seconds": forward_seconds,
                      "total_seconds": time.perf_counter() - start, "forward_shape": list(logits.shape), "finite": True},
        "result": {"class_names": bridge.CLASSES, "accuracy_measured": False, "instance_ids_produced": False, "confidence_definition": "maximum softmax score; uncalibrated",
            "limitations": ["13 S3DIS classes; no computer or monitor class", "Semantic segmentation only, no object instances or hidden-shape completion", "CPU CUDA numerical parity not established on this GPU-less machine", "Whole-room output coverage through voxel mapping is not direct network evaluation of every raw vertex", "Public benchmark accuracy does not establish input scene accuracy"]},
    })
    print(f"正在将分类映射回 {len(raw_xyz):,} 个原始点并保存结果。", flush=True)
    labels, confidence = voxel_labels[voxel_to_network], voxel_confidence[voxel_to_network]
    np.savez_compressed(args.out / "labels.npz", labels=labels, confidence=confidence,
        source_index=np.arange(len(raw_xyz), dtype=np.int64), class_names=np.asarray(bridge.CLASSES, dtype="U16"),
        voxel_representative_source_index=representative, raw_to_voxel_index=voxel_to_network,
        voxel_labels=voxel_labels, voxel_confidence=voxel_confidence)
    vertices = np.empty(len(raw_xyz), dtype=[("x", "f8"), ("y", "f8"), ("z", "f8"), ("red", "u1"), ("green", "u1"), ("blue", "u1"), ("prediction", "i2"), ("confidence", "f4")])
    colors = np.asarray([PALETTE[name] for name in bridge.CLASSES], dtype=np.uint8)[labels]
    for i, name in enumerate(("x", "y", "z")):
        vertices[name] = raw_xyz[:, i]
    for i, name in enumerate(("red", "green", "blue")):
        vertices[name] = colors[:, i]
    vertices["prediction"], vertices["confidence"] = labels, confidence
    PlyData([PlyElement.describe(vertices, "vertex")], text=False, byte_order="<").write(str(args.out / "predictions.ply"))
    representative_distances = np.linalg.norm(raw_xyz - raw_xyz[representative[voxel_to_network]], axis=1)
    report["alignment"] = {"prediction_row_i": "original PLY vertex i; unchanged original XYZ and order", "mapping": f"exact same {args.voxel_m * 100:g} cm integer voxel via stored raw_to_voxel_index; no nearest-neighbour search",
        "raw_vertices_assigned": len(labels), "raw_coverage_fraction": 1.0, "actual_network_vertices": len(representative), "mapped_other_raw_vertices": len(labels) - len(representative), "representative_distance_max_metres": float(representative_distances.max()), "voxel_diagonal_bound_metres": math.sqrt(3) * args.voxel_m}
    report["result"]["class_point_counts"] = {name: int((labels == i).sum()) for i, name in enumerate(bridge.CLASSES)}
    report["execution"]["total_seconds"] = time.perf_counter() - start
    report["adapter_sha256"] = {Path(__file__).name: sha256(__file__), "pointnext_cpu.py": sha256(ROOT / "code" / "pointnext_cpu.py")}
    report["output_sha256"] = {file.name: sha256(file) for file in args.out.iterdir() if file.is_file() and file.name != "report.json"}
    write_json(args.out / "report.json", report)
    print(f"Saved {args.out / 'report.json'}; status={report['status']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "model" / "next" / "model.pth")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--stream-preview", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--voxel-m", type=float, default=DEFAULT_VOXEL_METRES,
                        help="PointNeXt input voxel edge length in metres (default: 0.04)")
    args = parser.parse_args()
    args.input, args.out, args.checkpoint = args.input.resolve(), args.out.resolve(), args.checkpoint.resolve()
    cache = ROOT / ".cache" / "prediction"
    if args.out == cache or not args.out.is_relative_to(cache):
        parser.error("--out must be a subdirectory of .cache/prediction")
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a new empty output directory to preserve earlier results")
    if args.threads < 1:
        parser.error("Thread count must be positive")
    if not math.isfinite(args.voxel_m) or args.voxel_m <= 0:
        parser.error("--voxel-m must be positive and finite")
    args.out.mkdir(parents=True, exist_ok=True)
    report = {"status": "running", "started_utc": dt.datetime.now(dt.timezone.utc).isoformat()}
    try:
        run(args, report)
        return 0
    except Exception as exc:
        report.update({"status": "failed", "error": str(exc), "traceback": traceback.format_exc()})
        write_json(args.out / "report.json", report)
        print(report["traceback"], file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

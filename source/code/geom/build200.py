"""Neural predictions -> regularized structure/observed objects -> MESH+OBST.

Works with a prediction folder, not a room-name whitelist.  ScanNet200 and the
13-class comparison share the same structure and object fitting rules.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES13 = ("ceiling", "floor", "wall", "beam", "column", "window", "door",
           "table", "chair", "sofa", "bookcase", "board", "clutter")
# This is a compatibility grouping for the structural fitter, not a claim that
# the source model predicted a S3DIS class. Original 200 labels stay intact.
MAP13 = {
    "ceiling": 0, "floor": 1, "shower floor": 1,
    "wall": 2, "shower wall": 2, "closet wall": 2,
    "column": 4, "pillar": 4, "window": 5,
    "door": 6, "closet door": 6, "bathroom stall door": 6, "shower door": 6,
    "table": 7, "desk": 7, "coffee table": 7, "end table": 7, "dining table": 7,
    "counter": 7, "kitchen counter": 7, "bathroom counter": 7,
    "chair": 8, "office chair": 8, "armchair": 8, "sofa chair": 8,
    "folded chair": 8, "stool": 8, "seat": 8, "bench": 8,
    "couch": 9, "sofa": 9,
    "cabinet": 10, "kitchen cabinet": 10, "file cabinet": 10, "bathroom cabinet": 10,
    "bookshelf": 10, "shelf": 10, "wardrobe": 10, "closet": 10, "dresser": 10,
    "nightstand": 10, "bookcase": 10,
    "board": 11, "whiteboard": 11, "blackboard": 11, "bulletin board": 11,
}
DEVICE_CLASSES = {"monitor", "laptop", "computer tower"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _host_path(value):
    text = str(value)
    if os.name == "nt" and re.match(r"^/mnt/[a-z]/", text):
        return Path(text[5].upper() + ":/" + text[7:])
    win = PureWindowsPath(text)
    if os.name != "nt" and win.is_absolute() and win.drive:
        return Path("/mnt/" + win.drive[0].lower() + "/" + "/".join(win.parts[1:]))
    return Path(text)


def resolve_source(report, source_root=None):
    """Resolve a relocated original by exact content, without editing reports."""
    expected = report.get('input_sha256')
    if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
        raise ValueError('Prediction must record the original input SHA256')
    reported = _host_path(report.get('input', '')).resolve()
    if reported.is_file():
        if sha(reported) != expected:
            raise ValueError('Recorded input exists but differs from prediction content')
        return reported
    archive = Path(source_root or ROOT / 'origin_cloud').resolve()
    for path in sorted(archive.rglob('*.ply')):
        if sha(path) == expected:
            return path.resolve()
    raise FileNotFoundError('No original PLY matches the prediction input SHA256')


def semantic_mapping(class_names, labels, backend):
    names = [str(x).lower().strip() for x in class_names]
    if backend == "s3dis13":
        if tuple(names) != NAMES13:
            raise ValueError("s3dis13 comparison requires the exact original 13-class ordering")
        lookup = np.arange(13, dtype=np.int16)
    else:
        if len(names) != 200:
            raise ValueError("scannet200 requires all 200 original class names")
        from infer200 import config_values, MODEL
        if not (MODEL / "config.py").is_file():
            raise FileNotFoundError("The paired official ScanNet200 config is required to verify class order")
        expected = list(config_values(MODEL / "config.py")["CLASS_LABELS_200"])
        if names != expected:
            raise ValueError("NPZ class names do not match the paired official ScanNet200 config")
        lookup = np.array([MAP13.get(name, 12) for name in names], dtype=np.int16)
    count = np.bincount(labels, minlength=len(names))
    rows = []
    for i, name in enumerate(names):
        device = backend == "scannet200" and name in DEVICE_CLASSES
        rows.append({"source_index": i, "source_name": name, "source_points": int(count[i]),
            "adapter_id": int(lookup[i]), "adapter_name": NAMES13[int(lookup[i])],
            "mapping_kind": "identity" if backend == "s3dis13" else
                "device_retained_independently; compatibility_bucket_only" if device else
                "explicit_compatibility_group" if name in MAP13 else "unmodelled_compatibility_bucket",
            "independent_device_semantics": name if device else None})
    return lookup[labels], {"purpose": "Canonical 13-slot structural adapter only; original neural labels remain the object input",
        "source_backend": backend, "class_table": rows, "unmapped_adapter_bucket": "clutter=12, not an affirmative clutter prediction",
        "computer_classes_not_relabelled_as_s3dis_computers": True,
        "device_neural_point_counts": {name: int(count[names.index(name)]) if name in names else None for name in sorted(DEVICE_CLASSES)}}


def _preview(path, xyz, rgb, geometry, backend):
    """Reuse the established low-level renderer, with truthful new captions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from template_view import _draw, _axes, _bounds, COLORS
    from geometry import transform_points
    COLORS.update(cabinet="#8b6b4e")
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})
    boxes = geometry["boxes"]
    domain = np.asarray(geometry["domain"]).reshape(3, 2)
    floors = [b for b in boxes if b["kind"] == "floor"]
    frame = _bounds(floors) if floors else domain.copy()
    roof = min([b["xb"][4] for b in boxes if b["kind"] == "ceiling"], default=domain[2, 1])
    frame[2] = [domain[2, 0], max(roof, 1.8)]
    selected = np.random.default_rng(25326354).choice(len(xyz), min(100000, len(xyz)), replace=False)
    p = transform_points(xyz[selected], geometry["transform"])
    color = np.asarray(rgb[selected], float) / 255.
    cut = .18
    visible = ((p[:, 0] < frame[0, 1] - cut) & (p[:, 1] > frame[1, 0] + cut)
               & (p[:, 2] < roof - cut) & (p >= domain[:, 0]).all(1) & (p <= domain[:, 1]).all(1))
    shown = [b for b in boxes if b["kind"] != "ceiling" and not
             (b["kind"] == "wall" and (b["xb"][0] >= frame[0, 1] - cut or b["xb"][3] <= frame[1, 0] + cut))]
    objects = geometry.get("template_objects", [])
    priority = {"computer": 0, "chair": 1, "table": 2}
    targets = sorted(objects, key=lambda o: (priority.get(o["kind"], 3), -o.get("support_points", 0)))
    detail = [boxes[i] for i in targets[0]["box_indices"]] if targets else []
    limits = _bounds(detail) if detail else frame.copy()
    if detail:
        margin = np.maximum(np.diff(limits, axis=1).ravel() * .20, .18)
        limits[:, 0] -= margin
        limits[:, 1] += margin
    fig = plt.figure(figsize=(19, 10), facecolor="#f5f7f8")
    headers = ["原始 RGB · 仅作显示采样", "结构规整 + 神经语义对象候选", "候选局部 · 仅拟合有观测支持的部件"]
    for col in range(3):
        ax = fig.add_subplot(2, 3, col + 1, projection="3d")
        plan = fig.add_subplot(2, 3, col + 4)
        bounds = limits if col == 2 else frame
        _axes(ax, bounds)
        _axes(plan, bounds, plan=True)
        if col == 0:
            ax.scatter(*p[visible].T, c=color[visible], s=.7, linewidths=0, depthshade=False)
            plan.scatter(p[visible, 0], p[visible, 1], c=color[visible], s=.7, linewidths=0)
        elif col == 1:
            _draw(ax, shown)
            _draw(plan, shown, plan=True)
        elif detail:
            _draw(ax, detail, detail=True)
            _draw(plan, detail, plan=True, detail=True)
            ax.text2D(.02, .96, ", ".join(targets[0].get("semantic_class_counts", {})), transform=ax.transAxes, va="top", fontsize=9)
        else:
            ax.text2D(.5, .5, "没有足够语义 + 几何支持的对象\n未凭空添加", transform=ax.transAxes, ha="center")
        ax.set_title(headers[col], fontsize=12, pad=14)
    fig.suptitle(f"{backend} → 规则 FDS：{len(boxes)} 个 OBST，{len(objects)} 个对象候选", fontsize=19, y=.98)
    device_note = ("电脑由独立 monitor / laptop / computer tower 神经语义支持，不要求靠近桌面；没有深色识别规则。"
                   if backend == "scannet200" else "13 类模型没有电脑类别；本对照未用颜色 / 几何规则补出电脑。")
    fig.text(.5, .035, device_note + "\n前两列共享显示裁切；顶面及近侧外墙仅在图中隐藏。候选和简化外形不等于识别已证实。",
             ha="center", fontsize=10, linespacing=1.6)
    fig.subplots_adjust(left=.04, right=.98, top=.90, bottom=.14, wspace=.24, hspace=.20)
    fig.savefig(path, dpi=145, facecolor=fig.get_facecolor())
    plt.close(fig)
    return {"display_cutaway_only": True, "sampled_points": len(selected), "visible_points": int(visible.sum()),
            "full_obst_count": len(boxes), "visible_obst_count": len(shown)}


def build(prediction_dir, out, cell=.1, source_backend="scannet200", check=True, chid=None):
    from geometry import build_geometry, _box_metrics
    from structure import regularize_structure
    from objects200 import fit_objects, STRUCTURE
    from fds_io import write_fds, validate_fds
    if source_backend not in {"scannet200", "s3dis13"}:
        raise ValueError("source_backend must be scannet200 or s3dis13")
    prediction_dir, out = Path(prediction_dir).resolve(), Path(out).resolve()
    if any(out.is_relative_to((ROOT / name).resolve()) for name in ["origin_cloud", "model", "env"]):
        raise ValueError("Choose a separate output directory; source/model/environment folders are protected")
    if out == prediction_dir:
        raise ValueError("Geometry output must be separate from neural predictions")
    started = time.perf_counter()
    report_file, npz_file = prediction_dir / "report.json", prediction_dir / "pred.npz"
    report = json.loads(report_file.read_text(encoding="utf-8-sig"))
    revoked_file = ROOT / "model/fit/revoked.json"
    if revoked_file.is_file():
        revoked = json.loads(revoked_file.read_text(encoding="utf-8"))
        if report.get("checkpoint_sha256") in {item["sha256"] for item in revoked.get("checkpoints", [])}:
            raise ValueError("This prediction uses a withdrawn checkpoint; start from a current valid neural prediction")
    with np.load(npz_file, allow_pickle=False) as data:
        xyz, rgb, normal = data["xyz"], data["rgb"], data["normal"]
        labels, confidence, names = data["label"], data["confidence"], data["class_names"].tolist()
    if xyz.shape != rgb.shape or xyz.shape != normal.shape or labels.shape != (len(xyz),) or confidence.shape != labels.shape:
        raise ValueError("Prediction array shape mismatch")
    if not np.issubdtype(labels.dtype, np.integer) or labels.min() < 0 or labels.max() >= len(names):
        raise ValueError("Expected consecutive source class indices, not sparse dataset IDs")
    if not np.isfinite(xyz).all() or not np.isfinite(normal).all() or not np.isfinite(confidence).all():
        raise ValueError("Nonfinite geometry, normals or confidence")
    canonical, mapping = semantic_mapping(names, labels, source_backend)
    source = resolve_source(report)
    source_hash = sha(source) if source.is_file() else None
    if source_hash is not None and source_hash != report.get("input_sha256"):
        raise ValueError("Original input hash differs from prediction report")
    print(f"Building {source_backend}: {len(xyz):,} points, {cell:g} m cells", flush=True)
    base = build_geometry(xyz, canonical, confidence, normal, cell=cell)
    before = Counter(box["kind"] for box in base["boxes"])
    geometry = regularize_structure(base, xyz, canonical, confidence, normal)
    # The structure module preserves old coarse furniture; remove it so both
    # backends use the SAME new observed-object fitter, without old templates.
    geometry["boxes"] = [b for b in geometry["boxes"] if b.get("kind") in STRUCTURE]
    geometry["template_objects"] = []
    replacement = fit_objects(geometry, xyz, rgb, labels, confidence, normal, names, source_backend)
    offset = len(geometry["boxes"])
    geometry["boxes"].extend(replacement["boxes"])
    for obj in replacement["objects"]:
        obj["box_indices"] = [i + offset for i in obj["box_indices"]]
    geometry["template_objects"] = replacement["objects"]
    geometry.setdefault("metrics", {}).update(_box_metrics(geometry["boxes"], cell))
    geometry["metrics"]["objects200"] = replacement["metrics"]
    geometry.setdefault("assumptions", []).extend(replacement["assumptions"])
    geometry["source_backend"] = source_backend
    out.mkdir(parents=True, exist_ok=True)
    case = str(chid or out.name)
    exported = write_fds(out / "model.fds", geometry, title="Conservative neural semantics and regularized structured geometry", case=case)
    validation = validate_fds(out / "model.fds", ROOT / "log/fds" / source_backend / exported["chid"]) if check else {"success": None, "status": "not_run", "geometry_only": True}
    display = _preview(out / "preview.png", xyz, rgb, geometry, source_backend)
    if source_hash is not None and sha(source) != source_hash:
        raise RuntimeError("Original point cloud changed while building")
    result = {"schema": "neural_semantics_to_structured_fds_v2", "source_backend": source_backend,
        "prediction_dir": str(prediction_dir), "prediction_report_sha256": sha(report_file),
        "source": str(source), "input_sha256": report.get("input_sha256"), "point_count": len(xyz),
        "model_checkpoint_sha256": report.get("checkpoint_sha256"), "neural_model": report.get("model"),
        "neural_training": report.get("fine_tune"), "semantic_mapping_13": mapping,
        "geometry": geometry, "before_regularization_counts": dict(before),
        "after_regularization_counts": dict(Counter(b["kind"] for b in geometry["boxes"])),
        "export": exported, "validation": validation, "display": display,
        "ground_truth_or_review_ROIs_used_for_geometry": False,
        "original_unchanged": True if source_hash else None,
        "elapsed_s": time.perf_counter() - started,
        "scope": "Candidate geometry and FDS initialization only; no dense semantic/instance GT or fire-physics validation"}
    (out / "geometry.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    devices = mapping["device_neural_point_counts"]
    lines = [f"输入后端：{source_backend}；点数 {len(xyz):,}；计算网格 {cell:g} m。",
        f"初始构件：{dict(before)}。", f"最终 OBST：{result['after_regularization_counts']}。",
        f"对象候选：{replacement['metrics']['accepted_objects_by_kind']}；部件 {len(replacement['boxes'])} 个。",
        f"独立电脑神经类别原始点数：{devices}。",
        "200→13 只作结构算法的兼容分组；原始 200 类仍独立用于对象拟合。" if source_backend == "scannet200" else
        "本模型只有 13 类，不支持独立电脑语义，本对照没有用深色规则补出电脑。",
        "桌椅需要观测水平面及观测落地支撑；高空悬浮柜块、弱语义组件和冲突组件被保守拒绝。",
        "保守拒绝也可能漏掉真实物体；块数减少不代表语义准确率提高。",
        "候选不是人工真值；没有读取 A/B/C 位置、review ROI 或逐点人工标注。",
        f"FDS 初始化：{validation.get('success')}；只验证解析和几何导入，没有火源、材料热物性或火灾物理验证。",
        "配置仅使用 MESH 和网格对齐的 OBST；未使用 STL、GEOM 或 cut-cell。",
        "完整映射、候选证据、剔除原因和结构保留统计见 geometry.json。"]
    (out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {out}: {len(geometry['boxes'])} OBST; validation={validation.get('success')}", flush=True)
    if check and not validation.get("success"):
        raise RuntimeError("FDS initialization/coordinate verification failed; inspect geometry.json validation")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cell", type=float, default=.1)
    parser.add_argument("--source-backend", choices=["scannet200", "s3dis13"], default="scannet200")
    parser.add_argument("--no-check", action="store_true")
    parser.add_argument("--chid")
    args = parser.parse_args()
    build(args.prediction_dir, args.out, args.cell, args.source_backend, not args.no_check, args.chid)


if __name__ == "__main__":
    main()

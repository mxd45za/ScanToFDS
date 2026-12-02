"""Inference-only CPU bridge for the author's PointNeXt-S S3DIS model.

The original OpenPoints encoder, decoder, head, convolutions and batch norms
are loaded from unchanged pinned source files. Only CUDA geometry operators
and import/build plumbing are supplied here. No learned parameter is replaced.
CPU/CUDA bitwise equivalence has NOT been established on this GPU-less host.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import sys
import types

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "code" / "pointnext"
# Released S3DIS npy/checkpoint indices follow the collection class_names.txt
# and the author's actual class2color/cmap indexing. S3DIS.classes in the
# upstream loader has conflicting display names for indices 7 through 10.
CLASSES = ("ceiling", "floor", "wall", "beam", "column", "window", "door",
           "table", "chair", "sofa", "bookcase", "board", "clutter")
COLOR_MEAN = (0.5136457, 0.49523646, 0.44921124)
COLOR_STD = (0.18308958, 0.18415008, 0.19252081)
PORT_CHANGES = (
    "Original source files remain byte-identical to recorded author revisions.",
    "Private registry/build shim avoids importing unrelated CUDA model families.",
    "Unused sklearn FactorAnalysis and easydict imports are omitted in memory; an attribute dict replaces EasyDict.",
    "Unused distutils.command.build import is omitted in memory for Python 3.12.",
    "FPS starts at index 0, preserves the CUDA binary-reduction tree's bit-reversed thread tie priority; geometry uses float32 direct squared differences.",
    "Ball query selects first K points in INPUT ORDER with squared distance strictly below radius squared, and fills with first valid point.",
    "Grouping uses torch.gather; three-NN uses stable distance/index ordering and Euclidean inverse-distance interpolation with 1e-8 epsilon.",
    "No architecture, channel, layer, weight, batch-norm statistic, radius or point-count parameter is altered.",
    "Inference only; no GPU numerical parity claim and no training/backward validation.",
)


class AttrDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    __setattr__ = dict.__setitem__


def attr(value):
    if isinstance(value, dict):
        return AttrDict({k: attr(v) for k, v in value.items()})
    if isinstance(value, list):
        return [attr(v) for v in value]
    return value


def squared_distances(query, support):
    delta = query[:, :, None, :] - support[:, None, :, :]
    return delta[..., 0] * delta[..., 0] + delta[..., 1] * delta[..., 1] + delta[..., 2] * delta[..., 2]


@torch.no_grad()
def furthest_point_sample(xyz, npoint):
    if xyz.device.type != "cpu" or xyz.dtype != torch.float32:
        raise ValueError("This inference bridge requires CPU float32 XYZ")
    b, n, _ = xyz.shape
    if not 0 < npoint <= n:
        raise ValueError(f"Invalid FPS count {npoint} for {n} points")
    out = torch.zeros((b, npoint), dtype=torch.long)
    distance = torch.full((b, n), 1e10, dtype=xyz.dtype)
    old = torch.zeros(b, dtype=torch.long)
    batches = torch.arange(b)
    # Author CUDA reduction keeps its left subtree on ties. As it combines
    # tid with tid+threads/2 then threads/4, ... its thread tie priority is
    # BIT REVERSED, not ascending. Within a thread the first maximum wins.
    threads = min(1024, 2 ** int(math.floor(math.log2(n))))
    thread_id = torch.arange(n) % threads
    bit_reversed = torch.zeros(n, dtype=torch.long)
    for bit in range(int(math.log2(threads))):
        bit_reversed = (bit_reversed << 1) | ((thread_id >> bit) & 1)
    order = torch.argsort(bit_reversed, stable=True)
    for j in range(1, npoint):
        d = xyz - xyz[batches, old, :].unsqueeze(1)
        d2 = d[..., 0] * d[..., 0] + d[..., 1] * d[..., 1] + d[..., 2] * d[..., 2]
        distance = torch.minimum(distance, d2)
        old = order[distance[:, order].argmax(dim=1)]
        out[:, j] = old
    return out


def grouping_operation(features, idx):
    b, c, _ = features.shape
    return torch.gather(features, 2, idx.long().reshape(b, 1, -1).expand(-1, c, -1)).reshape(b, c, *idx.shape[1:])


@torch.no_grad()
def ball_query(radius, nsample, support, query, chunk=128):
    b, n, _ = support.shape
    result = []
    ids = torch.arange(n).reshape(1, 1, n)
    radius32 = torch.tensor(radius, dtype=support.dtype, device=support.device)
    radius_squared = radius32 * radius32
    for start in range(0, query.shape[1], chunk):
        dist = squared_distances(query[:, start:start + chunk], support)
        valid_ids = torch.where(dist < radius_squared, ids, n)
        selected = torch.topk(valid_ids, min(nsample, n), dim=-1, largest=False, sorted=True).values
        first = selected[..., :1]
        first = torch.where(first == n, 0, first)
        selected = torch.where(selected == n, first, selected)
        if nsample > n:
            selected = torch.cat((selected, first.expand(-1, -1, nsample - n)), dim=-1)
        result.append(selected)
    return torch.cat(result, dim=1)


class QueryAndGroup(torch.nn.Module):
    def __init__(self, radius, nsample, relative_xyz=True, normalize_dp=False, **kwargs):
        super().__init__()
        self.radius, self.nsample = radius, nsample
        self.relative_xyz, self.normalize_dp = relative_xyz, normalize_dp
        if any(kwargs.values()):
            raise ValueError(f"Unsupported nondefault group settings: {kwargs}")

    def forward(self, query_xyz, support_xyz, features=None):
        idx = ball_query(self.radius, self.nsample, support_xyz, query_xyz)
        dp = grouping_operation(support_xyz.transpose(1, 2), idx)
        if self.relative_xyz:
            dp = dp - query_xyz.transpose(1, 2).unsqueeze(-1)
            if self.normalize_dp:
                dp = dp / self.radius
        return dp, grouping_operation(features, idx) if features is not None else None


class GroupAll(torch.nn.Module):
    def forward(self, query, support, features=None):
        return support.transpose(1, 2).unsqueeze(2), features.unsqueeze(2) if features is not None else None


def create_grouper(args):
    options = copy.deepcopy(args)
    method = options.pop("NAME", "ballquery")
    radius, nsample = options.pop("radius", 0.1), options.pop("nsample", 20)
    if nsample is None:
        return GroupAll()
    if method != "ballquery":
        raise ValueError(f"Only the released model's ballquery is supported: {method}")
    return QueryAndGroup(radius, nsample, **options)


def get_aggregation_feautres(p, dp, f, fj, feature_type="dp_fj"):
    if feature_type != "dp_fj":
        raise ValueError(f"Only released dp_fj aggregation is supported: {feature_type}")
    return torch.cat((dp, fj), dim=1)


def three_interpolation(unknown, known, features, chunk=256):
    chunks = []
    m = known.shape[1]
    for start in range(0, unknown.shape[1], chunk):
        d2 = squared_distances(unknown[:, start:start + chunk], known)
        idx = torch.argsort(d2, dim=-1, stable=True)[..., :min(3, m)]
        distances = torch.gather(d2, -1, idx).sqrt()
        if m < 3:
            shape = (*idx.shape[:-1], 3 - m)
            idx = torch.cat((idx, torch.zeros(shape, dtype=torch.long)), dim=-1)
            distances = torch.cat((distances, torch.full(shape, float("inf"))), dim=-1)
        reciprocal = 1.0 / (distances + 1e-8)
        weights = reciprocal / reciprocal.sum(dim=-1, keepdim=True)
        chunks.append((grouping_operation(features, idx) * weights.unsqueeze(1)).sum(dim=-1))
    return torch.cat(chunks, dim=-1)


class Registry:
    def __init__(self):
        self.classes = {}

    def register_module(self):
        def register(cls):
            self.classes[cls.__name__] = cls
            return cls
        return register

    def build(self, cfg):
        options = copy.deepcopy(cfg)
        name = options.pop("NAME")
        return self.classes[name](**options)


def verify_sources():
    manifest = json.loads((ROOT / "model" / "next" / "source.json").read_text(encoding="utf-8"))
    for item in manifest["files"]:
        file = ROOT / item["path"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != item["sha256"]:
            raise RuntimeError(f"Author source hash mismatch: {file}")
    return manifest


def build_model(checkpoint=None):
    import yaml

    manifest = verify_sources()
    checkpoint = Path(checkpoint or ROOT / "model" / "next" / "model.pth")
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != manifest["checkpoint"]["sha256"]:
        raise RuntimeError("Author checkpoint hash mismatch")
    namespace = "_pointnext_author_cpu"
    for suffix in ("", ".models", ".models.layers", ".models.backbone", ".models.segmentation"):
        module = types.ModuleType(namespace + suffix)
        module.__path__ = []
        sys.modules[module.__name__] = module
    registry = Registry()
    build = types.ModuleType(namespace + ".models.build")
    build.MODELS = registry
    build.build_model_from_cfg = registry.build
    sys.modules[build.__name__] = build
    utils = types.ModuleType(namespace + ".utils")
    utils.get_missing_parameters_message = utils.get_unexpected_parameters_message = str
    sys.modules[utils.__name__] = utils

    def load(suffix, relative, replacements=(), globals_extra=None):
        module = types.ModuleType(namespace + suffix)
        module.__file__ = str(SOURCE / relative)
        module.__package__ = module.__name__.rpartition(".")[0]
        if globals_extra:
            module.__dict__.update(globals_extra)
        sys.modules[module.__name__] = module
        text = Path(module.__file__).read_text(encoding="utf-8")
        for before, after in replacements:
            expected_count = 2 if before == "from easydict import EasyDict as edict\n" else 1
            if text.count(before) != expected_count:
                raise RuntimeError(f"Unexpected pinned import text in {relative}: {before}")
            text = text.replace(before, after)
        exec(compile(text, module.__file__, "exec"), module.__dict__)
        return module

    activation = load(".models.layers.activation", "models/layers/activation.py")
    norm = load(".models.layers.norm", "models/layers/norm.py", (
        ("from sklearn.decomposition import FactorAnalysis\n", ""),
        ("from easydict import EasyDict as edict\n", ""),
    ), {"edict": AttrDict})
    conv = load(".models.layers.conv", "models/layers/conv.py", (
        ("from distutils.command.build import build\n", ""),
    ))
    layers = sys.modules[namespace + ".models.layers"]
    for name in ("create_convblock1d", "create_convblock2d", "create_linearblock"):
        setattr(layers, name, getattr(conv, name))
    layers.create_act = activation.create_act
    layers.CHANNEL_MAP = {"dp_fj": lambda channels: channels + 3}
    for name in ("create_grouper", "furthest_point_sample", "three_interpolation", "get_aggregation_feautres"):
        setattr(layers, name, globals()[name])
    layers.random_sample = lambda xyz, count: torch.randint(0, xyz.shape[1], (xyz.shape[0], count), device=xyz.device)
    load(".models.backbone.pointnext", "models/backbone/pointnext.py")
    load(".models.segmentation.base_seg", "models/segmentation/base_seg.py")
    config = attr(yaml.safe_load((SOURCE / "cfgs/s3dis/pointnext-s.yaml").read_text(encoding="utf-8")))
    model = registry.build(config.model).cpu().eval()
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    status = model.load_state_dict(raw["model"], strict=True)
    report = {
        "model": "PointNeXt-S S3DIS Area5",
        "state_keys": len(raw["model"]), "missing_keys": list(status.missing_keys),
        "unexpected_keys": list(status.unexpected_keys),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "epoch": int(raw["epoch"]), "best_val": raw["best_val"],
        "checkpoint_sha256": manifest["checkpoint"]["sha256"],
        "official_revision": manifest["official_revision"],
        "openpoints_revision": manifest["openpoints_revision"],
        "port_changes": PORT_CHANGES, "class_names": CLASSES,
    }
    return model, report


def preprocess(xyz, rgb):
    """Author evaluation transforms: XYZAlign, ChromaticNormalize, RGB+height."""
    positions = torch.as_tensor(xyz, dtype=torch.float32).clone()
    positions -= positions.mean(dim=0, keepdim=True)
    positions[:, 2] -= positions[:, 2].min()
    colors = torch.as_tensor(rgb, dtype=torch.float32).clone()
    if colors.max() > 1:
        colors /= 255.0
    colors = (colors - torch.tensor(COLOR_MEAN)) / torch.tensor(COLOR_STD)
    # Dataset supplies heights from aligned room coordinates (z - global zmin),
    # not normalized z. For a complete room this equals XYZAlign's z.
    heights = positions[:, 2:3]
    features = torch.cat((colors, heights), dim=1)
    return {"pos": positions.unsqueeze(0), "x": features.T.unsqueeze(0)}


def operator_fixtures():
    """Check CPU kernels against scalar translations of author CUDA formulas."""
    xyz = torch.tensor([[[0., 0, 0], [1., 0, 0], [-1., 0, 0], [0., 1, 0], [0., -1, 0], [2., 0, 0], [2., 0, 0]]])
    # Independent scalar simulation of the CUDA thread-local search and
    # actual binary reduction tree, including exact-distance ties.
    distance = [1e10] * 7
    old = 0
    expected = [0]
    for _ in range(5):
        for k in range(7):
            distance[k] = min(distance[k], float(((xyz[0, k] - xyz[0, old]) ** 2).sum()))
        per_thread = [max(range(t, 7, 4), key=lambda k: distance[k]) for t in range(4)]
        stride = 2
        while stride:
            for t in range(stride):
                left, right = per_thread[t], per_thread[t + stride]
                if distance[right] > distance[left]:
                    per_thread[t] = right
            stride //= 2
        old = per_thread[0]
        expected.append(old)
    assert furthest_point_sample(xyz, 6).tolist()[0] == expected
    tied = torch.tensor([[[0., 0, 0], [1., 0, 0], [-1., 0, 0], [0., 0, 0], [0., 0, 0], [0., 0, 0], [0., 0, 0]]])
    assert furthest_point_sample(tied, 2).tolist() == [[0, 2]]
    support = torch.tensor([[[0., 0, 0], [.09, 0, 0], [.01, 0, 0], [.1, 0, 0]]])
    assert ball_query(.1, 4, support, support[:, :1]).tolist() == [[[0, 1, 2, 0]]]
    near_boundary = torch.tensor([[[0., 0, 0], [.06, .08, 0.]]])
    assert ball_query(.1, 2, near_boundary, near_boundary[:, :1]).tolist() == [[[0, 1]]]
    assert ball_query(.001, 3, support, torch.tensor([[[3., 3., 3.]]])).tolist() == [[[0, 0, 0]]]
    feature = torch.tensor([[[10., 20., 30., 40.]]])
    assert grouping_operation(feature, torch.tensor([[[2, 1, 0]]])).tolist() == [[[[30., 20., 10.]]]]
    known = torch.tensor([[[0., 0, 0], [1., 0, 0], [3., 0, 0]]])
    values = torch.tensor([[[2., 4., 8.]]])
    interpolated = three_interpolation(torch.tensor([[[.5, 0, 0]]]), known, values)
    reciprocal = torch.tensor([1 / (.5 + 1e-8), 1 / (.5 + 1e-8), 1 / (2.5 + 1e-8)])
    expected_value = (reciprocal * values[0, 0]).sum() / reciprocal.sum()
    assert torch.allclose(interpolated.squeeze(), expected_value)
    assert torch.allclose(three_interpolation(known[:, :1], known[:, :1], values[:, :, :1]), values[:, :, :1])
    raw = torch.tensor([[10., 20., 2.], [12., 22., 5.]])
    data = preprocess(raw, torch.tensor([[255., 0., 0.], [0., 255., 0.]]))
    assert torch.equal(data["pos"][0, :, 2], torch.tensor([0., 3.]))
    assert torch.equal(data["x"][0, 3], torch.tensor([0., 3.]))
    assert torch.allclose(data["x"][0, :3, 0], (torch.tensor([1., 0., 0.]) - torch.tensor(COLOR_MEAN)) / torch.tensor(COLOR_STD))
    return {"passed": 9, "scope": "FPS scalar reduction tree; FPS exact tie counterexample; ball input-order/boundary/padding; float32 radius-square diagonal boundary; empty ball; grouping; interpolation; singleton; preprocessing", "gpu_parity_tested": False}

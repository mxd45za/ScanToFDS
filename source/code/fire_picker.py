"""Offline 3-D selection of a gas cell above a Cartesian FDS obstruction."""
from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import secrets
import threading
import webbrowser

from localization import display_payload, display_text, localized, page

try:
    from . import materials, thermal
except ImportError:
    import materials
    import thermal


@dataclass(frozen=True)
class Mesh:
    id: str
    xb: tuple
    ijk: tuple

    def spacing(self, axis):
        return (self.xb[2 * axis + 1] - self.xb[2 * axis]) / self.ijk[axis]

    def edge(self, axis, index):
        return round(self.xb[2 * axis] + index * self.spacing(axis), 12) or 0.0

    def snap(self, box):
        indices = []
        for axis in range(3):
            start = self.xb[2 * axis]
            step = self.spacing(axis)
            for coord in box[2 * axis:2 * axis + 2]:
                index = max(0, min(self.ijk[axis], math.floor((coord - start) / step + .5)))
                indices.append(index)
        return tuple(indices)

    def print_bounds(self, indices):
        return [self.edge(i // 2, index) for i, index in enumerate(indices)]


@dataclass(frozen=True)
class Box:
    id: str
    kind: str
    rgb: tuple
    ijxb: tuple
    mesh: int


def _finite(value):
    try:
        return type(value) in (float, int) and math.isfinite(value)
    except OverflowError:
        return False


def _fire_settings(values):
    power = values.get("power_kw")
    duration = values.get("duration_s")
    if not _finite(power) or power <= 0:
        raise ValueError("火源功率必须为大于零的有限数值（kW）。")
    if not _finite(duration) or duration <= 0:
        raise ValueError("供火时长必须为大于零的有限数值（s）。")
    return {"power_kw": power, "duration_s": duration}


def _bounds(record):
    result = tuple(thermal._get(record, "XB"))
    if (len(result) != 6 or not all(map(_finite, result)) or
            any(result[i] > result[i + 1] for i in (0, 2, 4))):
        raise ValueError("火源预览要求 OBST、HOLE 和 MESH 使用有效的 XB。")
    return result


def _intersection(box, cut):
    return tuple((max if i % 2 == 0 else min)(a, b) for i, (a, b) in enumerate(zip(box, cut)))


def _subtract(box, hole):
    """Split a box around a HOLE, including a HOLE cutting a thin panel."""
    overlap = _intersection(box, hole)
    axes = (0, 2, 4)
    if any(overlap[i] > overlap[i + 1] or
           (overlap[i] == overlap[i + 1] and box[i] != box[i + 1]) for i in axes):
        return [box]
    pieces = []
    remaining = list(box)
    for i in axes:
        if remaining[i] < overlap[i]:
            piece = remaining.copy()
            piece[i + 1] = overlap[i]
            pieces.append(tuple(piece))
            remaining[i] = overlap[i]
        if remaining[i + 1] > overlap[i + 1]:
            piece = remaining.copy()
            piece[i] = overlap[i + 1]
            pieces.append(tuple(piece))
            remaining[i + 1] = overlap[i + 1]
    return pieces


def _record_rows(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    for name, _, _, block in materials._records(text):
        if name in {"GEOM", "MULT", "TRNX", "TRNY", "TRNZ"}:
            raise ValueError("火源预览支持固定的均匀直角网格和 OBST/HOLE。")
        if name in {"MESH", "OBST", "HOLE"}:
            yield {"name": name, "fields": thermal._fields(block)}


class Scene:
    def __init__(self, path):
        self.meshes = []
        self.boxes = []
        obstacles = []
        holes = []
        for record in _record_rows(path):
            kind = record["name"]
            fields = record["fields"]
            unsupported = {"MULT_ID", "DEVC_ID", "CTRL_ID", "CYLINDRICAL"}
            if unsupported.intersection(fields) or thermal._one(record, "THICKEN", False):
                raise ValueError("火源预览支持静态的均匀直角网格和固定物体。")
            xb = _bounds(record)
            identity = thermal._one(record, "ID")
            if kind == "MESH":
                ijk = thermal._get(record, "IJK")
                if (len(ijk) != 3 or not all(_finite(v) and int(v) == v and v >= 1 for v in ijk)
                        or any(xb[i] == xb[i + 1] for i in (0, 2, 4))):
                    raise ValueError("火源预览要求 MESH 使用有效的 IJK 及 XB。")
                self.meshes.append(Mesh(identity or str(len(self.meshes) + 1), xb, tuple(map(int, ijk))))
            elif kind == "HOLE":
                holes.append(xb)
            else:
                rgb = thermal._get(record, "RGB")
                if len(rgb) != 3 or not all(_finite(v) and 0 <= v <= 255 for v in rgb):
                    rgb = [145, 157, 172]
                obstacles.append((identity or f"OBST {len(obstacles) + 1}", xb, tuple(rgb),
                                  thermal._one(record, "PERMIT_HOLE", True)))
        if not self.meshes or not obstacles:
            raise ValueError("模型需要至少一个网格和一个物体才能点选火源。")
        for mesh_index, mesh in enumerate(self.meshes):
            snapped_holes = [(hole, mesh.snap(hole)) for hole in holes]
            for identity, bounds, rgb, permit in obstacles:
                clipped = _intersection(bounds, mesh.xb)
                lengths = [clipped[i + 1] - clipped[i] for i in (0, 2, 4)]
                if min(lengths) < -1e-9 or sum(value > 1e-9 for value in lengths) < 2:
                    continue
                indices = mesh.snap(clipped)
                if sum(indices[i + 1] > indices[i] for i in (0, 2, 4)) < 2:
                    continue
                pieces = [indices]
                if permit:
                    for raw_hole, hole in snapped_holes:
                        if all(bounds[i] < raw_hole[i + 1] and bounds[i + 1] > raw_hole[i] for i in (0, 2, 4)):
                            pieces = [piece for previous in pieces for piece in _subtract(previous, hole)]
                kind = identity.lower().split("_")[0]
                self.boxes.extend(Box(identity, kind, rgb, piece, mesh_index) for piece in pieces)
        if not self.boxes:
            raise ValueError("网格内没有可预览的物体。")

    def payload(self, settings):
        return {"boxes": [{"id": b.id, "kind": b.kind, "rgb": b.rgb,
                           "xb": self.meshes[b.mesh].print_bounds(b.ijxb)} for b in self.boxes],
                "settings": settings or {}}

    def patch(self, xyz, support_id=None):
        if (not isinstance(xyz, (tuple, list)) or len(xyz) != 3
                or not all(map(_finite, xyz))):
            raise ValueError("点火位置需要三个有限坐标（m）。")
        x, y, z = xyz
        # The preview is ray-cast against snapped obstruction faces. The server
        # recomputes the gas cell and checks occupancy before accepting it.
        tolerance = 1e-7
        for mesh_index, mesh in enumerate(self.meshes):
            if not (mesh.xb[0] - tolerance <= x <= mesh.xb[1] + tolerance
                    and mesh.xb[2] - tolerance <= y <= mesh.xb[3] + tolerance):
                continue
            ij = [min(max(0, math.floor((coord - mesh.xb[2 * axis]) / mesh.spacing(axis) + 1e-9)),
                      mesh.ijk[axis] - 1) for axis, coord in enumerate((x, y))]
            i, j = ij
            k = round((z - mesh.xb[4]) / mesh.spacing(2))
            if not 0 <= k < mesh.ijk[2] or abs(mesh.edge(2, k) - z) > tolerance:
                continue
            column = [b for b in self.boxes if b.mesh == mesh_index and
                      b.ijxb[0] <= i < b.ijxb[1] and b.ijxb[2] <= j < b.ijxb[3]]
            if any(b.ijxb[4] <= k < b.ijxb[5] for b in column):
                continue
            support = next((b for b in column if b.ijxb[5] == k
                            and (support_id is None or b.id == support_id)), None)
            if support is None:
                continue
            gas = mesh.print_bounds((i, i + 1, j, j + 1, k, k + 1))
            patch = [*gas[:4], gas[4], gas[4]]
            cx, cy, cz = (round((gas[t] + gas[t + 1]) / 2, 12) for t in (0, 2, 4))
            next_solid = min((b.ijxb[4] for b in column if b.ijxb[4] > k), default=mesh.ijk[2])
            return {"xb": patch, "xyz": [cx, cy, gas[4]], "support_id": support.id,
                    "mesh_id": mesh.id, "area_m2": round((gas[1] - gas[0]) * (gas[3] - gas[2]), 12),
                    "gas_xb": gas, "gas_xyz": [cx, cy, cz],
                    "gas_clearance_m": round(mesh.edge(2, next_solid) - gas[4], 12)}
        raise ValueError("这里的上方没有可用气体网格。请在地面或物体的水平顶面重新点选。")


def select_patch(fds_path, xyz):
    """Resolve a +Z face and the adjacent gas cell for an exact FDS deck."""
    return Scene(fds_path).patch(xyz)


def pick_fire(fds_path, *, settings=None, dialog_host=None):
    """Return the confirmed patch and optional edited fire settings, or None."""
    if settings is not None:
        settings = _fire_settings(settings)
    scene = Scene(fds_path)
    selected = None

    def select(body):
        nonlocal selected
        selected = None
        selected = scene.patch(body.get("xyz"), body.get("support_id"))
        return selected

    def confirm(body):
        if selected is None or body.get("gas_xyz") != selected["gas_xyz"]:
            raise ValueError("请先点选并确认显示的位置。")
        confirmed_settings = _fire_settings(body) if settings is not None else {}
        return dict(selected, **confirmed_settings)

    return _local_dialog("选择点火位置并确认", scene.payload(settings),
                         {"select": select, "confirm": confirm}, 4096, dialog_host=dialog_host)


REVIEW_ISSUE_REASONS = {
    "class": "物体类别不对", "size": "尺寸或形状不对", "angle": "朝向不对",
    "position": "位置不对", "conflict": "与其他物体冲突", "duplicate": "重复识别",
    "incorrect_detection": "这里没有这个物体", "unsure": "暂不确定",
}
REVIEW_ADDITION_REASONS = {
    "unsure": "暂不确定", "missed_detection": "原点云里有，AI 没识别到",
    "count_low": "同类物体识别得太少", "scenario_addition": "这次模拟需要额外添加",
}
REVIEW_CABINET_TYPES = {"unknown": "待确认", "bookcase": "书柜", "storage_cabinet": "储物柜",
                        "electrical_cabinet": "配电柜", "server_rack": "服务器机柜"}
REVIEW_CABINET_MATERIALS = {"auto": "用途与材质分别确认", "STEEL": "钢", "ALUMINUM": "铝", "PINE": "松木",
                            "MDF": "中密度纤维板", "PLYWOOD": "胶合板", "UNKNOWN": "待确认"}

PHOTO_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def scene_photo_files(source):
    """Find case-local photos without mixing inputs in a shared PLY folder."""
    if source is None:
        return ()
    source = Path(source).resolve()
    dedicated = source.with_name(source.stem + "_photos")
    shared = source.parent / "photos"
    try:
        if dedicated.is_dir():
            folder = dedicated
        elif shared.is_dir() and {p for p in source.parent.iterdir()
                                  if p.suffix.lower() == ".ply" and p.is_file()} == {source}:
            folder = shared
        else:
            return ()
        if folder.is_symlink() or folder.resolve() != folder:
            return ()
        return tuple(sorted((p for p in folder.iterdir() if
                             p.suffix.lower() in PHOTO_TYPES and p.is_file() and p.resolve() == p),
                            key=lambda p: p.name.casefold()))
    except (OSError, RuntimeError):
        return ()


def review_geometry(fds_path, *, groups, classes, preview, validate=None,
                    next_fire=False, chair_material=None, initial=None, regenerate=None, training=False,
                    workbench=None, workbench_actions=None, photos=(), photo_evidence=None, dialog_host=None,
                    navigation=None):
    """Collect corrections and adjustable seat placements against this FDS draft."""
    if __package__:
        from .seat_spec import dimensions
    else:
        from seat_spec import dimensions

    scene = Scene(fds_path)
    payload = scene.payload(None)
    domain = [(min if i % 2 == 0 else max)(mesh.xb[i] for mesh in scene.meshes) for i in range(6)]
    group_by_id = {group["id"]: group for group in groups}
    payload["review"] = {"groups": groups, "classes": classes, "next_fire": next_fire,
                         "can_regenerate": regenerate is not None,
                         "training": bool(training),
                         "chair_material": chair_material or {"summary": "椅子部件按预设分配材料。"},
                         "issue_reasons": REVIEW_ISSUE_REASONS, "addition_reasons": REVIEW_ADDITION_REASONS,
                         "cabinet_types": REVIEW_CABINET_TYPES, "cabinet_materials": REVIEW_CABINET_MATERIALS,
                         "seat_defaults": {template: dimensions({"template": template}) for template in ("chair", "stool")},
                         "initial": initial or {"labels": {}, "chairs": [], "issues": {}}}
    if workbench is not None:
        evidence = photo_evidence or {}
        payload["review"]["workbench"] = {**workbench, "photos": [
            {"name": photo.name, "url": f"photo/{index}", **evidence.get(photo.name, {})}
            for index, photo in enumerate(photos)
        ]}

    def chair_fields(body):
        chair_id = body.get("id")
        yaw = body.get("yaw_deg")
        if not isinstance(chair_id, str) or not chair_id.startswith("chair_new_") or not chair_id[10:].isascii() or not chair_id[10:].isdigit() or len(chair_id) > 22:
            raise ValueError("椅子编号无效。")
        if not _finite(yaw) or yaw not in (0, 90, 180, 270):
            raise ValueError("椅子方向必须为 0°、90°、180° 或 270°。")
        xyz = [body.get(axis) for axis in ("x", "y", "z")]
        if (not all(map(_finite, xyz)) or not all(domain[2*i] <= value <= domain[2*i+1] for i, value in enumerate(xyz))):
            raise ValueError("椅子位置必须位于模型计算域内。")
        reason = body.get("reason", "unsure")
        if not isinstance(reason, str) or reason not in REVIEW_ADDITION_REASONS:
            raise ValueError("请选择有效的新增原因。")
        chair = {"id": chair_id, "x": xyz[0], "y": xyz[1], "z": xyz[2],
                 "yaw_deg": int(yaw), "reason": reason, **dimensions(body)}
        replaces = body.get("replaces")
        if replaces is not None:
            if not isinstance(replaces, str) or group_by_id.get(replaces, {}).get("kind") != "chair":
                raise ValueError("只能调整本场景中已识别的椅凳。")
            chair["replaces"] = replaces
        origin = body.get("origin")
        if origin is not None:
            if origin not in ("learned", "learned_miss") or (origin == "learned") != (replaces is not None):
                raise ValueError("座具建议的来源与修改类型不一致。")
            chair["origin"] = origin
        confirmed_miss = body.get("confirmed_miss", False)
        if not isinstance(confirmed_miss, bool):
            raise ValueError("请确认原始扫描中是否有这件椅凳。")
        if confirmed_miss:
            if replaces is not None or origin is not None or reason not in ("missed_detection", "count_low"):
                raise ValueError("只有手动补放并标明漏检原因的椅凳可用于漏检学习。")
            chair["confirmed_miss"] = True
        return chair

    def chair_preview(body):
        chair = chair_fields(body)
        result = preview(chair)
        if isinstance(result, dict):
            return {**result, "chair": {**chair, **result.get("chair", {}), "reason": chair["reason"],
                                        **({"replaces": chair["replaces"]} if "replaces" in chair else {})}}
        return {"chair": chair, "boxes": result}

    def review_edits(body):
        labels, chairs, issues = body.get("labels"), body.get("chairs"), body.get("issues", {})
        if not isinstance(labels, dict) or not isinstance(chairs, list) or not isinstance(issues, dict):
            raise ValueError("改类、摆放或问题记录格式无效。")
        for group_id, kind in labels.items():
            if group_id not in group_by_id or not isinstance(kind, str) or kind not in classes:
                raise ValueError("纠正类别与本次识别结果不匹配。")
            group = group_by_id[group_id]
            allowed = group.get("allowed_kinds")
            if allowed is not None and kind not in allowed:
                raise ValueError("此物体不能改为所选类别。")
        if any(not isinstance(chair, dict) for chair in chairs):
            raise ValueError("椅子摆放记录格式无效。")
        chairs = [chair_fields(chair) for chair in chairs]
        if len({chair["id"] for chair in chairs}) != len(chairs):
            raise ValueError("椅子编号重复。")
        replacements = [chair["replaces"] for chair in chairs if "replaces" in chair]
        if len(set(replacements)) != len(replacements):
            raise ValueError("同一个识别物体只能有一份几何修改。")
        if any(labels.get(group_id, "chair") != "chair" for group_id in replacements):
            raise ValueError("已调整的椅凳不能同时改成其他类别。请先撤销几何调整。")
        checked_issues = {}
        for group_id, issue in issues.items():
            if group_id not in group_by_id or not isinstance(issue, dict):
                raise ValueError("待复核问题没有对应的物体。")
            reasons = issue.get("reasons", [])
            note = issue.get("note", "")
            if (not isinstance(reasons, list) or len(reasons) > len(REVIEW_ISSUE_REASONS)
                    or any(not isinstance(reason, str) or reason not in REVIEW_ISSUE_REASONS for reason in reasons)):
                raise ValueError("请选择有效的问题原因。")
            if not isinstance(note, str) or len(note) > 300:
                raise ValueError("补充说明最多 300 字。")
            note.encode("utf-8")
            reasons = list(dict.fromkeys(reasons))
            if len(reasons) > 1 and "unsure" in reasons:
                reasons.remove("unsure")
            checked_issues[group_id] = {"reasons": reasons or ["unsure"], "note": note.strip()}
        result = {"labels": {key: value for key, value in labels.items() if group_by_id[key]["kind"] != value},
                  "chairs": chairs, "issues": checked_issues}
        blocks = []
        if workbench is not None:
            edits = body.get("openings", [])
            removed = body.get("excluded_walls", [])
            open_boundaries = body.get("open_boundaries", [])
            blocks = body.get("block_edits", [])
            if (not isinstance(edits, list) or not all(isinstance(item, dict) for item in edits)
                    or not isinstance(removed, list) or not all(isinstance(item, str) for item in removed)
                    or not isinstance(open_boundaries, list) or not all(isinstance(item, str) for item in open_boundaries)
                    or any(item not in removed for item in open_boundaries)
                    or not isinstance(blocks, list) or not all(isinstance(item, dict) for item in blocks)):
                raise ValueError("洞口、墙体或几何块输入无效。")
            result.update(openings=edits, excluded_walls=removed, block_edits=blocks)
            if "open_boundaries" in body:
                result["open_boundaries"] = open_boundaries
        new_block_groups = {}
        for row in blocks:
            target = row.get("group_id") or row.get("id")
            if (isinstance(target, str) and re.fullmatch(r"user_(obst|group)_[0-9]{1,10}", target)
                    and row.get("delete", False) is False):
                new_block_groups.setdefault(target, []).append(row)
        cabinet_kinds = ("cabinet", "bookcase")
        cabinet_specs = body.get("cabinet_specs", {})
        if not isinstance(cabinet_specs, dict):
            raise ValueError("柜体设置格式无效。")
        for group_id, spec in cabinet_specs.items():
            group = group_by_id.get(group_id)
            added = new_block_groups.get(group_id, [])
            if group is not None:
                is_cabinet = labels.get(group_id, group["kind"]) in cabinet_kinds
            else:
                is_cabinet = (bool(added) and all(row.get("kind") in cabinet_kinds
                    and row.get("group_kind", row.get("kind")) in cabinet_kinds
                    and (group_id.startswith("user_group_") or row.get("id") == group_id and not row.get("group_id"))
                    for row in added))
            if not is_cabinet:
                raise ValueError("柜体设置必须对应当前场景的柜体。")
            if (not isinstance(spec, dict) or set(spec) != {"type", "material"}
                    or not isinstance(spec["type"], str) or spec["type"] not in materials.CABINET_TYPES
                    or not isinstance(spec["material"], str) or spec["material"] not in materials.CABINET_MATERIAL_CHOICES):
                raise ValueError("请选择有效的柜体用途和材料。")
        if "cabinet_specs" in body:
            result["cabinet_specs"] = cabinet_specs
        if validate is not None:
            validate(result)
        else:
            for chair in chairs:
                preview(chair)
        return result

    actions = {"chair-preview": chair_preview, "confirm": review_edits}
    if regenerate is not None:
        actions["regenerate"] = lambda body: regenerate(review_edits(body))
    if workbench_actions:
        actions.update({key: value for key, value in workbench_actions.items() if key not in actions})
    if navigation and navigation.get("can_return_to_case"):
        payload["review"]["navigation"] = navigation
        actions["resume-case"] = lambda _: {"_workbench_action": "resume_case"}
    return _local_dialog("复核几何并确认修改", payload, actions, 1024 * 1024,
                         photos=photos, dialog_host=dialog_host, closing_actions={"confirm", "resume-case"},
                         request_limits={"train-obst-pair": 8 * 1024 * 1024})


def configure_case(fds_path, *, defaults, preview, validate=None, dialog_host=None, navigation=None, export=None,
                   save_material=None, browse_directory=None):
    """Select FDS work conditions in the same browser renderer as geometry review."""
    scene = Scene(fds_path)
    payload = scene.payload(None)
    domain = [(min if i % 2 == 0 else max)(mesh.xb[i] for mesh in scene.meshes) for i in range(6)]
    payload["scenario"] = {"defaults": defaults, "domain": domain}

    def finish(body):
        if validate is not None:
            normalized = validate(body)
            return normalized if isinstance(normalized, dict) else body
        preview(body)
        return body

    actions = {"case-preview": preview}
    if save_material is not None:
        actions["case-material-save"] = save_material
    if navigation is None or export is None:
        return _local_dialog("设置并预览 FDS 工况", payload, {**actions, "confirm": finish},
                             1024 * 1024, dialog_host=dialog_host)

    payload["scenario"]["navigation"] = navigation

    def directory_value(body):
        directory = body.get("output_directory")
        if not isinstance(directory, str) or len(directory) > 32767 or re.search(r"[\x00-\x1f]", directory):
            raise ValueError("请输入有效的导出目录。")
        return directory

    def export_case(body):
        settings = body.get("settings")
        if not isinstance(settings, dict):
            raise ValueError("请填写有效的工况。")
        return export(finish(settings), directory_value(body))

    def back_to_review(body):
        draft, fields = body.get("draft"), body.get("draft_ui")
        if (draft is not None and not isinstance(draft, dict)
                or fields is not None and not isinstance(fields, dict)):
            raise ValueError("工况草稿格式无效。")
        return {"action": "review", "draft": draft, "draft_ui": fields, "output_directory": directory_value(body)}

    actions.update({"case-export": export_case, "back-review": back_to_review})
    if browse_directory is not None:
        actions["case-output-directory"] = lambda body: {"output_directory": browse_directory(directory_value(body))}
    return _local_dialog("设置并预览 FDS 工况", payload, actions, 1024 * 1024,
                         dialog_host=dialog_host, closing_actions={"back-review"})


def _local_dialog(prompt, payload, actions, max_bytes, *, photos=(), dialog_host=None,
                  closing_actions=("confirm",), request_limits=None):
    host = getattr(dialog_host, "origin", None)
    host = host if host and re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", host) else None
    payload = {**payload, "entry": str(Path(__file__).resolve().parents[1] / "scantofds.py"), "workbench_origin": host}
    scene_data = json.dumps(display_payload(payload), ensure_ascii=False, allow_nan=False).encode("utf-8")
    review_code = Path(__file__).with_name("review_view.js").read_text(encoding="utf-8") if "review" in payload else ""
    use_bench = "scenario" in payload or "workbench" in payload.get("review", {})
    bench_code = Path(__file__).with_name("bench_view.js").read_text(encoding="utf-8") if use_bench else ""
    burner_code = Path(__file__).with_name("burner_view.js").read_text(encoding="utf-8") if "scenario" in payload else ""
    assembled_page = PAGE.replace("/* review module */", review_code).replace("/* bench module */", bench_code)
    page_data = page(assembled_page.replace("/* burner module */", burner_code), 'workbench').encode("utf-8")
    state = {"closed": False, "result": None}
    replied = threading.Event()
    ancestor = host or "'none'"
    token = secrets.token_urlsafe(24)
    photo_routes = {f"/{token}/photo/{index}": path for index, path in enumerate(photos)}
    lock = threading.Lock()

    class PickerServer(ThreadingHTTPServer):
        daemon_threads = True
        timeout = .2

        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(4)
            return connection, address

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def valid_url(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}" and self.path.startswith(f"/{token}/")

        def reply(self, status, body, content_type="application/json; charset=utf-8"):
            if not isinstance(body, bytes):
                body = json.dumps(display_payload(body), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; connect-src 'self'; "
                             f"img-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors {ancestor}")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if not self.valid_url():
                self.reply(404, {})
            elif self.path == f"/{token}/":
                self.reply(200, page_data, "text/html; charset=utf-8")
            elif self.path == f"/{token}/scene":
                self.reply(200, scene_data)
            elif self.path in photo_routes:
                photo = photo_routes[self.path]
                try:
                    if photo.resolve() != photo:
                        raise FileNotFoundError(photo)
                    content = photo.read_bytes()
                except (OSError, RuntimeError):
                    self.reply(404, {})
                else:
                    self.reply(200, content, PHOTO_TYPES[photo.suffix.lower()])
            else:
                self.reply(404, {})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (not self.valid_url() or origin not in (None, f"http://127.0.0.1:{self.server.server_port}")
                    or self.headers.get("Content-Type") != "application/json"):
                self.reply(403, {})
                return
            closing = False
            try:
                route = self.path.rsplit("/", 1)[-1]
                length = int(self.headers.get("Content-Length", "0"))
                if not 1 <= length <= (request_limits or {}).get(route, max_bytes):
                    raise ValueError("无效请求。")
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("无效请求。")
                with lock:
                    if state["closed"]:
                        status, response = 409, {"error": "这一页已确认或取消，请查看终端或生成进度页。"}
                    elif route in actions:
                        result = actions[route](body)
                        if route in closing_actions:
                            state["result"] = result
                            state["closed"] = True
                            closing = True
                            result = {"ok": True}
                        status, response = 200, result
                    elif route == "cancel":
                        state["closed"] = True
                        closing = True
                        status, response = 200, {"ok": True}
                    else:
                        status, response = 404, {}
                self.reply(status, response)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (ValueError, RuntimeError, OSError) as exc:
                self.reply(400, {"error": str(exc)})
            finally:
                if closing:
                    replied.set()

    with PickerServer(("127.0.0.1", 0), Handler) as server:
        address = f"http://127.0.0.1:{server.server_port}/{token}/"
        print(localized(f"{display_text(prompt)} in your browser: {address}", f"在浏览器{prompt}：{address}"), flush=True)
        if dialog_host is None or not dialog_host.open_dialog(address):
            threading.Thread(target=webbrowser.open, args=(address,), daemon=True).start()
        try:
            while not replied.is_set():
                server.handle_request()
        except KeyboardInterrupt:
            return None
    return state["result"]


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>选择 FDS 点火位置 · ScanToFDS</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#e8eef1;color:#1b2c33;font:15px 'Microsoft YaHei',system-ui,sans-serif}
main{display:grid;grid-template-columns:minmax(320px,1fr) 315px;min-height:100vh}
main.review{grid-template-columns:minmax(320px,1fr) minmax(330px,385px)}
main.bench{grid-template-columns:minmax(320px,1fr) minmax(405px,480px)}
.bench-panel{display:grid;gap:10px}.bench-panel[hidden],.bench-panel [hidden]{display:none!important}
.bench-panel details{border:1px solid #bbc8cd;padding:10px;border-radius:6px;background:white}
.bench-panel summary{cursor:pointer;font-weight:700}.bench-panel h2{margin:0;font-size:17px}
.bench-group{display:grid;gap:8px;padding-top:9px}.bench-fields{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.bench-fields label{display:grid;gap:3px;color:#30454d}.bench-fields input,.bench-fields select,.bench-panel textarea{width:100%;min-width:0;padding:6px;font:inherit}
.bench-checks{display:flex;flex-wrap:wrap;gap:5px 12px}.bench-checks label{display:flex;align-items:center;gap:4px}
.bench-checks input,.bench-fields input[type=checkbox]{width:auto}.bench-fields .wide{grid-column:1/-1}
.bench-list{display:grid;gap:5px;max-height:180px;overflow:auto}.bench-list button{text-align:left;font-size:13px;padding:6px 8px}
.case-slice-row{display:grid;grid-template-columns:minmax(0,1fr) auto;align-items:center;gap:8px}
.case-slice-row label{display:flex;align-items:center;gap:4px;white-space:nowrap;font-size:13px}
.bench-panel .muted,.bench-note{font-size:13px}.bench-panel small{color:#4f616b}
.actions[hidden]{display:none!important}
.toolbar .bench-mode{pointer-events:auto;display:inline-flex;flex-wrap:wrap;gap:5px}.bench-mode[hidden]{display:none}
.bench-mode button[aria-pressed=true],.bench-list button[aria-pressed=true],.bench-input-panel button[aria-pressed=true],.case-boundary-row button[aria-pressed=true]{background:#d8eae9;border-color:#3c7e84}
.case-boundary-row{grid-template-columns:minmax(98px,1fr) minmax(88px,1fr) auto;align-items:end;padding:6px 0;border-bottom:1px solid #dae4e6}
.case-boundary-row:last-child{border:0}.case-boundary-row button{grid-column:3;padding:6px 8px}
.bench-input-panel{display:grid;gap:6px;background:#edf3f5;border-radius:4px;padding:7px}.bench-panel textarea{resize:vertical}
.canvas-note{position:absolute;bottom:15px;left:16px;color:#f3f7f8;background:#1d3640e8;padding:6px 9px;border-radius:5px;font-size:13px;pointer-events:none}
.canvas-note[hidden]{display:none}
@media(max-width:770px){main.bench{grid-template-columns:1fr}.bench .stage{position:relative}}
.stage{position:relative;min-height:380px;background:#172b36}canvas{display:block;width:100%;height:100vh;touch-action:none;cursor:crosshair}
.review .stage{align-self:start;position:sticky;top:0}
.model-pane{position:relative;min-width:0}
.stage.with-photos{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,42%)}
.scene-photo{min-width:0;height:100vh;display:grid;grid-template-rows:auto minmax(0,1fr) auto;gap:12px;padding:14px;background:#11232e;color:#e8eef1;border-left:1px solid #48616b}
.scene-photo[hidden],#benchPhotoToggle[hidden]{display:none}
.scene-photo h2{font-size:17px;margin:0}
.scene-photo-viewport{display:grid;place-items:center;min-height:0;min-width:0;position:relative}
.scene-photo-viewport img{width:100%;height:100%;object-fit:contain;min-height:0}
.scene-photo-viewport img[hidden]{display:none}
.scene-photo-map{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.scene-photo-map[hidden],.scene-photo-evidence[hidden]{display:none}
.scene-photo-evidence{display:grid;gap:6px;margin-top:8px;border-top:1px solid #48616b;padding-top:8px}
.scene-photo-evidence h3{font-size:14px;margin:0}.scene-photo-evidence p{font-size:12px}
.scene-photo-candidates{display:flex;gap:5px;flex-wrap:wrap;max-height:80px;overflow:auto}
.scene-photo-candidates button{font-size:13px;padding:4px 7px}
.scene-photo-candidates button[aria-pressed=true]{background:#ffdb8c;border-color:#ddae51}
.scene-photo-nav{display:flex;justify-content:space-between;gap:6px;align-items:center;flex-wrap:wrap}
.scene-photo-nav button,.scene-photo-nav a{padding:5px 7px}
.scene-photo-nav a{color:#e2f3f5;text-underline-offset:3px}
.scene-photo-name{font-size:13px;overflow-wrap:anywhere}
@media(max-width:1120px){.review .stage.with-photos{position:relative;grid-template-columns:1fr}.stage.with-photos canvas{height:55vh;min-height:320px}.scene-photo{height:clamp(260px,50vh,450px);border-left:0;border-top:1px solid #48616b}}
.toolbar{position:absolute;top:16px;left:16px;display:flex;flex-wrap:wrap;align-items:flex-start;gap:8px;right:16px;pointer-events:none}
.toolbar button,.toolbar label{pointer-events:auto;background:#f3f7f8}.toolbar label{padding:9px 10px;border-radius:5px;white-space:nowrap}
.wall-view-controls{display:grid;gap:5px}.toolbar .wall-opacity{display:grid;grid-template-columns:1fr auto;gap:3px 10px;padding:5px 10px;font-size:13px}
.wall-opacity[hidden]{display:none}.wall-opacity input{grid-column:1/-1;width:100%;margin:2px 0;accent-color:#126056}
.wall-opacity output{font-variant-numeric:tabular-nums;text-align:right}
aside{background:#f7f9f8;padding:25px;display:flex;flex-direction:column;gap:13px}h1{font-size:24px;margin:0}
.panel{display:grid;gap:13px}.panel[hidden]{display:none}
p{margin:0;line-height:1.55}.muted{color:#4f616b}.selection{background:#e6edf0;padding:14px;border-radius:7px}
.selection strong{display:block;margin-bottom:5px}.mono{font-variant-numeric:tabular-nums}
.settings{margin:0;padding:10px 12px 12px;border:1px solid #a7babe;border-radius:7px;min-width:0}
.settings legend{padding:0 5px;color:#4f616b}.settings label{display:flex;align-items:center;justify-content:space-between;gap:8px}
.settings label+label{margin-top:8px}.settings input{width:84px;padding:6px;border:1px solid #a7babe;border-radius:4px;color:#1b2c33;font:inherit;font-variant-numeric:tabular-nums}
.status{min-height:48px;color:#8b3024}.status .status-note{color:#334a5b}.status .status-saved{color:#176b4c}.actions{display:flex;flex-wrap:wrap;gap:8px}
button{padding:9px 12px;border:1px solid #a7babe;border-radius:5px;font:inherit;color:#1b2c33;cursor:pointer;background:#f7f9f8}
button:disabled{opacity:.45;cursor:default}button.primary{background:#126056;color:white;border-color:#126056}
.review aside{padding:20px;height:100vh;min-height:0}
.review #reviewPanel,.bench #casePanel{flex:1;min-height:0;overflow:auto;align-content:start;padding-right:4px}
.review-section{min-width:0;border:1px solid #bbc8cd;border-radius:6px;background:#fff;padding:10px}
.review-section>summary{cursor:pointer;font-weight:700}
.review-section>summary span{margin-left:6px;font-size:13px;font-weight:400}
.review-section-body{display:grid;gap:10px;margin-top:10px}
.detail h2{margin:0;font-size:16px}
.group-list{height:clamp(150px,24vh,220px);overflow:auto;display:grid;align-content:start;border:1px solid #a7babe;border-radius:6px}
.group-category{min-width:0;border-bottom:1px solid #dae4e6}.group-category:last-child{border-bottom:0}
.group-category>summary{cursor:pointer;background:#eaf1f2;padding:7px 8px;color:#26454e;font-size:13px;font-weight:700}
.group-category>summary span{float:right;font-size:12px;font-weight:400}
.group-category[open]>summary{border-bottom:1px solid #dae4e6}
.group-row{display:flex;align-items:center;gap:7px;padding:3px 8px 3px 21px;border-bottom:1px solid #dae4e6}
.group-row:last-child{border:0}.group-row.active{background:#fff2cc}
.group-row button{flex:1;min-width:0;border:0;background:transparent;text-align:left;padding:6px 4px;overflow-wrap:anywhere}
.group-row span{font-size:12px;white-space:nowrap}.group-row input{accent-color:#126056}
.learned-seat{border-left:3px solid #518476;padding:5px 8px;background:#e0eeea;color:#204e45}
.learned-seat[hidden]{display:none}
.detail{padding:10px 12px;background:#e8eef0;border-radius:7px;display:grid;gap:8px}
.detail label,.detail p,.parts{font-size:13px}.detail select,.detail input,.detail textarea{padding:5px 6px;background:white;border:1px solid #a7babe;border-radius:4px;font:inherit;min-width:0}
.detail select{margin-left:7px}.parts{display:grid;gap:5px}.parts p{line-height:1.3}.parts:empty{display:none}
.details-fields{display:flex;gap:7px;align-items:center}.details-fields label{flex:1}.details-fields input{width:100%}
.chair-options{display:grid;gap:7px}.chair-options[hidden]{display:none}.chair-options .actions{gap:6px}.chair-options button,.review .actions button{padding:7px 8px}
.cabinet-options{display:grid;gap:6px}.cabinet-options[hidden]{display:none}
.seat-fields{display:grid;grid-template-columns:1fr 1fr;gap:5px 7px}.seat-fields input{width:100%}
.issue-control{display:grid;gap:8px;padding:7px 9px;background:#f7f9f8;border-radius:5px}
.issue-control[hidden],.issue-fields[hidden]{display:none}.issue-control input[type=checkbox]{accent-color:#126056}
.issue-fields{display:grid;gap:6px}.issue-fields textarea{display:block;width:100%;margin-top:4px;resize:vertical}
.issue-reasons{display:grid;grid-template-columns:1fr 1fr;gap:3px 6px}.issue-reasons label{display:flex;align-items:start;gap:3px}
.diagnostics{border-left:3px solid #9cafb6;padding-left:8px}.diagnostics ul{font-size:12px;margin:3px 0 0;padding-left:18px}
.review .status{min-height:21px}.review footer{font-size:12px}
.case-output-file{display:grid;gap:5px;font-size:13px;font-weight:600}
.case-output-file[hidden]{display:none}.case-output-file input{width:100%;min-width:0;box-sizing:border-box}
.case-output-directory{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:6px;align-items:center}
.case-output-directory button{white-space:nowrap}
.case-material-value[readonly]{background:#e7edef;color:#42545a}
.case-material-value:not([readonly]){background:#fff}
.case-material-preview-table{font-size:12px;border-collapse:collapse;width:100%;background:#e7edef}
.case-material-preview-table td,.case-material-preview-table th{text-align:left;vertical-align:top;padding:5px;border-bottom:1px solid #cedbdd}
@media(max-width:760px){main,main.review{grid-template-columns:1fr}.review .stage{position:relative}canvas{height:55vh;min-height:380px}aside{padding:17px}.review aside{height:auto}.review #reviewPanel{overflow:visible}}
.viewport-guides{position:absolute;right:15px;bottom:15px;display:grid;justify-items:end;gap:5px;pointer-events:none;color:#eef6fc}
.viewport-guides[hidden]{display:none}
.model-pane canvas.viewport-axes{width:98px;height:90px;min-height:0;cursor:inherit;background:#102631c9;border-radius:6px}
.viewport-scale{display:grid;justify-items:center;gap:4px;padding:5px 8px 8px;min-width:58px;border-radius:5px;background:#102631e8;font-size:12px;line-height:1.15;font-variant-numeric:tabular-nums}
.viewport-scale-line{height:5px;border:1px solid currentColor;border-top:0;box-sizing:border-box}
.model-pane .canvas-note{max-width:calc(100% - 158px)}
</style>
<main>
<section class="stage" aria-label="计算模型三维视图">
<div class="model-pane">
<canvas id="model" aria-label="三维 FDS 几何"></canvas>
<div class="toolbar">
<button id="iso" type="button">斜视</button><button id="top" type="button">俯视</button>
<div class="wall-view-controls">
<label><input id="walls" type="checkbox" checked> 显示墙面和顶棚</label>
<label id="wallOpacityControl" class="wall-opacity" hidden><span>不透明度</span><output id="wallOpacityValue" for="wallOpacity">70%</output>
<input id="wallOpacity" type="range" min="0" max="100" value="70" aria-label="墙面和顶棚不透明度"></label>
</div>
<label><input id="floor" type="checkbox"> 只显示地面</label>
<label id="caseSliceView" hidden><input id="showCaseSlices" type="checkbox" checked> 显示切片（SLCF）</label>
<div id="benchViewModes" class="bench-mode" hidden></div>
<button id="benchPhotoToggle" type="button" aria-controls="benchPhotos" aria-expanded="false" hidden>现场照片</button>
</div>
<span id="canvasNote" class="canvas-note" hidden></span>
<div id="viewportGuides" class="viewport-guides" hidden>
<canvas id="viewportAxes" class="viewport-axes" role="img" aria-label="坐标轴方向，X 红色、Y 绿色、Z 蓝色"></canvas>
<div class="viewport-scale" aria-label="长度比例尺"><span id="viewportScaleValue"></span><span id="viewportScaleLine" class="viewport-scale-line" aria-hidden="true"></span></div>
</div>
</div>
<section id="benchPhotos" class="scene-photo" aria-labelledby="benchPhotoHeading" hidden>
<h2 id="benchPhotoHeading">现场照片</h2>
<div class="scene-photo-viewport">
<img id="benchPhotoImage" alt="">
<svg id="benchPhotoMap" class="scene-photo-map" aria-hidden="true" hidden></svg>
<p id="benchPhotoError" role="status" hidden>这张照片无法读取。</p>
</div>
<div>
<p id="benchPhotoName" class="scene-photo-name" aria-live="polite"></p>
<div class="scene-photo-nav">
<button id="benchPhotoPrev" type="button">上一张</button>
<button id="benchPhotoNext" type="button">下一张</button>
<a id="benchPhotoOpen" target="_blank" rel="noopener">放大查看</a>
</div>
<section id="benchPhotoEvidence" class="scene-photo-evidence" hidden>
<h3>照片识别候选</h3>
<div id="benchPhotoCandidates" class="scene-photo-candidates" aria-label="照片中的候选物体"></div>
<p id="benchPhotoStatus" aria-live="polite"></p>
<div class="scene-photo-nav"><button id="benchPhotoLocate" type="button">定位三维点</button><button id="benchPhotoReset" type="button" hidden>返回全景</button></div>
</section>
</div>
</section>
</section>
<aside>
<section id="firePanel" class="panel">
<h1>选择点火位置</h1>
<p class="muted">单击地面或物体的水平顶面。拖动旋转，滚轮缩放。勾选「只显示地面」可以点选桌下位置。</p>
<fieldset id="settings" class="settings" hidden>
<legend>点火源设定</legend>
<label for="power">火源功率（kW） <input id="power" type="number" inputmode="decimal" step="any" min="0" required></label>
<label for="duration">供火时长（s） <input id="duration" type="number" inputmode="decimal" step="any" min="0" required></label>
</fieldset>
<div class="selection" aria-live="polite"><strong id="support">尚未选择</strong><p id="coordinates" class="mono">橙色框标出火源所在网格。</p></div>
</section>
<section id="reviewPanel" class="panel" hidden>
<section id="manualReview" class="panel" aria-labelledby="manualReviewTitle">
<h1 id="manualReviewTitle">人工复核</h1>
<p class="muted">点列表或模型选中物体。勾选框只控制预览显示。</p>
<details id="reviewItems" class="review-section" open>
<summary>物品列表 <span id="groupCount" class="muted"></span></summary>
<div class="review-section-body">
<p id="learnedNotice" class="learned-seat" hidden></p>
<div id="groupList" class="group-list" aria-label="按类别浏览模型"></div>
<section id="benchReview" class="bench-panel" hidden></section>
<div class="detail" aria-live="polite">
<h2 id="detailName">尚未选中物体</h2>
<p id="learnedSeatStatus" class="learned-seat" hidden></p>
<label id="classControl" hidden>识别类别<select id="classSelect"></select></label>
<button id="adoptSuggestion" type="button" hidden></button>
<div id="diagnostics" class="diagnostics" hidden><p>程序检查提示</p><ul id="diagnosticItems"></ul></div>
<div id="issueControl" class="issue-control" hidden>
<label><input id="issueMarked" type="checkbox"> 这个物体识别有误</label>
<div id="issueFields" class="issue-fields" hidden>
<p class="muted">可多选。原因不明时保留「暂不确定」。</p>
<div id="issueReasons" class="issue-reasons" role="group" aria-label="识别有误的原因"></div>
<label>补充说明（可选）<textarea id="issueNote" rows="2" maxlength="300" placeholder="例如：靠背朝向反了"></textarea></label>
</div>
<div id="reasonRepair" class="issue-fields" hidden>
<p id="reasonMessage" class="muted" aria-live="polite"></p>
<div class="actions"><button id="reasonTry" type="button">提交原因并试修</button><button id="reasonCompare" type="button" hidden>看修正前</button></div>
<div id="reasonDecision" class="actions" hidden><button id="reasonAccept" type="button">这版正确</button><button id="reasonReject" type="button">仍然不对，我来改</button></div>
</div>
</div>
<button id="adjustChair" type="button" hidden>调整这把椅凳</button>
<button id="seatSuggestion" type="button" hidden>采用相似实例的尺寸建议</button>
<div id="cabinetOptions" class="cabinet-options" hidden>
<p id="cabinetHint" class="muted"></p>
<label>柜体用途<select id="cabinetType"></select></label>
<label>导热材料<select id="cabinetMaterial"></select></label>
</div>
<p id="materialSummary" class="muted">点选物体可查看材料和部件。</p>
<div id="materialParts" class="parts"></div>
<div id="chairOptions" class="chair-options" hidden>
<label>座具类型<select id="seatTemplate"><option value="chair">靠背椅</option><option value="stool">无靠背凳</option></select></label>
<div class="seat-fields">
<label>座宽（m）<input id="seatWidth" type="number" inputmode="decimal" step="any" min="0.2" max="1.5"></label>
<label>座深（m）<input id="seatDepth" type="number" inputmode="decimal" step="any" min="0.2" max="1.5"></label>
<label>座高（m）<input id="seatHeight" type="number" inputmode="decimal" step="any" min="0.2" max="1.2"></label>
<label id="seatTotalLabel">总高（m）<input id="seatTotal" type="number" inputmode="decimal" step="any" min="0.2" max="1.8"></label>
</div>
<p id="seatActual" class="muted"></p>
<label id="chairReasonLabel">新增原因<select id="chairReason"></select></label>
<p id="chairReasonHelp" class="muted"></p>
<label id="confirmMissLabel" hidden><input id="confirmMiss" type="checkbox"> 确认原点云中确有这件椅凳，用于漏检学习</label>
<label id="localSeatEditLabel" hidden><input id="localSeatEdit" type="checkbox"> 仅用于本次布置</label>
<div class="details-fields"><label>X（m）<input id="chairX" type="number" step="any"></label><label>Y（m）<input id="chairY" type="number" step="any"></label></div>
<p id="chairPose" class="mono"></p>
<div class="actions"><button id="applyXY" type="button">应用尺寸和坐标</button><button id="moveChair" type="button">重新摆放</button><button id="turnChair" type="button">旋转 90°</button><button id="dropChair" type="button">撤销摆放</button></div>
</div>
<section id="benchObjectTools" class="bench-panel" hidden></section>
</div>
<div class="actions"><button id="addChair" type="button">添加椅子</button><button id="addStool" type="button">添加凳子</button></div>
</div>
</details>
<details id="reviewUnknown" class="review-section">
<summary>未知物品复核</summary>
<div class="review-section-body">
<div id="missAdvice" class="learned-seat" hidden><p>疑似漏检的椅凳，需人工复核。</p><div id="missAdviceActions" class="actions"></div></div>
<section id="benchUnknownReview" class="bench-panel" hidden></section>
<p id="reviewUnknownEmpty" class="muted">当前没有待复核的未知物品。</p>
</div>
</details>
</section>
<details id="obstTraining" class="review-section" hidden>
<summary>OBST 识别训练</summary>
<div class="review-section-body bench-panel">
<p class="muted">当前点云 <strong id="obstTrainingSource"></strong></p>
<div class="bench-fields">
<label class="wide">已核对的 FDS 文件<input id="obstTrainingFile" type="file" accept=".fds"></label>
<label class="wide">FDS 坐标系<select id="obstTrainingFrame"><option value="scene">工作台坐标</option><option value="raw">原始点云坐标</option></select></label>
</div>
<div class="actions"><button id="obstTrainingStart" type="button" disabled>训练 OBST 识别</button></div>
<p id="obstTrainingStatus" class="muted" role="status"></p>
</div>
</details>
<footer class="muted">可提交修改并检查新几何，确认正确后再生成正式 FDS。</footer>
</section>
<section id="casePanel" class="panel bench-panel" hidden></section>
<small id="localEntry" class="muted"></small>
<section id="caseOutputFile" class="case-output-file" aria-label="FDS 保存位置" hidden>
<label for="caseOutputDirectory">FDS 输出目录</label>
<div class="case-output-directory"><input id="caseOutputDirectory" type="text" autocomplete="off" spellcheck="false">
<button id="caseBrowseDirectory" type="button" aria-label="浏览 FDS 输出目录">浏览…</button></div>
<label for="caseFileName">FDS 文件名</label><input id="caseFileName" type="text" readonly class="case-material-value">
</section>
<p id="status" class="status" role="status"></p>
<div class="actions"><button id="regenerate" type="button" hidden>提交修改并重生成预览</button><button id="confirm" class="primary" type="button" disabled>确认并生成 FDS</button><button id="caseNewVariant" type="button" hidden>新建方案</button><button id="skipReview" type="button" hidden>跳过修改</button><button id="cancel" type="button">取消</button><button id="endWorkbench" type="button" hidden>结束工作台</button></div>
</aside>
</main>
<script>
'use strict';
const get = id => document.getElementById(id);
const canvas = get('model');
const status = get('status');
const dot = (a,b) => a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
const faces = [[0,4,7,3],[1,2,6,5],[0,1,5,4],[3,7,6,2],[0,3,2,1],[4,5,6,7]];
const lines = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
const shades = [.73,.87,.81,.70,.56,1.13];
const shell = new Set(['wall','ceiling','window','beam']);
const wallCeilingKinds = new Set(['wall','ceiling']);
const wallLayers = {faces:8, edges:9, overlay:10};
const names = {floor:'地面',wall:'墙',ceiling:'顶棚',window:'窗',beam:'梁',column:'柱',
               platform:'桌面',sofa:'沙发',cabinet:'柜体',chair:'椅子',support:'桌腿或支架',computer:'电脑'};
let boxes=[], visible=[], camera, selected, renderer, active=true, busy=false, drag;
let review=null;
let scenario=null;
let workbenchOrigin=null, wallOpacityEdited=false;
let angle=-Math.PI/3, elevation=.72, zoom=1, radius=1, center=[0,0,0];

function geometry(objects, edge, edgeColor=[.18,.24,.27]) {
    const data=[];
    for (const item of objects) {
        const [a,b,c,d,e,f]=item.xb;
        const corners=[[a,c,e],[b,c,e],[b,d,e],[a,d,e],[a,c,f],[b,c,f],[b,d,f],[a,d,f]];
        if (edge) {
            for (const pair of lines) for (const index of pair) data.push(...corners[index], ...edgeColor);
        } else {
            faces.forEach((face,i) => {
                const color=item.rgb.map(v => Math.min(1, v*shades[i]/255));
                for (const index of [0,1,2,0,2,3]) data.push(...corners[face[index]], ...color);
            });
        }
    }
    return new Float32Array(data);
}

function paintScene(fills, edges, overlay=[]) {
    const shellVisible = item => wallCeilingKinds.has(item.kind);
    const other = item => !shellVisible(item);
    renderer.upload(0, geometry(fills.filter(other), false));
    renderer.upload(1, geometry(edges.filter(other), true));
    renderer.upload(wallLayers.faces, geometry(fills.filter(shellVisible), false));
    renderer.upload(wallLayers.edges, geometry(edges.filter(shellVisible), true));
    renderer.upload(wallLayers.overlay, geometry(overlay.filter(shellVisible), true, [.24,.88,.79]));
}

function setWallOpacity(value) {
    const input = get('wallOpacity');
    input.value = value;
    get('wallOpacityValue').textContent = input.value + '%';
}

window.addEventListener('message', event=>{
    if (!workbenchOrigin || event.origin!==workbenchOrigin || event.source!==window.parent ||
        event.data?.type!=='fds-wall-opacity' || wallOpacityEdited) return;
    const value=event.data.value;
    if (Number.isInteger(value) && value>=0 && value<=100) {
        setWallOpacity(value);
        render();
    }
});

function createRenderer() {
    const gl=canvas.getContext('webgl',{alpha:false,antialias:true});
    if (!gl) throw Error('当前浏览器无法打开 WebGL。可以复制上方终端中的本地网址，用 Edge 或 Chrome 打开。');
    function shader(type,source) {
        const s=gl.createShader(type);gl.shaderSource(s,source);gl.compileShader(s);
        if (!gl.getShaderParameter(s,gl.COMPILE_STATUS)) throw Error('三维视图初始化失败。');
        return s;
    }
    const program=gl.createProgram();
    gl.attachShader(program,shader(gl.VERTEX_SHADER,
        'attribute vec3 p,c; uniform vec3 origin,eye,right,up; uniform float halfHeight,aspect,depth,bias; varying vec3 col; void main(){vec3 v=p-origin; gl_Position=vec4(dot(v,right)/(halfHeight*aspect),dot(v,up)/halfHeight,-dot(v,eye)/depth-bias,1.);gl_PointSize=3.0;col=c;}'));
    gl.attachShader(program,shader(gl.FRAGMENT_SHADER,'precision mediump float; varying vec3 col; uniform float opacity, pointMode; void main(){if(pointMode>0.5 && length(gl_PointCoord-vec2(0.5))>0.5)discard;gl_FragColor=vec4(col,opacity);}'));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program,gl.LINK_STATUS)) throw Error('三维视图初始化失败。');
    gl.useProgram(program);
    const locations=Object.fromEntries(['origin','eye','right','up','halfHeight','aspect','depth','bias','opacity','pointMode'].map(n=>[n,gl.getUniformLocation(program,n)]));
    const pos=gl.getAttribLocation(program,'p'), color=gl.getAttribLocation(program,'c');
    const buffers=Array.from({length:12},(_,i)=>({buffer:gl.createBuffer(),length:0,opacity:i===6?.24:1}));
    const wall = new Set(Object.values(wallLayers));
    const drawOrder = [0, wallLayers.faces, 1, wallLayers.edges, 2, 3, 4, 5, wallLayers.overlay, 6, 7, 11];
    const linesOnly = new Set([1, 3, 5, 7, wallLayers.edges, wallLayers.overlay]);
    const overlays = new Set([3, 4, 5, 6, 7, wallLayers.overlay, 11]);
    gl.enableVertexAttribArray(pos);gl.enableVertexAttribArray(color);gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);gl.clearColor(.09,.16,.20,1);gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);
    function upload(index,data,opacity=index===6?.24:1) {
        const target=buffers[index];gl.bindBuffer(gl.ARRAY_BUFFER,target.buffer);
        gl.bufferData(gl.ARRAY_BUFFER,data,gl.DYNAMIC_DRAW);target.length=data.length/6;target.opacity=opacity;
    }
    function draw(view, wallOpacity) {
        gl.viewport(0,0,canvas.width,canvas.height);
        gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
        for (const name of ['origin','eye','right','up']) gl.uniform3fv(locations[name],view[name]);
        for (const name of ['halfHeight','aspect','depth']) gl.uniform1f(locations[name],view[name]);
        for (const i of drawOrder) {
            const {buffer,length,opacity}=buffers[i];
            const alpha=wall.has(i)?wallOpacity:opacity;
            if (!length || !alpha) continue;
            gl.uniform1f(locations.bias,(i===1||i===wallLayers.edges) ? .0002 : i===2 ? .0004 : 0);
            gl.uniform1f(locations.opacity,alpha);
            gl.uniform1f(locations.pointMode,i===4?1:0);
            gl.bindBuffer(gl.ARRAY_BUFFER,buffer);
            gl.vertexAttribPointer(pos,3,gl.FLOAT,false,24,0);gl.vertexAttribPointer(color,3,gl.FLOAT,false,24,12);
            const overlay=overlays.has(i);
            const transparentFace=i===wallLayers.faces && alpha<1;
            if (overlay) gl.disable(gl.DEPTH_TEST);
            if (transparentFace) {
                gl.depthMask(false);
                gl.enable(gl.CULL_FACE);
            }
            gl.drawArrays(i===4?gl.POINTS:(linesOnly.has(i)?gl.LINES:gl.TRIANGLES),0,length);
            if (transparentFace) {
                gl.disable(gl.CULL_FACE);
                gl.depthMask(true);
            }
            if (overlay) gl.enable(gl.DEPTH_TEST);
        }
    }
    return {upload,draw};
}

const viewportAxisColors = ['#ff8b8b','#83e6a7','#8cc5ff'];
const viewportScaleFormat = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits:3});

function renderViewportGuides(view, ratio) {
    const pixelsPerMetre = canvas.clientWidth / (2 * view.halfHeight * view.aspect);
    if (!(Number.isFinite(pixelsPerMetre) && pixelsPerMetre > 0)) {
        get('viewportGuides').hidden = true;
        return;
    }
    get('viewportGuides').hidden = false;
    const target = Math.min(112, canvas.clientWidth * .25) / pixelsPerMetre;
    const unit = 10 ** Math.floor(Math.log10(target));
    const length = unit * [5,2,1].find(step => unit * step <= target);
    get('viewportScaleValue').textContent = `${viewportScaleFormat.format(length)} m`;
    get('viewportScaleLine').style.width = `${length * pixelsPerMetre}px`;

    const axes = get('viewportAxes');
    const width = axes.clientWidth, height = axes.clientHeight;
    const pixelWidth = Math.round(width * ratio), pixelHeight = Math.round(height * ratio);
    if (axes.width !== pixelWidth || axes.height !== pixelHeight) {axes.width = pixelWidth; axes.height = pixelHeight;}
    const draw = axes.getContext('2d');
    if (!draw) return;
    draw.setTransform(ratio,0,0,ratio,0,0);
    draw.clearRect(0,0,width,height);
    const x = width * .5, y = height * .5;
    draw.font = 'bold 12px system-ui';
    draw.textAlign = 'center';
    draw.textBaseline = 'middle';
    draw.lineWidth = 1.6;
    const labelPoints = [];
    for (const [axis,name] of ['X','Y','Z'].entries()) {
        const dx = 29 * view.right[axis], dy = -29 * view.up[axis];
        const extent = Math.hypot(dx,dy);
        let label;
        draw.fillStyle = draw.strokeStyle = viewportAxisColors[axis];
        draw.beginPath();
        if (extent < 3) {
            draw.arc(x,y,3,0,2*Math.PI);
            draw.stroke();
            label = [x-10,y+11];
        } else {
            const ux = dx/extent, uy = dy/extent;
            const tipX = x+dx, tipY = y+dy;
            const arrow = Math.min(6,extent*.5);
            draw.moveTo(x,y); draw.lineTo(tipX,tipY); draw.stroke();
            draw.beginPath();
            draw.moveTo(tipX,tipY);
            draw.lineTo(tipX-arrow*ux+2.5*uy,tipY-arrow*uy-2.5*ux);
            draw.lineTo(tipX-arrow*ux-2.5*uy,tipY-arrow*uy+2.5*ux);
            draw.closePath(); draw.fill();
            label = [tipX+9*ux,tipY+9*uy];
        }
        if (labelPoints.some(([lx,ly]) => Math.hypot(lx-label[0],ly-label[1]) < 12)) {
            label[1] += label[1] > y ? -12 : 12;
        }
        draw.fillText(name,...label);
        labelPoints.push(label);
    }
}

function render() {
    if (!renderer) return;
    const ratio=Math.min(2,window.devicePixelRatio||1);
    const width=Math.max(1,Math.round(canvas.clientWidth*ratio)), height=Math.max(1,Math.round(canvas.clientHeight*ratio));
    if (canvas.width!==width||canvas.height!==height) {canvas.width=width;canvas.height=height;}
    const eye=[Math.cos(angle)*Math.cos(elevation), Math.sin(angle)*Math.cos(elevation),Math.sin(elevation)];
    const right=[-Math.sin(angle),Math.cos(angle),0], up=cross(eye,right), aspect=width/height;
    const viewRadius=Math.max(radius,scenario?.windRadius || 0);
    camera={origin:center,eye,right,up,aspect,halfHeight:viewRadius/(zoom*Math.min(1,aspect)),depth:2.5*viewRadius};
    renderer.draw(camera,get('wallOpacity').valueAsNumber/100);
    renderViewportGuides(camera, ratio);
}

function filter() {
    const showWalls=get('walls');
    get('wallOpacityControl').hidden=!showWalls.checked && !showWalls.indeterminate;
    if (review) {reviewFilter();return;}
    visible=boxes.filter(item=>get('floor').checked?item.kind==='floor':showWalls.checked||!shell.has(item.kind));
    paintScene(visible,visible);
    if (scenario) paintCasePreview();
    render();
}

function intersect(ray, direction, xb) {
    let lo=0, hi=Infinity, face=-1;
    for (let i=0;i<3;i++) {
        const p=ray[i], d=direction[i], a=xb[2*i], b=xb[2*i+1];
        if (Math.abs(d)<1e-12) {if(p<a||p>b)return null;continue;}
        const t=(a-p)/d, u=(b-p)/d, first=Math.min(t,u), last=Math.max(t,u);
        if (first>lo) {lo=first;face=2*i+(d<0?1:0);}
        hi=Math.min(hi,last);
        if (lo>hi+1e-9) return null;
    }
    return face<0?null:{distance:lo,face};
}

function rayAt(event) {
    const rect=canvas.getBoundingClientRect(), direction=camera.eye.map(v=>-v);
    const sx=(2*(event.clientX-rect.left)/rect.width-1)*camera.halfHeight*camera.aspect;
    const sy=(1-2*(event.clientY-rect.top)/rect.height)*camera.halfHeight;
    const ray=center.map((v,i)=>v+camera.right[i]*sx+camera.up[i]*sy+camera.depth*camera.eye[i]);
    return {ray,direction};
}

async function post(route,data={}) {
    let response;
    try {
        response=await fetch(route,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
    } catch {
        throw Error('暂时无法连接本地工作台。请确认程序终端仍开着，再重试。');
    }
    const result = formatAppResponse(await response.json());
    if(!response.ok)throw Error(result.error||'无法保存选择。');
    return result;
}

function updateSelection(result) {
    selected=result;get('confirm').disabled=!result||busy||!active;
    const name=result&&(names[result.support_id.split('_')[0].toLowerCase()]||result.support_id);
    get('support').textContent=result?'下方物体  '+name:'尚未选择';
    get('coordinates').textContent=result?'火源网格中心  ('+result.gas_xyz.map(v=>v.toFixed(3)).join(', ')+') m':'橙色框标出火源所在网格。';
    const marker=result?[{xb:result.gas_xb,rgb:[242,107,40]}]:[];
    renderer.upload(2,geometry(marker,false));renderer.upload(3,geometry(marker,true,[1,.58,.11]));render();
}

async function pick(event) {
    if (!active||busy) return;
    if (scenario) {await pickCase(event);return;}
    if (review) {await reviewPick(event);return;}
    status.textContent='';updateSelection(null);
    const {ray,direction}=rayAt(event);
    let nearest=null;
    for (const item of visible) {
        const hit=intersect(ray,direction,item.xb);
        if (hit&&(!nearest||hit.distance<nearest.distance)) nearest={...hit,item};
    }
    if (!nearest||nearest.face!==5) {
        status.textContent=formatAppText('请单击地面、桌面或其他水平顶面。');return;
    }
    const xyz=ray.map((v,i)=>v+nearest.distance*direction[i]);
    busy=true;
    try {updateSelection(await post('select',{xyz,support_id:nearest.item.id}));}
    catch(e) {status.textContent=e.message;}
    finally {busy=false;get('confirm').disabled=!selected||!active;}
}

function finish(text) {
    active=false;status.textContent=formatAppText(text);
    get('confirm').disabled=true;get('cancel').disabled=true;
    get('endWorkbench').disabled=true;get('caseNewVariant').disabled=true;
    get('caseOutputDirectory').disabled=true;get('caseBrowseDirectory').disabled=true;
    get('settings').disabled=true;
    if (review) for (const input of get('reviewPanel').querySelectorAll('input,select,textarea,button')) input.disabled=true;
    get('skipReview').disabled=true;
    get('regenerate').disabled=true;
}

let caseNavigation = null, reviewNavigation = false;
const caseViewFields = ['caseWindPreview','showCaseSlices'];
const caseDraftFields = ['caseChid','caseStart','caseEnd','caseAmbient','caseGX','caseGY','caseGZ','caseRadiation',
    'caseWindEnabled','caseWindSpeed','caseWindDirection',...caseViewFields,
    'caseMeshCount','caseDirection','caseRefine','caseDEVC','caseHRR','caseSMOKE3D','caseSLCF','caseBNDFInterval','caseWall'];
const thermalDraftFields = ['caseConstruction','caseThermalMaterial','caseThermalThickness',
    'caseWallCondition','caseWallConditionValue',
    'caseConfirmSolid','caseObjectPyrolysis','caseObjectBurnAway','caseMaterialSource',
    'caseMaterialDensity','caseMaterialHeat','caseMaterialConductivity','caseMaterialEmissivity'];
const reactionDraftFields = ['caseFuel','caseSoot','caseCO'];

function draftFields(ids) {
    return Object.fromEntries(ids.map(id => get(id)).filter(Boolean)
        .map(input => [input.id,input.type === 'checkbox' ? input.checked : input.value]));
}

function restoreDraftFields(ids, values) {
    for (const id of ids) {
        const input = get(id), value = values?.[id];
        if (!input) continue;
        if (input.type === 'checkbox' && typeof value === 'boolean') input.checked = value;
        if (input.type !== 'checkbox' && typeof value === 'string') {
            if (input.tagName !== 'SELECT' || Array.from(input.options).some(option => option.value === value)) input.value = value;
        }
    }
}

function workbenchDraft() {
    const output_directory = get('caseOutputDirectory').value;
    const hiddenSlices = scenario.slices.map(slice => scenario.hiddenSlices.has(slice));
    try { return {output_directory,draft:caseSettings(),draft_ui:{fields:draftFields(caseViewFields),hiddenSlices}}; }
    catch {
        // Keep valid sections and pending form values when any case setting is incomplete.
        const draft = {
            slices:structuredClone(scenario.slices),wall_mode:get('caseWall').value,
            thermal_overrides:structuredClone(scenario.thermalOverrides),
            thermal_category_overrides:structuredClone(scenario.thermalCategoryOverrides)
        };
        for (const read of [
            caseMeshSettings,
            () => ({boundaries:caseBoundarySettings()}),
            () => ({wind:caseWindSettings()}),
            () => ({burners:caseBurnerSettings()}),
            () => ({boundary_quantities:caseBoundaryOutputs({})})
        ]) {
            try { Object.assign(draft, read()); } catch { /* The raw inputs remain available. */ }
        }
        const draft_ui = {fields:draftFields(caseDraftFields),hiddenSlices,bounds:caseBoundaryFaces.map(([face]) => {
            const mode = get(`caseBoundary${face}Mode`), value = get(`caseBoundary${face}Value`);
            return [face,mode.value,value.value];
        })};
        draft_ui.boundary_outputs = Array.from(get('caseBoundaryQuantities').querySelectorAll('input:checked'), input => input.value);
        if (activeSlice()) draft_ui.slice = {index:scenario.selectedSlice,value:get('casePlaneValue').value};
        if (!draft.burners) {
            draft_ui.burners = {groups:scenario.burnerGroups,name:scenario.burnerName,fields:draftFields(reactionDraftFields)};
        }
        if (scenario.thermalDraftDirty) {
            const {id,each,group} = caseThermalTarget();
            draft_ui.thermal = {id,each,category:group?.id,fields:draftFields([...thermalDraftFields, ...casePyrolysisDraftFields()])};
        }
        return {output_directory,draft,draft_ui};
    }
}

function syncCaseFilename() {
    const chid = get('caseChid').value.trim();
    get('caseFileName').value = chid ? `${chid}.fds` : '';
    const nextChid = caseNavigation?.next_chid;
    get('caseNewVariant').hidden = !nextChid || chid === nextChid;
}

function editCaseOutput() {
    syncCaseFilename();
    if (status.querySelector('.status-saved')) status.textContent = formatAppText('输出设置已修改，尚未导出。');
}

function initializeCaseNavigation(navigation) {
    caseNavigation = navigation;
    get('caseOutputFile').hidden = false;
    get('caseOutputDirectory').value = navigation.output_directory || '';
    get('caseChid').addEventListener('input', editCaseOutput);
    get('caseOutputDirectory').addEventListener('input', editCaseOutput);
    get('confirm').textContent = '导出 FDS';
    get('cancel').textContent = navigation.last_output ? '继续复核几何' : '返回几何复核';
    get('endWorkbench').hidden = false;
    const draft = navigation.draft_ui;
    restoreDraftFields(caseDraftFields, draft?.fields);
    syncCaseFilename();
    if (!draft) return;
    if (Array.isArray(draft.hiddenSlices)) {
        scenario.slices.forEach((slice,i) => { if (draft.hiddenSlices[i] === true) scenario.hiddenSlices.add(slice); });
        renderCaseSlices();
    }
    syncCaseWindControls();
    const boundaries = new Map((Array.isArray(draft.bounds) ? draft.bounds : []).filter(row => Array.isArray(row) && row.length === 3)
        .map(([face,mode,value]) => [face,{mode,value}]));
    for (const [face] of caseBoundaryFaces) {
        const saved = boundaries.get(face);
        if (!saved) continue;
        const mode = get(`caseBoundary${face}Mode`), input = get(`caseBoundary${face}Value`);
        restoreDraftFields([mode.id], {[mode.id]:saved.mode});
        mode.onchange();
        restoreDraftFields([input.id], {[input.id]:saved.value});
    }
    if (Array.isArray(draft.boundary_outputs)) {
        for (const input of get('caseBoundaryQuantities').querySelectorAll('input')) {
            input.checked = draft.boundary_outputs.includes(input.value);
        }
    }
    if (Number.isInteger(draft.slice?.index) && scenario.slices[draft.slice.index]) {
        selectCaseSlice(draft.slice.index);
        restoreDraftFields(['casePlaneValue'], {casePlaneValue:draft.slice.value});
    }
    if (Array.isArray(draft.burners?.groups)) {
        scenario.burnerGroups = draft.burners.groups.map(group => {
            const faces = group.faces.filter(region => boxes.some(box =>
                box.id === region.obst_id && box.xb.every((value, i) => Math.abs(value - region.limits[i]) <= 1e-6)));
            return {...group,faces,selectedFace:Math.min(group.selectedFace, faces.length - 1)};
        });
        restoreDraftFields(reactionDraftFields, draft.burners.fields);
        syncFuelReference(false);
        selectCaseBurner(draft.burners.name);
    }
    const thermal = draft.thermal;
    if (thermal) {
        get('caseThermalScope').value = thermal.each ? 'individual' : 'category';
        restoreDraftFields(['caseThermalCategory'], {caseThermalCategory:thermal.category});
        selectCaseThermalCategory();
        restoreDraftFields(['caseThermalObject'], {caseThermalObject:thermal.id});
        showCaseThermalEditor();
        if (caseThermalTarget().id === thermal.id) {
            restoreDraftFields(['caseObjectPyrolysis'], thermal.fields);
            setCaseMaterialChoices(thermal.fields?.caseThermalMaterial);
            restoreDraftFields([...thermalDraftFields, ...casePyrolysisDraftFields()], thermal.fields);
            updateCaseThermalDraft();
        }
    } else syncCaseThermalEditor();
}

function workbenchBusy(pending) {
    busy = pending;
    for (const id of ['confirm','cancel','endWorkbench','caseOutputDirectory','caseBrowseDirectory','caseNewVariant']) get(id).disabled = pending;
    if (caseNavigation) get('caseChid').disabled = pending;
}

get('caseNewVariant').onclick = () => {
    const nextChid = caseNavigation?.next_chid;
    if (!active || busy || !nextChid) return;
    get('caseChid').value = nextChid;
    syncCaseFilename();
    status.textContent = formatAppText`已准备新方案 ${get('caseFileName').value}，尚未导出。`;
};

get('caseBrowseDirectory').onclick = async () => {
    if (!caseNavigation || !active || busy) return;
    const directory = get('caseOutputDirectory');
    workbenchBusy(true);
    status.textContent = formatAppText('正在打开本机的文件夹选择窗口。');
    try {
        const result = await post('case-output-directory', {output_directory:directory.value.trim()});
        if (typeof result.output_directory === 'string') {
            directory.value = result.output_directory;
            status.textContent = formatAppText('已更新 FDS 输出目录。');
        } else status.textContent = formatAppText('已取消选择目录。');
    } catch (error) { status.textContent = error.message; }
    finally { workbenchBusy(false); }
};

async function exportWorkbenchCase() {
    if (!active || busy) return;
    if (scenario.thermalDraftDirty || scenario.thermalDirty) {
        get('caseThermalSection').open = true;
        get('caseThermalSection').scrollIntoView({block:'nearest'});
        if (scenario.thermalDraftDirty) status.textContent = formatAppText('请先点「应用」保存当前的热学设置。');
        else await refreshCase('热学清单已更新，请核对后再确认导出。');
        return;
    }
    workbenchBusy(true);
    try {
        const directory = get('caseOutputDirectory');
        const output_directory = directory.value.trim();
        if (!output_directory) {
            directory.disabled = false;
            directory.focus();
            throw Error('请填写 FDS 输出目录。');
        }
        const settings = caseSettings();
        const result = await post('case-export',{settings,output_directory});
        const note = document.createElement('span');
        note.className = 'status-saved';
        note.textContent = formatAppText`已导出 ${result.output}。`;
        status.replaceChildren(note);
        get('cancel').textContent = '继续复核几何';
        if (typeof result.output_directory === 'string') directory.value = result.output_directory;
        caseNavigation.next_chid = result.next_chid;
        syncCaseFilename();
    } catch (error) { status.textContent = error.message; }
    finally { workbenchBusy(false); }
}

get('confirm').onclick=async()=>{
    if(caseNavigation) {await exportWorkbenchCase();return;}
    if(scenario) {await submitCase();return;}
    if(review) {await submitReview(false);return;}
    if(!active||busy||!selected)return;
    const request={gas_xyz:selected.gas_xyz};
    if (!get('settings').hidden) {
        for (const [id,key,label] of [['power','power_kw','火源功率'],['duration','duration_s','供火时长']]) {
            const input=get(id), value=input.valueAsNumber;
            if (!Number.isFinite(value)||value<=0) {
                status.textContent=formatAppText`${label}必须大于零。`;input.focus();return;
            }
            request[key]=value;
        }
    }
    busy=true;get('confirm').disabled=true;get('cancel').disabled=true;
    get('settings').disabled=true;
    try {await post('confirm',request);finish('位置已确认。终端正在继续生成 FDS，可以关闭此页。');}
    catch(e){status.textContent=e.message;busy=false;get('confirm').disabled=false;get('cancel').disabled=false;get('settings').disabled=false;}
};
get('skipReview').onclick=()=>submitReview(true);
get('cancel').onclick=async()=>{
    if(!active)return;
    if (!caseNavigation && !reviewNavigation) {
        try {await post('cancel');finish('已取消生成。');}
        catch(e){status.textContent=e.message;}
        return;
    }
    if (busy) return;
    try {
        const payload = caseNavigation ? workbenchDraft() : {};
        workbenchBusy(true);
        await post(caseNavigation ? 'back-review' : 'resume-case',payload);
        finish(caseNavigation ? '正在返回几何复核。' : '正在返回工况设置。');
    }
    catch(e){status.textContent=e.message;workbenchBusy(false);}
};
get('endWorkbench').onclick=async()=>{
    if(!active||busy)return;
    try {workbenchBusy(true);await post('cancel');finish('工作台已结束。');}
    catch(e){status.textContent=e.message;workbenchBusy(false);}
};
for(const id of ['walls','floor']) {
    get(id).onchange=()=>{if(renderer)filter();};
}
get('wallOpacity').oninput=event=>{
    const value=event.target.valueAsNumber;
    wallOpacityEdited=true;
    setWallOpacity(value);
    render();
    if (workbenchOrigin) {
        window.parent.postMessage({type:'fds-wall-opacity',value},workbenchOrigin);
    }
};
get('iso').onclick=()=>{angle=-Math.PI/3;elevation=.72;zoom=1;render();};
get('top').onclick=()=>{angle=-Math.PI/2;elevation=Math.PI/2;zoom=1;render();};
function screenAxisDelta(axis, dx, dy) {
    if (axis < 0) return null;
    const u = camera.right[axis], v = camera.up[axis];
    if (Math.hypot(u,v) <= .04) return null;
    return (dx*u-dy*v)*(2*camera.halfHeight/canvas.clientHeight)/(u*u+v*v);
}
canvas.onpointerdown=e=>{
    if(e.button!==0)return;
    drag={x:e.clientX,y:e.clientY,angle,elevation,moved:false,
          plane:scenario && e.shiftKey && caseSliceVisible(activeSlice()) ? activeSlice().position : undefined,
          block:review?.bench && e.shiftKey ? beginBlockStretch() : null};
    canvas.setPointerCapture(e.pointerId);
};
canvas.onpointermove=e=>{
    if(!drag)return;
    const dx=e.clientX-drag.x, dy=e.clientY-drag.y;
    if(Math.hypot(dx,dy)>4)drag.moved=true;
    if(drag.moved){
        if (drag.plane !== undefined) {
            const shift = screenAxisDelta(xyzNames.indexOf(activeSlice()?.axis), dx, dy);
            if (shift !== null) shiftCaseSlice(drag.plane + shift);
        } else if (drag.block) {
            const shift = screenAxisDelta(Math.floor(drag.block.face/2), dx, dy);
            if (shift !== null) stretchBlock(drag.block, shift);
        } else {angle=drag.angle-dx*.009;elevation=Math.max(scenario?-Math.PI/2:.08,Math.min(Math.PI/2,drag.elevation+dy*.009));render();}
    }
};
canvas.onpointerup=e=>{
    if(!drag)return;
    const {moved, block} = drag;
    drag=null;
    if (block && moved) endBlockStretch(block, true);
    else if(!moved&&renderer)pick(e);
};
canvas.onpointercancel=()=>{if (drag?.block) endBlockStretch(drag.block, false);drag=null;};
canvas.addEventListener('wheel',e=>{
    e.preventDefault();zoom=Math.max(.45,Math.min(10,zoom*Math.exp(-e.deltaY*.0014)));render();
},{passive:false});
window.addEventListener('resize',render);

/* review module */
/* bench module */
/* burner module */

(async()=>{
    try{
        const response=await fetch('scene');
        if(!response.ok)throw Error('无法读取本地几何。');
        const scene = formatAppResponse(await response.json());
        if (scene.workbench_origin && window.parent!==window) {
            workbenchOrigin=scene.workbench_origin;
            window.parent.postMessage({type:'fds-wall-opacity-request'},workbenchOrigin);
        }
        get('localEntry').textContent = '本地入口 · ' + scene.entry;
        boxes=scene.boxes;
        const bounds=[Infinity,-Infinity,Infinity,-Infinity,Infinity,-Infinity];
        for(const b of boxes) for(let i=0;i<6;i++) bounds[i]=(i%2?Math.max:Math.min)(bounds[i],b.xb[i]);
        center=[0,2,4].map(i=>(bounds[i]+bounds[i+1])/2);
        radius=.56*Math.hypot(...[0,2,4].map(i=>bounds[i+1]-bounds[i]));
        const {power_kw,duration_s}=scene.settings;
        if(power_kw!=null&&duration_s!=null){
            get('power').value=power_kw;
            get('duration').value=duration_s;
            get('settings').hidden=false;
        }
        renderer=createRenderer();
        if (scene.review) {
            await initializeReview(scene.review);
            if (scene.review.navigation?.can_return_to_case) {
                reviewNavigation = true;
                get('cancel').textContent = '放弃本轮修改并回工况';
                get('endWorkbench').hidden = false;
            }
        }
        if (scene.scenario) initializeCase(scene.scenario);
        if (!active) return;
        filter();
    }catch(e){status.textContent=e.message;}
})();
</script>
</html>
"""

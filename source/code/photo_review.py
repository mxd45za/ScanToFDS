"""Bind a photo recognition result to the exact PLY and photos in the review page."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from localization import console as print


WEIGHTS_FILE = 'yoloe-11s-seg-pf.pt'
WEIGHTS_URL = 'https://github.com/ultralytics/assets/releases/download/v8.3.0/' + WEIGHTS_FILE
VISUAL_WEIGHTS_FILE = 'yoloe-11s-seg.pt'
DETECT_CONFIDENCE = '.55'
VISUAL_PROPOSAL_CONFIDENCE = '.18'


def _numeric(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _vector(value, size):
    return isinstance(value, list) and len(value) == size and all(map(_numeric, value))


def _local_point(point, rotation, origin):
    return [round(sum(point[i] * rotation[i][axis] for i in range(3)) - origin[axis], 5)
            for axis in range(3)]


def evidence_for(photos, source_sha, transform, *, sidecar=None):
    """Load points in the original workbench input coordinate frame and align to FDS."""
    if not photos or not isinstance(source_sha, str) or not isinstance(transform, dict):
        return {}
    sidecar = sidecar or photos[0].parent / 'evidence.json'
    try:
        if sidecar.stat().st_size > 12_000_000 or sidecar.resolve() != sidecar:
            return {}
        document = json.loads(sidecar.read_bytes())
        if document['schema'] != 'photo_point_evidence_v1' or document['source_sha256'] != source_sha:
            return {}
        model = document['model']
        frames = document['photos']
        rotation = transform['rotation_world_to_aligned']
        origin = transform['origin_aligned']
        if (not isinstance(model, str) or not isinstance(frames, dict) or not _vector(origin, 3)
                or len(rotation) != 3 or not all(_vector(row, 3) for row in rotation)):
            return {}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
        return {}
    result = {}
    for photo in photos:
        frame = frames.get(photo.name)
        if not isinstance(frame, dict) or not isinstance(frame.get('detections'), list):
            continue
        try:
            with photo.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != frame.get('sha256'):
                    continue
        except OSError:
            continue
        candidates = []
        for row in frame['detections'][:20]:
            if not isinstance(row, dict):
                continue
            label, score, box = (row.get(key) for key in ('label', 'score', 'box'))
            if (not isinstance(label, str) or not label.strip() or not _numeric(score) or not 0 <= score <= 1
                    or not _vector(box, 4) or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1)):
                continue
            count = row.get('point_count', 0)
            xyz = row.get('xyz', [])
            uv = row.get('uv', [])
            if (type(count) is not int or not isinstance(xyz, list) or not isinstance(uv, list)
                    or not (len(xyz) == len(uv) <= min(700, count)) or not all(_vector(p, 3) for p in xyz)
                    or not all(_vector(p, 2) and all(0 <= v <= 1 for v in p) for p in uv)):
                continue
            views = row.get('views')
            depth_joint = row.get('depth_joint_count')
            cabinet_score = row.get('cabinet_score')
            mask = row.get('mask')
            outline = []
            for polygon in mask[:4] if isinstance(mask, list) else ():
                if isinstance(polygon, list) and len(polygon) >= 3:
                    sampled = polygon[::max(1, math.ceil(len(polygon) / 300))]
                    if len(sampled) >= 3 and all(_vector(p, 2) and all(0 <= v <= 1 for v in p) for p in sampled):
                        outline.append(sampled)
            candidates.append({'label': label[:70], 'score': score, 'box': box, 'point_count': count,
                               'xyz': [_local_point(point, rotation, origin) for point in xyz], 'uv': uv,
                               'mask': outline, 'origin': 'photo_annotation' if row.get('origin') == 'photo_annotation'
                               else 'detector',
                               'cabinet_score': cabinet_score if _numeric(cabinet_score) and 0 <= cabinet_score <= 1 else None,
                               'measured_depth': row.get('status') == 'measured_depth_support',
                               'depth_joint_count': depth_joint if type(depth_joint) is int
                               and 0 < depth_joint <= count else None,
                               'views': views if type(views) is int and views >= 1 else None})
        result[photo.name] = {'model': model[:100], 'detections': candidates}
    return result


def _append_visual_detections(base_file, visual_file):
    from photo_detect import same_target

    base = json.loads(base_file.read_bytes())
    visual = json.loads(visual_file.read_bytes())
    if visual.get('cabinet_head_sha256') != base.get('cabinet_head_sha256'):
        return
    added = 0
    for name, rows in base['images'].items():
        if visual['image_sha256'].get(name) != base['image_sha256'][name]:
            continue
        for item in visual['images'].get(name, []):
            if (item['label'] == 'electrical cabinet'
                    and item.get('class_source') == 'trained_electrical_cabinet_photo_head'
                    and not any(same_target(item, original) for original in rows)):
                rows.append(item)
                added += 1
    if added:
        base['model'] += ' + visual cabinet proposal'
        base_file.write_text(json.dumps(base, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def prepare_evidence(source, photos, source_sha, transform, *, root):
    """Return workbench evidence and its verified sidecar path, when available."""
    if not photos:
        print('照片辅助：没有配套照片，继续按点云生成和复核。', flush=True)
        return {}, None
    source = Path(source).resolve()
    sidecar = photos[0].parent / 'evidence.json'
    authored = evidence_for(photos, source_sha, transform, sidecar=sidecar)
    if authored:
        print(f'照片辅助：已载入 {len(authored)} 张本场景照片的识别证据。', flush=True)
        return authored, sidecar

    folder = photos[0].parent
    calibration = folder / 'calibration'
    calibration_files = tuple(calibration / name for name in ('cameras.txt', 'images.txt'))
    if not all(path.is_file() for path in calibration_files):
        print('照片辅助：已找到照片。补齐 photos/calibration 的相机标定后可关联点云，本次显示原照片。', flush=True)
        return {}, None

    weights = root / 'model' / 'photo' / WEIGHTS_FILE
    cabinet_head = weights.with_name('cabinet.json')
    cabinet_backbone = weights.with_name('mobilenet_v3_small.pth')
    references = [weights.with_name(file) for file in ('ref.json', 'ref.jpg', VISUAL_WEIGHTS_FILE)]
    if not weights.is_file():
        print('照片辅助：本地识别环境不可用，本次继续点云复核。', flush=True)
        return {}, None

    from native_runtime import EntryError, platform_name, run_python

    try:
        prerequisites = [*photos, *calibration_files, weights, root / 'code/photo_detect.py', root / 'code/photo_fuse.py']
        with_cabinet = cabinet_head.is_file() and cabinet_backbone.is_file()
        if with_cabinet:
            prerequisites.extend((cabinet_head, cabinet_backbone, root / 'code/cabinet_model.py'))
        with_references = with_cabinet and all(path.is_file() for path in references)
        if with_references:
            prerequisites.extend((*references, root / 'code/photo_objects.py'))
        fingerprint = hashlib.sha256(
            f'{source_sha}|{platform_name()}|{DETECT_CONFIDENCE}|{VISUAL_PROPOSAL_CONFIDENCE}'.encode())
        for path in prerequisites:
            with path.open('rb') as stream:
                fingerprint.update(path.name.encode('utf-8'))
                fingerprint.update(hashlib.file_digest(stream, 'sha256').digest())
        cache = root / '.cache' / 'photo_support' / fingerprint.hexdigest()[:24]
        cached = cache / 'evidence.json'
        known = evidence_for(photos, source_sha, transform, sidecar=cached)
        if known:
            print(f'照片辅助：已复用 {len(known)} 张未变更照片的识别证据。', flush=True)
            return known, cached

        print(f'照片辅助：正在识别 {len(photos)} 张有标定的照片并核对三维点。', flush=True)
        cache.mkdir(parents=True, exist_ok=True)
        deadline = max(120, 12 * len(photos))
        with TemporaryDirectory(dir=cache) as temporary:
            temporary = Path(temporary)
            detections, output = temporary / 'det.json', temporary / 'evidence.json'
            selected = [value for photo in photos for value in ('--photo', photo.name)]
            cabinet = ['--cabinet-head', cabinet_head] if with_cabinet else []
            settings = dict(root=root, photo=True, check=True, timeout=deadline)
            run_python('code/photo_detect.py', folder, *selected, '--weights', weights, '--out', detections,
                       '--source-url', WEIGHTS_URL, '--confidence', DETECT_CONFIDENCE, '--multiscale', *cabinet,
                       **settings)
            if with_references:
                visual = temporary / 'visual.json'
                try:
                    run_python('code/photo_objects.py', folder, '--reference', references[0],
                               '--weights', references[2], '--out', visual,
                               '--confidence', VISUAL_PROPOSAL_CONFIDENCE, *cabinet, **settings)
                    _append_visual_detections(detections, visual)
                except (OSError, ValueError, KeyError, subprocess.SubprocessError):
                    print('配电柜参考照片检查未完成，继续使用通用照片识别结果。', flush=True)
            run_python('code/photo_fuse.py', source, '--photos', folder, '--calibration', calibration,
                       '--detections', detections, '--out', output, **settings)
            known = evidence_for(photos, source_sha, transform, sidecar=output)
            if known:
                output.replace(cached)
                support = sum(bool(item['xyz']) for frame in known.values() for item in frame['detections'])
                print(f'照片辅助：{support} 个照片候选通过三维点核对。', flush=True)
                return known, cached
    except (OSError, EntryError, subprocess.SubprocessError) as error:
        print(f'照片辅助：本次无法完成 ({error.__class__.__name__})，继续点云复核。', flush=True)
        return {}, None
    print('照片辅助：没有可读取的关联结果，继续点云复核。', flush=True)
    return {}, None

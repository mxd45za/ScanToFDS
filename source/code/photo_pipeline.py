"""Use calibrated photo evidence in the structured FDS build."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from localization import console as print
import fire_picker
import materials
from photo_geometry import refine, simplify_structure
from photo_review import prepare_evidence
import quality


def _sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _confirmations(folder, sidecar, source_sha):
    file = folder / 'objects.json'
    if not file.is_file():
        return ()
    document = json.loads(file.read_bytes())
    if (document.get('source_sha256') != source_sha or
            document.get('evidence_sha256') != _sha(sidecar)):
        print('照片对象确认记录和本次点云或证据版本不一致，跳过旧确认。', flush=True)
        return ()
    return document


def _confirmed_slabs(source, geometry, source_sha):
    profile = source.with_suffix('.room.json')
    if not profile.is_file():
        return geometry, None
    settings = json.loads(profile.read_bytes())
    if settings.get('source_sha256') != source_sha:
        print('结构连续性确认与当前点云不匹配，保留自动识别的结构。', flush=True)
        return geometry, None
    if settings.get('fill_enclosed_slab_gaps') is not True:
        return geometry, None
    from structure import complete_confirmed_slabs

    return complete_confirmed_slabs(geometry)


def _write(stage, record, geometry, checked, audit, seconds):
    from elements import append_holes
    from fds_io import write_fds
    from build_fds import summary

    with TemporaryDirectory(dir=stage.parent) as directory:
        rebuilt = Path(directory) / 'model.fds'
        write_fds(rebuilt, geometry, title='PointNeXt structured room and furniture',
                  case=record['export']['chid'])
        append_holes(rebuilt, geometry)
        deck = rebuilt.read_bytes().replace(b'&TIME T_END=0. /', f'&TIME T_END={seconds:.6f} /'.encode('ascii'))
    record.update(geometry=geometry, quality=checked, summary=summary(geometry, np))
    record.setdefault('stages', {})['photo_geometry'] = audit
    record['code_sha256']['photo_geometry'] = _sha(Path(__file__).with_name('photo_geometry.py'))
    record['export'].update(obst_count=checked['obst_count'], sha256=hashlib.sha256(deck).hexdigest())
    metadata = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    previous = stage.read_bytes()
    materials._atomic_write(stage, deck)
    try:
        materials._atomic_write(stage.with_suffix('.json'), metadata)
    except OSError:
        materials._atomic_write(stage, previous)
        raise


def apply(stage, source, *, root, seconds):
    """Return verified photo data for the UI and update the draft if checks pass."""
    photos = fire_picker.scene_photo_files(source)
    report_path = stage.with_suffix('.json')
    record = json.loads(report_path.read_bytes())
    geometry = record['geometry']
    source_sha = record['source']['sha256']
    evidence, sidecar = prepare_evidence(source, photos, source_sha, geometry.get('transform'), root=root)
    audit = {'applied': [], 'unresolved': [], 'structural_obsts_merged': 0}
    try:
        if sidecar:
            raw = json.loads(sidecar.read_bytes())
            raw['photos'] = {name: row for name, row in raw['photos'].items() if name in evidence}
            reviews = _confirmations(photos[0].parent, sidecar, source_sha)
            geometry, audit = refine(geometry, raw, reviews, source_sha256=source_sha)
        else:
            geometry, audit['structural_obsts_merged'] = simplify_structure(geometry)
        geometry, slabs = _confirmed_slabs(source, geometry, source_sha)
        if slabs:
            record.setdefault('stages', {})['confirmed_slab_completion'] = slabs
        if audit['applied'] or audit['structural_obsts_merged'] or slabs:
            checked = quality.check(geometry)
            if not checked['passed']:
                raise ValueError('; '.join(checked['errors']))
            _write(stage, record, geometry, checked, audit, seconds)
        if slabs:
            areas = {kind: item['added_area_m2'] for kind, item in slabs['slabs'].items()}
            print(f"封闭缺口补全：地面 {areas.get('floor', 0):g} m²，顶棚 {areas.get('ceiling', 0):g} m²。",
                  flush=True)
        if sidecar or audit['structural_obsts_merged']:
            print(f"照片与几何：生成 {len(audit['applied'])} 个物体，"
                  f"精确合并 {audit['structural_obsts_merged']} 个结构块。", flush=True)
        if audit.get('pending_doors'):
            print(f"照片识别到 {len(audit['pending_doors'])} 个门候选，开闭状态和扇数待确认。", flush=True)
        for item in audit['unresolved']:
            print(f"照片物体待复核：{item.get('photo')} · {item.get('kind')} · {item.get('reason')}", flush=True)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f'照片几何无法通过检查：{error}。继续使用点云几何。', flush=True)
    return photos, evidence

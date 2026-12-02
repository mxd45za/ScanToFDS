"""ScanToFDS: convert PLY point clouds into structured FDS input decks using PointNeXt on CPU."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from uuid import uuid4

sys.dont_write_bytecode = True
from localization import console, display_text, localized, set_language
from native_runtime import ROOT, EntryError, delegate_entry, platform_name, recorded_path, run_python

PREDICTIONS = ROOT / '.cache' / 'prediction'
print = console


class EntryParser(argparse.ArgumentParser):
    def format_help(self):
        help_text = super().format_help()
        return localized(help_text, help_text.replace('usage:', '用法:', 1)
                         .replace('\npositional arguments:', '\n位置参数:').replace('\noptions:', '\n选项:'))

    def format_usage(self):
        usage = super().format_usage()
        return localized(usage, usage.replace('usage:', '用法:', 1))

    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, f'{self.prog}: {localized("error", "错误")}: {display_text(message)}\n')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def check_runtime():
    import numpy
    import plyfile
    import scipy
    import torch

    print(f'{platform_name()} 原生 Python：{sys.executable}')
    separator, period = localized((', ', '.'), ('，', '。'))
    versions = separator.join((f'PyTorch {torch.__version__}', f'NumPy {numpy.__version__}', f'SciPy {scipy.__version__}'))
    print(localized('CPU inference dependencies loaded: ', 'CPU 识别依赖已加载：') + versions + period)
    linux_photos = sys.platform.startswith('linux') and (ROOT / 'env/photo/lib/ultralytics').is_dir()
    photos = importlib.util.find_spec('ultralytics') or linux_photos
    print('照片识别依赖：' + ('已安装。' if photos else '可选，尚未安装。'))
    return 0


def has_prediction(directory, digest):
    try:
        report = json.loads((directory / 'report.json').read_bytes())
    except (OSError, ValueError):
        return False
    return (report.get('schema') == 'pointnext_s_cpu_one_voxel_pass_v1'
            and report.get('status') == 'complete' and report.get('input', {}).get('sha256') == digest
            and report.get('preprocessing', {}).get('voxel_metres') == .04
            and (directory / 'labels.npz').is_file())


def add_fire_arguments(parser):
    parser.add_argument('--fire', dest='material_mode', action='store_const', const='pyrolysis',
                        help=localized('Use reference kinetics and open the ignition picker', '采用参考热解动力学并打开点火位置选择页'))
    parser.add_argument('--fire-at', nargs=3, type=float, metavar=('X', 'Y', 'Z'),
                        help=localized('Set the ignition point on an exposed upper face in metres', '指定外露上表面的点火坐标，单位为米'))
    parser.add_argument('--fire-kw', type=float, default=10.,
                        help=localized('Propane pilot power (default: 10 kW)', '丙烷引火源功率，默认 10 kW'))
    parser.add_argument('--fire-duration', type=float, default=15.,
                        help=localized('Pilot cutoff time (default: 15 s)', '引火源停止供燃料的时间，默认 15 秒'))


def choose_training_source():
    import tkinter as tk
    from tkinter import filedialog

    cases = ROOT.parent / 'cases'
    if not cases.is_dir():
        cases = ROOT / 'cases'
    window = tk.Tk()
    window.withdraw()
    try:
        return filedialog.askopenfilename(
            parent=window, title=localized('Select a PLY point cloud', '选择要复核和训练的 PLY 点云'),
            initialdir=cases, filetypes=[(localized('PLY point clouds', 'PLY 点云'), '*.ply')]) or None
    finally:
        window.destroy()


def choose_output_directory(initial_directory):
    import tkinter as tk
    from tkinter import filedialog

    window = tk.Tk()
    window.withdraw()
    try:
        window.attributes('-topmost', True)
        return filedialog.askdirectory(parent=window, title=localized('Choose the FDS output folder', '选择 FDS 导出目录'),
                                       initialdir=initial_directory, mustexist=True) or None
    finally:
        window.destroy()


def matching_export(output, source):
    """Recognize an intact generated FDS for the same source path."""
    try:
        if output.is_symlink() or output.with_suffix('.json').is_symlink():
            return False
        report = json.loads(output.with_suffix('.json').read_bytes())
        return (output.is_file() and report['schema'] == 'structured_ready_fds_v1'
                and recorded_path(report['source']['display_copy']).resolve() == source.resolve()
                and recorded_path(report['export']['file']).resolve() == output.resolve()
                and report['export']['sha256'] == sha(output))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def automatic_output(source, *, replace_existing=False):
    from scenario import default_chid

    chid = default_chid(source.stem)
    if chid.isdecimal():
        folder = source.parent.name
        if re.fullmatch(rf'{chid}_[A-Za-z][A-Za-z0-9_-]*', folder):
            chid = default_chid(folder)
        else:
            chid = default_chid(f'case_{chid}')
    elif not chid:
        chid = 'case_' + sha(source)[:10]
    output = source.with_name(chid + '.fds')
    if output_occupied(output) and not (replace_existing and matching_export(output, source)):
        return next_case_path(output)
    return output


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    set_language(argv)
    if not argv or argv == ['--CN']:
        source = choose_training_source()
        if source is None:
            return 0
        argv = [*argv, source, '--workbench', '--meshes', '1', '--solid-cell', '.1']

    parser = EntryParser(add_help=False, description=localized(__doc__, '用 CPU 版 PointNeXt 将 PLY 点云转换为结构化 FDS 配置文件。'))
    parser.add_argument('-h', '--help', action='help', help=localized('Show this help and exit', '显示帮助并退出'))
    parser.add_argument('--CN', action='store_true', help=localized('Use the Chinese interface', '使用中文界面'))
    parser.add_argument('input', type=Path, nargs='?', help=localized('XYZRGB PLY, coordinates in metres, Z up', 'XYZRGB PLY 点云，坐标单位为米，Z 轴向上'))
    parser.add_argument('--check', action='store_true', help=localized('Check Python dependencies for export', '检查导出所需的 Python 依赖'))
    parser.add_argument('--out', type=Path,
                        help=localized('Export directly to this FDS file', '直接导出到此 FDS 文件'))
    parser.add_argument('--progress', action=argparse.BooleanOptionalAction, default=None,
                        help=localized('Show live progress in a browser (enabled by default in the workbench)', '在浏览器显示生成进度，工作台默认开启'))
    parser.add_argument('--cell', type=float, default=.1)
    parser.add_argument('--seconds', type=float, help=localized('FDS T_END in seconds', '设置 FDS 的 T_END，单位为秒'))
    parser.add_argument('--meshes', type=int, choices=(1, 4),
                        help=localized('1: one mesh with four threads; 4: four meshes split horizontally', '1 为单网格四线程，4 为水平方向划分的四个网格'))
    parser.add_argument('--materials', type=Path, default=ROOT / 'config' / 'materials.json',
                        help=localized('JSON file with reference material presets', '包含材料参考预设的 JSON 文件'))
    parser.add_argument('--material-mode', choices=('thermal', 'reference_fire', 'pyrolysis'), default='thermal',
                        help=localized('Thermal mode, prescribed burning, or HT3D pyrolysis with a pilot', '导热、规定燃烧或带引火源的 HT3D 热解'))
    add_fire_arguments(parser)
    parser.add_argument('--review', action=argparse.BooleanOptionalAction, default=None,
                        help=localized('Open geometry review before export', '导出前打开几何复核'))
    parser.add_argument('--train', action='store_true',
                        help=localized('Review the scene and learn from confirmed corrections', '复核几何并从确认的修正中学习'))
    parser.add_argument('--train-obst', type=Path, metavar='REVIEWED_FDS',
                        help=localized('Learn from a PLY and a reviewed FDS file', '用点云和复核过的 FDS 文件进行 OBST 配对训练'))
    parser.add_argument('--workbench', action='store_true',
                        help=localized('Open geometry review and FDS case settings', '打开几何复核与 FDS 工况设置'))
    parser.add_argument('--fresh-recognition', action='store_true',
                        help=localized('Re-run recognition with feedback from other scans only', '重新识别，仅采用其他点云的反馈，不改动已保存的复核记录'))
    parser.add_argument('--learned-seats', choices=('auto', 'suggest', 'off'), default='auto',
                        help=localized('Apply eligible learned seats, show suggestions, or disable them', '自动应用通过校验的椅凳、仅提示候选或关闭'))
    parser.add_argument('--heat-model', choices=('ht3d', 'surface1d'), default='ht3d',
                        help=localized('Allow HT3D on confirmed solids or use only 1D material layers', '允许已确认实心的物块用 HT3D，或仅采用 1D 材料层'))
    parser.add_argument('--solid-cell', type=float,
                        help=localized('Optional uniform HT3D solid grid spacing in metres', '可选的 HT3D 固体均匀网格尺寸，单位为米'))
    args = parser.parse_args(argv)
    if args.check:
        try:
            return check_runtime()
        except (ImportError, OSError) as exc:
            parser.error(str(exc))
    if args.input is None:
        parser.error('请提供 XYZRGB PLY 点云路径。')
    if args.train_obst is not None:
        sys.path.insert(0, str(ROOT / 'code'))
        import obst_learning

        try:
            receipt = obst_learning.train_pair(args.input.resolve(), args.train_obst.resolve())
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        print(obst_training_message(receipt), flush=True)
        return 0 if receipt['accepted'] else 1
    input_workbench = (args.out is None and args.review is None and not (args.workbench or args.train)
                       and args.material_mode == 'thermal' and args.heat_model == 'ht3d')
    if input_workbench:
        args.workbench = True
    fire_mode = args.material_mode == 'pyrolysis'
    if args.workbench and (fire_mode or args.material_mode == 'reference_fire' or args.fire_at is not None
                           or args.fire_kw != 10. or args.fire_duration != 15.):
        parser.error('Set the fire and optional HT3D pyrolysis in --workbench')
    review_mode = args.workbench or args.train or (args.review if args.review is not None else fire_mode and args.fire_at is None)
    automatic = (not review_mode and not fire_mode and args.review is None
                 and args.material_mode == 'thermal' and args.heat_model == 'ht3d')
    args.fresh_generation = args.workbench or automatic
    args.explicit_case_options = {key for key in ('meshes', 'seconds') if getattr(args, key) is not None}
    if args.meshes is None:
        args.meshes = 1 if automatic or input_workbench else 4
    if args.seconds is None:
        args.seconds = 120. if fire_mode or args.workbench else 1.
    if not math.isfinite(args.seconds) or args.seconds <= 0 or (not (fire_mode or args.workbench) and args.seconds > 60):
        parser.error('T_END must be positive and finite (up to 60 s in the existing modes)')
    if not .05 <= args.cell <= .2:
        parser.error('--cell must be between 0.05 and 0.2 m')
    if fire_mode:
        if args.heat_model != 'ht3d':
            parser.error('Pyrolysis mode uses HT3D')
        if not (math.isfinite(args.fire_kw) and args.fire_kw > 0
                and math.isfinite(args.fire_duration) and args.fire_duration > 0):
            parser.error('Pilot power and duration must be positive and finite')
        if args.fire_at is not None and not all(math.isfinite(v) for v in args.fire_at):
            parser.error('--fire-at needs finite coordinates')
    elif args.fire_at is not None or args.fire_kw != 10. or args.fire_duration != 15.:
        parser.error('Pilot options require --fire')
    if args.solid_cell is not None and (args.heat_model != 'ht3d' or not math.isfinite(args.solid_cell) or args.solid_cell <= 0):
        parser.error('--solid-cell requires HT3D and a positive finite spacing in metres')
    source = args.input.resolve()
    if not source.is_file():
        parser.error('点云文件不存在：' + str(source))
    sys.path.insert(0, str(ROOT / 'code'))
    from scenario import _chid

    args.replace_output = args.fresh_generation and not args.fresh_recognition
    output = (args.out if args.out is not None else
              automatic_output(source, replace_existing=args.replace_output)).resolve()
    if not args.materials.is_file():
        parser.error('Material preset file not found: ' + str(args.materials))
    if output.suffix.lower() != '.fds':
        parser.error('--out 指定的文件名须以 .fds 结尾')
    try:
        _chid(output.stem)
    except ValueError as exc:
        parser.error(f'FDS 文件名须与 Job ID（CHID）一致。{exc}')
    if output_occupied(output):
        if not args.replace_output or not matching_export(output, source):
            parser.error('输出位置已有其他文件，请另选名称。')
    if not args.workbench or args.out is not None:
        try:
            require_output_location(output)
        except ValueError as exc:
            parser.error(str(exc))
    print(f'运行入口：{Path(__file__).resolve()}', flush=True)
    print(f'运行环境：{platform_name()} 原生。', flush=True)
    if args.workbench:
        print('确认几何和工况后的输出位置：' + str(output), flush=True)
    elif args.out is None:
        print('自动输出位置：' + str(output), flush=True)
    from progress_view import GenerationProgress

    enabled = (review_mode or (fire_mode and args.fire_at is None)) if args.progress is None else args.progress
    with GenerationProgress(enabled=enabled) as progress:
        args.generation_progress = progress if progress.address else None
        args.generation_cancelled = False
        try:
            code = generate(args, source, output, fire_mode, review_mode, automatic)
        except KeyboardInterrupt:
            progress.finish('本次生成已取消。', cancelled=True)
            raise
        except Exception as error:
            progress.finish(str(error), failed=True)
            raise
        if args.generation_cancelled:
            progress.finish('本次生成已取消。', cancelled=True)
        elif code:
            progress.finish('生成中止。请查看进度日志和终端错误。', failed=True)
        else:
            exported = getattr(args, 'session_exports', None)
            progress.finish(f'已导出 {len(exported)} 份方案。最后一份为 {exported[-1]}' if exported else '已导出 ' + str(output))
        return code


def progress_snapshot(progress, factory, *args, label=None, **options):
    if progress is not None:
        try:
            progress.set_preview(factory(*args, **options), label=label)
        except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
            progress.log(f'此步预览暂不可用，生成继续：{error}')


def generate(args, source, output, fire_mode, review_mode, automatic):
    progress = args.generation_progress
    if progress:
        from progress_snapshot import cloud_snapshot
        progress.update('read', f'读取 {source.name} 的坐标和颜色。')
        progress_snapshot(progress, cloud_snapshot, source, label='原始点云')
    digest = sha(source)
    prediction = PREDICTIONS / digest
    if args.workbench or getattr(args, 'fresh_recognition', False):
        prediction = prediction / uuid4().hex
    if not has_prediction(prediction, digest):
        if prediction.is_dir() and any(prediction.iterdir()):
            prediction = prediction / uuid4().hex
        print('1/3 PointNeXt-S: actual CPU inference', flush=True)
        proc = run_python('code/predict_next.py', '--input', source, '--out', prediction,
                          *(['--stream-preview'] if progress else []), on_line=progress.log if progress else None,
                          stream=True)
        if proc.returncode:
            return proc.returncode
    else:
        print('1/3 Reusing unchanged complete PointNeXt prediction: ' + str(prediction), flush=True)
        if progress:
            progress.update('recognize', '已找到与原点云对应的分类结果。')
    if progress:
        progress.update('recognize', '逐点类别已映射回原始点云，可逐项查看。')
        progress_snapshot(progress, cloud_snapshot, source, prediction, max_points=9000,
                          label='原点云分类总览', source_sha256=digest)
        if not review_mode:
            progress.skip('review', '本次使用直接导出。')
    if fire_mode or review_mode or automatic:
        cache = ROOT / '.cache' / 'fire' / 'draft'
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='scene_', dir=cache) as folder:
            stage = Path(folder) / 'model.fds'
            code = build_geometry(args, source, prediction, stage,
                                  min(args.seconds, 1.) if fire_mode or args.workbench or automatic else args.seconds)
            if code:
                return code
            if args.workbench:
                return run_workbench_session(stage, output, args)
            if review_mode and progress:
                progress.update('review', '加载点云和几何草稿，等待你复核。')
            if review_mode and not run_review(stage, args, fire_mode or args.workbench):
                args.generation_cancelled = True
                print('已取消几何复核，本次未输出 FDS。', flush=True)
                return 0
            if automatic:
                run_review(stage, args, False, interactive=False, automatic=True)
                return finish_workbench(stage, output, args, automatic=True)
            if not review_mode and args.learned_seats == 'auto':
                run_review(stage, args, fire_mode, interactive=False)
            if fire_mode:
                finalize(stage, args.materials.resolve(), 'thermal', args.meshes,
                         'ht3d', args.solid_cell, format_deck=False)
                return finish_fire(stage, output, args)
            if progress:
                progress.skip('scenario', '按命令行设置生成工况。')
                progress.update('export', '正在校验并写出 FDS。')
            code = finalize(stage, args.materials.resolve(), args.material_mode, args.meshes,
                            args.heat_model, args.solid_cell)
            if not code:
                publish(stage, output, args.input)
                print('已生成复核后的 FDS：' + str(output), flush=True)
            return code
    code = build_geometry(args, source, prediction, output, args.seconds)
    if code:
        return code
    if args.learned_seats == 'auto':
        run_review(output, args, False, interactive=False)
    if progress:
        progress.skip('scenario', '按命令行设置生成工况。')
        progress.update('export', '正在校验并写出 FDS。')
    return finalize(output, args.materials.resolve(), args.material_mode, args.meshes, args.heat_model, args.solid_cell,
                    export_chid=output.stem)


def run_workbench_session(stage, output, args):
    review_stage = stage.with_name('review_stage.fds')
    accepted = stage.with_name('accepted.fds')
    edits = None
    navigation = {'output_directory': str(output.parent)}
    args.session_exports = []
    progress = getattr(args, 'generation_progress', None)
    while True:
        if progress:
            progress.update('review', '继续复核已确认的几何。' if edits is not None else '加载点云和几何草稿，等待你复核。')
        for suffix in ('.fds', '.json'):
            shutil.copyfile(stage.with_suffix(suffix), review_stage.with_suffix(suffix))
        reply = run_review(review_stage, args, True, resume_edits=edits,
                           navigation={'can_return_to_case': True} if edits is not None else None)
        if reply is False:
            args.generation_cancelled = not args.session_exports
            return 0
        if reply is True:
            for suffix in ('.fds', '.json'):
                shutil.copyfile(review_stage.with_suffix(suffix), accepted.with_suffix(suffix))
            edits = json.loads(accepted.with_suffix('.json').read_bytes())['review']['edits']
        reply = finish_workbench(accepted, output, args, navigation=navigation)
        if not isinstance(reply, dict) or reply.get('action') != 'review':
            return reply


def build_geometry(args, source, prediction, output, seconds):
    print('2/3 Semantic instances -> structured geometry -> FDS', flush=True)
    progress = getattr(args, 'generation_progress', None)
    if progress:
        progress.update('geometry', '根据分类结果拟合墙面、地面和家具。')
    proc = run_python('code/build_fds.py', '--input', source, '--prediction', prediction,
                      '--out', output, '--cell', args.cell, '--seconds', seconds,
                      *(['--stream-preview'] if progress else []), on_line=progress.log if progress else None,
                      stream=True)
    if proc.returncode == 0:
        sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'code' / 'geom')]
        import photo_pipeline
        if progress:
            progress.update('geometry', '按点云和可用照片核对几何草稿。')
        args.scene_photos = photo_pipeline.apply(output, source, root=ROOT, seconds=seconds)
        if progress:
            from progress_snapshot import geometry_snapshot
            progress_snapshot(progress, geometry_snapshot, output.with_suffix('.json'), label='可复核的 FDS 几何')
    return proc.returncode


def obst_training_message(receipt):
    return (f'本次核对通过 {len(receipt["accepted"])} 个有点云支持的 OBST，'
            f'跳过 {len(receipt["skipped"])} 个，样本库共 {receipt["total_samples"]} 条。')


def merge_obst_suggestion(draft, proposal, *, confirmed=False):
    labels = proposal.get('labels', {})
    parts = proposal.get('block_edits', [])
    touched = {edit['id'] for edit in draft.get('block_edits', [])}
    if (labels.keys() & draft.get('labels', {}).keys()
            or proposal.get('id') in draft.get('labels', {})
            or any(pose.get('replaces') == proposal.get('id') for pose in draft.get('chairs', []))
            or touched.intersection(edit['id'] for edit in parts)):
        raise ValueError('该物体已有复核修改，请先撤回冲突的修改。')
    corrections = [{key: value for key, value in edit.items() if key not in ('paired_learning', 'auto_fit')}
                   if confirmed else {**edit, 'auto_fit': True} for edit in parts]
    return {**draft, 'labels': {**draft.get('labels', {}), **labels},
            'block_edits': [*draft.get('block_edits', ()), *corrections]}


def run_review(stage, args, next_fire, *, state_root=None, model_path=None, seat_model_path=None,
               miss_model_path=None, preset_path=None, aperture_path=None, shape_model_path=None,
               reason_model_path=None, regression_model_path=None, verifier_path=None, verifier_feedback_path=None,
               open_boundary_path=None, obst_model_path=None, interactive=True, automatic=False,
               resume_edits=None, navigation=None):
    sys.path[:0] = [str(ROOT / 'code'), str(ROOT / 'code' / 'geom')]
    import fire_picker
    import miss_learning
    import obst_learning
    import open_boundary_learning
    import opening_learning
    import review_learning
    import seat_learning
    import seat_transfer
    import shape_learning
    from scene_review import CLASSES, SceneReview

    review = SceneReview(stage, args.materials, args.material_mode, args.heat_model, state_root=state_root)
    progress = getattr(args, 'generation_progress', None)
    last_review_preview = None

    def show_reviewed_geometry(geometry):
        nonlocal last_review_preview
        if progress is None:
            return
        from progress_snapshot import geometry_snapshot

        try:
            snapshot = {**geometry_snapshot(geometry), 'reviewed': True}
        except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
            progress.log(f'复核模型回放暂不可用：{error}')
            return
        if snapshot != last_review_preview:
            progress.set_preview(snapshot, label='复核后的模型')
            last_review_preview = snapshot

    fresh = getattr(args, 'fresh_generation', False) and resume_edits is None
    independent = getattr(args, 'fresh_recognition', False)
    allow_same_scan = fresh and not independent
    initial = dict(resume_edits) if resume_edits is not None else review.load(restore=not fresh and not independent)
    initial.pop('training', None)
    baseline = {**review.report}
    policy = args.learned_seats
    training = interactive and not independent
    workbench = automatic or (getattr(args, 'workbench', False) and interactive)
    learning = (review_learning.suggest(baseline, review.groups, model_path=model_path, exclude_source=independent)
                if interactive or fresh else {'suggestions': []})
    if seat_model_path is None and model_path is not None:
        seat_model_path = Path(model_path).with_name('seats.json')
    if miss_model_path is None and model_path is not None:
        miss_model_path = Path(model_path).with_name('miss.json')
    if model_path is not None:
        trial_folder = Path(model_path).parent
        verifier_path = verifier_path or trial_folder / 'seat_verifier.json'
        verifier_feedback_path = verifier_feedback_path or trial_folder / 'seat_labels.json'
        preset_path = preset_path or trial_folder / 'presets.json'
        obst_model_path = obst_model_path or trial_folder / 'obst_learning.json'
    seat_suggestions = (seat_learning.suggest(baseline, review.groups, model_path=seat_model_path,
                                              include_confirmed_source=allow_same_scan)
                        if policy != 'off' else {'suggestions': []})
    misses = (miss_learning.suggest(baseline, review.groups, model_path=miss_model_path)
              if policy != 'off' else {'suggestions': []})
    verifier_receipt = {'enabled': False, 'candidates': []}
    proposals = misses['suggestions']
    candidate_labels = {}
    if workbench and policy != 'off':
        import seat_candidates
        import seat_verifier

        try:
            verifier = seat_verifier.load(verifier_path)
            source = baseline['source']['sha256']
            if independent and verifier and source in {*verifier['train_sources'], *verifier['validation_sources'],
                                                       *verifier.get('holdout_sources', [])}:
                verifier = None
            if interactive or verifier is not None:
                generated = seat_candidates.propose(baseline, review.groups)
                proposals = seat_verifier.review_proposals(proposals, generated, verifier)
                verifier_receipt = {'enabled': verifier is not None, 'threshold': verifier['threshold'] if verifier else None,
                                    'candidates': proposals}
        except (OSError, ValueError, KeyError, TypeError) as exc:
            verifier_receipt['error'] = str(exc)
        if not independent:
            try:
                candidate_labels = seat_verifier.labels(baseline['source']['sha256'], path=verifier_feedback_path)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                verifier_receipt['feedback_error'] = str(exc)
    offered = [row for row in proposals if row.get('decision') != 'reject'
               and candidate_labels.get(row.get('id')) != 'false_positive']
    draft, portable = seat_transfer.prepare(review, initial, seat_suggestions['suggestions'], offered, policy)
    if resume_edits is not None:
        draft = initial
        portable['applied'] = []
    learned_sizes = {row['pose']['replaces']: row['pose'] for row in portable['applied'] + portable['advisory']
                     if row['pose'].get('replaces')}
    portable_ids = {row['pose']['id']: row['key'] for row in portable['applied'] + portable['advisory']}
    pending = {row['pose']['id'] for row in portable['applied']}
    committed = initial
    iterations = []
    scan = None
    aperture_suggestions = []
    aperture_receipts = []
    open_boundary_suggestions = []
    open_boundary_applied = []
    open_boundary_receipts = []
    retained_wall_edits = {}
    retained_wall_groups = set()
    retained_solid_openings = []
    shape_receipts = []
    shape_inference = {}
    regression_receipts = []
    regression_inference = {}
    reason_history = []
    reason_inference = []
    undo_receipts = []
    paired = {'suggestions': [], 'applied': []}
    transferred_obst_labels = {}
    paired_manual_receipts = []
    trials = {}
    manual_watch = {}
    rejected_repairs = {}
    source_sha = baseline['source']['sha256']
    if aperture_path is None and model_path is not None:
        aperture_path = Path(model_path).with_name('apertures.json')
    if open_boundary_path is None and model_path is not None:
        open_boundary_path = Path(model_path).with_name('open_boundaries.json')
    if shape_model_path is None and model_path is not None:
        shape_model_path = Path(model_path).with_name('shapes.json')
    if reason_model_path is None and model_path is not None:
        reason_model_path = Path(model_path).with_name('reasons.json')
    if regression_model_path is None and model_path is not None:
        regression_model_path = Path(model_path).with_name('geometry_regression.json')

    journal = None
    if workbench and training:
        from review_undo import ReviewUndo
        import preset_review
        import reason_feedback
        import seat_verifier
        import shape_regression

        journal = ReviewUndo(review.state_root.with_name('undo') / review.scene_path.name, {
            'scene': review.scene_path, 'classification': model_path or review_learning.MODEL,
            'dimensions': seat_model_path or seat_learning.MODEL, 'misses': miss_model_path or miss_learning.MODEL,
            'apertures': aperture_path or opening_learning.MODEL, 'open_boundaries': open_boundary_path or open_boundary_learning.MODEL,
            'shapes': shape_model_path or shape_learning.MODEL, 'reasons': reason_model_path or reason_feedback.MODEL,
            'regression': regression_model_path or shape_regression.MODEL, 'seat_labels': verifier_feedback_path or seat_verifier.FEEDBACK,
            'presets': preset_path or preset_review.PRESETS,
            'seat_verifier': verifier_path or seat_verifier.MODEL,
            'obst_training': obst_model_path or obst_learning.MODEL,
        })

    def submitted(action):
        def write(*positional, **named):
            nonlocal committed
            before = committed
            histories = (iterations, aperture_receipts, open_boundary_receipts, shape_receipts, regression_receipts,
                         reason_history, paired_manual_receipts)
            lengths = [len(rows) for rows in histories]
            try:
                with (journal.record(committed) if journal else nullcontext({})) as undo:
                    response = action(*positional, **named)
            except Exception:
                committed = before
                for rows, length in zip(histories, lengths):
                    del rows[length:]
                raise
            return {**response, 'can_undo': bool(journal and journal.available), 'undo_recorded': undo.get('recorded', False)}
        return write

    def additions_in(geometry, edits):
        placed = [chair for chair in edits['chairs'] if not chair.get('replaces') and not chair.get('origin')]
        parts = {pose['id']: [] for pose in placed}
        for box in geometry['boxes']:
            if box.get('user_added') and box.get('object_id') in parts:
                parts[box['object_id']].append(box)
        return placed, parts

    def commit(geometry, edits, *, preview=False, accepted_before=None):
        nonlocal committed
        keep_ids = {pose['id'] for pose in edits['chairs']}
        rejected = set(initial.get('rejected_learned', [])) | {portable_ids[pid] for pid in pending - keep_ids}
        edits['rejected_learned'] = sorted(rejected)
        changed = edits != committed
        labels = edits['labels']
        prior_labels = committed['labels']
        updates = {key: labels.get(key, review.by_id[key]['kind']) for key in labels.keys() | prior_labels.keys()
                   if labels.get(key) != prior_labels.get(key)}
        if training and not iterations and not fresh and resume_edits is None:
            updates.update(labels)
        updates = {key: value for key, value in updates.items() if transferred_obst_labels.get(key) != value}
        actual = {obj['object_id']: obj['actual_dimensions'] for obj in geometry.get('template_objects', [])
                  if obj.get('reviewed_group_id')}
        revised = []
        for pose in edits['chairs']:
            target = pose.get('replaces')
            received = learned_sizes.get(target)
            if not target or pose.get('origin'):
                continue
            if received and pose.get('reason') != 'scenario_addition' and all(
                    abs(received[field] - pose[field]) < 1.e-6 for field in seat_transfer.SIZE_FIELDS):
                continue
            revised.append({**pose, 'actual_dimensions': actual[pose['id']]})
        classified, sizes, missed = ({'accepted': [], 'model_updated': False} for _ in range(3))
        shapes = {'accepted': [], 'model_updated': False}
        regression = {'accepted': [], 'model_updated': False}
        manual_feedback = {'accepted': [], 'skipped': {}}
        if training:
            previous = [pose for pose in committed['chairs'] if pose.get('replaces') and not pose.get('origin')]
            classified = review_learning.update(baseline, review.groups, updates, model_path=model_path)
            sizes = seat_learning.update(baseline, review.groups, revised, previous=previous, model_path=seat_model_path)
            added, parts = additions_in(geometry, edits)
            audit = review_learning.audit_additions(baseline, review.groups, added, parts_by_id=parts)
            missed = miss_learning.update(baseline, review.groups, edits['chairs'], audit, previous=committed['chairs'],
                                          model_path=miss_model_path)
            inferred_labels = {row['id']: row['kind'] for row in learning.get('applied', ())}
            inferred_labels.update(transferred_obst_labels)
            old_blocks = {row['id']: row for row in committed.get('block_edits', ())}
            supervised = {
                'labels': {key: value for key, value in labels.items()
                           if prior_labels.get(key) != value and inferred_labels.get(key) != value},
                'block_edits': [row for row in edits.get('block_edits', ()) if old_blocks.get(row['id']) != row],
            }
            paired_manual = obst_learning.update_review(baseline, review.groups, geometry, supervised,
                                                        model_path=obst_model_path)
            paired_manual_receipts.append(paired_manual)
            apertures = opening_learning.update(scan, source_sha, edits, committed, path=aperture_path,
                                                initial=not iterations)
            aperture_receipts.append(apertures)
            boundary_feedback = open_boundary_learning.update(scan, source_sha, edits, committed,
                                                             applied=open_boundary_applied, path=open_boundary_path)
            open_boundary_receipts.append(boundary_feedback)
            if workbench:
                shapes = shape_learning.update(baseline, review.groups, geometry, edits, previous=committed,
                                               model_path=shape_model_path)
                shape_receipts.append(shapes)
                training_baselines = {identity: item['geometry'] for identity, item in manual_watch.items()}
                training_baselines.update(accepted_before or {})
                regression = shape_regression.update(baseline, review.groups, geometry, edits, previous=committed,
                                                     before_by_id=training_baselines, model_path=regression_model_path)
                regression_receipts.append(regression)
                accepted = {sample['id'] for sample in shapes['accepted'] + classified['accepted']}
                accepted.update(row['id'] for row in sizes['accepted'])
                accepted.update(row['id'] for row in regression['accepted'])
                default_reasons = {sample['id']: 'size' for receipt in (sizes, shapes, regression)
                                   for sample in receipt['accepted']}
                default_reasons.update({sample['id']: 'class' for sample in classified['accepted']})
                resolved = set()
                for identity, default in default_reasons.items():
                    if identity in manual_watch or identity in (accepted_before or {}):
                        continue
                    issue = edits['issues'].get(identity, {'reasons': [default], 'note': ''})
                    action = reason_feedback.manual_action(baseline, review.by_id[identity], geometry, edits,
                                                           issue['reasons'])
                    if action:
                        record_reason(identity, issue, action, 'manual')
                        resolved.add(identity)
                previous_blocks = {row['id']: row for row in committed.get('block_edits', ())}
                previous_poses = {row.get('replaces'): row for row in committed['chairs'] if row.get('replaces')}
                changed_blocks = [row for row in edits.get('block_edits', ())
                                  if not row.get('auto_fit') and row != previous_blocks.get(row['id'])]
                changed_poses = {row['replaces'] for row in edits['chairs'] if row.get('replaces') and not row.get('origin')
                                 and row != previous_poses.get(row['replaces'])}
                touched = {group['id'] for group in review.groups if group['id'] in changed_poses or any(
                    row.get('group_id') == group['id'] or row['id'] in group['parts'] for row in changed_blocks)}
                touched -= resolved | set(manual_watch) | set(accepted_before or {})
                if touched:
                    prior_geometry, _, _ = review.plan(committed)
                    inferred_reasons = {'translate': 'position', 'resize': 'size', 'refit': 'size'}
                    for identity in sorted(touched):
                        group = review.by_id[identity]
                        issue = edits['issues'].get(identity)
                        reasons = issue['reasons'] if issue and issue['reasons'] != ['unsure'] else ('angle', 'position', 'size')
                        action = reason_feedback.manual_action(baseline, group, geometry, edits, reasons,
                                                               before_geometry=prior_geometry)
                        if not action:
                            continue
                        evidence = None if action == 'remove' else reason_feedback.manual_evidence(
                            baseline, group, prior_geometry, geometry)
                        if evidence is not None and not evidence['accepted']:
                            manual_feedback['skipped'][identity] = '点云支撑不足以验证这次摆放或尺寸调整。'
                            continue
                        if not issue or issue['reasons'] == ['unsure']:
                            issue = {'reasons': [inferred_reasons.get(action, 'angle')], 'note': ''}
                        receipt = record_reason(identity, issue, action, 'manual', evidence=evidence)
                        manual_feedback['accepted'].extend(receipt.get('accepted', ()))
                        manual_feedback['skipped'].update(receipt.get('skipped', {}))
                        if receipt.get('accepted'):
                            resolved.add(identity)
                for identity, remembered in list(manual_watch.items()):
                    if group_signature(geometry, identity) == remembered['signature']:
                        continue
                    group = review.by_id[identity]
                    evidence = None
                    if identity not in accepted:
                        reasons = set(remembered['issue']['reasons'])
                        if not reasons.intersection({'size', 'angle', 'position', 'conflict'}):
                            continue
                        evidence = reason_feedback.manual_evidence(baseline, group, remembered['geometry'], geometry)
                        if not evidence['accepted']:
                            continue
                    action = reason_feedback.manual_action(baseline, review.by_id[identity], geometry, edits,
                                                           remembered['issue']['reasons'],
                                                           before_geometry=remembered['geometry'])
                    record_reason(identity, remembered['issue'], action or 'manual_correction', 'manual', evidence=evidence)
                    resolved.add(identity)
                    manual_watch.pop(identity)
                for identity in resolved:
                    edits['issues'].pop(identity, None)
                issue_changes = {identity for identity in set(committed['issues']) | set(edits['issues'])
                                 if edits['issues'].get(identity) != committed['issues'].get(identity)} - resolved
                if issue_changes:
                    flags = {key: edits['issues'][key] for key in issue_changes if key in edits['issues']}
                    removed_flags = {key: committed['issues'][key] for key in issue_changes if key in committed['issues']}
                    manual_feedback['issue_flags'] = reason_feedback.record(
                        baseline, review.groups, flags, previous=removed_flags, model_path=reason_model_path)
            if changed or preview:
                review.log_training(edits, {'classification': classified, 'dimensions': sizes, 'missing': missed,
                                            'apertures': apertures, 'furniture_shapes': shapes,
                                            'geometry_regression': regression, 'open_boundaries': boundary_feedback,
                                            'manual_repairs': manual_feedback, 'obst_pairs': paired_manual})
        if interactive and not independent and (changed or edits != committed):
            review.save(edits)
        committed = edits
        if preview:
            iterations.append({'number': len(iterations) + 1, 'obst_count': len(geometry['boxes']),
                               'classification_feedback': classified, 'dimension_feedback': sizes,
                               'missed_seat_feedback': missed,
                               'shape_feedback': shapes,
                               'manual_repair_feedback': manual_feedback,
                               'geometry_regression': regression,
                               'open_boundary_feedback': boundary_feedback if training else {},
                               'seat_dimensions': actual})
        return classified, sizes, missed

    def regenerate(draft, *, accepted_before=None):
        geometry, _, edits = review.plan(draft)
        previous = committed
        previous_feedback = len(reason_history)
        classified, sizes, missed = commit(geometry, edits, preview=True, accepted_before=accepted_before)
        rebuild = review.rebuilt_scene(stage.with_name('review.fds'), geometry, edits)
        show_reviewed_geometry(geometry)
        number = len(iterations)
        updated = sum(len(item['accepted']) for item in (classified, sizes, missed))
        if training:
            updated += len(aperture_receipts[-1]['accepted'])
            updated += len(open_boundary_receipts[-1]['accepted']) + len(open_boundary_receipts[-1]['restored'])
            updated += len(paired_manual_receipts[-1]['accepted'])
            if workbench:
                updated += len(shape_receipts[-1]['accepted'])
                updated += len(regression_receipts[-1]['accepted'])
                updated += sum(len(entry['learning'].get('accepted', ())) for entry in reason_history[previous_feedback:])
        message = f'已重新生成第 {number} 版几何。'
        if training:
            boundary_feedback = open_boundary_receipts[-1]
            if updated:
                message += f'本轮采用 {updated} 条经确认的训练样本。'
                if boundary_feedback['accepted']:
                    message += f'已记录 {len(boundary_feedback["accepted"])} 面实际开敞边界。'
            elif (set(edits.get('excluded_walls', ())) - set(edits.get('open_boundaries', ())) - set(open_boundary_applied)
                  or any(block.get('delete') and block.get('id', '').startswith('wall_') and not block.get('auto_fit')
                         for block in edits.get('block_edits', ()))):
                message += '墙体删除已用于当前场景。要让其他算例学习这类开敞空间，请选中墙面，点「确认实际开敞并移除整面」，再提交。'
            elif edits == previous:
                message += '这次提交与上一版相同，已保留之前的修改。'
            else:
                receipts = [classified, sizes, missed]
                if workbench:
                    receipts += [shape_receipts[-1], regression_receipts[-1], iterations[-1]['manual_repair_feedback']]
                skipped = [detail for receipt in receipts for detail in receipt.get('skipped', {}).values()
                           if isinstance(detail, str)]
                message += ('修改已保存到当前场景。训练未收录，' + skipped[0] if skipped else
                            '修改已保存到当前场景。这次没有可用于其他算例的已确认标注。')
        if training and workbench:
            losses = regression_receipts[-1].get('losses', {})
            if regression_receipts[-1].get('model_updated') and losses:
                message += ' 边界回归 MSE ' + '、'.join(
                    f'{row["initial_mse"]:.4g}→{row["training_mse"]:.4g}' for row in losses.values()) + '。'
            receipt = reason_history[-1]['learning'] if len(reason_history) > previous_feedback else {}
            if receipt.get('model_updated') and receipt.get('fit', {}).get('trained'):
                fit = receipt['fit']
                message += f' 修正模型损失 {fit["loss_before"]:.4f}→{fit["loss_after"]:.4f}。'
        return {'rebuild': rebuild, 'edits': edits, 'iteration': number, 'message': message,
                'missed_seat_feedback': missed,
                'workbench': feedback_payload() if workbench else None}

    if interactive or automatic:
        groups = review.display_groups(learning['suggestions'])
        for group in groups:
            if group['id'] in learned_sizes:
                group['learned_dimensions'] = learned_sizes[group['id']]
        ui_initial = {**draft, 'pending_learned_ids': sorted(pending),
                      'miss_advice': [{**row['pose'], 'candidate_id': row['evidence'].get('id')}
                                      for row in portable['advisory'] if row['pose']['origin'] == 'learned_miss']}
        if fresh:
            saved_walls = review.saved_wall_edits() if allow_same_scan else {}
            if saved_walls:
                proposed = {**ui_initial, **saved_walls}
                try:
                    review.validate(proposed)
                except ValueError as error:
                    print(f'已保存的墙面修正需要复核：{error}', flush=True)
                else:
                    ui_initial = proposed
                    retained_wall_edits = saved_walls
                    removed_parts = {row['id'] for row in saved_walls.get('block_edits', ())}
                    retained_wall_groups = set(saved_walls.get('excluded_walls', ())) | {
                        group['id'] for group in review.groups
                        if group['kind'] == 'wall' and removed_parts.intersection(group['parts'])}
                    print(f'已沿用本点云保存的 {len(retained_wall_groups)} 组墙面修正。', flush=True)
            learning['applied'] = []
            for row in learning['suggestions']:
                if row['id'] in retained_wall_groups:
                    continue
                candidate = {**ui_initial, 'labels': {**ui_initial['labels'], row['id']: row['kind']}}
                try:
                    review.validate(candidate)
                except ValueError:
                    continue
                ui_initial = candidate
                learning['applied'].append(row)
        actions = None
        if workbench:
            import block_review
            import preset_review
            import reason_feedback
            import reason_repair
            import scan_review
            import shape_regression

            scan = scan_review.scan_payload(baseline, review.groups)
            scan['can_undo'] = bool(journal and journal.available)
            scan['blocks'] = block_review.payload(baseline['geometry'], review.groups)
            scan['presets'] = preset_review.list_presets(preset_path)
            advisory = {}

            def obst_advisories(edits):
                visible = []
                for key, proposal in advisory.items():
                    try:
                        merge_obst_suggestion(edits, proposal)
                    except ValueError:
                        continue
                    visible.append({**proposal, 'key': key, 'xb': proposal['block_edits'][0]['xb']})
                return visible
            if allow_same_scan:
                restored = opening_learning.restore_confirmed_walls(
                    scan, source_sha, review.load().get('openings', []), ui_initial.get('excluded_walls', ()),
                    path=aperture_path)
                if restored:
                    restored_ids = {row['id'] for row in restored}
                    other = [row for row in ui_initial.get('openings', []) if row['id'] not in restored_ids]
                    proposed = {**ui_initial, 'openings': other + restored}
                    try:
                        review.validate(proposed)
                    except ValueError as error:
                        print(f'已保存的实墙修正需要复核：{error}', flush=True)
                    else:
                        ui_initial = proposed
                        retained_solid_openings = restored
                        print(f'已沿用本点云保存的 {len(restored)} 处实墙确认。', flush=True)
            aperture_suggestions = opening_learning.suggest(scan, source_sha, path=aperture_path)
            open_boundary_suggestions = open_boundary_learning.suggest(scan, source_sha, path=open_boundary_path,
                                                                      exclude_source=independent)
            scan['open_boundary_suggestions'] = open_boundary_suggestions
            wall_rows = {wall['id']: wall for wall in scan['wall_ids']}
            for row in open_boundary_suggestions:
                identity = row['id']
                if identity in retained_wall_groups:
                    continue
                wall_rows[identity]['open_boundary_hint'] = row['message']
                if row['action'] != 'remove' or resume_edits is not None:
                    continue
                exclusions = sorted(set(ui_initial.get('excluded_walls', ())) | {identity})
                candidate = {**ui_initial, 'excluded_walls': exclusions}
                try:
                    review.validate(candidate)
                except ValueError:
                    wall_rows[identity]['open_boundary_hint'] = row['message'] + ' 自动移除未通过几何检查，请复核。'
                    continue
                ui_initial = candidate
                open_boundary_applied.append(identity)
            if open_boundary_applied:
                print(f'已采用 {len(open_boundary_applied)} 条开敞边界反馈。', flush=True)
            shape_inference = shape_learning.suggest(baseline, review.groups, model_path=shape_model_path)
            def feedback_payload():
                nonlocal regression_inference, reason_inference
                regression_inference = shape_regression.suggest(
                    baseline, review.groups, model_path=regression_model_path, validate=review.plan,
                    include_confirmed_source=allow_same_scan)
                reason_inference = reason_feedback.suggest(
                    baseline, review.groups, model_path=reason_model_path, include_confirmed_source=allow_same_scan,
                    exclude_source=independent)
                scan['shape_suggestions'] = shape_inference['suggestions'] + regression_inference['suggestions']
                scan['reason_suggestions'] = [row for row in reason_inference if not row.get('exact_confirmed')]
                return {'shape_suggestions': scan['shape_suggestions'], 'reason_suggestions': scan['reason_suggestions'],
                        'obst_suggestions': obst_advisories(committed)}

            feedback_payload()
            seeded = []
            if resume_edits is None and 'block_edits' not in initial:
                candidates = [row for row in shape_inference['suggestions'] if row['method'] == 'observed_l_tabletop']
                if allow_same_scan:
                    candidates += [row for row in regression_inference['suggestions']
                                   if row['metrics'].get('training_source_seen')]
                candidates += [row for row in regression_inference['suggestions']
                               if not row['metrics'].get('training_source_seen')
                               and row['metrics']['independent_training_scans'] >= 2
                               and row['metrics']['after_score'] - row['metrics']['before_score'] >= .05]
                for candidate in candidates:
                    if (candidate['id'] in ui_initial['labels'] or candidate['id'] in seeded or
                            any(chair.get('replaces') == candidate['id'] for chair in ui_initial['chairs'])):
                        continue
                    block_edits = [*ui_initial.get('block_edits', []),
                                   *[{**edit, 'auto_fit': True} for edit in candidate['block_edits']]]
                    proposed = {**ui_initial, 'block_edits': block_edits}
                    try:
                        review.validate(proposed)
                    except ValueError:
                        continue
                    ui_initial = proposed
                    seeded.append(candidate['id'])
            if seeded:
                print(f'已在初始预览应用 {len(seeded)} 件由点云支持的家具拟合。', flush=True)
            automatic_repairs = []
            if resume_edits is None and 'block_edits' not in initial:
                # Transfer an accepted repair only when the new scan itself shows a measurable gain.
                safe_reasons = {'size', 'angle', 'position', 'conflict'}
                transferable = {item['id']: item for item in reason_inference
                                if item.get('preferred_action') and item.get('context', {}).get('feedback_accepted', 0)
                                and (item.get('exact_confirmed') or
                                     (item['feedback_similarity'] >= .62 and set(item['reasons']) <= safe_reasons))
                                and item['id'] not in seeded and item['id'] not in retained_wall_groups
                                and item['id'] not in ui_initial['labels']
                                and all(chair.get('replaces') != item['id'] for chair in draft['chairs'])}
                if transferable:
                    scoped = {**ui_initial, 'issues': {identity: {'reasons': item['reasons'], 'note': ''}
                                                      for identity, item in list(transferable.items())[:8]}}
                    scorer = reason_feedback.scorer(baseline, review.groups, model_path=reason_model_path,
                                                    exclude_source=independent)
                    fit = reason_repair.suggest(baseline, review.groups, scoped, validate=review.plan,
                                                 rank_actions=scorer,
                                                 classification={row['id']: row['kind'] for row in learning['suggestions']})
                    for candidate in fit['proposals']:
                        prior = transferable[candidate['id']]
                        local_discrete = prior.get('exact_confirmed') and candidate['action'].startswith(('remove', 'class:'))
                        if candidate['action'] != prior['preferred_action'] or (not local_discrete and (
                                candidate['labels'] or candidate['metrics'].get('source_points', 0) < 35
                                or candidate['metrics'].get('improvement', 0.) < .05)):
                            continue
                        auto = {**candidate, 'block_edits': [{**row, 'auto_fit': True} for row in candidate['block_edits']]}
                        proposed = reason_repair.apply_proposal(ui_initial, auto)
                        try:
                            review.validate(proposed)
                        except ValueError:
                            continue
                        ui_initial = proposed
                        automatic_repairs.append(candidate)
                    if automatic_repairs:
                        print(f'已结合本场点云重新求得 {len(automatic_repairs)} 件修正。', flush=True)
            scan['automatic_repairs'] = automatic_repairs

            try:
                paired.update(obst_learning.suggest(baseline, review.groups, model_path=obst_model_path))
            except (OSError, ValueError, KeyError, TypeError) as exc:
                paired['error'] = str(exc)
            for number, proposal in enumerate(paired['suggestions'], 1):
                key = str(number)
                try:
                    proposed = merge_obst_suggestion(ui_initial, proposal)
                    review.validate(proposed)
                except ValueError:
                    continue
                if proposal['automatic'] and resume_edits is None:
                    ui_initial = proposed
                    paired['applied'].append(proposal)
                    transferred_obst_labels.update(proposal.get('labels', {}))
                else:
                    advisory[key] = proposal
            if paired['applied']:
                print(f'已结合当前点云采用 {len(paired["applied"])} 个跨场景 OBST 拟合。', flush=True)
            scan['obst_training'] = {'source': Path(args.input).name, 'enabled': not independent}

            scan['obst_suggestions'] = obst_advisories(ui_initial)

            def train_obst_pair(body):
                if independent:
                    raise ValueError('独立识别只读取已保存的学习数据。')
                name, text, frame = body.get('name'), body.get('fds'), body.get('frame')
                if (not isinstance(name, str) or Path(name).suffix.lower() != '.fds'
                        or not isinstance(text, str) or not text.strip() or len(text.encode('utf-8')) > 4 * 1024 * 1024
                        or frame not in ('scene', 'raw')):
                    raise ValueError('请选择一份 4 MB 以内的 FDS 文件及其坐标系。')
                transform = (baseline['geometry'].get('transform') or {}) if frame == 'scene' else {}
                with tempfile.TemporaryDirectory(prefix='obst_pair_', dir=stage.parent) as folder:
                    reference = Path(folder) / 'reference.fds'
                    reference.write_text(text, encoding='utf-8')
                    receipt = obst_learning.train_pair(Path(args.input).resolve(), reference, transform=transform,
                                                       model_path=obst_model_path)
                return {**receipt, 'accepted_ids': receipt['accepted'], 'skip_reasons': receipt['skipped'],
                        'accepted': len(receipt['accepted']), 'skipped': len(receipt['skipped']),
                        'message': obst_training_message(receipt)}

            def accept_obst_suggestion(body):
                key = body.get('key')
                proposal = advisory.get(key) if isinstance(key, str) else None
                edits = body.get('edits')
                if proposal is None or not isinstance(edits, dict):
                    raise ValueError('请先选择当前点云里的疑似物品。')
                return regenerate(merge_obst_suggestion(edits, proposal, confirmed=True))

            def edited_geometry(body, *, allow_conflicts_for=None):
                supplied = body.get('edits', {})
                if not isinstance(supplied, dict):
                    raise ValueError('当前几何修改无效。')
                edits = {'labels': {}, 'chairs': [], 'issues': {}, **supplied}
                edits['block_edits'] = body.get('block_edits', edits.get('block_edits', []))
                if body.get('fit_ids') is not None:
                    edits['block_edits'] = block_review.fit_group_records(baseline['geometry'], edits['block_edits'], body['fit_ids'])
                opening_learning.validate_confirmed_walls(scan, edits)
                scan_review.guard_opening_edits(baseline, review.groups, edits)
                return review.plan(edits, allow_conflicts_for=allow_conflicts_for)

            def save_preset(body):
                if independent:
                    raise ValueError('独立识别只读取已保存的学习数据。')
                row = preset_review.save_preset(edited_geometry(body)[0], review.groups, group_id=body.get('group_id'),
                                                block_ids=body.get('block_ids'), name=body.get('name'),
                                                preset_id=body.get('preset_id'), path=preset_path)
                return {'preset': row, 'presets': preset_review.list_presets(preset_path)}

            def insert_preset(body):
                records = preset_review.instantiate(body.get('preset_id'), body.get('xyz'), edited_geometry(body)[0],
                                                   size=body.get('size'), yaw=body.get('yaw', 0), path=preset_path)
                draft = {**body, 'block_edits': [*body.get('block_edits', []), *records]}
                edited_geometry(draft)
                return {'block_edits': records}

            actions = {'save-block-preset': submitted(save_preset), 'insert-block-preset': insert_preset,
                       'review-presets': lambda _: {'presets': preset_review.list_presets(preset_path)},
                       'train-obst-pair': submitted(train_obst_pair),
                       'accept-obst-suggestion': submitted(accept_obst_suggestion)}

            def seat_status():
                try:
                    return seat_verifier.feedback_summary(feedback_path=verifier_feedback_path, model_path=verifier_path)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    return {'message': f'当前无法读取椅凳训练记录。{exc}'}

            if interactive and policy != 'off' and 'error' not in verifier_receipt:
                scan['seat_training'] = seat_status()
                recognized = {}
                try:
                    named = {g['id']: review.edit_pose(g) for g in review.groups if g['kind'] in ('chair', 'stool')}
                    recognized = seat_candidates.existing_candidates(baseline, review.groups,
                                                                      {k: v for k, v in named.items() if v})
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    verifier_receipt['existing_error'] = str(exc)
                candidates = {row['id']: row for row in proposals}
                existing = [{**row, 'existing_geometry': True, 'provenance': ['recognized']}
                            for row in recognized.values()]
                for row in seat_verifier.classify(existing, verifier):
                    candidates.setdefault(row['id'], row)
                scan['seat_candidates'] = [
                    {**{key: row[key] for key in ('id', 'placement', 'score', 'decision', 'provenance', 'existing_geometry')
                        if key in row},
                     'label': candidate_labels.get(row['id'])} for row in candidates.values()]

                def candidate_preview(body):
                    candidate = candidates.get(body.get('id'))
                    if candidate is None:
                        raise ValueError('请先选中当前点云的候选。')
                    visible = next(row for row in scan['seat_candidates'] if row['id'] == candidate['id'])
                    return {'candidate': visible, 'evidence': seat_verifier.source_points(baseline, candidate),
                            'message': '请对照原点云为这处候选标注。'}

                def candidate_label(body):
                    if not training:
                        raise ValueError('独立识别不记录训练样本。')
                    candidate = candidates.get(body.get('id'))
                    if candidate is None:
                        raise ValueError('请先选中当前点云的候选。')
                    label = body.get('label')
                    receipt = seat_verifier.record(baseline, candidate, label, path=verifier_feedback_path)
                    fit = (seat_verifier.refresh_from_feedback if receipt['recorded'] else seat_verifier.feedback_summary)(
                        feedback_path=verifier_feedback_path, model_path=verifier_path)
                    scan['seat_training'] = fit
                    return {**receipt, 'id': candidate['id'],
                            'training': fit, 'message': (fit['message'] if receipt['recorded'] else
                                                        '暂不确定，跳过该候选的训练标注。')}

                actions.update({'seat-candidate-preview': candidate_preview, 'seat-candidate-label': submitted(candidate_label)})

            def preview_blocks(body):
                geometry, _, canonical = edited_geometry(body)
                return {'block_edits': canonical.get('block_edits', []),
                        'rebuild': review.rebuilt_scene(stage.with_name('object_preview.fds'), geometry, canonical)}

            actions['preview-blocks'] = preview_blocks

            def group_signature(geometry, identity):
                return tuple(sorted((row['kind'], tuple(round(n, 8) for n in row['xb']))
                                    for row in block_review.payload(geometry, review.groups)
                                    if row['group_id'] == identity))

            def record_reason(identity, issue, action=None, outcome=None, *, evidence=None):
                if not training:
                    return {}
                outcomes = [{'id': identity, 'action': action, 'outcome': outcome,
                             'reasons': issue['reasons']}] if outcome else []
                result = reason_feedback.record(baseline, review.groups, {identity: issue},
                                                outcomes=outcomes, model_path=reason_model_path)
                reason_history.append({'id': identity, 'reasons': issue['reasons'], 'action': action,
                                       'outcome': outcome or 'reported', 'learning': result, 'evidence': evidence})
                return result

            def rebuild_reason(geometry, canonical):
                return review.rebuilt_scene(stage.with_name('reason_preview.fds'), geometry, canonical)

            def reason_preview(body):
                identity = body.get('id')
                if not isinstance(identity, str) or identity not in review.by_id:
                    raise ValueError('请先选中要修正的物体。')
                geometry, _, canonical = edited_geometry(body, allow_conflicts_for=identity)
                issue = canonical['issues'].get(identity)
                human_issue = issue is not None and issue['reasons'] != ['unsure']
                if not human_issue:
                    prior = next((row for row in reason_inference if row['id'] == identity), None)
                    if prior is None:
                        return {'id': identity, 'message': '请先勾选具体原因。证据不足时可以手动修正。'}
                    reasons = [reason for reason in prior['reasons'] if reason != 'incorrect_detection']
                    if not reasons:
                        return {'id': identity, 'message': '相似场景曾有多检。请先对照这次的点云，确认后勾选「这里没有这个物体」。'}
                    issue = {'reasons': reasons, 'note': ''}
                rejection_key = (identity, group_signature(geometry, identity), tuple(sorted(issue['reasons'])))
                blocked = rejected_repairs.setdefault(rejection_key, set())
                manual_watch[identity] = {'signature': rejection_key[1], 'issue': issue, 'geometry': geometry}
                scoped = {**canonical, 'issues': {identity: issue}}
                classification = {item['id']: item['kind'] for item in learning['suggestions']}
                rank_actions = reason_feedback.scorer(baseline, review.groups, model_path=reason_model_path,
                                                      exclude_source=independent)
                candidates = reason_repair.suggest(baseline, review.groups, scoped, validate=review.plan,
                                                  learned=scan['shape_suggestions'],
                                                  classification=classification, rank_actions=rank_actions,
                                                  rejected=blocked, active_geometry=geometry,
                                                  allow_projected_conflict=human_issue and 'conflict' in issue['reasons'],
                                                  explicit=human_issue)
                proposals = reason_feedback.rank(baseline, review.groups, candidates['proposals'], model_path=reason_model_path,
                                                 exclude_source=independent)
                diagnostics = candidates['diagnostics'].get(identity, {})
                if not proposals:
                    trials.pop(identity, None)
                    message = candidates['unresolved'].get(identity, '没有发现另一种有点云支撑的修正。你可以手动调整。')
                    return {'id': identity, 'message': message, 'diagnostics': diagnostics,
                            'editor': next(iter(diagnostics), None)}
                candidate = proposals[0]
                amended = reason_repair.apply_proposal(canonical, candidate)
                amended['issues'] = {**canonical['issues'], identity: issue}
                revised, _, final_edits = review.plan(amended)
                if group_signature(revised, identity) == rejection_key[1]:
                    trials.pop(identity, None)
                    return {'id': identity, 'message': '该建议与当前几何相同。请核对点云后手动调整。',
                            'diagnostics': diagnostics, 'editor': candidate['reason']}
                token = uuid4().hex
                trials[identity] = {'token': token, 'basis': canonical, 'edits': final_edits,
                                    'candidate': candidate, 'issue': issue, 'rejection_key': rejection_key}
                return {'id': identity, 'trial_id': token, 'proposal': candidate, 'diagnostics': diagnostics,
                        'rebuild': rebuild_reason(revised, final_edits),
                        'message': candidate['summary']}

            def reason_resolve(body):
                identity, token, decision = body.get('id'), body.get('trial_id'), body.get('decision')
                if not isinstance(identity, str) or decision not in ('accepted', 'rejected'):
                    raise ValueError('请选择确认修正或继续手动调整。')
                trial = trials.get(identity)
                if trial is None or token != trial['token']:
                    raise ValueError('这版试修已结束，请重新提交原因。')
                candidate, issue = trial['candidate'], trial['issue']
                reason = candidate['reason']
                addressed = {**issue, 'reasons': [reason]}
                action = candidate.get('action', candidate['method'])
                if decision == 'rejected':
                    rejected_repairs[trial['rejection_key']].add((candidate['reason'], candidate['method']))
                    receipt = record_reason(identity, addressed, action, decision)
                    trials.pop(identity)
                    return {'id': identity, 'feedback': receipt,
                            'message': '已恢复试修前的模型。你可以试另一种修正，或手动改好后再次提交。'}
                _, _, current = edited_geometry(body, allow_conflicts_for=identity)
                if current != trial['basis']:
                    raise ValueError('试修后还有新的编辑。请先保留这些编辑，再重新提交原因。')
                before = manual_watch.pop(identity, None)
                remaining = [item for item in issue['reasons'] if item != reason]
                if remaining and action != 'remove':
                    trial['edits']['issues'][identity] = {**issue, 'reasons': remaining}
                else:
                    trial['edits']['issues'].pop(identity, None)
                result = regenerate(trial['edits'], accepted_before={identity: before['geometry']} if before else None)
                receipt = record_reason(identity, addressed, action, decision)
                trials.pop(identity)
                learned = '已更新本地修正反馈。' if receipt.get('model_updated') else ''
                if receipt.get('fit', {}).get('trained') and receipt.get('model_updated'):
                    fit = receipt['fit']
                    learned = f'修正模型损失 {fit["loss_before"]:.4f}→{fit["loss_after"]:.4f}。'
                return {**result, 'id': identity, 'workbench': feedback_payload(), 'feedback': receipt,
                        'message': '已应用并保存试修。' + learned}

            def undo_last(_):
                nonlocal committed
                prepared = {}

                def prepare(prior):
                    geometry, _, edits = review.plan(prior)
                    rebuild = review.rebuilt_scene(stage.with_name('review.fds'), geometry, edits)
                    prepared.update(geometry=geometry, edits=edits, rebuild=rebuild)

                restored = journal.restore(validate=prepare)['restored']
                committed = prepared['edits']
                trials.clear()
                manual_watch.clear()
                rejected_repairs.clear()
                undo_receipts.append({'restored': restored})
                show_reviewed_geometry(prepared['geometry'])
                updated = {**feedback_payload(), 'presets': preset_review.list_presets(preset_path),
                           'seat_candidate_labels': seat_verifier.labels(source_sha, path=verifier_feedback_path),
                           'seat_training': seat_status() if policy != 'off' else None}
                for candidate in scan.get('seat_candidates', ()):
                    candidate['label'] = updated['seat_candidate_labels'].get(candidate['id'])
                message = '已撤销上次提交。'
                if set(restored) - {'scene', 'presets'}:
                    message += '已恢复提交前的学习数据。'
                return {'edits': committed, 'rebuild': prepared['rebuild'], 'workbench': updated,
                        'can_undo': journal.available, 'message': message}

            actions.update({'reason-preview': reason_preview, 'reason-resolve': submitted(reason_resolve)})
            if journal is not None:
                actions['undo-review'] = undo_last

        def validate(edits):
            if workbench:
                opening_learning.validate_confirmed_walls(scan, edits)
                scan_review.guard_opening_edits(baseline, review.groups, edits)
            review.validate(edits)

        if fresh or open_boundary_applied:
            initial_geometry, _, committed = review.plan(ui_initial)
            if retained_wall_edits or retained_solid_openings or open_boundary_applied:
                show_reviewed_geometry(initial_geometry)
        if automatic:
            result = ui_initial
        else:
            source_path = getattr(args, 'input', None)
            photos = fire_picker.scene_photo_files(source_path) if workbench else ()
            photo_evidence = {}
            if workbench:
                if hasattr(args, 'scene_photos'):
                    photos, photo_evidence = args.scene_photos
                else:
                    from photo_review import prepare_evidence
                    photo_evidence, _ = prepare_evidence(source_path, photos, source_sha, baseline['geometry'].get('transform'),
                                                         root=ROOT)
            print('几何复核：确认分类和家具后继续。', flush=True)
            result = fire_picker.review_geometry(stage, groups=groups,
                                                 classes=CLASSES, preview=review.preview, validate=validate,
                                                 next_fire=next_fire and args.fire_at is None,
                                                 chair_material=review.chair_material(), initial=ui_initial,
                                                 regenerate=submitted(regenerate), training=training,
                                                 workbench=scan, workbench_actions=actions,
                                                 photos=photos, photo_evidence=photo_evidence,
                                                 dialog_host=getattr(args, 'generation_progress', None),
                                                 **({'navigation': navigation} if navigation else {}))
    else:
        if not (draft['labels'] or draft['chairs'] or draft.get('cabinet_specs') or portable['blocked'] or portable['advisory']):
            return True
        result = draft
    if result is None:
        return False
    if result.get('_workbench_action') == 'resume_case':
        return result
    with (journal.record(committed) if journal else nullcontext()):
        edits = review.apply(result)
        geometry = review.report['geometry']
        show_reviewed_geometry(geometry)
        learned, size_update, miss_update = commit(geometry, edits)
    labels = edits['labels']
    placed, placed_parts = additions_in(geometry, edits)
    auto_seat_ids = {item['pose']['id'] for item in portable['applied']
                     if item['pose'].get('origin') == 'learned_miss' and not item['pose'].get('replaces')}
    automatic_seats = [item['object_id'] for item in geometry.get('template_objects', [])
                       if item.get('object_id') in auto_seat_ids and item.get('box_indices')]
    additions = review_learning.audit_additions(baseline, review.groups, placed, parts_by_id=placed_parts)
    issue_routes = {key: {'class_label_supplied': key in labels,
                          'geometry_checks': [reason for reason in issue['reasons']
                                              if reason in ('size', 'angle', 'position', 'conflict')],
                          'instance_review': any(reason in ('duplicate', 'incorrect_detection')
                                                 for reason in issue['reasons'])}
                    for key, issue in edits['issues'].items()}
    review.report['review'] = {'edits': edits, 'restored_edits': initial, 'baseline_sha256': review.baseline_hash,
                               'fresh_generation': fresh,
                               'independent_recognition': independent,
                               'learning_scope': 'other_scans_by_source_sha256' if independent else 'scene_edits_and_review_models',
                               'retained_same_case_wall_edits': retained_wall_edits,
                               'retained_same_case_solid_openings': retained_solid_openings,
                               'learning_inference': learning, 'learning_update': learned,
                               'geometry_learning_inference': seat_suggestions, 'geometry_learning_update': size_update,
                               'training_mode': training, 'portable_geometry': portable,
                               'missed_seat_inference': misses, 'missed_seat_learning_update': miss_update,
                               'seat_verifier': verifier_receipt,
                               'automatic_seat_additions': automatic_seats,
                               'obst_pair_inference': paired, 'obst_pair_manual_feedback': paired_manual_receipts,
                               'iterations': iterations, 'undos': undo_receipts,
                               'issue_routing': issue_routes, 'added_object_evidence': additions,
                               'added_chairs_are_observed_point_labels': False}
    if workbench:
        review.report['review'].update(scan_scores=scan['scores'], aperture_suggestions=aperture_suggestions,
                                       aperture_feedback=aperture_receipts, shape_inference=shape_inference,
                                       open_boundary_suggestions=open_boundary_suggestions,
                                       open_boundary_applied=open_boundary_applied,
                                       open_boundary_feedback=open_boundary_receipts,
                                       shape_feedback=shape_receipts, geometry_regression=regression_receipts,
                                       geometry_regression_inference=regression_inference, reason_inference=reason_inference,
                                       reason_feedback=reason_history, automatic_reason_repairs=scan['automatic_repairs'])
        for name in ('block_review', 'scan_review', 'preset_review', 'opening_learning', 'open_boundary_learning', 'shape_learning',
                     'reason_repair', 'reason_feedback', 'repair_ml', 'shape_regression', 'review_undo'):
            review.report['code_sha256'][name] = sha(ROOT / 'code' / (name + '.py'))
        review.report['code_sha256']['bench_view'] = sha(ROOT / 'code' / 'bench_view.js')
    for name in ('scene_review', 'review_learning', 'seat_learning', 'seat_spec', 'miss_learning', 'seat_transfer',
                 'obst_learning', 'fire_picker'):
        review.report['code_sha256'][name] = sha(ROOT / 'code' / (name + '.py'))
    if workbench and policy != 'off':
        for name in ('seat_candidates', 'seat_verifier'):
            review.report['code_sha256'][name] = sha(ROOT / 'code' / (name + '.py'))
    review.report['code_sha256']['review_view'] = sha(ROOT / 'code' / 'review_view.js')
    stage.with_suffix('.json').write_text(json.dumps(review.report, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                         encoding='utf-8')
    print(f"已采用 {sum(bool(p.get('origin')) for p in edits['chairs'])} 条点云修正建议。", flush=True)
    adjusted = sum(bool(p.get('replaces')) for p in edits['chairs'])
    samples = len(learned['accepted'])
    summary = localized('Automatic geometry generated. ', '已生成自动几何。') if automatic else localized(
        'Geometry review confirmed. ', '已确认复核。')
    summary += localized(
        f'Class corrections: {len(labels)}. Adjusted seats: {adjusted}. '
        f'Seats added automatically: {len(automatic_seats)}. Seats added manually: {len(placed)}. New training examples: {samples}.',
        f'更正 {len(labels)} 个类别，调整 {adjusted} 件原有椅凳，自动补放 {len(automatic_seats)} 件椅凳，'
        f'手动补放 {len(placed)} 件，本次加入分类更新的样本 {samples} 个。',
    )
    print(summary, flush=True)
    open_count = sum(len(receipt['accepted']) for receipt in open_boundary_receipts)
    if open_count:
        print(f'本次记录了 {open_count} 面经确认的实际开敞边界。', flush=True)
    if edits['issues']:
        print(f"已记录 {len(edits['issues'])} 个对象的问题；原因本身不作为类别样本。", flush=True)
    if additions['chair_audits']:
        print(f"补放椅凳中有 {additions['candidate_count']} 个漏检候选，结果随 FDS 的 JSON 保存。", flush=True)
        for row in additions['chair_audits']:
            if row['reason'] in ('missed_detection', 'count_low'):
                print(f"新增椅凳 {row['id'].removeprefix('chair_new_')}：{row['note']}。", flush=True)
    return True


def write_export_report(path, report):
    report['ready'] = bool(report['quality']['passed'])
    report['verification'] = {'scope': 'static geometry and thermal input checks', 'solver_run': False}
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def audit_thermal_export(path, plan, case=None, *, collect_errors=False):
    import scenario
    import thermal

    placeholders = {row['id'] for row in plan['assignments'] if row['heat_model'] == 'unmodeled'}
    solids = {row['id'] for row in plan['assignments'] if row['heat_model'] == 'ht3d' and row['confirmed_solid']}
    sources = set()
    insulation = set()
    if case:
        for burner in case['burners'] or ([case['burner']] if case['burner'] else []):
            name = burner.get('name', scenario.CASE_PREFIX)
            faces = burner.get('faces', ())
            if faces:
                sources.update(f'{name}_SURF{i}' for i in range(1, len(faces) + 1))
            else:
                sources.add(name)
            if burner.get('block_xb'):
                placeholders.add(f'{name}_BLOCK')
        if case['settings']['wall_mode'] == 'adiabatic':
            insulation.add(scenario.ADIABATIC_ID)
    audit = thermal.audit if collect_errors else thermal.require
    checked = audit(path, geometry_only_ids=placeholders, prescribed_surfaces=sources, adiabatic_surfaces=insulation,
                    prescribed_wall_surfaces=scenario.prescribed_wall_surfaces(case) if case else None)
    if not checked['ok']:
        return checked
    if set(checked['ht3d_objects']) != solids:
        raise ValueError('导出的 HT3D 构件与已确认实心清单不一致。')
    removals = {row['id'] for row in plan['assignments'] if row.get('burn_away')}
    if set(checked['burn_away_objects']) != removals:
        raise ValueError('导出的 BURN_AWAY 构件与耗尽移除清单不一致。')
    return checked


def ht3d_contact_messages(audit, assignments):
    labels = {row['id']: row['category_label'] for row in assignments}
    grouped = {}
    for issue in audit['errors']:
        contact = issue.get('contact')
        if contact is None:
            continue
        source = contact.get('source')
        target = contact['target']
        key = (issue['code'], contact['axis'], labels.get(source, source), labels.get(target, target))
        grouped.setdefault(key, set()).add(target)
    axes = {'X': 'X', 'Y': 'Y', 'Z': 'Z（竖直）'}
    messages = []
    for (code, axis, source, target), ids in grouped.items():
        direction = axes[axis]
        examples = '、'.join(sorted(ids)[:3])
        if code == 'ht3d_contact_missing_exposed_axis':
            action = f'「{target}」有 {len(ids)} 个物块沿 {direction} 方向缺少对气体开放的 HT3D 边界'
        else:
            cause = '有效的实体材料' if code == 'ht3d_contact_missing_bulk' else '相容的 HT3D 端面'
            action = f'「{source}」沿 {direction} 方向的 HT3D 导热路径进入「{target}」，有 {len(ids)} 个接触物块缺少{cause}'
        messages.append(f'{action}（{examples}）。')
    return messages


HT3D_CONTACT_HELP = ('保留贴合几何时，可把受影响构件改为有明确层厚的 1D 导热。'
                     '继续使用 HT3D 时，请核对实际相接构件的实体材料和各方向的外露边界。')


def print_thermal_preview(plan):
    counts = plan['model_counts']
    print(f'导出前热学检查：一维材料层导热 {counts["surface1d"]} 件，三维实体导热（HT3D） {counts["ht3d"]} 件，'
          f'关闭固体导热 {counts["unmodeled"]} 件。质量按所选材料参数估算。', flush=True)
    if plan['unresolved_ids']:
        unknown = sorted((row for row in plan['assignments'] if row['heat_model'] == 'unmodeled'),
                         key=lambda row: (row['kind'] != 'support', row['id']))
        examples = '；'.join(f'{row["id"]} 几何体积 {row["geometry_volume_m3"]:.5g} 立方米'
                            for row in unknown[:4])
        print('关闭固体导热的物块示例：' + examples + '。逐件热学设置见同名 JSON。', flush=True)
    material_names = {row['id']: row['name'] for row in plan['material_choices']}
    shown = set()
    for row in plan['assignments']:
        key = (row['material'], row['heat_model'])
        if row['estimated_mass_kg'] is None or key in shown:
            continue
        shown.add(key)
        basis = 'OBST 实体体积' if row['heat_model'] == 'ht3d' else '最大单面面积乘材料层厚度'
        reference = row['reference_material_id'] or row['material']
        name = row.get('material_name') or material_names.get(reference, reference)
        source = '手动设置' if row['material_parameter_source'] == 'manual' else '预设'
        print(f'{row["id"]} 使用 {name}（{source}），几何体积 {row["geometry_volume_m3"]:.5g} 立方米'
              f'{localized(", ", "，")}按{basis}估算 {row["estimated_mass_kg"]:.5g} kg{localized(".", "。")}',
              flush=True)


def finalize(output, material_config, material_mode='thermal', mesh_count=4, heat_model='ht3d', solid_cell=None,
             *, format_deck=True, thermal_overrides=None, thermal_category_overrides=None,
             prescribed_faces_on=(), reactive_layers=(), export_chid=None, defer_thermal_audit=False):
    """Apply shared physics and partition policy to an exported deck."""
    output = Path(output).resolve()
    if not isinstance(material_config, dict):
        material_config = Path(material_config).resolve()
    if mesh_count not in (1, 4):
        raise ValueError('Only 1 or 4 Cartesian meshes are supported')
    sys.path.insert(0, str(ROOT / 'code'))
    import materials
    report_path = output.with_suffix('.json')
    record = json.loads(report_path.read_text(encoding='utf-8'))
    selection = {'config': material_config, 'mode': material_mode, 'geometry': record.get('geometry'),
                 'heat_model': heat_model, 'solid_cell': solid_cell, 'thermal_overrides': thermal_overrides,
                 'thermal_category_overrides': thermal_category_overrides}
    if not defer_thermal_audit:
        print_thermal_preview(materials.preview(output, **selection))
    assigned = materials.apply(output, **selection)
    record['materials'] = assigned
    import coupling
    paired = coupling.apply(output, assigned, geometry=record.get('geometry'), prescribed_faces_on=prescribed_faces_on,
                            reactive_on=reactive_layers)
    if mesh_count == 4:
        import meshes
        stage = output.with_name(output.stem + '_mesh4.fds')
        partition = meshes.convert(output, stage)
        os.replace(stage, output)
        partition['output'] = str(output)
        record['partition'] = partition
        record['export']['mesh_count'] = 4
        record['export']['mpi_processes'] = 4
        record['export']['omp_threads_per_process'] = 1
        record['code_sha256']['meshes'] = sha(ROOT / 'code' / 'meshes.py')
        if paired['coupled_count']:
            paired = coupling.reconcile_meshes(output, paired)
    record['coupling'] = paired
    record['code_sha256']['coupling'] = sha(ROOT / 'code' / 'coupling.py')
    if not defer_thermal_audit:
        record['thermal'] = audit_thermal_export(output, assigned)
    record['code_sha256']['thermal'] = sha(ROOT / 'code' / 'thermal.py')
    if format_deck:
        import deck_format
        deck_format.apply(output, geometry=record.get('geometry'))
        record['code_sha256']['deck_format'] = sha(ROOT / 'code' / 'deck_format.py')
    if export_chid is not None:
        set_export_chid(output, export_chid)
        record['export']['chid'] = export_chid
    record['physical_scope'] = ('Geometry volumes, reference 1-D layers, user-confirmed solid HT3D volumes, and unmodeled thermal data '
                                'are distinguished per OBST. Material identity and mass are not measured from the scan.')
    record['export']['sha256'] = sha(output)
    record['code_sha256']['materials'] = sha(ROOT / 'code' / 'materials.py')
    record['code_sha256']['fds_entry'] = sha(__file__)
    write_export_report(report_path, record)
    if not defer_thermal_audit:
        print('Material presets applied: ' + material_mode + '; conduction: ' + heat_model, flush=True)
    return 0


def output_occupied(path):
    return any(item.exists() or item.is_symlink() for item in (path, path.with_suffix('.json')))


def require_output_location(path):
    if os.name == 'nt' and path.resolve().is_relative_to(Path('D:/_神经网络').resolve()):
        raise ValueError('原始项目目录只用于保留旧数据，请选择其他导出目录。')


def case_output(directory, chid):
    from scenario import _chid

    folder = Path(directory.strip()).expanduser()
    if not folder.is_absolute() or not folder.is_dir():
        raise ValueError('请选择已存在的导出目录。')
    output = folder.resolve() / (_chid(chid) + '.fds')
    require_output_location(output)
    return output


def browse_output_directory(directory, fallback):
    import subprocess

    initial = Path(directory.strip()).expanduser()
    if not initial.is_absolute() or not initial.is_dir():
        initial = fallback
    process = run_python(Path(__file__), '--pick-output-directory', initial, *localized((), ('--CN',)),
                         capture_output=True, text=True, encoding='utf-8',
                         creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if process.returncode:
        raise ValueError('当前桌面无法打开目录浏览器，请直接输入导出目录。')
    return json.loads(process.stdout)


def next_case_path(path):
    from scenario import CHID_LENGTH

    prefix, _, version = path.stem.rpartition('_v')
    base = prefix if prefix and version.isascii() and version.isdecimal() else path.stem
    number = max(2, int(version) + 1) if base != path.stem else 2
    while True:
        suffix = f'_v{number}'
        candidate = path.with_name(base[:CHID_LENGTH - len(suffix)] + suffix + '.fds')
        if not output_occupied(candidate):
            return candidate
        number += 1


def set_export_chid(path, chid):
    from scenario import _chid, _get, _one, _quoted, _read, _rewrite

    chid = _chid(chid)
    _, text, records, bom = _read(path)
    head = _one(records, 'HEAD', required=True)
    if _get(head, 'CHID', '') != chid:
        header = _rewrite(head, 'HEAD', {'CHID': _quoted(chid)}, first=('CHID',))
        path.write_bytes((text[:head[1]] + header + text[head[2]:]).encode('utf-8-sig' if bom else 'utf-8'))


def finish_workbench(stage, output, args, *, automatic=False, navigation=None):
    import coupling
    import deck_format
    import fire
    import fire_picker
    import materials
    import scenario

    progress = getattr(args, 'generation_progress', None)
    if progress:
        progress.update('scenario', '正在按预设组织工况。' if automatic else '等待确认 Job ID、时间、边界、材料和火源。')
    original = stage.read_text(encoding='ascii')
    chid = scenario._chid(output.stem)
    source_report = stage.with_suffix('.json').read_bytes()
    defaults = scenario.defaults(stage, end=args.seconds, count=args.meshes, direction='XY', chid=chid)
    defaults['case_preset'] = {key: defaults[key] for key in (
        't_begin', 't_end', 'mesh_count', 'direction', 'ambient', 'radiation', 'gravity',
        'refinement', 'boundaries', 'frequencies', 'boundary_quantities', 'boundary_quantity_choices',
        'slices', 'burner', 'burners', 'wall_mode', 'pyrolysis', 'wind')}
    geometry = json.loads(source_report).get('geometry')

    def material_config():
        return materials.with_user_materials(args.materials, materials.USER_MATERIALS)

    def save_case_material(data):
        from preset_review import _edit_lock

        reference = data.get('pyrolysis_reference')
        parameters = data.get('pyrolysis_parameters', {})
        kinetics = None
        if reference is not None:
            if reference not in ('PINE', 'PU_FOAM') or not isinstance(parameters, dict):
                raise ValueError('请选择支持的热解参考材料并核对动力学参数。')
            preset = json.loads(fire.CATALOG.read_bytes())['materials']['MAT_' + reference]
            checked = fire.kinetic_parameters(preset, parameters)['manual_pyrolysis_parameters']
            kinetics = {'pyrolysis_reference': reference, 'pyrolysis_parameters': checked}
        elif parameters:
            raise ValueError('请先选择热解预设，再保存动力学参数。')
        entry = materials.user_material_entry(data, kinetics)
        with _edit_lock(materials.USER_MATERIALS):
            materials.save_user_material(entry, materials.USER_MATERIALS)
        choices = fire.kinetic_material_choices(materials._material_choices(material_config()))
        return {'material': next(row for row in choices if row['id'] == entry['id'])}

    def material_settings(settings):
        wall_mode = settings['wall_mode']
        heat = {'basic': 'geometry_only', 'default': 'surface1d', 'adiabatic': 'surface1d',
                'ht3d': args.heat_model}[wall_mode]
        overrides = settings.get('thermal_overrides') or {}
        categories = settings.get('thermal_category_overrides') or {}
        if wall_mode == 'adiabatic':
            shell_ids = {materials._string_field(block, 'ID')[0]
                         for name, _, _, block in materials._records(original) if name == 'OBST'}
            shell_ids = {identity for identity in shell_ids
                         if identity and identity.lower().split('_')[0] in scenario.SHELL}
            if (any(identity in shell_ids and row.get('construction') != 'unknown' for identity, row in overrides.items())
                    or any(kind in scenario.SHELL and row.get('construction') != 'unknown' for kind, row in categories.items())):
                raise ValueError('绝热围护面不能同时设置材料导热，请选择一种。')
            overrides = {**overrides, **{identity: {'construction': 'unknown'} for identity in shell_ids}}
        return {'heat_model': heat, 'solid_cell': args.solid_cell if heat == 'ht3d' else None,
                'thermal_overrides': overrides, 'thermal_category_overrides': categories}

    def preview_configuration(spec):
        settings = scenario._settings(spec)
        thermal_plan = materials.preview(stage, config=material_config(), geometry=geometry, **material_settings(settings))
        fire.kinetic_material_choices(thermal_plan['material_choices'])
        enabled, objects, removals = kinetic_request(settings, thermal_plan['effective_thermal_overrides'])
        plan = scenario.preview(stage, {**spec, 'pyrolysis': enabled}, thermal_assignments=thermal_plan['assignments'])
        scenario.add_wall_metadata(plan, thermal_plan['assignments'])
        reactive = set()
        if enabled:
            reactive = update_kinetic_mass(thermal_plan, objects, burn_away_ids=removals)
        solids = {row['id'] for row in thermal_plan['assignments'] if row['heat_model'] == 'ht3d'} | reactive
        burners = plan['burners'] or ([plan['burner']] if plan['burner'] else [])
        if any(not row.get('block_xb') and solids.intersection(row['support_ids']) for row in burners):
            raise ValueError('指定的规定火源面位于热解物块或 HT3D 实体上。请选择独立燃烧器，或选择普通 1D 表面。')
        return {**plan, 'thermal_plan': thermal_plan}

    defaults['thermal_plan'] = materials.preview(stage, config=material_config(), geometry=geometry,
                                                 **material_settings(defaults))
    fire.kinetic_material_choices(defaults['thermal_plan']['material_choices'])
    preset_fields = ('id', 'heat_model', 'reference_material_id', 'material', 'thermal_thickness_m', 'thermal_properties')
    defaults['thermal_preset_rows'] = [{key: row.get(key) for key in preset_fields}
                                       for row in defaults['thermal_plan']['assignments']]
    current_bounds = {row['id']: tuple(row['xb']) for row in defaults['thermal_plan']['assignments']}

    def restored_defaults(settings, old_bounds, explicit=()):
        restored = {**defaults, **{key: value for key, value in settings.items() if key in defaults}}
        for option, field in (('seconds', 't_end'), ('meshes', 'mesh_count')):
            if option in explicit:
                restored[field] = defaults[field]
        overrides = restored.get('thermal_overrides') or {}
        stale = {identity for identity in overrides
                 if identity not in old_bounds or old_bounds[identity] != current_bounds.get(identity)}
        if stale:
            message = '以下物块的几何已变，请重新确认其单件材料和导热：' + '、'.join(sorted(stale))
            if automatic:
                raise ValueError(message)
            remaining = {key: value for key, value in overrides.items() if key not in stale}
            restored.update(notice=message, thermal_overrides=remaining)
            if any(row.get('pyrolysis') for row in overrides.values()):
                restored['pyrolysis'] = any(row.get('pyrolysis') for row in
                                            [*remaining.values(), *restored['thermal_category_overrides'].values()])
        try:
            restored['thermal_plan'] = preview_configuration(restored)['thermal_plan']
        except (ValueError, TypeError) as exc:
            if automatic:
                raise
            restored.setdefault('notice', str(exc))
        return restored

    if navigation is not None and isinstance(navigation.get('draft'), dict):
        defaults = restored_defaults(navigation['draft'], navigation.get('geometry', current_bounds))
    elif (getattr(args, 'replace_output', False) and not getattr(args, 'fresh_recognition', False)
            and matching_export(output, args.input)):
        previous = json.loads(output.with_suffix('.json').read_bytes())
        settings = previous.get('scenario', {}).get('settings')
        if isinstance(settings, dict) and previous['source'].get('sha256') == json.loads(source_report)['source']['sha256']:
            old_volumes = {row['id']: tuple(row['xb']) for row in previous.get('materials', {}).get('assignments', ())}
            defaults = restored_defaults({**settings, 'chid': chid}, old_volumes, getattr(args, 'explicit_case_options', ()))
            print('已读取同一份点云和输出文件的上次工况。', flush=True)

    def build_case_deck(selected, configuration, staging):
        file = staging / 'configured.fds'
        file.write_text(original, encoding='ascii')
        file.with_suffix('.json').write_bytes(source_report)
        settings = configuration['settings']
        burners = configuration['burners'] or ([configuration['burner']] if configuration['burner'] else [])
        prescribed_faces_on = {identity for row in burners if not row.get('block_xb') for identity in row['support_ids']}
        effective = configuration['thermal_plan']['effective_thermal_overrides']
        enabled, objects, removals = kinetic_request(configuration['settings'], effective)
        layers = {row['id'] for row in configuration['thermal_plan']['assignments']
                  if row['heat_model'] == 'surface1d' and row.get('kinetic_material_id')}
        finalize(file, material_config(), 'thermal', 1, format_deck=False,
                 prescribed_faces_on=prescribed_faces_on, reactive_layers=layers,
                 defer_thermal_audit=True, **material_settings(settings))
        report = json.loads(file.with_suffix('.json').read_bytes())
        if enabled:
            reactive_ids = update_kinetic_mass(report['materials'], objects, burn_away_ids=removals)
            reactive_rows = [row for row in report['materials']['assignments'] if row['id'] in reactive_ids]
            layer_rows = [row for row in reactive_rows if row['heat_model'] == 'surface1d']
            bulk_rows = [row for row in reactive_rows if row['heat_model'] == 'ht3d']
            report['fire'] = fire.apply(file, pilot_enabled=False, object_ids=reactive_ids,
                                        layer_rows=layer_rows, bulk_rows=bulk_rows)
            report['code_sha256']['fire'] = sha(ROOT / 'code' / 'fire.py')
        case_report = scenario.apply(file, {**selected, 'pyrolysis': enabled}, thermal_assignments=report['materials']['assignments'])
        scenario.add_wall_metadata(case_report, report['materials']['assignments'])
        if report['coupling']['coupled_count'] and settings['wall_mode'] != 'adiabatic' and len(case_report['meshes']) > 1:
            report['coupling'] = coupling.reconcile_meshes(file, report['coupling'])
        return file, report, case_report

    def preview_case(spec):
        configuration = preview_configuration(spec)
        plan = configuration['thermal_plan']
        if not plan['model_counts']['ht3d']:
            return configuration
        with tempfile.TemporaryDirectory(prefix='thermal_preview_', dir=stage.parent) as folder:
            file, report, case_report = build_case_deck(spec, configuration, Path(folder))
            check = audit_thermal_export(file, report['materials'], case_report, collect_errors=True)
        messages = ht3d_contact_messages(check, plan['assignments'])
        if messages:
            plan['contact_check'] = {'messages': messages, 'help': HT3D_CONTACT_HELP, 'blocking': True}
        elif not check['ok']:
            plan['contact_check'] = {'messages': [row['message'] for row in check['errors'][:4]], 'blocking': True}
        elif not check['ht3d_contact_checked']:
            plan['contact_check'] = {'messages': ['当前网格或边界未纳入 HT3D 接触静态检查，需由原生 FDS 核验。'],
                                     'blocking': False}
        return configuration

    def export_case(selected, destination, staging):
        selected = {**selected, 'chid': destination.stem}
        if progress and navigation is None:
            progress.update('export', '正在组装并校验 FDS 配置。')
        configuration = preview_configuration(selected)
        file, report, case_report = build_case_deck(selected, configuration, staging)
        deck_format.apply(file, geometry=report.get('geometry'))
        check = audit_thermal_export(file, report['materials'], case_report, collect_errors=True)
        if not check['ok']:
            messages = ht3d_contact_messages(check, report['materials']['assignments'])
            if messages:
                remainder = f'另有 {len(messages) - 3} 类接触问题。' if len(messages) > 3 else ''
                raise ValueError(' '.join(['HT3D 接触检查未通过。', *messages[:3], remainder, HT3D_CONTACT_HELP]))
            audit_thermal_export(file, report['materials'], case_report)
        report['thermal'] = check
        print_thermal_preview(report['materials'])
        settings = case_report['settings']
        case_report['output'] = str(destination)
        case_report.pop('source', None)
        report['scenario'] = case_report
        report['export'].update(sha256=sha(file), chid=settings['chid'],
                                t_begin_seconds=settings['t_begin'], t_end_seconds=settings['t_end'],
                                mesh_count=len(case_report['meshes']), mesh_cells=case_report['total_cells'],
                                mpi_processes=case_report['mpi_processes'], omp_threads_per_process=case_report['omp_threads_per_process'])
        report['code_sha256']['scenario'] = sha(ROOT / 'code' / 'scenario.py')
        report['code_sha256']['deck_format'] = sha(ROOT / 'code' / 'deck_format.py')
        if settings['pyrolysis']:
            report['physical_scope'] += ' Reactive material kinetics use a shared propane surrogate.'
        write_export_report(file.with_suffix('.json'), report)
        replace = getattr(args, 'replace_output', False) and report['ready'] and (navigation is None or destination == output)
        publish(file, destination, args.input, replace_existing=replace)
        print('已生成工况 FDS：' + str(destination), flush=True)
        return settings

    def write_case(selected, destination):
        with tempfile.TemporaryDirectory(prefix='export_', dir=stage.parent) as folder:
            return export_case(selected, destination, Path(folder))

    if navigation is not None:
        def save_variant(settings, directory):
            destination = case_output(directory, settings.get('chid'))
            if output_occupied(destination) and not (
                    destination == output and getattr(args, 'replace_output', False) and matching_export(output, args.input)):
                raise ValueError('该目录已有同名文件，请修改 Job ID（CHID）或选择其他目录。')
            saved = write_case(settings, destination)
            if destination not in args.session_exports:
                args.session_exports.append(destination)
            next_chid = next_case_path(destination).stem
            navigation.update(draft=saved, draft_ui=None, next_chid=next_chid,
                              output_directory=str(destination.parent), geometry=current_bounds)
            if progress:
                progress.log('已导出 ' + str(destination))
            return {'output': str(destination), 'output_directory': str(destination.parent), 'next_chid': next_chid}

        nav = {'draft_ui': navigation.get('draft_ui'),
               'output_directory': navigation.get('output_directory', str(output.parent)),
               'next_chid': navigation.get('next_chid'),
               'last_output': str(args.session_exports[-1]) if args.session_exports else None}
        reply = fire_picker.configure_case(stage, defaults=defaults, preview=preview_case,
                                          validate=lambda spec: preview_configuration(spec)['settings'],
                                          dialog_host=progress, navigation=nav, export=save_variant,
                                          browse_directory=lambda directory: browse_output_directory(directory, output.parent),
                                          save_material=save_case_material)
        if isinstance(reply, dict) and reply.get('action') == 'review':
            draft = reply.get('draft') or navigation.get('draft') or defaults
            navigation.update(draft={key: value for key, value in draft.items() if key != 'thermal_plan'},
                              draft_ui=reply.get('draft_ui'), output_directory=reply['output_directory'],
                              geometry=current_bounds)
            return reply
        args.generation_cancelled = not args.session_exports
        return 0

    while True:
        selected = defaults if automatic else fire_picker.configure_case(
            stage, defaults=defaults, preview=preview_case,
            validate=lambda spec: preview_configuration(spec)['settings'], dialog_host=progress,
            save_material=save_case_material)
        if selected is None:
            args.generation_cancelled = True
            print('已取消工况设置，本次未写出 FDS。', flush=True)
            return 0
        try:
            write_case(selected, output)
            return 0
        except ValueError as exc:
            if automatic:
                raise
            defaults = {**defaults, **selected, 'notice': str(exc)}
            print(str(exc), flush=True)
            if progress:
                progress.update('scenario', '工况需调整，请按页面提示修改并确认。')


def kinetic_request(settings, effective):
    overrides = [*settings['thermal_overrides'].values(), *settings['thermal_category_overrides'].values()]
    if any(type(row[key]) is not bool for row in overrides for key in ('pyrolysis', 'burn_away') if key in row):
        raise ValueError('逐物块热解和耗尽移除开关必须为启用或关闭。')
    for row in overrides:
        if 'pyrolysis_parameters' not in row:
            continue
        if not row.get('pyrolysis'):
            raise ValueError('请先开启热解，再设置热解反应参数。')
        if not isinstance(row['pyrolysis_parameters'], dict):
            raise ValueError('热解反应参数必须按 FDS 参数名设置。')
    selected = {identity for identity, row in effective.items() if row.get('pyrolysis')}
    removals = {identity for identity, row in effective.items() if row.get('burn_away')}
    targeted = any('pyrolysis' in row for row in overrides)
    if removals - selected:
        raise ValueError('请先给要耗尽后移除的物块开启热解。')
    return (bool(selected) if targeted else settings['pyrolysis']), (selected if targeted else None), removals


def update_kinetic_mass(plan, object_ids=None, *, burn_away_ids=()):
    """Validate thermal construction and report the effective kinetic thermal inputs."""
    import fire
    import materials

    catalog = json.loads(fire.CATALOG.read_bytes())['materials']
    overrides = plan.get('effective_thermal_overrides', {})
    material_choices = {choice['id']: choice for choice in plan.get('material_choices', [])}
    changed = set()
    for part in plan['assignments']:
        key = part['id']
        removable = key in burn_away_ids
        one_dimensional = part['construction'] == 'thin' and part['heat_model'] == 'surface1d'
        if object_ids is not None and key not in object_ids:
            continue
        if removable and not one_dimensional:
            raise ValueError(key + '：BURN_AWAY 需要有明确层厚的 1D 导热。FDS 的 HT3D 不支持 BURN_AWAY。')
        if removable and part['geometry_volume_m3'] <= 0:
            raise ValueError(key + '：BURN_AWAY 需要有体积的物块。')
        if part['heat_model'] != 'ht3d' and not (object_ids is not None and one_dimensional):
            continue
        identity = 'MAT_' + materials._id(part['material'])
        material_id = part.get('reference_material_id') or part['material']
        choice = material_choices.get(material_id, {})
        library_reference = choice.get('pyrolysis_reference')
        base = 'MAT_' + materials._id(library_reference or material_id)
        if base not in catalog:
            continue
        thermal_inputs = part['thermal_properties'] if library_reference else part.get('manual_thermal_properties', {})
        properties, curves = fire.kinetic_inputs(catalog[base], thermal_inputs)
        library_parameters = (choice.get('pyrolysis_parameters') or {}) if library_reference else {}
        parameters = {**library_parameters, **(overrides.get(key, {}).get('pyrolysis_parameters') or {})}
        part.update(fire.kinetic_parameters(catalog[base], parameters, object_id=key))
        part['kinetic_reference_material_id'] = base
        part['kinetic_thermal_properties'] = thermal_inputs
        density = properties['density']
        part['thermal_properties'] = properties
        part['kinetic_curves'] = curves
        part['density_kg_m3'] = density
        part['estimated_mass_kg'] = density * part['thermal_volume_m3']
        part['kinetic_material_id'] = fire.kinetic_material_id(identity, removable, part['manual_pyrolysis_parameters'])
        part['burn_away'] = removable
        if removable:
            part['burn_away_mass_basis'] = 'FDS cell and assigned thermal layer; no imposed bulk fuel mass'
        changed.add(key)
    if object_ids is not None and object_ids - changed:
        raise ValueError('以下物块需要明确 1D 层厚或确认 HT3D 实心，再选有热解预设的材料：' + ', '.join(sorted(object_ids - changed)))
    if not changed:
        raise ValueError('没有可用的热解物块。请选择 1D 层或已确认的 HT3D 实心，并指定有热解预设的材料。')
    return changed


def finish_fire(stage, output, args):
    import deck_format
    import fire
    import fire_picker
    stage_report = stage.with_suffix('.json')
    report = json.loads(stage_report.read_text(encoding='utf-8'))
    update_kinetic_mass(report['materials'])

    progress = getattr(args, 'generation_progress', None)
    if progress:
        progress.update('scenario', '设置点火位置和火源参数。')
    print('3/3 Select ignition and export the reactive HT3D deck', flush=True)
    selection = (fire_picker.select_patch(stage, args.fire_at) if args.fire_at is not None else
                 fire_picker.pick_fire(stage, settings={'power_kw': args.fire_kw, 'duration_s': args.fire_duration},
                                       dialog_host=progress))
    if selection is None:
        args.generation_cancelled = True
        print('已取消点火选址，本次未输出 FDS。', flush=True)
        return 0
    if progress:
        progress.update('export', '正在写出材料、火源和 FDS 配置。')
    power_kw = selection.get('power_kw', args.fire_kw)
    duration_s = selection.get('duration_s', args.fire_duration)
    report['fire'] = fire.apply(stage, selection, power_kw=power_kw,
                                duration_s=duration_s, end_seconds=args.seconds)
    deck_format.apply(stage, geometry=report.get('geometry'))
    report['thermal'] = audit_thermal_export(stage, report['materials'])
    report['physical_scope'] += ' Confirmed compatible solids use reference kinetics and a propane surrogate.'
    report['source']['display_copy'] = str(args.input.resolve())
    report['thermal']['path'] = str(output)
    report['materials']['file'] = str(output)
    report['materials']['note'] = 'The fire report lists compatible confirmed solids using a separate kinetic material.'
    report['export'].update(file=str(output), sha256=sha(stage), t_end_seconds=args.seconds)
    for name in ('fire', 'fire_picker', 'deck_format'):
        report['code_sha256'][name] = sha(ROOT / 'code' / (name + '.py'))
    write_export_report(stage_report, report)
    publish(stage, output, args.input)
    print('已生成点火 FDS：' + str(output), flush=True)
    return 0


def publish(stage, output, source, *, replace_existing=False):
    sys.path.insert(0, str(ROOT / 'code'))
    from review_learning import _exclusive

    stage_report = stage.with_suffix('.json')
    report = json.loads(stage_report.read_bytes())
    require_output_location(output)
    report['export']['file'] = str(output)
    report['source']['display_copy'] = str(source.resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.fire_', dir=output.parent) as folder:
        local = Path(folder) / 'model.fds'
        local_report = local.with_suffix('.json')
        output_report = output.with_suffix('.json')
        previous_report = local.with_name('previous.json')
        shutil.copyfile(stage, local)
        set_export_chid(local, output.stem)
        report['export'].update(chid=output.stem, sha256=sha(local))
        local_report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        key = hashlib.sha256(os.path.normcase(str(output.resolve())).encode()).hexdigest()
        lock = ROOT / '.cache' / 'export_locks' / key
        with _exclusive(lock):
            if output_occupied(output):
                if not replace_existing or not matching_export(output, source):
                    raise FileExistsError('输出位置已有其他文件：' + str(output))
                shutil.copyfile(output_report, previous_report)
            os.replace(local_report, output_report)
            try:
                os.replace(local, output)
            except OSError:
                if previous_report.exists():
                    os.replace(previous_report, output_report)
                else:
                    output_report.unlink()
                raise


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(errors='backslashreplace')
    try:
        set_language(sys.argv[1:])
        if len(sys.argv) in (3, 4) and sys.argv[1] == '--pick-output-directory' and sys.argv[3:] in ([], ['--CN']):
            sys.stdout.write(json.dumps(choose_output_directory(sys.argv[2]), ensure_ascii=False) + '\n')
            raise SystemExit(0)
        delegated = delegate_entry(__file__)
        raise SystemExit(main() if delegated is None else delegated)
    except (EntryError, ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)

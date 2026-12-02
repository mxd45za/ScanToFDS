"""Select a project Python and child environment for the current OS."""
from __future__ import annotations

import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

from localization import console


ROOT = Path(__file__).resolve().parent


class EntryError(RuntimeError):
    pass


def platform_name():
    if sys.platform == 'win32':
        return 'Windows'
    if sys.platform.startswith('linux'):
        return 'Linux'
    raise EntryError(f'当前入口支持 Windows 和 Linux。检测到 {sys.platform}。')


def python_for(root=ROOT):
    """Stay on the current OS; use the project environment if provisioned."""
    platform = platform_name()
    location = ('win', 'Scripts', 'python.exe') if platform == 'Windows' else ('space', 'bin', 'python')
    executable = location[1:]
    if (root.parent / 'cases').is_dir():
        bundled = root.parent.joinpath('.venv', *executable)
        if bundled.is_file():
            return bundled
    candidate = root.joinpath('env', *location)
    if candidate.is_file():
        return candidate
    if not sys.executable:
        raise EntryError(f'找不到 {platform} 本地 Python。')
    return Path(sys.executable)


def child_env(root=ROOT, *, photo=False):
    platform = platform_name()
    cache = root / '.cache'
    locations = {
        'HF_HOME': cache / 'hf', 'HF_HUB_CACHE': cache / 'hf' / 'hub',
        'TORCH_HOME': cache / 'torch', 'XDG_CACHE_HOME': cache / 'xdg',
        'TMPDIR': cache / 'tmp', 'PYTHONPYCACHEPREFIX': cache / 'pycache',
    }
    if photo:
        locations['YOLO_CONFIG_DIR'] = cache / 'photo_support' / 'yolo'
        (locations['YOLO_CONFIG_DIR'] / 'Ultralytics').mkdir(parents=True, exist_ok=True)
    for folder in locations.values():
        folder.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({name: str(path) for name, path in locations.items()})
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONUTF8='1', PYTHONIOENCODING='utf-8',
               PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    module_paths = [str(root)]
    if photo:
        env.update(YOLO_AUTOINSTALL='false', MPLBACKEND='Agg')
        linux_overlay = root / 'env' / 'photo' / 'lib'
        if platform == 'Linux' and linux_overlay.is_dir():
            module_paths.append(str(linux_overlay))
    if env.get('PYTHONPATH'):
        module_paths.append(env['PYTHONPATH'])
    env['PYTHONPATH'] = os.pathsep.join(module_paths)
    return env


def run_python(script, *args, root=ROOT, photo=False, on_line=None, stream=False, **options):
    """Launch the original scripts with ordinary paths and the native interpreter."""
    script = Path(script)
    if not script.is_absolute():
        script = root / script
    command = [str(python_for(root)), str(script), *(str(value) for value in args)]
    env = child_env(root, photo=photo)
    if on_line is None and not stream:
        return subprocess.run(command, cwd=root, env=env, **options)
    with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding='utf-8', errors='replace', bufsize=1, **options) as process:
        for line in process.stdout:
            if on_line is None or not on_line(line.rstrip()):
                console(line.rstrip('\n'), flush=True)
        return subprocess.CompletedProcess(command, process.wait())


def delegate_entry(script):
    """Move the CLI itself into the native project environment before importing heavy modules."""
    local = python_for()
    if os.path.normcase(os.path.abspath(local)) == os.path.normcase(os.path.abspath(sys.executable)):
        return None
    return subprocess.run([str(local), str(Path(script).resolve()), *sys.argv[1:]],
                          env=child_env()).returncode


def recorded_path(value, root=ROOT):
    """Locate a legacy recorded file in this checkout without converting new inputs."""
    candidate = Path(value)
    if candidate.exists():
        return candidate
    text = str(value).replace('\\', '/')
    if sys.platform == 'win32':
        drive = re.fullmatch(r'/mnt/([a-zA-Z])/(.*)', text)
        if drive:
            native = Path(f'{drive[1]}:/{drive[2]}')
            if native.exists():
                return native
    parts = PurePosixPath(text).parts
    project_names = {root.name.casefold(), '_神经网络2'}
    if '..' not in parts:
        for index, name in enumerate(parts):
            if name.casefold() in project_names:
                relocated = root.joinpath(*parts[index + 1:])
                if relocated.is_file():
                    return relocated
    return candidate

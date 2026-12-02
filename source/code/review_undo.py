"""Record and safely reverse the most recent submission on this geometry baseline."""
from __future__ import annotations

from base64 import b64decode, b64encode
from contextlib import ExitStack, contextmanager
import copy
import hashlib
import json
from pathlib import Path

from materials import _atomic_write
from review_learning import _exclusive, _publish


SCHEMA = 'review_undo_v1'
HISTORY_SCHEMA = 'review_undo_history_v1'
MAX_STEPS = 20


def _read(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def _fingerprint(contents):
    return hashlib.sha256(contents).hexdigest() if contents is not None else None


def _replace(path, contents):
    if contents is None:
        path.unlink(missing_ok=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(path, contents)


class ReviewUndo:
    def __init__(self, path, files):
        self.path = Path(path).resolve()
        self.files = {key: Path(file).resolve() for key, file in files.items()}
        if len(set(self.files.values())) != len(self.files) or self.path in self.files.values():
            raise ValueError('复核撤销的数据路径重叠。')
        # All workbenches for this project share a lock across submission and
        # rollback. Individual learning writers still use their native locks.
        self.submit_lock = self.path.parent / 'submit'

    @property
    def available(self):
        return self.path.is_file()

    def _steps(self):
        raw = _read(self.path)
        if raw is None:
            return []
        try:
            document = json.loads(raw)
            if document['schema'] == SCHEMA:
                return [document]
            if document['schema'] == HISTORY_SCHEMA and isinstance(document['steps'], list) and document['steps']:
                return document['steps']
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError('无法读取本次撤销记录，请保留当前复核。') from exc
        raise ValueError('无法读取本次撤销记录，请保留当前复核。')

    def _save(self, steps):
        if steps:
            _publish(self.path, {'schema': HISTORY_SCHEMA, 'steps': steps[-MAX_STEPS:]})
        else:
            self.path.unlink()

    @contextmanager
    def _file_locks(self, keys):
        with ExitStack() as stack:
            for path in sorted((self.files[key] for key in keys), key=str):
                stack.enter_context(_exclusive(path))
            yield

    @contextmanager
    def record(self, previous_edits):
        """Run one user submission and remember the files that it changed."""
        with _exclusive(self.submit_lock):
            steps = self._steps()
            previous_edits = copy.deepcopy(previous_edits)
            before = {key: _read(path) for key, path in self.files.items()}
            receipt = {'recorded': False}
            try:
                yield receipt
                after = {key: _read(path) for key, path in self.files.items()}
                changes = {
                    key: {'before': b64encode(before[key]).decode('ascii') if before[key] is not None else None,
                          'after_sha256': _fingerprint(after[key])}
                    for key in before if before[key] != after[key]
                }
                if changes:
                    self._save([*steps, {'schema': SCHEMA, 'previous_edits': previous_edits, 'changes': changes}])
                    receipt['recorded'] = True
            except Exception:
                with self._file_locks(before):
                    for key, prior in before.items():
                        path = self.files[key]
                        if _read(path) != prior:
                            _replace(path, prior)
                raise

    def restore(self, *, validate=None):
        """Undo one commit if its model files have not since been changed."""
        with _exclusive(self.submit_lock):
            steps = self._steps()
            if not steps:
                raise ValueError('当前几何没有可撤销的提交。')
            try:
                step = steps[-1]
                changes = step['changes']
                edits = step['previous_edits']
                if step['schema'] != SCHEMA or not changes or not isinstance(edits, dict) or not isinstance(changes, dict):
                    raise ValueError('invalid record')
                for row in changes.values():
                    digest = row['after_sha256']
                    if digest is not None and (not isinstance(digest, str) or len(digest) != 64
                                               or any(c not in '0123456789abcdef' for c in digest)):
                        raise ValueError('invalid digest')
                before = {key: b64decode(row['before'], validate=True) if row['before'] is not None else None
                          for key, row in changes.items()}
                if changes.keys() - self.files.keys():
                    raise ValueError('unknown data key')
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError('无法读取本次撤销记录，请保留当前复核。') from exc
            with self._file_locks(changes):
                current = {key: _read(self.files[key]) for key in changes}
                if any(_fingerprint(current[key]) != row.get('after_sha256') for key, row in changes.items()):
                    raise ValueError('提交后有更新的复核或学习数据，撤销会覆盖这些修改。请核对最新记录。')
                if validate is not None:
                    validate(edits)
                applied = []
                try:
                    for key, prior in before.items():
                        _replace(self.files[key], prior)
                        applied.append(key)
                    self._save(steps[:-1])
                except Exception:
                    for key in reversed(applied):
                        _replace(self.files[key], current[key])
                    raise
            return {'edits': edits, 'restored': sorted(changes)}

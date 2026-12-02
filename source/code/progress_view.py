"""Read-only progress dashboard for a local PLY-to-FDS run."""

from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
from threading import Event, Lock, Thread
from time import monotonic
from urllib.parse import urlsplit
import webbrowser

from localization import console, display_payload, display_text, page as localized_page


STAGES = {
    'read': '读取点云',
    'recognize': '点云识别',
    'geometry': '生成几何',
    'review': '复核模型',
    'scenario': '设置工况',
    'export': '校验并导出',
}
GEOMETRY_LABELS = {
    'structure': '房间结构',
    'cabinet': '柜体',
    'seats': '座椅',
    'backs': '靠背',
    'sofa': '沙发',
}
PREVIEW_EVENT = '@GFDS_PREVIEW@'
PREVIEW_LABELS = {
    'raw': '原始点云',
    'sampled': '体素代表点',
    'labels': '分类点云',
    'geometry': '几何草稿',
}


class GenerationProgress:
    """Serve one browser page until the generation process exits."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.address = None
        self.origin = None
        self._server = None
        self._thread = None
        self._lock = Lock()
        self._terminal_frames_seen = Event()
        self._started = monotonic()
        self._last_poll = None
        self._stage = 'read'
        self._status = 'running'
        self._message = ''
        self._dialog = None
        self._stages = {
            name: {'id': name, 'label': label, 'status': 'current' if name == 'read' else 'pending', 'detail': ''}
            for name, label in STAGES.items()
        }
        self._logs = deque(maxlen=60)
        self._counts = {}
        self._preview = None
        self._preview_data = b'null'
        self._preview_revision = 0
        self._frames = deque(maxlen=24)
        self._source = str(Path(__file__).resolve().parents[1] / 'scantofds.py')

    def __enter__(self):
        if not self.enabled:
            return self
        self._started = monotonic()
        source = Path(__file__).with_name('progress_view.html').read_text(encoding='utf-8')
        page = localized_page(source, 'progress').encode('utf-8')
        token = '/' + secrets.token_urlsafe(24) + '/'
        dashboard = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_GET(self):
                if self.headers.get('Host') != f'127.0.0.1:{self.server.server_port}':
                    self.send_error(404)
                    return
                if self.path == token:
                    self.reply(page, 'text/html; charset=utf-8')
                elif self.path == token + 'state':
                    payload = dashboard._snapshot()
                    data = json.dumps(display_payload(payload), ensure_ascii=False).encode('utf-8')
                    self.reply(data, 'application/json; charset=utf-8')
                    if payload['status'] != 'running' and payload['preview'] is None:
                        dashboard._terminal_frames_seen.set()
                elif self.path == token + 'preview':
                    with dashboard._lock:
                        data = dashboard._preview_data
                    self.reply(data, 'application/json; charset=utf-8')
                elif self.path.startswith(token + 'frames?after='):
                    after = self.path[len(token + 'frames?after='):]
                    if not re.fullmatch(r'[0-9]{1,10}', after):
                        self.send_error(400)
                        return
                    data, terminal = dashboard._frames_after(int(after))
                    self.reply(data, 'application/json; charset=utf-8')
                    if terminal:
                        dashboard._terminal_frames_seen.set()
                else:
                    self.send_error(404)

            def reply(self, data, content_type):
                self.send_response(200)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(len(data)))
                self.send_header('Cache-Control', 'no-store')
                self.send_header('X-Content-Type-Options', 'nosniff')
                self.send_header('Referrer-Policy', 'no-referrer')
                self.send_header(
                    'Content-Security-Policy',
                    "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; "
                    "style-src 'unsafe-inline'; frame-src http://127.0.0.1:*; frame-ancestors 'none'; base-uri 'none'",
                )
                self.end_headers()
                self.wfile.write(data)

        self._server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.origin = f'http://127.0.0.1:{self._server.server_port}'
        self.address = self.origin + token
        self._thread = Thread(
            target=self._server.serve_forever, kwargs={'poll_interval': .1}, daemon=True,
        )
        self._thread.start()
        console(f'在浏览器查看生成进度：{self.address}', flush=True)
        Thread(target=webbrowser.open, args=(self.address,), daemon=True).start()
        return self

    def __exit__(self, error_type, error, _traceback):
        if self._server is None:
            return
        if self._status == 'running':
            if isinstance(error, KeyboardInterrupt):
                self.finish('已取消生成。', cancelled=True)
            elif error:
                self.finish(str(error), failed=True)
            else:
                self.finish('生成已结束。')
        if self._last_poll is None or monotonic() - self._last_poll < 2:
            self._terminal_frames_seen.wait(1.3)
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
        self._server = None

    def _snapshot(self):
        with self._lock:
            self._last_poll = monotonic()
            return {
                'stages': [dict(item) for item in self._stages.values()],
                'stage': self._stage,
                'status': self._status,
                'message': self._message,
                'logs': list(self._logs),
                'counts': dict(self._counts),
                'dialog': self._dialog,
                'preview': self._preview,
                'elapsed': int(self._last_poll - self._started),
                'source': self._source,
            }

    def _frames_after(self, revision):
        with self._lock:
            frames = [data for number, data in self._frames if number > revision]
            terminal = self._status != 'running'
        return b'{"frames":[' + b','.join(frames) + b']}', terminal

    def update(self, stage, detail=None):
        if not self.enabled:
            return
        with self._lock:
            self._advance(stage, detail)

    def _advance(self, stage, detail):
        item = self._stages[stage]
        if self._stage != stage:
            previous = self._stages[self._stage]
            if previous['status'] == 'current':
                previous['status'] = 'done'
            self._dialog = None
            self._stage = stage
        item['status'] = 'current'
        if detail is not None:
            item['detail'] = str(detail)

    def skip(self, stage, detail=None):
        if not self.enabled:
            return
        with self._lock:
            item = self._stages[stage]
            item.update(status='skipped', detail=str(detail or '本次流程跳过。'))
            if stage == self._stage:
                self._dialog = None

    def log(self, line):
        """Consume structured preview records and retain ordinary log text."""
        if not self.enabled:
            return False
        line = str(line).strip()
        if not line:
            return False
        if line.startswith(PREVIEW_EVENT):
            try:
                event = json.loads(line[len(PREVIEW_EVENT):])
                self.set_preview(event['snapshot'], event.get('label'))
            except (TypeError, KeyError, ValueError, AttributeError):
                pass  # A preview event must not stop the generation process.
            return True
        with self._lock:
            match = re.search(r'原点云 ([\d,]+) 点，代表点 ([\d,]+) 个', line)
            if match:
                self._counts['points'], self._counts['representatives'] = (
                    int(value.replace(',', '')) for value in match.groups()
                )
            if self._stage == 'read' and (match or line.startswith(('正在校验 CPU 算子', '开始 CPU 模型前向'))):
                self._advance('recognize', '对代表点执行 CPU 语义分类，再将类别映射回原始点云。')
            if line.startswith('{'):
                try:
                    row = json.loads(line)
                except ValueError:
                    row = {}
                if isinstance(row, dict):
                    stage = GEOMETRY_LABELS.get(row.get('stage'))
                    if stage and isinstance(row.get('obst'), int):
                        count = row['obst']
                        self._counts['obst'] = count
                        line = f'{stage}已处理 · 当前 {count} 个 OBST'
                    elif isinstance(row.get('summary'), dict) and isinstance(row['summary'].get('obst_count'), int):
                        count = row['summary']['obst_count']
                        self._counts['obst'] = count
                        line = f'已生成几何草稿 · {count} 个 OBST'
            self._logs.append({'elapsed': int(monotonic() - self._started), 'text': line[:600]})
        return False

    def set_preview(self, snapshot, label=None):
        if not self.enabled:
            return
        kind = snapshot['kind']
        if kind not in PREVIEW_LABELS:
            raise ValueError('预览数据类型不受支持。')
        count = snapshot['count']
        if not isinstance(count, int) or count < 0:
            raise ValueError('预览数据数量无效。')
        label = label.strip() if isinstance(label, str) and label.strip() else PREVIEW_LABELS[kind]
        with self._lock:
            revision = self._preview_revision + 1
            frame = display_payload({**snapshot, 'revision': revision})
            data = json.dumps({**frame, 'label': display_text(label)}, ensure_ascii=False, allow_nan=False)
            self._preview_data = data.encode('utf-8')
            self._preview_revision = revision
            self._frames.append((revision, self._preview_data))
            self._preview = {'kind': kind, 'revision': revision, 'count': count, 'label': label}
            count_key = {'raw': 'points', 'sampled': 'representatives', 'geometry': 'obst'}.get(kind)
            if count_key:
                self._counts[count_key] = count

    def open_dialog(self, url):
        if self._server is None:
            return False
        parsed = urlsplit(url)
        if parsed.scheme != 'http' or parsed.hostname != '127.0.0.1' or parsed.username is not None:
            raise ValueError('工作台地址必须位于本机。')
        with self._lock:
            self._dialog = url
        return True

    def finish(self, message, failed=False, *, cancelled=False):
        if not self.enabled:
            return
        with self._lock:
            status = 'failed' if failed else 'cancelled' if cancelled else 'done'
            self._status = status
            current = self._stages[self._stage]
            if current['status'] == 'current':
                current['status'] = status
            self._message = str(message)
            self._dialog = None

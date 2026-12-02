"""Localize the browser and console without changing saved case data."""
from __future__ import annotations

import builtins
from functools import lru_cache
import json
from pathlib import Path
import re


_language = 'en'
_catalog_dir = Path(__file__).parent / 'code' / 'locales'
_display_fields = frozenset({
    'label', 'name', 'summary', 'message', 'error', 'text', 'detail', 'notice', 'reason',
    'description', 'warning', 'wind_warning', 'material', 'basis', 'category_label', 'material_name',
    'sample_notes', 'open_boundary_hint', 'diagnostics',
})
_label_maps = frozenset({'classes', 'issue_reasons', 'addition_reasons', 'cabinet_types', 'cabinet_materials'})
_label_fields = frozenset({'label', 'name', 'material', 'category_label', 'material_name'})
_data_fields = frozenset({'points', 'xyz', 'rgb', 'vertices', 'corners', 'xb', 'ijk', 'draft_ui'})
_numbered_label = re.compile(r'(.+?)(\s+[0-9]+(?:[a-zA-Z])?)\Z')


def set_language(argv):
    global _language
    options = argv[:argv.index('--')] if '--' in argv else argv
    _language = 'zh-CN' if '--CN' in options else 'en'


def localized(english, chinese):
    return chinese if _language == 'zh-CN' else english


@lru_cache(maxsize=None)
def _catalog(name):
    return json.loads((_catalog_dir / f'{name}_en.json').read_text(encoding='utf-8'))


@lru_cache(maxsize=None)
def _translations(names, *, descriptive=False):
    terms = {key: value for name in names for key, value in _catalog(name).items()
             if not descriptive or len(key) > 2}
    pattern = re.compile('|'.join(map(re.escape, sorted(terms, key=len, reverse=True))))
    return terms, pattern


def _replace(value, *names, descriptive=False):
    terms, pattern = _translations(names, descriptive=descriptive)
    return pattern.sub(lambda match: terms.get(match[0], match[0]), value)


def page(source, name):
    rendered = source if _language == 'zh-CN' else _replace(source, name)
    formatter = _catalog_dir.parent / 'ui_punctuation.js'
    return rendered.replace('<script>', '<script>\n' + formatter.read_text(encoding='utf-8') + '\n</script>\n<script>', 1)


def display_text(text, *, label=False):
    if _language == 'zh-CN' or not isinstance(text, str):
        return text
    labels = _catalog('backend')
    if text in labels:
        return labels[text]
    if label:
        match = _numbered_label.fullmatch(text)
        if match and match[1] in labels:
            return labels[match[1]] + match[2]
        return text
    return _replace(text, 'backend', 'console', descriptive=True)


def display_payload(value, field=''):
    if _language == 'zh-CN' or field in _data_fields:
        return value
    if isinstance(value, dict):
        if field in _label_maps:
            return {key: display_text(item, label=True) for key, item in value.items()}
        translated = {key: item if key == 'name' and (value.get('user_defined') or 'url' in value)
                      else display_payload(item, key) for key, item in value.items()}
        if field == 'material_choices' and not value.get('user_defined') and 'note' in value:
            translated['note'] = display_text(value['note'])
        return translated
    if isinstance(value, (list, tuple)):
        return [display_payload(item, field) for item in value]
    if field in _display_fields:
        return display_text(value, label=field in _label_fields)
    return value


def console(*values, **kwargs):
    if _language == 'en':
        values = tuple(display_text(value) if isinstance(value, str) and not value.lstrip().startswith(('{', '['))
                       else value for value in values)
    builtins.print(*values, **kwargs)

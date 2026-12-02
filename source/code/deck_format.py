"""Organize generated FDS namelists for export."""
from __future__ import annotations

from collections import Counter
import re

import materials


SECTIONS = (
    ('HEAD',),
    ('MESH', 'MULT', 'TRNX', 'TRNY', 'TRNZ'),
    ('TIME', 'MISC', 'RADI', 'PRES', 'WIND', 'CLIP', 'COMB'),
    ('SPEC', 'REAC', 'PART', 'PROP'),
    ('MATL',),
    ('SURF', 'RAMP', 'TABL'),
    ('OBST', 'GEOM'),
    ('HOLE',),
    ('VENT', 'HVAC'),
    ('INIT', 'ZONE'),
    ('DUMP',),
    ('DEVC', 'CTRL', 'BNDF', 'SLCF', 'ISOF', 'SM3D', 'PROF'),
)
SECTION_BY_RECORD = {name: index for index, names in enumerate(SECTIONS) for name in names}
UNLISTED_SECTION = len(SECTIONS)
OBST_SECTION = SECTION_BY_RECORD['OBST']
LABELS = {'table': 'desk', 'station': 'desk', 'platform': 'desk', 'door': 'door', 'window': 'window',
          'floor': 'floor', 'ceiling': 'ceiling', 'wall': 'wall', 'column': 'column', 'beam': 'beam',
          'chair': 'chair', 'sofa': 'sofa', 'cabinet': 'cabinet', 'bookcase': 'bookcase', 'board': 'board',
          'computer': 'computer', 'bed': 'bed', 'equipment': 'equipment', 'support': 'support',
          'clutter': 'clutter', 'burner': 'burner'}
CABINET_LABELS = {'bookcase': 'bookcase', 'storage_cabinet': 'storage cabinet',
                  'electrical_cabinet': 'electrical cabinet', 'server_rack': 'server rack'}


def _object_labels(records, geometry):
    owners = {}
    if geometry and geometry.get('boxes'):
        from scene_review import groups_for

        for group in groups_for(geometry):
            kind = group['kind']
            label = LABELS.get(kind, 'object')
            if kind in materials.CABINET_KINDS:
                values = {(geometry['boxes'][i].get('cabinet_type'),
                           geometry['boxes'][i].get('cabinet_type_source')) for i in group['part_indices']}
                if len(values) == 1:
                    cabinet_type, source = next(iter(values))
                    if source in ('confirmed', 'predicted_class') and cabinet_type in CABINET_LABELS:
                        label = CABINET_LABELS[cabinet_type]
                        if source == 'predicted_class':
                            label += ' candidate'
            for part in group['parts']:
                owners[part] = (group['id'], label)

    labels = {}
    counts = Counter()
    by_owner = {}
    for index, (_, _, _, block) in enumerate(records):
        identity, _ = materials._string_field(block, 'ID')
        prefix = re.split(r'[^a-z]+', (identity or '').lower(), maxsplit=1)[0]
        if (identity or '').startswith('FDS_CASE_BURNER'):
            prefix = 'burner'
        owner, label = owners.get(identity, (index, LABELS.get(prefix, 'object')))
        if owner not in by_owner:
            counts[label] += 1
            by_owner[owner] = f'{label} {counts[label]}'
        labels[index] = by_owner[owner]
    return labels


def _obst_bounds(record):
    block = record[3]
    if re.search(r'\bMULT_ID\s*=', block, re.I):
        return None
    try:
        return materials._coords(block)
    except ValueError:
        return None


def _may_interact(left, right):
    return (left is None or right is None
            or all(min(left[i + 1], right[i + 1]) >= max(left[i], right[i]) for i in (0, 2, 4)))


def _group_order(records, groups):
    """Move a part next to its object only across noninteracting OBSTs."""
    order = list(range(len(records)))
    bounds = [_obst_bounds(record) for record in records]
    for members in groups.values():
        if len(members) < 2:
            continue
        anchor = order.index(members[0])
        for index in members[1:]:
            position = order.index(index)
            crossed = order[anchor + 1:position]
            if any(_may_interact(bounds[other], bounds[index]) for other in crossed):
                anchor = position
            else:
                order[anchor + 1:position + 1] = [index, *crossed]
                anchor += 1
    return order


def _obst_lines(records, geometry):
    if any(kind != 'OBST' for kind, _, _, _ in records):
        return [block.strip() for _, _, _, block in records]
    labels = _object_labels(records, geometry)
    groups = {}
    for index, label in labels.items():
        groups.setdefault(label, []).append(index)
    lines = []
    previous = None
    for index in _group_order(records, groups):
        label = labels[index]
        if label != previous:
            if lines:
                lines.append('')
            lines.append('! ' + label)
            previous = label
        lines.append(records[index][3].strip())
    return lines


def render(text, *, geometry=None):
    """Retain every namelist and discard generated prose comments."""
    sections = {}
    kinds = Counter()
    for record in materials._records(text):
        kind = record[0]
        kinds[kind] += 1
        section = UNLISTED_SECTION + 1 if kind == 'TAIL' else SECTION_BY_RECORD.get(kind, UNLISTED_SECTION)
        sections.setdefault(section, []).append(record)
    if kinds['HEAD'] != 1 or kinds['TAIL'] != 1:
        raise ValueError('Formatted FDS requires one HEAD and one TAIL namelist')
    blocks = []
    for section, records in sorted(sections.items()):
        if section == OBST_SECTION:
            lines = _obst_lines(records, geometry)
        else:
            lines = [block.strip() for _, _, _, block in records]
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks) + '\n'


def apply(path, *, geometry=None):
    """Atomically format a completed export."""
    path = materials._fds_path(path, must_exist=True)
    text = path.read_text(encoding='utf-8-sig')
    materials._atomic_write(path, render(text, geometry=geometry).encode('utf-8'))

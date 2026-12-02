"""Requested dimensions of a manually placed seat, before FDS grid snapping."""
from __future__ import annotations

import math


DEFAULTS = {
    'chair': {'width_m': .45, 'depth_m': .42, 'seat_height_m': .45, 'total_height_m': 1.00},
    'stool': {'width_m': .40, 'depth_m': .36, 'seat_height_m': .45, 'total_height_m': .45},
}
OFFICE_BACK_HEIGHT_M = .55


def seat_color(role):
    return [71, 60, 52] if ('leg' in str(role) or 'support' in str(role)) else [166, 121, 83]


def leg_corner_cells(width, depth):
    """Use corner cells where the grid can represent four separate legs."""
    if min(width, depth) < 3:
        return [((width - 1) // 2, (depth - 1) // 2)]
    return [(x, y) for x in (0, width - 1) for y in (0, depth - 1)]


def dimensions(pose):
    template = pose.get('template', 'chair')
    if not isinstance(template, str) or template not in DEFAULTS:
        raise ValueError('请选择靠背椅或无靠背凳。')
    fields = {name: pose.get(name, value) for name, value in DEFAULTS[template].items()}
    if template == 'stool':
        fields['total_height_m'] = fields['seat_height_m']
    limits = {'width_m': (.20, 1.50), 'depth_m': (.20, 1.50),
              'seat_height_m': (.20, 1.20), 'total_height_m': (.20, 1.80)}
    for name, value in fields.items():
        low, high = limits[name]
        if (not isinstance(value, (int, float)) or isinstance(value, bool)
                or not math.isfinite(value) or not low <= value <= high):
            raise ValueError('宽和深可设为 0.20–1.50 m，座高可设为 0.20–1.20 m，总高最多 1.80 m。')
    if template == 'chair' and 'total_height_m' not in pose:
        fields['total_height_m'] = round(fields['seat_height_m'] + OFFICE_BACK_HEIGHT_M, 8)
    if template == 'chair' and fields['total_height_m'] <= fields['seat_height_m']:
        raise ValueError('靠背椅的总高要大于座高。')
    return {'template': template, **fields}

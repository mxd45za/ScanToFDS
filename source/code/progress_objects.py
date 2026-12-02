"""Turn actual geometry checkpoints into object-by-object replay instructions."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from math import prod

from scene_review import CLASSES, groups_for


@dataclass
class _Object:
    kind: str
    label: str
    boxes: tuple[int, ...]
    holes: tuple[int, ...]
    identities: frozenset[str]
    shape: tuple
    appearance: tuple
    bounds: tuple
    name: str = ''


def _wall_plane(xb, segments, cell):
    width_x, width_y = xb[1] - xb[0], xb[3] - xb[2]
    orientation = 0 if width_x < .66 * width_y else 1 if width_y < .66 * width_x else None
    candidates = []
    for segment in segments:
        axis = segment.get('axis')
        identity = segment.get('segment_id')
        normal = segment.get('solid_normal_bounds_m')
        along = segment.get('snapped_along_bounds_m') or segment.get('along_bounds_m')
        if axis not in (0, 1) or (orientation is not None and orientation != axis) or not (identity and normal and along):
            continue
        lo, hi = xb[2 * axis:2 * axis + 2]
        along_index = 2 - 2 * axis
        start, stop = xb[along_index:along_index + 2]
        shared = min(stop, along[1]) - max(start, along[0])
        gap = max(lo - normal[1], normal[0] - hi, 0)
        if shared > 1e-7 and gap <= cell + 1e-7:
            candidates.append((gap, abs(lo + hi - sum(normal)), -shared / (stop - start), identity))
    return min(candidates)[-1] if candidates else None


def _object_groups(geometry, snapshot):
    geometry = geometry.get('geometry', geometry)

    def make_object(kind, label, box_indices=(), hole_indices=(), fitted_plane=None):
        source = ([geometry['boxes'][i] for i in box_indices]
                  + [geometry['holes'][i] for i in hole_indices])
        rendered = ([snapshot['boxes'][i] for i in box_indices]
                    + [snapshot['holes'][i] for i in hole_indices])
        bounds = [part['xb'] for part in source]
        envelope = tuple(extent(b[i] for b in bounds) for i, extent in enumerate((min, max) * 3))
        identities = frozenset(part['object_id'] for part in source if isinstance(part.get('object_id'), str))
        if fitted_plane:
            identities |= {fitted_plane}
        shape = tuple(sorted((part.get('kind', kind), tuple(round(x, 6) for x in part['xb'])) for part in source))
        appearance = tuple(sorted((part['kind'], tuple(tuple(xyz) for xyz in part['corners']),
                                   tuple(part.get('rgb', ()))) for part in rendered))
        return _Object(kind, label, box_indices, hole_indices, identities, shape, appearance, envelope)

    objects, fitted = [], defaultdict(list)
    segments = geometry.get('wall_segments', ())
    for group in groups_for(geometry):
        kind, indices = group['kind'], group['part_indices']
        remaining = []
        for index in indices:
            plane = _wall_plane(geometry['boxes'][index]['xb'], segments, geometry['cell']) if kind == 'wall' else None
            if plane:
                fitted[plane].append(index)
            else:
                remaining.append(index)
        if remaining:
            objects.append(make_object(kind, CLASSES[kind], tuple(remaining)))
    objects.extend(make_object('wall', CLASSES['wall'], tuple(indices), fitted_plane=plane)
                   for plane, indices in fitted.items())
    objects.sort(key=lambda item: min(item.boxes))
    for index, hole in enumerate(geometry.get('holes', ())):
        hole_kind = hole.get('kind', 'hole')
        kind, label = {'door_opening': ('door', '门洞'), 'window_opening': ('window', '窗洞')}.get(
            hole_kind, ('hole', '开口'))
        objects.append(make_object(kind, label, hole_indices=(index,)))
    return objects


def _overlap(a, b):
    intersection = prod(max(0, min(a[i + 1], b[i + 1]) - max(a[i], b[i])) for i in (0, 2, 4))
    volumes = [prod(bounds[i + 1] - bounds[i] for i in (0, 2, 4)) for bounds in (a, b)]
    return intersection / max(volumes) if max(volumes) > 0 else 0


def _matching(previous, current):
    """Keep numbers through reordering, clipping, and known instance updates."""
    exact = defaultdict(deque)
    for index, item in enumerate(previous):
        exact[item.kind, bool(item.holes), item.shape].append(index)
    matched = {}
    used = set()
    for index, item in enumerate(current):
        same = exact[item.kind, bool(item.holes), item.shape]
        if same:
            matched[index] = same.popleft()
            used.add(matched[index])

    candidates = []
    for index, item in enumerate(current):
        if index in matched:
            continue
        for prior, old in enumerate(previous):
            if prior in used or (old.kind, bool(old.holes)) != (item.kind, bool(item.holes)):
                continue
            shared_id = len(old.identities & item.identities)
            shared_parts = len(set(old.shape) & set(item.shape))
            overlap = _overlap(old.bounds, item.bounds)
            if shared_id or shared_parts or (not (old.identities and item.identities) and overlap >= .5):
                candidates.append((-shared_id, -shared_parts, -overlap, index, prior))
    for _, _, _, index, prior in sorted(candidates):
        if index not in matched and prior not in used:
            matched[index] = prior
            used.add(prior)
    return matched, used


class GeometryPlayback:
    """Keep one previous checkpoint, and index each change into the two snapshots."""

    def __init__(self):
        self.previous = []
        self.numbers = Counter()

    def steps(self, geometry, snapshot):
        current = _object_groups(geometry, snapshot)
        matched, used = _matching(self.previous, current)

        def change(action, before=None, after=None):
            item = after or before
            return {'action': action, 'name': item.name, 'kind': item.kind,
                    'boxes': after.boxes if after else (), 'holes': after.holes if after else (),
                    'previous_boxes': before.boxes if before else (),
                    'previous_holes': before.holes if before else ()}

        steps = [change('remove', before=item) for i, item in enumerate(self.previous) if i not in used]
        for index, item in enumerate(current):
            if index not in matched:
                self.numbers[item.label] += 1
                item.name = f'{item.label} {self.numbers[item.label]}'
                steps.append(change('add', after=item))
            else:
                prior = self.previous[matched[index]]
                item.name = prior.name
                if item.appearance != prior.appearance:
                    steps.append(change('update', before=prior, after=item))
        self.previous = current
        return steps

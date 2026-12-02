"""Partition one rectilinear gas grid without moving modeled solids or openings."""
from __future__ import annotations

from itertools import product
from math import ceil, prod


DIRECTIONS = ('X', 'Y', 'Z', 'XY', 'XZ', 'YZ', 'XYZ')


def process_count(assignments):
    """Allow multiple Cartesian meshes on a rank while keeping contiguous MPI ranks."""
    if len(assignments) == 1 and assignments[0] is None:
        return 1
    if not assignments or any(rank is None for rank in assignments):
        raise ValueError('Every mesh needs an explicit MPI_PROCESS when multiple meshes are present')
    processes = len(set(assignments))
    if assignments != sorted(assignments) or sorted(set(assignments)) != list(range(processes)):
        raise ValueError('MPI_PROCESS ranks must start at 0 and be contiguous in mesh order')
    return processes


def _divisors(number):
    pairs = [(i, number // i) for i in range(1, int(number ** .5) + 1) if number % i == 0]
    return sorted({value for pair in pairs for value in pair})


def _tensor_shape(ijk, ranks, axes):
    divisors = _divisors(ranks)
    options = [tuple(d for d in divisors if d <= ijk[a]) if a in axes else (1,) for a in range(3)]
    candidates = []
    for shape in product(*options):
        if prod(shape) != ranks:
            continue
        active = sum(n > 1 for n in shape)
        if active != min(len(axes), ranks - 1):
            continue
        smallest = prod(n // p for n, p in zip(ijk, shape))
        largest = prod(ceil(n / p) for n, p in zip(ijk, shape))
        # Minimize the worst load ratio, then the number of interface cells.
        interfaces = sum((shape[a] - 1) * prod(ijk[b] for b in range(3) if a != b) for a in axes)
        candidates.append(((largest / smallest, interfaces, shape), shape))
    return min(candidates)[1] if candidates else None


def _stripe(lo, hi, ranks, axis):
    cells = hi[axis] - lo[axis]
    size, extra = divmod(cells, ranks)
    edges = [lo[axis] + size * i + min(i, extra) for i in range(ranks + 1)]
    for index in range(ranks):
        beg, end = list(lo), list(hi)
        beg[axis], end[axis] = edges[index:index + 2]
        yield tuple(beg), tuple(end)


def _bisect(lo, hi, ranks, axes, phase=0):
    if ranks == 1:
        yield lo, hi
        return
    if len(axes) == 1:
        yield from _stripe(lo, hi, ranks, axes[0])
        return
    sizes = [b - a for a, b in zip(lo, hi)]
    n_left, n_right = ranks // 2, ranks - ranks // 2
    # Alternate the selected directions for non-factorable ranks. A split can
    # be skipped locally when that chunk has exhausted cells on the axis.
    for off in range(len(axes)):
        axis_index = (phase + off) % len(axes)
        axis = axes[axis_index]
        cross = prod(sizes[b] for b in axes if b != axis)
        min_left = ceil(n_left / cross)
        max_left = sizes[axis] - ceil(n_right / cross)
        if min_left <= max_left:
            cells_left = max(min_left, min(max_left, (sizes[axis] * n_left + ranks // 2) // ranks))
            plane = lo[axis] + cells_left
            left_hi = (*hi[:axis], plane, *hi[axis + 1:])
            right_lo = (*lo[:axis], plane, *lo[axis + 1:])
            # With four or more ranks, XYZ can use a different second cut
            # direction on each side even when a full tensor product is impossible.
            right_phase = axis_index + 1 + (len(axes) == 3 and n_left > 1 and n_right > 1)
            yield from _bisect(lo, left_hi, n_left, axes, axis_index + 1)
            yield from _bisect(right_lo, hi, n_right, axes, right_phase)
            return
    # Odd-sized index domains can make an exactly half-and-half rank split
    # impossible. Allocate ranks in proportion to one feasible physical cut.
    axis_index, axis = next((i, a) for i, a in enumerate(axes) if sizes[a] > 1)
    cross = prod(sizes[b] for b in axes if b != axis)
    cells_left = sizes[axis] // 2
    left_capacity, right_capacity = cells_left * cross, (sizes[axis] - cells_left) * cross
    n_left = max(1, ranks - right_capacity, min(left_capacity, n_left))
    plane = lo[axis] + cells_left
    yield from _bisect(lo, (*hi[:axis], plane, *hi[axis + 1:]), n_left, axes, axis_index + 1)
    yield from _bisect((*lo[:axis], plane, *lo[axis + 1:]), hi, ranks - n_left, axes, axis_index + 1)


def divide(ijk, xb, rank_count, direction, *, refinement=1, identity='DOMAIN'):
    """Return exact integer-cell coverage and an MPI-ready physical grid."""
    if not isinstance(direction, str) or direction not in DIRECTIONS:
        raise ValueError('请选择 X、Y、Z、XY、XZ、YZ 或 XYZ 方向。')
    if type(refinement) != int or not 1 <= refinement <= 4:
        raise ValueError('每个原始网格可细分为 1–4 份。')
    axes = tuple('XYZ'.index(c) for c in direction)
    ijk = tuple(n * refinement for n in ijk)
    if type(rank_count) != int or not 1 <= rank_count <= prod(ijk[a] for a in axes):
        raise ValueError('所选方向的网格单元不足以划分这么多个计算网格。')
    spacing = [(xb[2 * a + 1] - xb[2 * a]) / ijk[a] for a in range(3)]
    shape = _tensor_shape(ijk, rank_count, axes)
    if shape:
        breaks = []
        for n, k in zip(ijk, shape):
            size, extra = divmod(n, k)
            edges = [size * i + min(i, extra) for i in range(k + 1)]
            breaks.append(list(zip(edges[:-1], edges[1:])))
        pairs = [(tuple(a[0] for a in row), tuple(a[1] for a in row))
                 for row in (tuple(reversed(rev)) for rev in product(*reversed(breaks)))]
    else:
        pairs = list(_bisect((0, 0, 0), ijk, rank_count, axes))
    pairs.sort(key=lambda pair: tuple(reversed(pair[0])))
    actual_axes = [a for a in axes if any(lo[a] > 0 or hi[a] < ijk[a] for lo, hi in pairs)]
    meshes = []
    for rank, (lo, hi) in enumerate(pairs):
        local_ijk = [b - a for a, b in zip(lo, hi)]
        mesh = {'id': identity if rank_count == 1 else identity + '_' + str(rank + 1),
                'ijk': local_ijk, 'mpi_process': rank, 'cell_count': prod(local_ijk),
                'xb': [float(xb[2 * a] + bound[a] * spacing[a]) for a in range(3) for bound in (lo, hi)],
                'cell_index_bounds': [bound[a] for a in range(3) for bound in (lo, hi)]}
        meshes.append(mesh)
    assert len(meshes) == rank_count and sum(m['cell_count'] for m in meshes) == prod(ijk)
    return {'meshes': meshes, 'total_cells': prod(ijk), 'mesh_count': rank_count,
            'ijk': list(ijk), 'cell_size': list(map(float, spacing)), 'direction': direction,
            'actual_direction': ''.join('XYZ'[a] for a in actual_axes),
            'layout': 'rectangular' if shape else 'balanced_local_splits',
            'subdivisions': list(shape) if shape else None}

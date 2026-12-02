"""Split one uniform Cartesian FDS domain into four MPI meshes.

MESH is split and VENT MB shortcuts become explicit original-domain XB planes.
Geometry, thermal properties, devices and times remain byte-for-byte unchanged.
Mesh cell sizes and the external boundary conditions stay unchanged.
Run the result with four MPI ranks and OMP_NUM_THREADS=1; this converter does not
start the solver or certify the physical model.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path
import re

import materials

MARKER = "! FOUR CARTESIAN MPI MESHES v1"
NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"


def _fields(block):
    # Remove strings before inspecting field names, so IDs containing '=' work.
    clean = re.sub(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"", "''", block)
    keys = re.findall(r"\b([A-Za-z][A-Za-z0-9_]*)\s*(?:\([^)]*\))?\s*=", clean)
    keys = [key.upper() for key in keys]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate fields in MESH are unsupported')
    if set(keys) - {'ID', 'IJK', 'XB', 'MPI_PROCESS'}:
        raise ValueError('MESH supports only ID, IJK, XB and MPI_PROCESS in this converter')
    if re.search(r'\b(?:IJK|XB)\s*\(', clean, re.I):
        raise ValueError('Indexed MESH array assignments are unsupported')


def _numbers(block, key, count):
    match = re.search(r'\b' + key + r'\s*=\s*(' + NUM +
                      r'(?:\s*,\s*' + NUM + '){' + str(count-1) + '})', block, re.I)
    if (not match or re.match(r'\s*,\s*' + NUM, block[match.end():])
            or not re.match(r'\s*(?:,\s*)?(?:[A-Za-z][A-Za-z0-9_]*\s*=|/)', block[match.end():])):
        raise ValueError(f'{key} must contain exactly {count} explicit numbers')
    return [Fraction(v.strip().replace('D', 'e').replace('d', 'e'))
            for v in match.group(1).split(',')]


def _format(value):
    # Python repr is the shortest decimal that round-trips the same binary64.
    return repr(float(value))


def _boundary_vents(text, records, bounds):
    """Resolve MB against the original one-mesh domain, never a new interface.

    FDS 6.11.1 User Guide, VENT basics, warns that MB acts on individual meshes.
    Explicit XB also works with older FDS releases lacking DB support.
    """
    patches, changes = [], []
    faces = {'XMIN': (0, 0), 'XMAX': (0, 1), 'YMIN': (1, 0),
             'YMAX': (1, 1), 'ZMIN': (2, 0), 'ZMAX': (2, 1)}
    for kind, start, end, block in records:
        if kind != 'VENT' or not re.search(r'\bMB\s*=', block, re.I):
            continue
        face, span = materials._string_field(block, 'MB')
        if face not in faces:
            raise ValueError('VENT MB must be one of XMIN/XMAX/YMIN/YMAX/ZMIN/ZMAX')
        if re.search(r'\b(?:XB|DB|PBX|PBY|PBZ)\s*=', block, re.I):
            raise ValueError('VENT MB mixed with other placement fields is unsupported')
        surface, _ = materials._string_field(block, 'SURF_ID')
        if surface and surface.upper() in {'PERIODIC', 'HVAC'}:
            raise ValueError('Special PERIODIC/HVAC mesh boundaries require separate review')
        axis, side = faces[face]
        xb = list(bounds)
        xb[2*axis] = xb[2*axis+1] = bounds[2*axis+side]
        assignment = re.search(r'\bMB\s*=\s*', block[:span[0]], re.I)
        original = text[start:end]
        replaced = original[:assignment.start()] + 'XB=' + ','.join(_format(v) for v in xb) + original[span[1]:]
        patches.append((start, end, replaced))
        changes.append({'original_mb': face, 'surface_id': surface,
                        'xb': [float(v) for v in xb]})
    return patches, changes


def convert(source, output, report=None):
    source = materials._fds_path(source, must_exist=True, writing=False)
    output = materials._fds_path(output)
    if materials._same_file(source, output):
        raise ValueError('Use a separate output FDS; the source must remain unchanged')
    if report is not None:
        report = materials._safe_destination(report)
        if report.suffix.lower() != '.json':
            raise ValueError('Report must be a separate .json file')
    raw = source.read_bytes()
    text = raw.decode('utf-8-sig')
    records = list(materials._records(text))
    mesh_records = [r for r in records if r[0] == 'MESH']
    if len(mesh_records) != 1 or MARKER in text:
        raise ValueError('Exactly one original MESH is required; an already split deck is rejected')
    if any(r[0] in {'TRNX', 'TRNY', 'TRNZ', 'MULT'} for r in records):
        raise ValueError('Nonuniform transformations and MULT repetitions are unsupported')
    for kind, _, _, block in records:
        if kind != 'MESH' and re.search(r'\b(?:MESH_ID|MESH_NUMBER)\s*=', block, re.I):
            raise ValueError('Mesh-specific references require manual review before splitting')
    _, start, end, block = mesh_records[0]
    _fields(block)
    counts = _numbers(block, 'IJK', 3)
    if any(v.denominator != 1 or v < 1 for v in counts):
        raise ValueError('IJK must contain positive integers')
    counts = [int(v) for v in counts]
    bounds = _numbers(block, 'XB', 6)
    if any(bounds[2*d] >= bounds[2*d+1] for d in range(3)):
        raise ValueError('XB bounds must be finite and increasing')
    if counts[0] < 2 or counts[1] < 2:
        raise ValueError('A 2 x 2 horizontal split requires at least two X and Y cells')
    spacing = [(bounds[2*d+1] - bounds[2*d])/counts[d] for d in range(3)]
    xbreak = [0, counts[0]//2, counts[0]]
    ybreak = [0, counts[1]//2, counts[1]]
    identity, _ = materials._string_field(block, 'ID')
    identity = identity or 'DOMAIN'
    meshes = []
    # X varies fastest: MPI ranks 0/1 are the lower-Y pair, 2/3 the upper-Y pair.
    for y, x in itertools.product(range(2), range(2)):
        rank = len(meshes)
        cell_bounds = [xbreak[x], xbreak[x+1], ybreak[y], ybreak[y+1], 0, counts[2]]
        ijk = [cell_bounds[2*d+1]-cell_bounds[2*d] for d in range(3)]
        xb = [bounds[2*d] + cell_bounds[2*d+side]*spacing[d]
              for d in range(3) for side in range(2)]
        mesh_id = identity + '_' + str(rank+1)
        line = ("&MESH ID='" + mesh_id.replace("'", "''") + "', IJK=" +
                ','.join(map(str, ijk)) + ', XB=' + ','.join(_format(v) for v in xb) +
                f', MPI_PROCESS={rank} /')
        meshes.append({'id': mesh_id, 'mpi_process': rank, 'ijk': ijk,
                       'xb': [float(v) for v in xb], 'cell_index_bounds': cell_bounds,
                       'cell_count': ijk[0]*ijk[1]*ijk[2], 'line': line})
    # Prove coverage in integer cell-index space (shared faces are not overlap).
    total = counts[0]*counts[1]*counts[2]
    if sum(m['cell_count'] for m in meshes) != total:
        raise AssertionError('Cell count changed')
    for a, b in itertools.combinations(meshes, 2):
        left, right = a['cell_index_bounds'], b['cell_index_bounds']
        if all(min(left[2*d+1], right[2*d+1]) > max(left[2*d], right[2*d]) for d in range(3)):
            raise AssertionError('Meshes overlap in cell-index space')
    newline = '\r\n' if '\r\n' in text else '\n'
    replacement = MARKER + newline + newline.join(m['line'] for m in meshes)
    patches, vent_changes = _boundary_vents(text, records, bounds)
    patches.append((start, end, replacement))
    result_text = text
    for patch_start, patch_end, patch_text in sorted(patches, reverse=True):
        result_text = result_text[:patch_start] + patch_text + result_text[patch_end:]
    result_bytes = (b'\xef\xbb\xbf' if raw.startswith(b'\xef\xbb\xbf') else b'') + result_text.encode('utf-8')
    result = {'source': str(source), 'output': str(output),
              'source_sha256': hashlib.sha256(raw).hexdigest(),
              'output_sha256': hashlib.sha256(result_bytes).hexdigest(),
              'split': [2, 2, 1], 'mpi_processes': 4, 'omp_threads_per_process': 1,
              'original_ijk': counts, 'original_xb': [float(v) for v in bounds],
              'cell_size': [float(v) for v in spacing], 'original_cells': total,
              'output_cells': sum(m['cell_count'] for m in meshes),
              'non_mesh_and_non_mb_vent_text_unchanged': True,
              'vent_boundary_conversions': vent_changes, 'solver_run': False,
              'meshes': [{k: v for k, v in m.items() if k != 'line'} for m in meshes]}
    materials._atomic_write(output, result_bytes)
    if report is not None:
        materials._atomic_write(report, (json.dumps(result, indent=2, ensure_ascii=False)+'\n').encode('utf-8'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    result = convert(args.source, args.out, args.report)
    print(f"4 MPI meshes, {result['output_cells']} cells; wrote {result['output']}")


if __name__ == '__main__':
    main()

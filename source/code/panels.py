"""Connect the opposite faces of one explicitly selected horizontal FDS panel.

This geometric approximation retains the top elevation and uses a requested
number of uniform Cartesian cells. THICKNESS is the physical one-dimensional
thermal layer, not the snapped OBST thickness. Actual EXPOSED coupling must be
verified in the solver; this utility does not assert ignition or fire spread.
Only the standard library and the sibling materials.py are required.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import materials

MARKER = "! CONNECTED HORIZONTAL PANEL v1: "
NUM = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?"
WALL_QUANTITIES = {
    'WALL TEMPERATURE', 'BACK WALL TEMPERATURE', 'BURNING RATE', 'HRRPUA',
    'NET HEAT FLUX', 'RADIATIVE HEAT FLUX', 'CONVECTIVE HEAT FLUX',
}


def _numbers(block, key, count):
    pattern = r'\b' + re.escape(key) + r'\s*=\s*(' + NUM + r'(?:\s*,\s*' + NUM + r'){' + str(count-1) + r'})'
    match = re.search(pattern, block, re.I)
    if not match:
        raise ValueError(f'{key} must contain {count} explicit numbers')
    if re.match(r'\s*,\s*' + NUM, block[match.end():]):
        raise ValueError(f'{key} has more than {count} numbers; arrays are unsupported')
    return [float(v.replace('D', 'e').replace('d', 'e')) for v in match.group(1).split(',')], match.span(1)


def _replace_numbers(block, key, values):
    _, span = _numbers(materials._without_comments(block), key, len(values))
    return block[:span[0]] + ','.join(materials._fmt(v) for v in values) + block[span[1]:]


def _replace_string(block, key, value):
    _, span = materials._string_field(materials._without_comments(block), key)
    quoted = "'" + value.replace("'", "''") + "'"
    if span:
        return block[:span[0]] + quoted + block[span[1]:]
    return block.rstrip()[:-1].rstrip().rstrip(',') + ', ' + key + '=' + quoted + ' /'


def _surface_data(block):
    if re.search(r'\b(?:MATL_ID|THICKNESS)\s*\(', block, re.I):
        raise ValueError('Only one homogeneous thermal layer is supported')
    material, _ = materials._string_field(block, 'MATL_ID')
    if not material:
        raise ValueError('Panel faces require an explicit MATL_ID')
    # Multiple quoted materials or multiple thermal layers need a separate design.
    _, material_span = materials._string_field(block, 'MATL_ID')
    if re.match(r"\s*,\s*['\"]", block[material_span[1]:]):
        raise ValueError('Multiple MATL_ID values are unsupported')
    thickness, _ = _numbers(block, 'THICKNESS', 1)
    return material, thickness[0]


def _horizontal_surfaces(block):
    field, values, _ = materials._surface_field(block)
    if field == 'SURF_ID' and len(values) == 1:
        return values * 3
    if field == 'SURF_IDS' and len(values) == 3:
        return values
    raise ValueError('Selected panel requires SURF_ID or three values in SURF_IDS; SURF_ID6 is unsupported')


def _explicit_support(identity):
    return bool(re.match(r'^(?:support|table_leg|tableleg)(?:_|\b)', identity, re.I))


def _inside_xy(box, x, y, margin=1e-8):
    return box[0]+margin < x < box[1]-margin and box[2]+margin < y < box[3]-margin


def _overlap_xy(left, right, tol=1e-8):
    return min(left[1], right[1])-max(left[0], right[0]) > tol and min(left[3], right[3])-max(left[2], right[2]) > tol


def _exposed_point(panel, others, x, y, mesh_box, spacing):
    if not _inside_xy(panel, x, y):
        return False
    # Test the whole gas-cell footprint, not only the mathematical point, because
    # FDS selects a boundary cell. Adjacent cabinetry may cover part of that cell.
    i = math.floor((x-mesh_box[0])/spacing[0])
    j = math.floor((y-mesh_box[2])/spacing[1])
    footprint = [mesh_box[0]+i*spacing[0], mesh_box[0]+(i+1)*spacing[0],
                 mesh_box[2]+j*spacing[1], mesh_box[2]+(j+1)*spacing[1]]
    if footprint[0] < panel[0]-1e-7 or footprint[1] > panel[1]+1e-7 or footprint[2] < panel[2]-1e-7 or footprint[3] > panel[3]+1e-7:
        return False
    for box in others:
        if not _overlap_xy(footprint, box):
            continue
        if box[4] < panel[5]+1e-7 and box[5] > panel[5]+1e-7:
            return False
        if box[4] < panel[4]-1e-7 and box[5] > panel[4]-1e-7:
            return False
    return True


def convert(source, output, identity, thickness=None, geometry_cells=1, probe_x=None, probe_y=None, report=None):
    source = materials._fds_path(source, must_exist=True, writing=False)
    output = materials._fds_path(output)
    if materials._same_file(source, output):
        raise ValueError('Use a separate output FDS; the source must remain unchanged')
    if report is not None:
        report = materials._safe_destination(report)
        if report.suffix.lower() != '.json' or materials._same_file(report, source) or materials._same_file(report, output):
            raise ValueError('Report must be a separate .json file')
    if not isinstance(geometry_cells, int) or isinstance(geometry_cells, bool) or geometry_cells < 1:
        raise ValueError('geometry_cells must be a positive integer')
    if (probe_x is None) != (probe_y is None):
        raise ValueError('Specify both probe_x and probe_y, or neither')
    data = source.read_bytes()
    text = data.decode('utf-8-sig')
    if MARKER in text:
        raise ValueError('This deck already contains a converted panel; start from the original FDS')
    records = list(materials._records(text))
    meshes = [r for r in records if r[0] == 'MESH']
    if len(meshes) != 1 or any(r[0] in {'TRNX', 'TRNY', 'TRNZ', 'MULT'} for r in records):
        raise ValueError('Only one uniform Cartesian MESH without transformations or MULT is supported')
    mesh = meshes[0][3]
    if re.search(r'\b(?:MULT_ID|CYLINDRICAL)\s*=', mesh, re.I):
        raise ValueError('Repeated or cylindrical MESH is unsupported')
    mesh_box = materials._coords(mesh)
    ijk, _ = _numbers(mesh, 'IJK', 3)
    if any(v < 1 or not v.is_integer() for v in ijk):
        raise ValueError('MESH IJK must contain positive integers')
    spacing = [(mesh_box[2*d+1]-mesh_box[2*d])/ijk[d] for d in range(3)]
    if any(not math.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError('MESH bounds must be finite and increasing')
    obstacles = []
    surfaces = {}
    device_ids = set()
    for record in records:
        kind, start, end, block = record
        rid, _ = materials._string_field(block, 'ID')
        if kind == 'OBST':
            obstacles.append((rid or '', materials._coords(block), record))
        elif kind == 'SURF':
            if not rid or rid in surfaces:
                raise ValueError('SURF definitions require unique IDs')
            surfaces[rid] = record
        elif kind == 'DEVC' and rid:
            device_ids.add(rid)
    targets = [ob for ob in obstacles if ob[0] == identity]
    if len(targets) != 1:
        raise ValueError(f'Expected exactly one OBST ID={identity!r}, found {len(targets)}')
    _, old_box, target = targets[0]
    if any(not math.isfinite(v) for v in old_box) or any(old_box[2*d+1] <= old_box[2*d] for d in range(3)):
        raise ValueError('Panel must be a finite, nonzero axis-aligned box')
    if old_box[5]-old_box[4] >= min(old_box[1]-old_box[0], old_box[3]-old_box[2]):
        raise ValueError('Selected OBST is not a thin horizontal panel')
    top, side, bottom = _horizontal_surfaces(target[3])
    if top not in surfaces or bottom not in surfaces:
        raise ValueError('Top and bottom require explicitly defined material SURFs')
    top_material, top_depth = _surface_data(surfaces[top][3])
    bottom_material, bottom_depth = _surface_data(surfaces[bottom][3])
    if top_material != bottom_material or not math.isclose(top_depth, bottom_depth, rel_tol=1e-9):
        raise ValueError('Opposite faces must describe the same material and layer thickness')
    depth = top_depth if thickness is None else materials._number(thickness, 'thickness', positive=True)
    if depth <= 0:
        raise ValueError('Physical layer thickness must be positive')
    new_box = list(old_box)
    new_box[4] = old_box[5] - geometry_cells*spacing[2]
    if new_box[4] < old_box[4]-1e-7:
        raise ValueError('Requested geometry would thicken the panel; only shrinking the underside is supported')
    for d in range(3):
        if new_box[2*d] < mesh_box[2*d]-1e-7 or new_box[2*d+1] > mesh_box[2*d+1]+1e-7:
            raise ValueError('Panel must be contained within the MESH')
        for coord in new_box[2*d:2*d+2]:
            index = (coord-mesh_box[2*d])/spacing[d]
            if not math.isclose(index, round(index), abs_tol=1e-6):
                raise ValueError('Panel bounds must already align with uniform MESH planes')
    mismatch = (new_box[5]-new_box[4])-depth
    if mismatch >= spacing[2]-1e-7:
        raise ValueError('Geometric thickness exceeds the thermal layer by at least one z cell')
    for kind, _, _, block in records:
        if kind == 'HOLE':
            box = materials._coords(block)
            if _overlap_xy(box, old_box) and min(box[5], old_box[5]) > max(box[4], old_box[4]):
                raise ValueError('Selected panel intersects a HOLE; manual treatment is required')
    suffix = hashlib.sha256(identity.encode('utf-8')).hexdigest()[:8]
    prefix = 'PANEL_' + suffix
    derived = {}
    additions = [MARKER + identity,
        f'! Physical layer={materials._fmt(depth)} m; Cartesian geometry={materials._fmt(new_box[5]-new_box[4])} m.',
        '! Top and bottom EXPOSED; unchanged side SURF; verify coupling using paired probes.']
    for old_id in dict.fromkeys([top, bottom]):
        new_id = prefix + '_' + str(len(derived)+1)
        if new_id in surfaces:
            raise ValueError('Generated SURF ID collides with an existing definition')
        block = surfaces[old_id][3]
        block = _replace_string(block, 'ID', new_id)
        block = _replace_string(block, 'BACKING', 'EXPOSED')
        block = _replace_numbers(block, 'THICKNESS', [depth])
        additions.append(block)
        derived[old_id] = new_id
    changes = []
    modified = text[target[1]:target[2]]
    modified = _replace_numbers(modified, 'XB', new_box)
    _, _, span = materials._surface_field(materials._without_comments(modified))
    assigned = [derived[top], side, derived[bottom]]
    assignment = 'SURF_IDS=' + ','.join("'"+v.replace("'", "''")+"'" for v in assigned)
    modified = modified[:span[0]] + assignment + modified[span[1]:]
    changes.append((target[1], target[2], modified))
    extended = []
    final_boxes = []
    for rid, box, record in obstacles:
        if rid == identity:
            continue
        updated = list(box)
        contained = box[0] >= old_box[0]-1e-7 and box[1] <= old_box[1]+1e-7 and box[2] >= old_box[2]-1e-7 and box[3] <= old_box[3]+1e-7
        if _explicit_support(rid) and contained and math.isclose(box[5], old_box[4], abs_tol=1e-7) and new_box[4] > box[5]+1e-7:
            updated[5] = new_box[4]
            changes.append((record[1], record[2], _replace_numbers(text[record[1]:record[2]], 'XB', updated)))
            extended.append({'id': rid, 'old_xb': box, 'new_xb': updated})
        final_boxes.append(updated)
    if probe_x is None:
        candidates = []
        for i in range(int(ijk[0])):
            x = mesh_box[0]+(i+.5)*spacing[0]
            for j in range(int(ijk[1])):
                y = mesh_box[2]+(j+.5)*spacing[1]
                if _exposed_point(new_box, final_boxes, x, y, mesh_box, spacing):
                    distance = (x-(old_box[0]+old_box[1])/2)**2+(y-(old_box[2]+old_box[3])/2)**2
                    candidates.append((distance, x, y))
        if not candidates:
            raise ValueError('No unobstructed paired top/bottom probe location is available')
        _, probe_x, probe_y = min(candidates)
    else:
        probe_x = materials._number(probe_x, 'probe_x')
        probe_y = materials._number(probe_y, 'probe_y')
        if not _exposed_point(new_box, final_boxes, probe_x, probe_y, mesh_box, spacing):
            raise ValueError('Probe footprint is outside the panel or one of its faces is obstructed')
    probes = []
    for face, z, ior in [('TOP', new_box[5], 3), ('BOTTOM', new_box[4], -3)]:
        quantities = [('T', 'WALL TEMPERATURE'), ('M', 'BURNING RATE'), ('Q', 'HRRPUA')]
        if face == 'BOTTOM':
            quantities.append(('BACK_T', 'BACK WALL TEMPERATURE'))
        for code, quantity in quantities:
            pid = prefix + '_' + face + '_' + code
            if pid in device_ids:
                raise ValueError('Generated DEVC ID collides with an existing definition')
            additions.append(f"&DEVC ID='{pid}', XYZ={materials._fmt(probe_x)},{materials._fmt(probe_y)},{materials._fmt(z)}, IOR={ior}, QUANTITY='{quantity}', TIME_AVERAGED=.FALSE. /")
            probes.append({'id': pid, 'quantity': quantity, 'xyz': [probe_x, probe_y, z], 'ior': ior})
    relocated = []
    for kind, start, end, block in records:
        if kind != 'DEVC':
            continue
        quantity, _ = materials._string_field(block, 'QUANTITY')
        if quantity not in WALL_QUANTITIES or not re.search(r'\bIOR\s*=\s*-3\b', block, re.I):
            continue
        xyz, _ = _numbers(block, 'XYZ', 3)
        if _inside_xy(old_box, xyz[0], xyz[1]) and math.isclose(xyz[2], old_box[4], abs_tol=1e-7):
            xyz[2] = new_box[4]
            changes.append((start, end, _replace_numbers(text[start:end], 'XYZ', xyz)))
            rid, _ = materials._string_field(block, 'ID')
            relocated.append({'id': rid, 'xyz': xyz})
    tails = [r for r in records if r[0] == 'TAIL']
    if len(tails) != 1:
        raise ValueError('Exactly one TAIL namelist is required')
    changes.append((tails[0][1], tails[0][1], '\n'+'\n'.join(additions)+'\n\n'))
    for start, end, replacement in sorted(changes, reverse=True):
        text = text[:start] + replacement + text[end:]
    result = {
        'source': str(source), 'source_sha256': hashlib.sha256(data).hexdigest(),
        'output': str(output), 'panel_id': identity, 'old_xb': old_box, 'new_xb': new_box,
        'physical_thickness': depth, 'geometry_cells': geometry_cells, 'mesh_spacing': spacing,
        'original_surfaces': [top, side, bottom], 'assigned_surfaces': assigned,
        'extended_supports': extended, 'relocated_devices': relocated, 'paired_probes': probes,
        'solver_coupling_verified': False,
        'notes': ['Only thickness-direction heat transfer; no lateral solid conduction.',
                  'Prescribed temperature-triggered fuel supply is retained; no pyrolysis or depletion is introduced.',
                  'THICKNESS is an assumed physical layer; Cartesian panel thickness is a numerical approximation.',
                  'Fire source, simulation time, and unselected furniture are unchanged.'],
    }
    encoded = text.encode('utf-8')
    result['output_sha256'] = hashlib.sha256(encoded).hexdigest()
    materials._atomic_write(output, encoded)
    if report is not None:
        materials._atomic_write(report, (json.dumps(result, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--id', required=True, dest='identity', help='Exact OBST ID of one horizontal panel')
    parser.add_argument('--thickness', type=float, help='Physical layer depth in m; default: original SURF thickness')
    parser.add_argument('--geometry-cells', type=int, default=1)
    parser.add_argument('--probe-x', type=float)
    parser.add_argument('--probe-y', type=float)
    parser.add_argument('--report', type=Path, help='Optional JSON report, preferably under .cache')
    args = parser.parse_args()
    try:
        result = convert(args.source, args.out, args.identity, args.thickness, args.geometry_cells, args.probe_x, args.probe_y, args.report)
    except (ValueError, OSError) as exc:
        parser.exit(2, f'Error: {exc}\n')
    print(f"Saved {result['output']}")
    print(f"{result['panel_id']}: physical layer {result['physical_thickness']:g} m; top/bottom EXPOSED; sides retained.")
    print('Verify paired temperatures and burning rates with FDS; conversion alone does not demonstrate spread.')


if __name__ == '__main__':
    main()

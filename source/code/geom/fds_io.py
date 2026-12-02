"""Write and initialize geometry-only FDS decks; never supply fire or materials.

Public contract: ``write_fds(path, geometry, title=None, case=None)`` accepts
``geometry = {domain: [xmin,xmax,ymin,ymax,zmin,zmax], cell: .1,
              boxes: [{xb: [...], kind: 'wall'}, ...]}``.
Optional ``ijk``/``mesh_ijk`` supplies the three mesh cell counts.
``validate_fds(path, log_dir)`` runs the installed CPU FDS in an isolated log
folder and compares Smokeview's imported obstruction coordinates to the deck.

Reference: https://pages.nist.gov/fds/manuals.html (FDS User's Guide).
T_END=0 initializes geometry only; a successful initialization is not a physical
validation of room reconstruction, material assignments, or fire behaviour.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import numpy as np


FDS_EXE = Path(r"C:\Program Files\firemodels\FDS6\bin\fds_openmp.exe")
SMV_EXE = Path(r"C:\Program Files\firemodels\SMV6\smokeview.exe")
REFERENCE = "https://pages.nist.gov/fds/manuals.html"
COLORS = {
    "ceiling": (200, 200, 200), "floor": (160, 160, 160),
    "wall": (180, 180, 180), "beam": (160, 160, 160),
    "column": (235, 90, 70), "window": (90, 200, 220),
    "door": (190, 140, 90), "table": (140, 90, 45),
    "computer": (20, 20, 20),
    "chair": (120, 190, 90), "sofa": (170, 110, 200),
    "bookcase": (160, 110, 70), "board": (80, 160, 120),
    "clutter": (150, 150, 150), "object": (170, 140, 190),
}


def _xb(value):
    a = np.asarray(value, dtype=float).reshape(-1)
    if a.size != 6 or not np.all(np.isfinite(a)):
        raise ValueError("XB/domain must contain six finite numbers")
    return a


def _ascii(value):
    return str(value).encode("ascii", "replace").decode("ascii").replace("'", "").replace("\n", " ").replace("\r", " ")


def _case(value):
    result = re.sub(r"[^A-Za-z0-9_-]", "_", str(value))[:50]
    if not result:
        raise ValueError("A nonempty ASCII case identifier is required")
    return result


def write_fds(path, geometry, title=None, case=None):
    """Export explicitly grid-aligned, positive-volume inert OBST geometry.

    All six exterior MESH faces are OPEN, in the domain's empty buffer. These
    vents are numerical exterior boundaries and do not identify real doors.
    Structural opacity is 0.4 for inspection; it has no effect on physics.
    """
    path = Path(path)
    domain = _xb(geometry["domain"])
    widths = domain[1::2] - domain[::2]
    if np.any(widths <= 0):
        raise ValueError("All domain dimensions must be positive")
    cell = float(geometry.get("cell", 0.1))
    if not np.isfinite(cell) or cell <= 0:
        raise ValueError("cell must be finite and positive")
    raw_ijk = geometry.get("mesh_ijk", geometry.get("ijk"))
    ijk = np.rint(widths / cell).astype(int) if raw_ijk is None else np.asarray(raw_ijk, dtype=int)
    if ijk.shape != (3,) or np.any(ijk <= 0):
        raise ValueError("IJK must contain three positive integers")
    delta = widths / ijk
    if not np.allclose(delta, cell, atol=1e-7, rtol=0):
        raise ValueError("Domain dimensions must align with cell and IJK")
    chid = _case(case or geometry.get("case", path.parent.name))
    title = _ascii(title or "Point-cloud reconstruction: geometry initialization")
    lines = [
        "! Automatically exported geometry candidate from point-cloud predictions.",
        "! No ground-truth annotations are read by this exporter.",
        "! Geometry-only initialization: no fire, combustion, HVAC, or measured materials.",
        "! Built-in INERT surfaces are placeholders; semantic classes are only display colors.",
        "! Exterior OPEN boundaries describe the computational buffer, not detected doors.",
        "! Wall thickness and unsampled geometry may be reconstruction assumptions.",
        "! TRANSPARENCY controls display opacity only (0 invisible, 1 opaque).",
        f"! Reference: {REFERENCE}",
        f"&HEAD CHID='{chid}', TITLE='{title}' /",
        "&MESH ID='DOMAIN', IJK=" + ",".join(map(str, ijk)) + ", XB=" + ",".join(f"{x:.6f}" for x in domain) + " /",
        "&TIME T_END=0. /",
    ]
    for face in ("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"):
        lines.append(f"&VENT MB='{face}', SURF_ID='OPEN' /")
    count = 0
    for count, box in enumerate(geometry["boxes"], 1):
        xb = _xb(box["xb"])
        if np.any(xb[1::2] <= xb[::2]):
            raise ValueError(f"Box {count} has zero or negative volume")
        if np.any(xb[::2] < domain[::2] - 1e-7) or np.any(xb[1::2] > domain[1::2] + 1e-7):
            raise ValueError(f"Box {count} lies outside the computational domain")
        coords = (xb.reshape(3, 2) - domain[::2, None]) / delta[:, None]
        if not np.allclose(coords, np.rint(coords), atol=1e-5, rtol=0):
            raise ValueError(f"Box {count} is not aligned with FDS cells")
        kind = str(box.get("kind", "object"))
        rgb = tuple(int(x) for x in box.get("rgb", COLORS.get(kind, COLORS["object"])))
        if len(rgb) != 3 or any(x < 0 or x > 255 for x in rgb):
            raise ValueError(f"Box {count} has invalid RGB")
        opacity = float(box.get("opacity", 0.4 if kind in {"floor", "ceiling", "wall"} else 1.0))
        if not 0 <= opacity <= 1:
            raise ValueError(f"Box {count} has invalid opacity")
        lines.append(f"&OBST ID='{_case(kind)}_{count:05d}', XB="
                     + ",".join(f"{x:.6f}" for x in xb)
                     + ", SURF_ID='INERT', RGB=" + ",".join(map(str, rgb))
                     + f", TRANSPARENCY={opacity:.3f} /")
    lines.append("&TAIL /")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="ascii")
    return {"file": str(path.resolve()), "chid": chid, "obst_count": count,
            "mesh_ijk": ijk.tolist(), "mesh_cells": int(np.prod(ijk)),
            "cell": delta.tolist(), "domain": domain.tolist(),
            "geometry_only": True, "reference": REFERENCE,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _deck_geometry(path):
    text = Path(path).read_text(encoding="ascii")
    chid = re.search(r"&HEAD[^/]*CHID\s*=\s*'([^']+)'", text, re.I).group(1)
    mesh = re.search(r"&MESH\b(.*?)/", text, re.I | re.S).group(1)
    ijk = np.asarray([int(x) for x in re.search(r"IJK\s*=\s*([\d\s,]+)", mesh, re.I).group(1).strip(" ,").split(",")])
    number = r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?"
    xb_pattern = r"XB\s*=\s*(" + number + r"(?:\s*,\s*" + number + "){5})"
    domain = np.fromstring(re.search(xb_pattern, mesh, re.I).group(1), sep=",")
    boxes = []
    for block in re.finditer(r"&OBST\b(.*?)/", text, re.I | re.S):
        boxes.append(np.fromstring(re.search(xb_pattern, block.group(1), re.I).group(1), sep=","))
    return chid, domain, ijk, np.asarray(boxes, dtype=float).reshape(-1, 6)


def _smv_boxes(path):
    lines = Path(path).read_text(errors="replace").splitlines()
    blocks = []
    for i, line in enumerate(lines):
        if line.strip() != "OBST":
            continue
        count = int(lines[i + 1].strip())
        blocks.extend([list(map(float, row.split()[:6])) for row in lines[i + 2:i + 2 + count]])
    return np.asarray(blocks, dtype=float).reshape(-1, 6)


def _smv_grid_boxes(path, domain, ijk):
    """Read the second OBST block: FDS's actual integer cell boundaries."""
    lines = Path(path).read_text(errors="replace").splitlines()
    blocks = []
    for i, line in enumerate(lines):
        if line.strip() != "OBST":
            continue
        count = int(lines[i + 1].strip())
        blocks.extend([list(map(int, row.split()[:6])) for row in lines[i + 2 + count:i + 2 + 2 * count]])
    indices = np.asarray(blocks, dtype=float).reshape(-1, 3, 2)
    delta = (domain[1::2] - domain[::2]) / ijk
    return (domain[::2][None, :, None] + indices * delta[None, :, None]).reshape(-1, 6)


def _ordered_rows(boxes):
    if not len(boxes):
        return boxes
    return boxes[np.lexsort(tuple(boxes[:, i] for i in reversed(range(6))))]


def validate_fds(path, log_dir, timeout=300, exe=FDS_EXE):
    """Initialize a deck, retain runtime products under log_dir, compare XB.

    Success means parsing and geometry setup passed. Geometric completeness,
    object identities, and fire suitability are not validated by this check.
    """
    path, log_dir, exe = Path(path).resolve(), Path(log_dir).resolve(), Path(exe)
    if not exe.is_file():
        raise FileNotFoundError(f"FDS executable not found: {exe}")
    chid, domain, ijk, expected = _deck_geometry(path)
    log_dir.mkdir(parents=True, exist_ok=True)
    copied = log_dir / path.name
    if copied.resolve() != path:
        shutil.copy2(path, copied)
    env = os.environ.copy()
    env.update({"I_MPI_ROOT": str(exe.parent / "mpi"),
                "PATH": str(exe.parent / "mpi") + os.pathsep + str(exe.parent) + os.pathsep + env.get("PATH", ""),
                "OMP_NUM_THREADS": "1", "I_MPI_PIN": "0"})
    result = {"engine": str(exe), "input": str(path), "chid": chid,
              "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "threads": 1, "geometry_only": True, "gpu_tested": False,
              "reference": REFERENCE, "success": False,
              "scope": "FDS parsing and geometry initialization only; reconstruction correctness and fire physics not validated"}
    start = time.monotonic()
    with (log_dir / "console.log").open("wb") as console_file:
        try:
            process = subprocess.run([str(exe), copied.name], cwd=log_dir,
                                     env=env, stdout=console_file,
                                     stderr=subprocess.STDOUT, timeout=timeout)
            result["exit_code"] = process.returncode
        except subprocess.TimeoutExpired:
            result["timed_out"] = True
    result["seconds"] = round(time.monotonic() - start, 2)
    console = (log_dir / "console.log").read_text(errors="replace")
    output_path = log_dir / f"{chid}.out"
    output = output_path.read_text(errors="replace") if output_path.is_file() else ""
    result["warnings"] = [line.strip() for line in (console + "\n" + output).splitlines() if "WARNING" in line.upper()]
    result["last_console_lines"] = console.splitlines()[-20:]
    version = re.search(r"^\s*Revision\s*:\s*(.*)$", console, re.M)
    if version:
        result["version"] = version.group(1).strip()
    smv_path = log_dir / f"{chid}.smv"
    if result.get("exit_code") == 0 and "STOP: Set-up only" in console and smv_path.is_file():
        actual = _smv_boxes(smv_path)
        grid_actual = _smv_grid_boxes(smv_path, domain, ijk)
        result["input_obst_count"] = len(expected)
        result["smv_obst_count"] = len(actual)
        same_shape = expected.shape == actual.shape
        error = float(np.max(np.abs(_ordered_rows(expected) - _ordered_rows(actual)))) if same_shape and len(expected) else (0.0 if same_shape else None)
        result["max_xb_error_m"] = error
        grid_same_shape = expected.shape == grid_actual.shape
        grid_error = float(np.max(np.abs(_ordered_rows(expected) - _ordered_rows(grid_actual)))) if grid_same_shape and len(expected) else (0.0 if grid_same_shape else None)
        result["max_grid_xb_error_m"] = grid_error
        result["fds_geometry_matches_exported_boxes"] = bool(same_shape and error <= 1e-5 and grid_same_shape and grid_error <= 1e-5)
        result["mesh_ijk"] = ijk.tolist()
        result["mesh_cells"] = int(np.prod(ijk))
        result["success"] = result["fds_geometry_matches_exported_boxes"]
        result["smv_file"] = str(smv_path)
    (log_dir / "validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def validate_batch(paths, log_root, timeout=300):
    results = []
    for path in paths:
        path = Path(path)
        case = _deck_geometry(path)[0]
        results.append(validate_fds(path, Path(log_root) / case, timeout=timeout))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Geometry JSON to export or an FDS deck to initialize")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--case")
    args = parser.parse_args()
    if args.input.suffix.lower() == ".json":
        if args.out is None:
            parser.error("--out is required for geometry JSON")
        record = write_fds(args.out, json.loads(args.input.read_text(encoding="utf-8")), case=args.case)
        print(json.dumps(record, ensure_ascii=False))
        deck = args.out
    else:
        deck = args.input
    if args.log:
        record = validate_fds(deck, args.log)
        print(json.dumps(record, ensure_ascii=False))
        if not record["success"]:
            raise SystemExit(1)

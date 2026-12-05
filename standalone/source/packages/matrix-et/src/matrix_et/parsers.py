from __future__ import annotations

from pathlib import Path
import re

import numpy as np

from matrix_chem import MolecularGeometry
from matrix_chem.geometry_io import GeometryParseError, normalize_atom_symbol


ET_OUTPUT_FORMAT = "et_output"
_CHARGE_RE = re.compile(r"^\s*charge\s*:\s*([-+]?\d+)\s*$", re.IGNORECASE)
_MULTIPLICITY_RE = re.compile(r"^\s*multiplicity\s*:\s*(\d+)\s*$", re.IGNORECASE)


def read_et_output_geometry(path: Path | str) -> MolecularGeometry:
    """Read the last Cartesian geometry printed by eT in angstrom."""

    target = Path(path)
    lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks = _printed_angstrom_blocks(lines)
    if not blocks:
        blocks = _input_geometry_blocks(lines)
    if not blocks:
        raise GeometryParseError(f"eT output contains no Cartesian geometry: {target}")
    atoms, coordinates = blocks[-1]
    charge = _last_integer(lines, _CHARGE_RE, 0)
    multiplicity = _last_integer(lines, _MULTIPLICITY_RE, 1)
    return MolecularGeometry(
        atoms=tuple(atoms),
        coordinates_angstrom=np.asarray(coordinates, dtype=float),
        comment=target.name,
        source_format=ET_OUTPUT_FORMAT,
        source_path=target,
        charge=charge,
        multiplicity=multiplicity,
        metadata={"coordinate_block": "Geometry (angstrom)"},
    )


def _printed_angstrom_blocks(
    lines: list[str],
) -> list[tuple[list[str], list[list[float]]]]:
    blocks = []
    for index, raw in enumerate(lines):
        if "GEOMETRY (ANGSTROM)" not in raw.upper():
            continue
        block = _coordinate_rows(lines, index + 1)
        if block[0]:
            blocks.append(block)
    return blocks


def _input_geometry_blocks(
    lines: list[str],
) -> list[tuple[list[str], list[list[float]]]]:
    blocks = []
    for index, raw in enumerate(lines):
        if raw.strip().casefold() != "- geometry":
            continue
        block = _coordinate_rows(lines, index + 1)
        if block[0]:
            blocks.append(block)
    return blocks


def _coordinate_rows(
    lines: list[str], start: int
) -> tuple[list[str], list[list[float]]]:
    atoms: list[str] = []
    coordinates: list[list[float]] = []
    for raw in lines[start:]:
        stripped = raw.strip()
        upper = stripped.upper()
        if not stripped or set(stripped) <= {"=", "-"}:
            if atoms:
                break
            continue
        if upper.startswith(("ATOM ", "BASIS:")):
            continue
        fields = stripped.split()
        if len(fields) >= 4:
            try:
                atom = normalize_atom_symbol(fields[0])
                xyz = [float(value.replace("D", "E").replace("d", "e")) for value in fields[1:4]]
            except (GeometryParseError, ValueError):
                atom = ""
            if atom:
                atoms.append(atom)
                coordinates.append(xyz)
                continue
        if atoms:
            break
    return atoms, coordinates


def _last_integer(lines: list[str], pattern: re.Pattern[str], default: int) -> int:
    values = [int(match.group(1)) for raw in lines if (match := pattern.match(raw))]
    return values[-1] if values else default


__all__ = ["ET_OUTPUT_FORMAT", "read_et_output_geometry"]

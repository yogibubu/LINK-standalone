"""BDPCS3_Join HBF1 bond corrections and damped weighted IS1 reconstruction."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations
import json
from math import cos, erf, exp, pi
from pathlib import Path
import re

import numpy as np
from scipy.linalg import eigvalsh, solve

from matrix_chem.primitive_coordinates import (
    Primitive,
    eval_primitive,
    eval_primitives,
    primitive_b_matrix,
)
from matrix_chem.topology.continuous_graph import principal_quantum_number
from matrix_chem.topology.elements import atomic_number

BDPCS3_PROTOCOL_ID = "link-dpcs3-bdpcs3.v1"

# BDPCS3_Join reference radii in Angstrom. Bond perception and the
# HBF1 calibration share this table.
# fmt: off
_COVALENT_RADII = (
    0.0, .31, .28, 1.28, .96, .84, .76, .71, .66, .57, .58,
    1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76,
    1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22,
    1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75,
    1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39,
    1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01,
    1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87,
    1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
    1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.06, 2.00,
    1.96, 1.90, 1.87, 1.80, 1.68, 1.69, 1.50, 1.50, 1.50,
)
# fmt: on
_VDW_RADII = {
    1: 1.20,
    7: 1.66,
    8: 1.50,
    9: 1.46,
    15: 1.90,
    16: 1.89,
    17: 1.82,
    34: 1.82,
    35: 1.86,
    53: 2.04,
}
_CONJUGATION = {(6, 6): (1.52, 1.34, 1.20), (6, 16): (1.81, 1.60, 1.50)}


@dataclass(frozen=True)
class BDPCS3Result:
    coordinates_angstrom: np.ndarray
    iterations: int
    distance_rms_residual_angstrom: float
    max_distance_residual_angstrom: float
    covalent_bond_count: int
    hydrogen_bond_count: int


def _covalent_target(z1: int, z2: int, distance: float) -> float:
    shell = min(principal_quantum_number(max(z1, z2)), 3)
    core_valence = -0.003 * (shell - 1)
    conjugation = 0.0
    references = _CONJUGATION.get(tuple(sorted((z1, z2))))
    if references is not None:
        single, double, triple = references
        width = min(single - double, double - triple) / 1.5
        conjugation = -core_valence * exp(-(((distance - double) / width) ** 2))
    acid = 0.0014 * (shell - 1) if min(z1, z2) == 1 and max(z1, z2) in {7, 8, 15, 16} else 0.0
    radius = _COVALENT_RADII[z1] + _COVALENT_RADII[z2]
    cutoff = 0.5 * (1.0 - erf((distance - 1.3 * radius) / 0.057))
    return distance + (core_valence + conjugation + acid) * cutoff


def _hydrogen_bond_targets(numbers, xyz, distances, neighbors):
    """Apply the default H...A model, keeping the shortest contact per O-H."""
    contacts = {}
    acceptors = [i for i, z in enumerate(numbers) if z != 1 and z in _VDW_RADII]
    for h, z in enumerate(numbers):
        if z != 1:
            continue
        donor = next((i for i in neighbors[h] if numbers[i] != 1), None)
        if donor is None or numbers[donor] != 8:
            continue
        for atom in sorted(acceptors, key=lambda a: (distances[h, a], a)):
            if atom == donor or atom in neighbors[h]:
                continue
            acceptor = numbers[atom]
            vdw = _VDW_RADII[1] + _VDW_RADII[acceptor]
            distance = distances[h, atom]
            lower = max(0.9, _COVALENT_RADII[1] + _COVALENT_RADII[acceptor] - 0.1)
            upper = max(3.2, vdw + 0.2)
            if not lower <= distance <= upper:
                continue
            angle = eval_primitive(Primitive("angle", (donor, h, atom)), xyz)
            if angle < pi / 2:
                continue
            cutoff = 0.5 * (1.0 - erf((distance - vdw) / 0.50))
            amplitude = -0.032 * 0.5 * (1.0 - cos(angle))
            correction = amplitude * exp(-(((distance - 0.81 * vdw) / 0.50) ** 2)) * cutoff
            contacts[h, atom] = distance + correction
            break
    return contacts


def _is1_coordinates(xyz, bonds, neighbors, bond_orders, contacts):
    target_bonds = [Primitive("bond", pair) for pair in (*bonds, *contacts)]
    primitives = list(target_bonds)
    weights = [1000.0] * len(bonds) + [100.0] * len(contacts)
    linear = set()
    for center, adjacent in enumerate(neighbors):
        for i, k in combinations(adjacent, 2):
            atoms = (i, center, k)
            angle = eval_primitive(Primitive("angle", atoms), xyz)
            if angle > np.deg2rad(179.9):
                linear.update((atoms, atoms[::-1]))
                primitives.extend(Primitive("linear_bend", atoms, mode=mode) for mode in (-1, 1))
                weights.extend((100.0, 100.0))
            else:
                primitives.append(Primitive("angle", atoms))
                weights.append(100.0)
    for j, k in bonds:
        order = bond_orders[j, k]
        weight = order if order <= 1.0 else 1.0 + 99.0 * min(order - 1.0, 1.0)
        for i in neighbors[j]:
            for l in neighbors[k]:
                if i == k or l == j or i == l or (i, j, k) in linear or (j, k, l) in linear:
                    continue
                primitives.append(Primitive("dihedral", (i, j, k, l)))
                weights.append(weight)
    return target_bonds, primitives, np.reciprocal(weights)


def _ridge(gram: np.ndarray, rank: int) -> float:
    eigenvalues = eigvalsh(gram)
    threshold = max(np.max(np.abs(eigenvalues)) * 1e-10, 1e-14)
    positive = eigenvalues[eigenvalues > threshold]
    if not len(positive):
        return 1e-12
    return 0.01 * positive[-min(rank, len(positive))]


def _is1_lift(wilson: np.ndarray, rank: int) -> np.ndarray:
    gram = wilson.T @ wilson
    gram.flat[:: len(gram) + 1] += _ridge(gram, rank)
    return solve(gram, wilson.T, assume_a="pos")


def _limit_step(step: np.ndarray) -> np.ndarray:
    max_atom_step = np.max(np.linalg.norm(step, axis=1))
    return step * min(1.0, 0.15 / max(max_atom_step, 0.15))


def _backtransform(xyz, primitives, delta_q, rank):
    desired = eval_primitives(primitives, xyz) + delta_q
    periodic = np.array([p.kind == "dihedral" for p in primitives])
    trial = xyz.copy()
    for _ in range(12):
        residual = desired - eval_primitives(primitives, trial)
        residual[periodic] = np.arctan2(np.sin(residual[periodic]), np.cos(residual[periodic]))
        if np.linalg.norm(residual) <= 1e-8 * np.sqrt(len(residual)):
            break
        wilson = primitive_b_matrix(primitives, trial)
        delta_xyz = _is1_lift(wilson, rank) @ residual
        trial += _limit_step(delta_xyz.reshape(xyz.shape))
    return _limit_step(trial - xyz)


def refine_bdpcs3_hbf1(atoms, coordinates_angstrom, *, max_iterations=2000) -> BDPCS3Result:
    """Apply the BDPCS3_Join HBF1 defaults to a DPCS3 XYZ structure.

    The topology and the target distances are constructed once from the source
    geometry. Internal-coordinate rows are updated during the weighted IS1
    iterations. The input Cartesian frame, including its handedness, is used
    throughout. Near-linear valence angles use LINK's two-component bends.
    """
    xyz = np.array(coordinates_angstrom, dtype=float, copy=True)
    numbers = tuple(atomic_number(atom) for atom in atoms)
    if xyz.shape != (len(numbers), 3) or not np.all(np.isfinite(xyz)):
        raise ValueError("HBF1 requires one finite Cartesian position per atom")
    if len(numbers) < 2 or any(not z or z >= len(_COVALENT_RADII) for z in numbers):
        raise ValueError("HBF1 requires at least two atoms with BDPCS3 reference radii")
    if max_iterations < 1:
        raise ValueError("Weighted IS1 requires a positive iteration limit")

    distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
    if np.any(distances[np.triu_indices(len(xyz), 1)] < 1e-10):
        raise ValueError("HBF1 cannot correct coincident atoms")
    radii = np.array([_COVALENT_RADII[z] for z in numbers])
    geometry_bo = np.exp((radii[:, None] + radii[None, :] - distances) / 0.30)
    bound = geometry_bo > 0.5
    np.fill_diagonal(bound, False)
    neighbors = [np.flatnonzero(row).tolist() for row in bound]
    bonds = [(i, j) for i in range(len(xyz)) for j in neighbors[i] if j > i]
    if not bonds:
        raise ValueError("HBF1 found no covalent bonds")
    contacts = _hydrogen_bond_targets(numbers, xyz, distances, neighbors)
    targets = np.array(
        [
            *(_covalent_target(numbers[i], numbers[j], distances[i, j]) for i, j in bonds),
            *contacts.values(),
        ]
    )
    target_bonds, primitives, inverse_weights = _is1_coordinates(
        xyz,
        bonds,
        neighbors,
        geometry_bo,
        contacts,
    )
    rank = max(1, 3 * len(xyz) - (5 if np.linalg.matrix_rank(xyz - xyz.mean(0)) == 1 else 6))
    for iteration in range(max_iterations + 1):
        residual = targets - eval_primitives(target_bonds, xyz)
        rms = float(np.sqrt(np.mean(residual**2)))
        max_error = float(np.max(np.abs(residual)))
        if rms < 1e-6 and max_error <= 1e-7:
            break
        if iteration == max_iterations:
            raise RuntimeError(
                f"Weighted IS1 exceeded its iteration limit (max distance error {max_error:.3g} Å)"
            )
        bq = primitive_b_matrix(primitives, xyz)
        bd = bq[: len(target_bonds)]
        projection = bd @ _is1_lift(bq, rank)
        weighted = projection * inverse_weights
        system = weighted @ projection.T
        system.flat[:: len(system) + 1] += _ridge(system, rank)
        delta_q = weighted.T @ solve(system, residual, assume_a="pos")
        step = _backtransform(xyz, primitives, delta_q, rank)
        penalty = np.linalg.norm(residual / targets)
        for exponent in range(14):
            candidate = xyz + step * 2.0 ** (-exponent)
            change = targets - eval_primitives(target_bonds, candidate)
            if np.linalg.norm(change / targets) <= penalty:
                xyz = candidate
                break
        else:
            if rms <= 5e-5 and max_error <= 1e-4:
                break
            raise RuntimeError(
                f"Weighted IS1 line search stalled (max distance error {max_error:.3g} Å)"
            )
    return BDPCS3Result(xyz, iteration, rms, max_error, len(bonds), len(contacts))


def prepare_dpcs3_backend(backend):
    """Bind the opt-in geometry correction to the bundled DPCS3 QM model."""
    from matrix_qm.resources import GDV_L1_BASIS, GDV_L1_METHOD, packaged_basis_set_path

    if backend is None or backend.name.casefold() not in {"gdv", "g16", "gaussian"}:
        raise ValueError("--bdpcs3 requires a DPCS3 Gaussian-compatible backend")
    route = backend.route or ""
    if (
        backend.freeze_core
        or backend.electronic_state
        or re.search(r"\b(?:td|tda|oniom|scrf)\b", route, flags=re.IGNORECASE)
    ):
        raise ValueError("--bdpcs3 requires the gas-phase ground-state DPCS3 model")
    basis_path = packaged_basis_set_path(GDV_L1_BASIS)
    basis_names = r"(?:3F12-|3F12red|3F12m|DPCS3)"
    named_basis = re.fullmatch(basis_names, backend.basis.strip(), flags=re.IGNORECASE)
    route_basis = re.search(rf"(?<!\w){basis_names}(?=\s|$)", route, flags=re.IGNORECASE)
    if backend.basis_file is not None:
        if Path(backend.basis_file).read_bytes() != basis_path.read_bytes():
            raise ValueError("--bdpcs3 requires the packaged 3F12- basis")
    elif not named_basis and not route_basis:
        raise ValueError("--bdpcs3 requires the DPCS3 3F12- basis")

    model = re.search(
        r"\b(revDSDPBEP86D3(?:BJ)?|DSDPBEP86)(?=/|\s|$)",
        route,
        flags=re.IGNORECASE,
    )
    method = (model.group(1) if model else backend.method).strip()
    if method.casefold() == "dsdpbep86":
        bits = re.sub(r"\s+", "", route.casefold())
        if not all(
            token in bits
            for token in (
                "3/125=0079905785",
                "3/78=0429604296",
                "3/76=0310006900",
                "3/74=1004",
                "empiricaldispersion=gd3bj",
                "3/174=0437700",
                "3/175=-1",
                "3/176=0",
                "3/177=-1",
                "3/178=5500000",
            )
        ):
            raise ValueError("--bdpcs3 requires the revDSD and D3(BJ) DPCS3 IOPs")
    elif method.casefold() not in {"revdsdpbep86d3", "revdsdpbep86d3bj"}:
        raise ValueError("--bdpcs3 requires the revDSD-PBEP86-D3(BJ) DPCS3 method")

    # The backend assembles the canonical model itself from method/basis
    # when there is no slash in the route. An explicit IOP route is passed
    # through verbatim, so include its model before those options.
    extras = re.sub(r"^\s*#(?:[pPnNtT]\b)?\s*", "", route).strip()
    if model is not None:
        extras = re.sub(
            r"\b(?:revDSDPBEP86D3(?:BJ)?|DSDPBEP86)(?:\s*/\s*\S+)?",
            "",
            extras,
            count=1,
            flags=re.IGNORECASE,
        ).strip()
    extras = re.sub(
        rf"(?<!\w)(?:GenECP|Gen|{basis_names})(?=\s|$)", "", extras, flags=re.IGNORECASE
    ).strip()
    if not re.search(r"\bPseudo\s*=\s*Read\b", extras, flags=re.IGNORECASE):
        extras = f"{extras} Pseudo=Read".strip()
    if "/" in extras:
        extras = f"#p {method}/Gen {extras}"
    return replace(
        backend,
        method=method or GDV_L1_METHOD,
        basis=GDV_L1_BASIS,
        basis_file=basis_path,
        route=extras,
    )


def write_postoptimization_bdpcs3(result, run_dir, *, charge, multiplicity):
    """Preserve the electronic endpoint and publish a separate correction."""
    from matrix_chem.geometry_io import write_xyz
    from matrix_core.atomic_io import atomic_write_bytes

    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    report = {
        "schema": "matrix.link.dpcs3_bdpcs3_result.v1",
        "protocol_id": BDPCS3_PROTOCOL_ID,
        "optimizer_status": result.status,
        "converged": result.converged,
    }
    receipt = root / "link_bdpcs3.json"

    def record():
        atomic_write_bytes(receipt, (json.dumps(report, indent=2) + "\n").encode())

    if not result.converged:
        report["status"] = "skipped_unconverged"
        record()
        return report

    source = root / "link_dpcs3.xyz"
    corrected = root / "link_bdpcs3.xyz"
    metadata = f"charge={charge} multiplicity={multiplicity}"
    write_xyz(
        source,
        result.atoms,
        result.final_coordinates_angstrom,
        comment=f"LINK converged DPCS3 | {metadata}",
        precision=12,
    )
    report["dpcs3_xyz"] = str(source)
    try:
        refined = refine_bdpcs3_hbf1(result.atoms, result.final_coordinates_angstrom)
        write_xyz(
            corrected,
            result.atoms,
            refined.coordinates_angstrom,
            comment=f"LINK BDPCS3 HBF1 / weighted IS1 | {metadata}",
            precision=12,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        report.update(status="correction_failed", reason=str(exc))
        record()
        raise
    report.update(
        status="completed",
        bdpcs3_xyz=str(corrected),
        iterations=refined.iterations,
        distance_rms_residual_angstrom=refined.distance_rms_residual_angstrom,
        max_distance_residual_angstrom=refined.max_distance_residual_angstrom,
    )
    record()
    return report


def run_dpcs3_bdpcs3_request(path):
    """Execute the registered KeyMaker DPCS3-to-BDPCS3 geometry protocol."""
    from matrix_core import load_keymaker_protocol_library
    from matrix_core.atomic_io import atomic_write_bytes
    from .input_deck import run_optimization_input

    manifest = load_keymaker_protocol_library().resolve_action("exploitation", "link.dpcs3_bdpcs3")
    if (
        manifest.protocol_id != BDPCS3_PROTOCOL_ID
        or manifest.status != "approved"
        or manifest.owner_api != __name__
        or manifest.action != "run_dpcs3_bdpcs3_request"
    ):
        raise RuntimeError("KEYMAKER DPCS3-to-BDPCS3 protocol mismatch")
    request_path = Path(path).resolve()
    request = json.loads(request_path.read_text(encoding="utf-8"))
    fields = {"schema", "input_deck", "run_directory"}
    if (
        not isinstance(request, dict)
        or set(request) != fields
        or request["schema"] != "matrix.link.dpcs3_bdpcs3_request.v1"
        or any(
            not isinstance(request[key], str) or not request[key].strip()
            for key in ("input_deck", "run_directory")
        )
    ):
        raise ValueError("Invalid LINK DPCS3-to-BDPCS3 protocol request")
    deck = request_path.parent / request["input_deck"]
    run_dir = request_path.parent / request["run_directory"]
    run_optimization_input(deck, run_dir=run_dir, apply_bdpcs3=True)
    result_path = run_dir / "link_bdpcs3.json"
    report = json.loads(result_path.read_text(encoding="utf-8"))
    report["protocol_manifest_sha256"] = manifest.sha256
    atomic_write_bytes(result_path, (json.dumps(report, indent=2) + "\n").encode())
    return report

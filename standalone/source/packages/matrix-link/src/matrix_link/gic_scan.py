"""Run a portable GIC relaxed scan with LINK's constrained optimizer."""

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from matrix_chem import build_topology_objects, read_xyz, write_xyz
from matrix_chem.topology.elements import atomic_number
from matrix_smith.gic_input import coordinate_targets, evaluate_expressions, read_coordinate_input, scan_point_count

from .input_deck import read_optimization_input, run_optimization_input
from .internal_constraints import ring_edges_intact, ring_scan_indices

_ANGSTROM = 0.529177210903


def _constraint_records(actions, targets, geometry, energy, point):
    """Measure the constraints on the geometry actually retained on disk."""
    if not np.all(np.isfinite(geometry)) or not np.isfinite(energy):
        raise ValueError(f"Nonfinite geometry or energy at scan point {point}")
    values = evaluate_expressions(tuple(item.expression for item in actions), geometry)[0]
    records = []
    for i, (action, target, actual) in enumerate(zip(actions, targets, values, strict=True)):
        residual = float(actual - target)
        if action.expression.periodic:
            residual = float(np.arctan2(np.sin(residual), np.cos(residual)))
        if not np.isfinite(residual) or abs(residual) > 1e-8:
            raise RuntimeError(f"Point {point} misses target {action.name}")
        records.append((point, i + 1, float(target), float(target + residual), residual,
                        float(energy)))
    return records


def _read_completed_point(result_file, geometry, actions, targets, atoms, point):
    """Validate both saved records and Cartesian constraints before reuse."""
    retained = json.loads(result_file.read_text())
    records = np.asarray(retained, dtype=float)
    if records.shape != (len(actions), 6) or not np.all(np.isfinite(records)):
        raise ValueError(f"Invalid completed scan records at point {point}")
    if (np.any(records[:, 0] != point)
            or np.any(records[:, 1] != np.arange(1, len(actions) + 1))
            or np.any(abs(records[:, 2] - targets) > 1e-8)
            or np.any(abs(records[:, 4]) > 1e-8)
            or np.any(records[:, 5] != records[0, 5])):
        raise RuntimeError(f"Existing point {point} belongs to a different target path")
    saved = read_xyz(geometry)
    if saved.atoms != atoms:
        raise ValueError(f"Existing point {point} has incompatible atoms")
    measured = _constraint_records(actions, targets, saved.coordinates_angstrom, records[0, 5], point)
    if not np.allclose(records[:, 3:5], np.asarray(measured)[:, 3:5], atol=1e-8, rtol=0):
        raise RuntimeError(f"Existing point {point} records disagree with its geometry")
    return retained, saved.coordinates_angstrom


def _ring_seed(expressions, rows, edges, targets, geometry):
    xyz = np.asarray(geometry)/_ANGSTROM
    index = np.asarray(edges, dtype=int)
    left, right = index.T
    bond_lengths = np.linalg.norm(xyz[left]-xyz[right], axis=1)
    rows = list(rows)
    target = np.r_[np.asarray(targets)[rows].astype(float), bond_lengths]

    def evaluate(x):
        values, gic_b, _ = evaluate_expressions(tuple(expressions[i] for i in rows), x*_ANGSTROM)
        vectors = x[left]-x[right]
        lengths = np.linalg.norm(vectors, axis=1)
        if np.any(lengths < 1e-8):
            raise ValueError("Coincident ring atoms in scan seed")
        jacobian = np.zeros((len(edges), len(x), 3))
        jacobian[np.arange(len(edges)), left] = vectors/lengths[:, None]
        jacobian[np.arange(len(edges)), right] = -vectors/lengths[:, None]
        return np.r_[values, lengths]-target, np.vstack((gic_b*_ANGSTROM, jacobian.reshape(len(edges), -1)))

    residual, b = evaluate(xyz)
    for _ in range(100):
        if np.max(abs(residual)) <= 1e-8:
            return xyz*_ANGSTROM
        step = (-b.T @ np.linalg.solve(b @ b.T + 1e-8*np.eye(len(target)), residual)).reshape(xyz.shape)
        scale = min(1., .2/max(1e-12, np.max(abs(step))))
        baseline = np.linalg.norm(residual)
        for _ in range(16):
            trial = xyz+scale*step
            trial_residual, trial_b = evaluate(trial)
            if np.linalg.norm(trial_residual) < baseline:
                xyz, residual, b = trial, trial_residual, trial_b
                break
            scale *= .5
        else:
            break
    raise RuntimeError("Ring seed cannot reach the target while preserving ring bond lengths")


def _leave_planar_seed(actions, rows, edges, geometry, projected):
    from matrix_smith.ring_reconstruction import (
        cremer_pople_cartesian_components,
        detach_ring_substituents,
        reposition_ring_substituents,
    )

    rings = {tuple(atom-1 for atom in actions[i].expression.atoms) for i in rows}
    protected = set().union(*rings)
    for ring in sorted(rings):
        indices = list(ring)
        old_amplitude = np.linalg.norm(cremer_pople_cartesian_components(geometry[indices]))
        new_amplitude = np.linalg.norm(cremer_pople_cartesian_components(projected[indices]))
        if old_amplitude > 1e-8 or new_amplitude <= 1e-8:
            continue
        plan = detach_ring_substituents(geometry, edges, ring, protected_atoms=protected)
        detached = tuple(part for part in plan.components if protected.isdisjoint(part.atoms))
        projected = reposition_ring_substituents(replace(plan, components=detached), projected)
    return projected


def run_gic_scan(input_deck, coordinates, run_dir, *, parity_invariant=False):
    deck_path = Path(input_deck).resolve()
    coordinate_path = Path(coordinates).resolve()
    deck = read_optimization_input(deck_path)
    if deck.stationary_point != "minimum" or deck.coordinates_angstrom is None:
        raise ValueError("A relaxed scan needs an explicit Cartesian input and a minimum search")
    actions = read_coordinate_input(coordinate_path, len(deck.atoms))
    points = scan_point_count(actions)
    if not points:
        raise ValueError("No scan axes found")
    expressions = tuple(item.expression for item in actions)
    frozen = evaluate_expressions(expressions, deck.coordinates_angstrom)[0]
    ring_rows, edges = ring_scan_indices(actions)
    original = seed = deck.coordinates_angstrom
    if edges:
        numbers = tuple(atomic_number(atom) for atom in deck.atoms)
        topology = build_topology_objects(original, numbers)[1]
        seed_edges = tuple(sorted(set(edges).union(tuple(sorted(pair)) for pair in topology.bonds)))
    root = Path(run_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    identity = root / "input-digest.json"
    files = [deck_path, coordinate_path]
    for optional in (deck.initial_hessian_path, deck.ellipsoidal_cpcm_path, deck.force_field_path):
        if optional is not None:
            files.append(Path(optional))
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]
    if identity.exists() and json.loads(identity.read_text()) != hashes:
        raise ValueError("Existing scan belongs to a different input")
    identity.write_text(json.dumps(hashes) + "\n")

    from .ring_scan_report import write_ring_scan_report
    write_ring_scan_report(actions, deck.atoms, original, root,
                           parity_invariant=parity_invariant)

    manifest = root / "points.csv"
    pending_manifest = manifest.with_suffix(".csv.tmp")
    with pending_manifest.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("point", "constraint", "target", "actual", "residual", "energy_hartree"))
        for index in range(1, points + 1):
            folder = root / f"point-{index}"
            folder.mkdir(exist_ok=True)
            result_file = folder / "result.json"
            geometry = folder / "final.xyz"
            targets = tuple(frozen[i] if target is None else target for i, target in
                            enumerate(coordinate_targets(actions, index)))
            if result_file.exists():
                if not geometry.is_file():
                    raise ValueError(f"Missing final geometry for point {index}")
                records, saved_xyz = _read_completed_point(
                    result_file, geometry, actions, targets, deck.atoms, index,
                )
                if edges:
                    if not ring_edges_intact(saved_xyz, original, edges):
                        raise RuntimeError(f"Existing point {index} failed the ring geometry check")
                    seed = saved_xyz
            else:
                point_input = folder / "ESALC.CONSTRAINTS"
                point_input.write_bytes(coordinate_path.read_bytes())
                (folder / "ESALC.SCAN_POINT").write_text(f"{index}\n")
                if edges:
                    projected = _ring_seed(expressions, ring_rows, seed_edges, targets, seed)
                    seed = _leave_planar_seed(actions, ring_rows, seed_edges, seed, projected)
                    if not ring_edges_intact(seed, original, edges):
                        raise RuntimeError(f"Ring scan seed {index} changed a ring bond excessively")
                    with (folder / "ESALC.SCAN_REFERENCE").open("w") as reference:
                        np.savetxt(reference, frozen.reshape(1, -1))
                        np.savetxt(reference, (original/_ANGSTROM).reshape(1, -1))
                result = run_optimization_input(
                    deck_path, run_dir=folder, constraint_path_override=point_input,
                    cartesian_seed=seed if edges else None,
                )
                if not result.converged:
                    raise RuntimeError(f"Point {index} did not converge. See {folder / 'optimization.log'}")
                if result.atoms != deck.atoms:
                    raise ValueError(f"Point {index} has incompatible atoms")
                if edges:
                    seed = result.final_coordinates_angstrom
                    if not ring_edges_intact(seed, original, edges):
                        raise RuntimeError(f"Point {index} failed the ring geometry check")
                records = _constraint_records(
                    actions, targets, result.final_coordinates_angstrom,
                    result.final_energy_hartree, index,
                )
                write_xyz(geometry, result.atoms, result.final_coordinates_angstrom,
                          comment=f"GIC scan point {index}", precision=14)
                pending = result_file.with_suffix(".tmp")
                pending.write_text(json.dumps(records, allow_nan=False) + "\n")
                pending.replace(result_file)
            writer.writerows(records)
            stream.flush()
    pending_manifest.replace(manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_deck", type=Path)
    parser.add_argument("coordinates", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parity-invariant", action="store_true",
                        help="Declare invariance of the electronic Hamiltonian under Cartesian inversion")
    options = parser.parse_args()
    print(run_gic_scan(options.input_deck, options.coordinates, options.out,
                       parity_invariant=options.parity_invariant))


if __name__ == "__main__":
    main()

"""Write automatically derived ring-path periods and initial search seeds."""
import json
from pathlib import Path
import numpy as np
from matrix_chem.geometry import MolecularGeometry
from matrix_chem.symmetry import analyze_molecular_symmetry
from matrix_chem.permutation_inversion import permutation_inversion_from_point_symmetry
from matrix_smith.puckering_path_symmetry import analyze_puckering_circle


def write_ring_scan_report(actions, atoms, coordinates_angstrom, directory, *, parity_invariant=False):
    groups = {}
    for action in actions:
        if action.ring_components:
            groups.setdefault(action.axis, []).append(action)
    if not groups:
        return None
    geometry = MolecularGeometry(tuple(atoms), np.asarray(coordinates_angstrom))
    symmetry = analyze_molecular_symmetry(geometry, distance_tolerance=1e-4,
                                         inertia_tolerance=1e-5, max_rotation_order=12)
    contract = permutation_inversion_from_point_symmetry(
        geometry, symmetry, nuclear_labels=tuple(atoms), tolerance_angstrom=1e-4)
    reports = []
    for axis, group in groups.items():
        ring = tuple(i-1 for i in group[0].expression.atoms)
        knots = [np.array([a.target for a in group]), np.array([a.scan_end for a in group])]
        if group[0].midpoint is not None:
            knots.insert(1, np.array([a.midpoint for a in group]))
        start = knots[0]/np.linalg.norm(knots[0])
        orthogonal = [v-start*np.dot(start, v) for v in knots[1:]]
        other = max(orthogonal, key=np.linalg.norm)
        if np.linalg.norm(other) < 1e-9:
            reports.append(dict(axis=axis, ring_size=len(ring), status="not_a_circle",
                                reason="The specified knots do not define a two-dimensional CP plane."))
            continue
        plane = np.column_stack((other/np.linalg.norm(other), start))
        if any(np.linalg.norm(v-plane@(plane.T@v)) > 1e-8 for v in knots):
            reports.append(dict(axis=axis, ring_size=len(ring), status="piecewise_non_coplanar",
                                reason="No single circle period is assigned to noncoplanar arcs."))
            continue
        report = analyze_puckering_circle(ring, plane, contract.operations, parity_invariant=parity_invariant)
        report.update(axis=axis, point_group=symmetry.point_group,
                      symmetry_source="ORACLE certified initial molecular point operations",
                      status="initial_symmetry_prediction_not_relaxed_branch_certification")
        reports.append(report)
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    (root/'ring-path-symmetry.json').write_text(json.dumps(reports, indent=2)+'\n')
    lines = []
    for r in reports:
        lines += [f"Ring axis {r['axis']}: N={r['ring_size']}; {r['status']}"]
        if 'geometric_cycle_deg' not in r:
            lines += [r['reason']]
            continue
        lines += [f"CP dimension = {r['cp_dimension']}; geometric cycle = {r['geometric_cycle_deg']:.8f} deg",
                  f"Symmetry-allowed energy period = {r['symmetry_allowed_energy_period_deg']:.8f} deg",
                  f"Hamiltonian parity invariance declared = {r['parity_invariant']}",
                  f"Symmetry-fixed stationary candidates (deg): {r['symmetry_forced_stationary_seeds_deg']}"]
        for seed in r['landmarks']:
            if seed['on_selected_circle']:
                lines += [f"Geometric seed: {seed['label']} atoms={seed['atoms_one_based']} side={seed['side']:+d} theta={seed['theta_deg']:.8f} deg"]
        lines += [r['interpretation']]
    path = root/'ring-path-symmetry.txt'
    path.write_text('\n'.join(lines)+'\n')
    return path

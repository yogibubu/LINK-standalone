"""Finite same-geometry determinant searches for an explicitly supplied pair.

Internal stability certifies a local reference, not selection among distinct
stationary determinants. The returned orbitals are a seed only; the caller
must still qualify the electronic forces before exporting an endpoint.
"""
from pathlib import Path
import hashlib
import json
import numpy as np


def require_single_hole_search(request):
    """The original, exchanged and both diagonal polarizations are mandatory."""
    if not isinstance(request, dict):
        raise ValueError('single-hole references require a finite electronic root search')
    angles = np.asarray(request.get('angles', []), float)
    cycles = request.get('maximum_cycles', 80)
    if (angles.ndim != 1 or len(angles) < 3 or not np.all(np.isfinite(angles))
            or not isinstance(cycles, int) or cycles < 1
            or any(not np.any(abs(np.mod(angles, np.pi)-required) < 1.e-12)
                   for required in (np.pi/4, np.pi/2, 3*np.pi/4))):
        raise ValueError('electronic root search must include exchanged and both diagonal polarizations')
    return request


def determinant_pair_seed(mo_coeff, ncore, active_density, angle):
    """Rotate the paired/open natural orbitals without changing electron count."""
    mo = np.asarray(mo_coeff, float).copy()
    density = np.asarray(active_density, float)
    if (mo.ndim != 2 or not isinstance(ncore, int) or not 0 <= ncore < mo.shape[1]-1
            or density.shape != (2, 2) or not np.all(np.isfinite(mo))
            or not np.all(np.isfinite(density)) or not np.isfinite(angle)):
        raise ValueError('finite two-orbital single-hole seed required')
    occupations, rotation = np.linalg.eigh(density)
    if not np.allclose(occupations, [1., 2.], atol=1.e-8, rtol=0):
        raise ValueError('the active density must represent one determinant')
    cosine, sine = np.cos(angle), np.sin(angle)
    rotate = np.array([[cosine, -sine], [sine, cosine]])
    mo[:, ncore:ncore+2] = mo[:, ncore:ncore+2]@rotation[:, ::-1]@rotate
    occupation = np.zeros(mo.shape[1])
    occupation[:ncore+1], occupation[ncore+1] = 2., 1.
    return mo, occupation


def select_single_hole_seed(pair, directory, *, angles, maximum_cycles=80):
    """Compare a fixed finite set of orbital guesses with the original root.

    Angles are electronic orbital rotations, never new nuclear geometries.
    Symmetry-incompatible guesses are recorded and skipped. Each native
    second-order ROHF search preserves the supplied Hamiltonian and geometry.
    Existing completed searches are reused by their exact request fingerprint.
    """
    from pyscf import lib, symm
    require_single_hole_search(dict(angles=list(angles), maximum_cycles=maximum_cycles))
    if pair.ncas != 2 or tuple(pair.nelecas) != (2, 1):
        raise ValueError('an exact two-orbital single-hole reference is required')
    angles = np.asarray(angles, float)
    if (angles.ndim != 1 or not len(angles) or not np.all(np.isfinite(angles))
            or not isinstance(maximum_cycles, int) or maximum_cycles < 1
            or getattr(pair._scf, 'irrep_nelec', {})):
        raise ValueError('fixed orbital rotations and an unconstrained root search required')
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    density = pair.fcisolver.make_rdm1(pair.ci, 2, (2, 1))
    fingerprint = hashlib.sha256(
        pair.mol.dumps().encode()+np.asarray(pair.mo_coeff).tobytes()
        +np.asarray(density).tobytes()).hexdigest()
    request = dict(schema='matrix.pyscf.single_hole_multistart.v1',
                   source_sha256=fingerprint, angles=angles.tolist(),
                   maximum_cycles=maximum_cycles, energy_tolerance_hartree=1.e-10,
                   orbital_tolerance=5.e-7, new_nuclear_geometries=0)
    request_file = out/'request.json'
    if request_file.exists() and json.loads(request_file.read_text()) != request:
        raise ValueError('do not overwrite a different electronic root search')
    request_file.write_text(json.dumps(request, indent=2)+'\n')
    rows = []
    best_energy = float(pair.e_mcscf)
    best = None
    for index, angle in enumerate(angles):
        mo, occupation = determinant_pair_seed(pair.mo_coeff, int(pair.ncore), density, angle)
        if pair.mol.symmetry:
            try:
                labels = symm.label_orb_symm(pair.mol, pair.mol.irrep_id, pair.mol.symm_orb, mo)
            except ValueError:
                rows.append(dict(index=index, angle=float(angle), symmetry_compatible=False))
                continue
            mo = lib.tag_array(mo, orbsym=np.asarray(labels))
        checkpoint, result = out/f'seed-{index}.chk', out/f'seed-{index}.json'
        solver = pair._scf.copy().newton()
        solver.chkfile = str(checkpoint)
        solver.conv_tol, solver.conv_tol_grad = 1.e-10, 5.e-7
        solver.max_cycle = maximum_cycles
        if result.exists():
            row = json.loads(result.read_text())
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != row['checkpoint_sha256']:
                raise ValueError('a completed electronic seed checkpoint changed')
            saved = lib.chkfile.load(str(checkpoint), 'scf')
            solver.mo_coeff, solver.mo_occ = saved['mo_coeff'], saved['mo_occ']
            solver.mo_energy, solver.e_tot = saved['mo_energy'], float(saved['e_tot'])
            solver.converged = row['native_converged']
        else:
            if checkpoint.exists():
                saved = lib.chkfile.load(str(checkpoint), 'scf')
                mo, occupation = saved['mo_coeff'], saved['mo_occ']
            solver.kernel(mo_coeff=mo, mo_occ=occupation)
            norm = float(np.linalg.norm(solver.get_grad(solver.mo_coeff, solver.mo_occ)))
            energy = float(solver.energy_tot(dm=solver.make_rdm1()))
            if (not np.isfinite(energy) or not np.isfinite(norm)
                    or abs(energy-float(solver.e_tot)) > 1.e-8):
                raise ValueError('native root energy is inconsistent with its determinant')
            row = dict(index=index, angle=float(angle), symmetry_compatible=True,
                       energy_hartree=energy, orbital_gradient_norm=norm,
                       native_converged=bool(solver.converged),
                       checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            result.write_text(json.dumps(row, indent=2)+'\n')
        rows.append(row)
        # The result is only a new optimization seed. Force qualification is
        # mandatory even when this native search already reports convergence.
        if row['energy_hartree'] < best_energy-1.e-8:
            best_energy, best = row['energy_hartree'], solver
    proof = dict(request, original_energy_hartree=float(pair.e_mcscf),
                 selected_energy_hartree=best_energy, changed=best is not None,
                 candidates=rows, endpoint_force_qualified=False)
    (out/'selection.json').write_text(json.dumps(proof, indent=2)+'\n')
    return best, proof


def verify_single_hole_root_selection(proof, request, *, endpoint_energy, source_energy):
    """Require all declared electronic seeds before accepting a replay packet."""
    require_single_hole_search(request)
    if (not isinstance(proof, dict)
            or proof.get('schema') != 'matrix.pyscf.single_hole_multistart.v1'
            or proof.get('new_nuclear_geometries') != 0
            or proof.get('angles') != request['angles']
            or proof.get('maximum_cycles') != request.get('maximum_cycles', 80)):
        raise ValueError('complete declared electronic root-selection evidence required')
    rows = proof.get('candidates', [])
    if (len(rows) != len(request['angles'])
            or sorted(row.get('index', -1) for row in rows) != list(range(len(rows)))):
        raise ValueError('electronic root selection omitted a declared seed')
    energies = [float(source_energy)]
    for row in rows:
        if row.get('angle') != request['angles'][row['index']]:
            raise ValueError('electronic root selection changed an orbital seed')
        if row.get('symmetry_compatible') is True:
            energy = float(row.get('energy_hartree', np.nan))
            norm = float(row.get('orbital_gradient_norm', np.nan))
            if (not np.isfinite(energy) or not np.isfinite(norm) or norm < 0
                    or not isinstance(row.get('native_converged'), bool)
                    or len(row.get('checkpoint_sha256', '')) != 64):
                raise ValueError('incomplete native electronic seed result')
            energies.append(energy)
        elif row.get('symmetry_compatible') is not False:
            raise ValueError('undeclared electronic seed symmetry treatment')
    if not any(row.get('symmetry_compatible') is True for row in rows):
        raise ValueError('electronic root selection contains no native comparison')
    selected = float(proof.get('selected_energy_hartree', np.nan))
    original = float(proof.get('original_energy_hartree', np.nan))
    if (not np.all(np.isfinite([selected, original, endpoint_energy, source_energy]))
            or abs(original-source_energy) > 1.e-8
            or abs(selected-min(energies)) > 1.e-8
            or endpoint_energy > selected+1.e-8
            or proof.get('changed') != (selected < original-1.e-8)):
        raise ValueError('endpoint does not retain the selected lower electronic reference')
    return proof

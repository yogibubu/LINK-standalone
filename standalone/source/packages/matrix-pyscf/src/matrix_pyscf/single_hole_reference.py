"""Exact single-hole representation of a nearly degenerate open-shell pair.

The geometry/fragment and isolated orbital are supplied by the caller. This
module performs no chemical perception, sampling, or energy-driven selection.
A two-orbital, three-electron CAS contains a single beta hole and adds no
multideterminant correlation to the restricted open-shell reference.
"""
import warnings
import numpy as np


def linear_pi_pair(reference_mol, reference_orbital, target_coordinates_bohr):
    """Transport both real Pi components with native spherical-AO rotations."""
    from scipy.spatial.transform import Rotation
    from pyscf.symm.Dmatrix import Dmatrix
    source = np.asarray(reference_mol.atom_coords(), float)
    target = np.asarray(target_coordinates_bohr, float)
    orbital = np.asarray(reference_orbital, float)
    if (source.shape != target.shape or len(source) < 2
            or not np.all(np.isfinite(target)) or orbital.shape != (reference_mol.nao_nr(),)):
        raise ValueError('matching linear-fragment geometry and finite reference orbital required')
    source_axis, target_axis = source[-1]-source[0], target[-1]-target[0]
    if min(np.linalg.norm(source_axis), np.linalg.norm(target_axis)) < 1.e-10:
        raise ValueError('a linear fragment needs distinct endpoint atoms')
    source_axis /= np.linalg.norm(source_axis)
    target_axis /= np.linalg.norm(target_axis)
    if (np.max(np.linalg.norm(np.cross(source-source[0], source_axis), axis=1)) > 1.e-8
            or np.max(np.linalg.norm(np.cross(target-target[0], target_axis), axis=1)) > 1.e-8
            or not np.allclose(np.linalg.norm(source-source[0], axis=1),
                               np.linalg.norm(target-target[0], axis=1), atol=1.e-8, rtol=0)):
        raise ValueError('the supplied fragment must retain its linear reference geometry')
    align = Rotation.align_vectors(target_axis[None], source_axis[None])[0]
    location = reference_mol.ao_loc_nr()
    columns = []
    for angle in (0., np.pi/2.):
        rotation = align*Rotation.from_rotvec(source_axis*angle)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            euler = rotation.as_euler('ZYZ')
        column = orbital.copy()
        for shell in range(reference_mol.nbas):
            angular = reference_mol.bas_angular(shell)
            block = column[location[shell]:location[shell+1]].reshape(-1, 2*angular+1)
            column[location[shell]:location[shell+1]] = (
                block@Dmatrix(angular, *euler, reorder_p=True).T).ravel()
        columns.append(column)
    fragment = reference_mol.set_geom_(target, unit='Bohr', inplace=False)
    pair = np.column_stack(columns)
    metric = pair.T@fragment.intor_symmetric('int1e_ovlp')@pair
    if not np.allclose(metric, np.eye(2), atol=1.e-6, rtol=0):
        raise ValueError('the reference does not define an orthonormal Pi pair')
    return fragment, pair


def single_hole_seed(mo_coeff, ncore, overlap_with_pair, *, orbital_symmetry=None):
    """Choose the closed partner by its fragment subspace, preserving irreps."""
    mo = np.asarray(mo_coeff, float)
    projection = np.asarray(overlap_with_pair, float)
    if (mo.ndim != 2 or not isinstance(ncore, int) or not 0 < ncore < mo.shape[1]
            or projection.shape != (mo.shape[1], 2)
            or not np.all(np.isfinite(mo)) or not np.all(np.isfinite(projection))):
        raise ValueError('finite molecular orbitals, closed core and pair projections required')
    symmetry = (np.zeros(mo.shape[1], int) if orbital_symmetry is None
                else np.asarray(orbital_symmetry))
    if symmetry.shape != (mo.shape[1],):
        raise ValueError('one symmetry label per molecular orbital required')
    choices = []
    for label in np.unique(symmetry[:ncore]):
        indices = np.flatnonzero(symmetry[:ncore] == label)
        rotation, values, _ = np.linalg.svd(projection[indices], full_matrices=True)
        choices.append((float(values[0]), indices, rotation, values))
    score, indices, rotation, values = max(choices, key=lambda item:item[0])
    if score <= 1.e-8 or (len(values)>1 and values[0]-values[1] <= 1.e-8):
        raise ValueError('a unique occupied partner is not resolved by the declared Pi subspace')
    other = np.setdiff1d(np.arange(ncore), indices)
    block = mo[:, indices]@rotation
    expanded = np.column_stack((mo[:, other], block[:, 1:], block[:, :1], mo[:, ncore:]))
    return expanded, np.array([[1., 0.]]), dict(
        schema='matrix.pyscf.single_hole_seed.v1',
        source_active_orbitals=1, source_active_electrons=[1, 0],
        active_orbitals=2, active_electrons=[2, 1],
        partner_projection_singular_values=values.tolist(),
        partner_symmetry=int(symmetry[indices[0]]),
        source_open_symmetry=int(symmetry[ncore]),
        invariant='unchanged alpha/beta determinant densities at the seed')


def restore_single_hole_ci(density):
    """Recover a missing checkpoint CI vector from its exact one-hole 1RDM."""
    density = np.asarray(density, float)
    if density.shape != (2, 2) or not np.all(np.isfinite(density)):
        raise ValueError('a finite two-orbital single-hole density is required')
    occupations, vectors = np.linalg.eigh(density)
    if not np.allclose(occupations, [1., 2.], atol=1.e-8, rtol=0):
        raise ValueError('checkpoint density is not an exact single-hole determinant')
    return vectors[:, 1][None, :]


def canonical_single_orbital_reference(pair):
    """Remove the occupied-active gauge before a single-determinant response.

    Optimize the physical pair with CI diagonalization, then express exactly
    that same determinant with its occupied natural orbital in the core.
    No wavefunction optimization or energy adjustment occurs in this map.
    """
    from copy import copy
    from pyscf import lib, mcpdft, symm
    if pair.ncas != 2 or tuple(pair.nelecas) != (2, 1):
        raise ValueError('two-orbital single-hole reference required')
    density = pair.fcisolver.make_rdm1(pair.ci, pair.ncas, pair.nelecas)
    occupations, rotation = np.linalg.eigh(density)
    if not np.allclose(occupations, [1., 2.], atol=1.e-8, rtol=0):
        raise ValueError('only an exact single-hole determinant can be canonicalized')
    mo = np.array(pair.mo_coeff, copy=True)
    mo[:, pair.ncore:pair.ncore+2] = mo[:, pair.ncore:pair.ncore+2]@rotation[:, ::-1]
    canonical = mcpdft.CASSCF(pair._scf, copy(pair.otfnal), 1, (1, 0),
                              grids_level=int(pair.grids.level))
    canonical.chkfile = None
    if pair.mol.symmetry:
        labels = symm.label_orb_symm(pair.mol, pair.mol.irrep_id, pair.mol.symm_orb, mo)
        mo = lib.tag_array(mo, orbsym=np.asarray(labels))
        canonical.fcisolver.wfnsym = int(labels[canonical.ncore])
        canonical.fcisolver.orbsym = np.asarray(labels)[canonical.ncore:canonical.ncore+1]
    canonical.mo_coeff, canonical.ci = mo, np.ones((1, 1))
    canonical.e_mcscf, canonical.e_cas, canonical.ci = canonical.casci(mo, ci0=canonical.ci)
    canonical.compute_pdft_energy_(dump_chk=False)
    difference = np.asarray([canonical.e_tot-pair.e_tot,
                             canonical.e_mcscf-pair.e_mcscf], float)
    if np.max(abs(difference)) > 1.e-8:
        raise ValueError('canonical response representation changed the electronic energy')
    canonical.converged = bool(pair.converged)
    return canonical, dict(
        schema='matrix.pyscf.single_hole_response_identity.v1',
        natural_occupations=occupations.tolist(),
        energy_differences_hartree=difference.tolist(),
        representation='exact natural-orbital determinant; no reoptimization')


def optimize_single_hole_determinant(pair, orbital_tolerance, maximum_cycles):
    """Optimize the equivalent ROHF determinant and restore the active pair.

    The CAS(3,2) occupied/active gauge can stall its orbital optimizer even
    when the same variational determinant has a regular ROHF representation.
    Both endpoint energies must agree after restoring the pair.
    """
    from pyscf import lib, symm
    from .reference_precision import _single_determinant_reference
    source_pair = np.asarray(pair.mo_coeff)[:, pair.ncore:pair.ncore+2].copy()
    canonical, _ = canonical_single_orbital_reference(pair)
    _single_determinant_reference(canonical, orbital_tolerance, maximum_cycles)
    mo = np.asarray(canonical.mo_coeff)
    labels = (symm.label_orb_symm(pair.mol, pair.mol.irrep_id,
                                pair.mol.symm_orb, mo)
              if pair.mol.symmetry else None)
    restored, ci, seed = single_hole_seed(
        mo, int(canonical.ncore),
        mo.T@canonical._scf.get_ovlp()@source_pair, orbital_symmetry=labels)
    if pair.mol.symmetry:
        labels = symm.label_orb_symm(pair.mol, pair.mol.irrep_id,
                                   pair.mol.symm_orb, restored)
        restored = lib.tag_array(restored, orbsym=np.asarray(labels))
        pair.fcisolver.orbsym = np.asarray(labels)[pair.ncore:pair.ncore+2]
        pair.fcisolver.wfnsym = seed['source_open_symmetry']
    pair.mo_coeff, pair.ci = restored, ci
    pair.e_mcscf, pair.e_cas, pair.ci = pair.casci(restored, ci0=ci)
    pair.compute_pdft_energy_()
    if max(abs(float(pair.e_mcscf)-float(canonical.e_mcscf)),
           abs(float(pair.e_tot)-float(canonical.e_tot))) > 1.e-8:
        raise RuntimeError('restored single-hole pair changed the optimized endpoint energies')
    pair.converged = True


def force_qualified_single_hole_endpoints(pair):
    """Qualify physical forces without redundant occupied-active response modes."""
    from .reference_precision import _optimize_reference, _endpoint_jets, _stationarity
    previous = None
    stages = []
    geometry = pair.mol.atom_coords().copy()
    sector = (pair.ncas, tuple(pair.nelecas), pair.mol.spin, pair.mol.groupname)
    for index, tolerance in enumerate((1.e-6, 1.e-6, 1.e-6)):
        stage = _optimize_reference(pair, tolerance, 80, energy_limit=1.e-9*10.**(-index))
        canonical, identity = canonical_single_orbital_reference(pair)
        stage['pair_orbital_gradient_norm'] = stage['orbital_gradient_norm']
        stage['orbital_gradient_norm'] = _stationarity(canonical)
        if not canonical.converged or stage['orbital_gradient_norm'] > 1.e-6:
            raise RuntimeError('canonical determinant is not stationary at the optimized pair')
        energies, gradients, response = _endpoint_jets(canonical)
        stage['response_representation_identity'] = identity
        if (not np.array_equal(geometry, pair.mol.atom_coords())
                or sector != (pair.ncas, tuple(pair.nelecas), pair.mol.spin, pair.mol.groupname)):
            raise RuntimeError('single-hole refinement changed the fixed electronic problem')
        if previous is not None:
            stage['endpoint_energy_change_hartree'] = float(np.max(abs(energies-previous[0])))
            stage['endpoint_force_change_hartree_per_bohr'] = float(np.max(abs(gradients-previous[1])))
        stages.append(stage)
        if (previous is not None and stages[-2]['orbital_gradient_norm'] <= 1.e-6
                and stage['endpoint_energy_change_hartree'] <= 1.e-8
                and stage['endpoint_force_change_hartree_per_bohr'] <= 1.e-6):
            return energies, gradients, dict(schema='matrix.pyscf.reference_force_precision.v1',
                qualified=True, new_geometries=0, energy_tolerance_hartree=1.e-8,
                maximum_orbital_gradient_hartree=1.e-6,
                force_tolerance_hartree_per_bohr=1.e-6, stages=stages,
                gradient_response=response,
                response_representation='canonical single-orbital determinant of optimized pair')
        previous = energies.copy(), gradients.copy()
    raise RuntimeError('state-followed forces did not stabilize at the fixed geometry')


def verify_single_hole_continuity(proof):
    """Read the state evidence before accepting an electronic endpoint packet."""
    if (not isinstance(proof, dict)
            or proof.get('schema') != 'matrix.pyscf.single_hole_continuity.v1'
            or proof.get('qualified') is not True or proof.get('root') != 0):
        raise ValueError('qualified single-hole electronic-continuity evidence required')
    occupations = np.asarray(proof.get('natural_occupations', []), float)
    # Older passing active-pair overlap checks imply the occupied-alpha check.
    coverage = np.asarray(proof.get('pair_occupied_alpha_overlap_singular_values',
                                    proof.get('active_pair_overlap_singular_values', [])), float)
    minimum = float(proof.get('minimum_pair_subspace_overlap', 0.))
    root_overlap = float(proof.get('native_root_overlap_squared', 0.))
    seed = proof.get('fixed_seed', {})
    energy = np.asarray(seed.get('seed_energy_differences_hartree', []), float)
    if (occupations.shape != (2,) or not np.allclose(occupations, [1., 2.], atol=1.e-8, rtol=0)
            or coverage.shape != (2,) or not np.all(np.isfinite(coverage))
            or not 0 < minimum <= 1 or np.min(coverage) < minimum
            or not np.isfinite(root_overlap) or not 1.-1.e-8 <= root_overlap <= 1.+1.e-8
            or energy.shape != (2,) or not np.all(np.isfinite(energy))
            or np.max(abs(energy)) > 1.e-8
            or seed.get('source_active_electrons') != [1, 0]
            or seed.get('active_electrons') != [2, 1]):
        raise ValueError('saved packet does not preserve its declared electronic reference')
    return proof

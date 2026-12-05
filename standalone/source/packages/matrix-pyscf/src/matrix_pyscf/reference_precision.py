"""Force-qualified orbital stationarity at a fixed MC-PDFT geometry.

An energy-converged reference alone does not certify its nonvariational
MC-PDFT force. Refine the same orbitals and compare complete endpoint E/G
blocks before returning data to an electronic-field fit.
"""
import numpy as np


def verify_reference_force_precision(proof):
    """Validate numerical evidence before reusing a saved endpoint packet."""
    if (not isinstance(proof, dict)
            or proof.get('schema') != 'matrix.pyscf.reference_force_precision.v1'
            or proof.get('qualified') is not True):
        raise ValueError('qualified reference-force precision evidence required')
    stages = proof.get('stages', [])
    energy_limit = proof.get('energy_tolerance_hartree', np.inf)
    force_limit = proof.get('force_tolerance_hartree_per_bohr', np.inf)
    if (len(stages) < 2 or not np.isfinite(energy_limit) or not 0 < energy_limit <= 1.e-8
            or not np.isfinite(force_limit) or not 0 < force_limit <= 1.e-6
            or any(stage.get('converged') is not True
                   or not np.isfinite(stage.get('orbital_gradient_norm', np.inf))
                   or not 0 <= stage['orbital_gradient_norm'] <= 1.e-6 for stage in stages[-2:])
            or not np.isfinite(stages[-1].get('endpoint_energy_change_hartree', np.inf))
            or not 0 <= stages[-1]['endpoint_energy_change_hartree'] <= energy_limit
            or not np.isfinite(stages[-1].get('endpoint_force_change_hartree_per_bohr', np.inf))
            or not 0 <= stages[-1]['endpoint_force_change_hartree_per_bohr'] <= force_limit):
        raise ValueError('saved endpoint forces do not meet reference precision requirements')
    return proof


def _stationarity(mc):
    return float(np.linalg.norm(mc.get_grad(mo_coeff=mc.mo_coeff)))


def _single_determinant_reference(mc, tolerance, maximum_cycles):
    """Optimize the exactly equivalent RHF/ROHF determinant for one CAS orbital.

    The CAS Hamiltonian is evaluated again and must reproduce the HF energy;
    this path introduces no electronic approximation or active-space change.
    """
    reference = mc._scf.copy().newton()
    occupation = np.zeros(mc.mo_coeff.shape[1])
    occupation[:mc.ncore] = 2.
    occupation[mc.ncore] = sum(mc.nelecas)
    reference.conv_tol = min(float(mc.conv_tol), 1.e-12)
    reference.conv_tol_grad = tolerance/2.
    reference.max_cycle = maximum_cycles
    reference.chkfile = None
    reference.kernel(mo_coeff=mc.mo_coeff, mo_occ=occupation)
    if not reference.converged:
        raise RuntimeError('equivalent determinant reference did not converge')
    order = np.r_[np.flatnonzero(reference.mo_occ == 2),
                  np.flatnonzero(reference.mo_occ == 1),
                  np.flatnonzero(reference.mo_occ == 0)]
    mo = reference.mo_coeff[:, order]
    if mc.mol.symmetry:
        from pyscf import lib, symm
        labels = symm.label_orb_symm(mc.mol, mc.mol.irrep_id, mc.mol.symm_orb, mo)
        mo = lib.tag_array(mo, orbsym=np.asarray(labels))
    mc.mo_coeff = mo
    mc.mo_energy = np.asarray(reference.mo_energy)[order]
    mc.e_mcscf, mc.e_cas, mc.ci = mc.casci(mo, ci0=mc.ci)
    if abs(float(mc.e_mcscf)-float(reference.e_tot)) > 1.e-8:
        raise RuntimeError('single-orbital CAS and determinant Hamiltonians disagree')
    mc.converged = True
    mc.compute_pdft_energy_()


def _optimize_reference(mc, orbital_tolerance, maximum_cycles, *, energy_limit=1.e-10):
    mc.conv_tol = min(float(mc.conv_tol), energy_limit)
    mc.conv_tol_grad = orbital_tolerance
    mc.max_cycle_macro = maximum_cycles
    mc.kernel(mo_coeff=mc.mo_coeff, ci0=mc.ci)
    norm = _stationarity(mc)
    solver_name = 'CASSCF'
    if not mc.converged or norm > orbital_tolerance:
        # Native second-order optimization of the same variational reference.
        # The MC-PDFT wrapper remains the gradient owner after optimization.
        solver = mc.newton()
        solver.e_tot = mc.e_mcscf
        solver.conv_tol = mc.conv_tol
        solver.conv_tol_grad = orbital_tolerance
        solver.max_cycle_macro = maximum_cycles
        solver.kernel(mo_coeff=mc.mo_coeff, ci0=mc.ci)
        for attribute in ('mo_coeff', 'mo_energy', 'ci', 'e_cas', 'converged'):
            setattr(mc, attribute, getattr(solver, attribute))
        mc.e_mcscf = float(solver.e_tot)
        mc.compute_pdft_energy_()
        norm = _stationarity(mc)
        solver_name = 'native second-order CASSCF'
    frozen = getattr(mc, 'frozen', None)
    unrestricted_orbitals = (frozen is None or np.asarray(frozen).size == 0
                            or (np.isscalar(frozen) and frozen == 0))
    if ((not mc.converged or norm > orbital_tolerance) and unrestricted_orbitals
            and getattr(mc, 'ncas', 0) == 1 and sum(mc.nelecas) in (1, 2)):
        _single_determinant_reference(mc, orbital_tolerance, maximum_cycles)
        norm = _stationarity(mc)
        solver_name = 'exact single-orbital CAS via RHF/ROHF Newton'
    if ((not mc.converged or norm > orbital_tolerance) and unrestricted_orbitals
            and getattr(mc, 'ncas', 0) == 2 and tuple(mc.nelecas) == (2, 1)):
        from .single_hole_reference import optimize_single_hole_determinant
        optimize_single_hole_determinant(mc, orbital_tolerance, maximum_cycles)
        norm = _stationarity(mc)
        solver_name = 'exact single-hole CAS via ROHF Newton and active-pair restoration'
    if not mc.converged or not np.isfinite(norm) or norm > orbital_tolerance:
        raise RuntimeError(f'MC-PDFT reference orbital stationarity is not qualified: '
                           f'norm={norm:.6g}, limit={orbital_tolerance:.6g}, '
                           f'converged={mc.converged}')
    return dict(solver=solver_name, orbital_gradient_norm=norm,
                energy_convergence_hartree=mc.conv_tol,
                orbital_tolerance=orbital_tolerance, converged=True)


def _endpoint_jets(mc):
    from pyscf.grad.casscf import Gradients as CASSCFGradients
    from .lagrange_response import qualified_pdft_gradient
    response = qualified_pdft_gradient(mc)
    response.conv_rtol = min(float(response.conv_rtol), 1.e-9)
    # An absolute 1e-9 response residual is already three orders below the
    # independently checked nuclear-force precision. A smaller relative
    # threshold near redundant closed-orbital rotations is not a force test.
    response.conv_atol = 1.e-9
    pdft_gradient = np.asarray(response.kernel(), float)
    if not response.converged:
        raise RuntimeError('MC-PDFT Lagrange response is not qualified: '
                           f'{response.response_recovery}')
    cas_gradient = np.asarray(CASSCFGradients(mc).kernel(), float)
    energies = np.asarray([mc.e_tot, mc.e_mcscf], float)
    gradients = np.stack((pdft_gradient, cas_gradient))
    if not np.all(np.isfinite(energies)) or not np.all(np.isfinite(gradients)):
        raise FloatingPointError('nonfinite MC-PDFT endpoint data')
    return energies, gradients, response.response_recovery


def force_qualified_endpoints(mc, *, orbital_tolerances=(1.e-5, 1.e-6, 1.e-6),
                              maximum_cycles=80, force_tolerance=1.e-6,
                              energy_tolerance=1.e-8):
    """Resume at the same geometry, active space, spin and spatial symmetry.

    Require two stationary references with stable complete MC-PDFT/CASSCF
    forces and energies. No geometry is displaced and no force is adjusted.
    A failed reference or unstable endpoint difference remains a failure.
    Energy convergence is tightened at each stage. The last two references
    must both have orbital-gradient norm at most 1e-6; force precision is
    measured explicitly rather than inferred from an orbital stopping flag.
    """
    tolerances = np.asarray(orbital_tolerances, float)
    if (tolerances.ndim != 1 or len(tolerances) < 2
            or not np.all(np.isfinite(tolerances)) or np.any(tolerances <= 0)
            or np.any(np.diff(tolerances) > 0)
            or not isinstance(maximum_cycles, int) or maximum_cycles < 1
            or not np.isfinite(force_tolerance) or force_tolerance <= 0
            or not np.isfinite(energy_tolerance) or energy_tolerance <= 0):
        raise ValueError('finite nonincreasing orbital tolerances and positive precision limits required')
    geometry = np.array(mc.mol.atom_coords(), copy=True)
    active_space = (mc.ncas, tuple(mc.nelecas), mc.mol.spin, mc.mol.groupname)
    previous = None
    history = []
    for index, tolerance in enumerate(tolerances):
        stage = _optimize_reference(mc, float(tolerance), maximum_cycles,
                                    energy_limit=1.e-9*10.**(-index))
        energies, gradients, response = _endpoint_jets(mc)
        if (not np.array_equal(geometry, mc.mol.atom_coords())
                or active_space != (mc.ncas, tuple(mc.nelecas), mc.mol.spin, mc.mol.groupname)):
            raise RuntimeError('reference precision refinement changed the declared electronic problem')
        if previous is not None:
            stage['endpoint_energy_change_hartree'] = float(np.max(abs(energies-previous[0])))
            stage['endpoint_force_change_hartree_per_bohr'] = float(np.max(abs(gradients-previous[1])))
        history.append(stage)
        if (previous is not None
                and history[-2]['orbital_gradient_norm'] <= 1.e-6
                and stage['orbital_gradient_norm'] <= 1.e-6
                and stage['endpoint_energy_change_hartree'] <= energy_tolerance
                and stage['endpoint_force_change_hartree_per_bohr'] <= force_tolerance):
            return energies, gradients, dict(
                schema='matrix.pyscf.reference_force_precision.v1', qualified=True,
                new_geometries=0, energy_tolerance_hartree=energy_tolerance,
                maximum_orbital_gradient_hartree=1.e-6,
                force_tolerance_hartree_per_bohr=force_tolerance, stages=history,
                gradient_response=response)
        previous = energies.copy(), gradients.copy()
    raise RuntimeError('MC-PDFT endpoint forces are not stable under reference refinement')

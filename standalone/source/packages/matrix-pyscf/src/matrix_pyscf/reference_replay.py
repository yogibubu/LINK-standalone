"""Resume fixed-geometry MC-PDFT references from immutable checkpoints."""
from pathlib import Path
import hashlib
import json
import socket

import numpy as np


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay_reference(job, output_directory, *, compute_host, processors=2):
    """Refine orbital/force precision without acquiring a nuclear geometry.

    Saved source energies identify the original reference. Completed qualified
    results are reused and unfinished work resumes its last saved orbitals.
    Both the source JSON and checkpoint remain unchanged.
    """
    if socket.getfqdn().lower() != compute_host.lower():
        raise ValueError('reference replay requires the verified declared compute host')
    if job.get('degenerate_fragment_reference'):
        from .single_hole_multistart import require_single_hole_search
        require_single_hole_search(job.get('single_hole_multistart'))
        if job.get('reuse_qualified_source'):
            raise ValueError('single-hole references cannot bypass the electronic root search')
    source, checkpoint = Path(job['source_result']), Path(job['source_checkpoint'])
    if _sha(source) != job['result_sha256'] or _sha(checkpoint) != job['checkpoint_sha256']:
        raise ValueError('fixed-geometry electronic source changed')
    source_packet = json.loads(source.read_text())
    prior_job = source_packet.get('replay_job', {})
    if (prior_job.get('role') is not None and job.get('role') != prior_job['role']
            or prior_job.get('id') is not None and job.get('id') != prior_job['id']):
        raise ValueError('preserve the frozen configuration identity and retained/validation role')
    out = Path(output_directory)
    out.mkdir(parents=True, exist_ok=True)
    request = out/'job.json'
    if request.exists() and json.loads(request.read_text()) != job:
        raise ValueError('do not overwrite a different reference replay')
    if not request.exists():
        request.write_text(json.dumps(job, indent=2)+'\n')
    result_file = out/'result.json'
    if result_file.exists():
        from .reference_precision import verify_reference_force_precision
        result = json.loads(result_file.read_text())
        proof = result['result'].get('reference_force_precision', {})
        verify_reference_force_precision(proof)
        if job.get('degenerate_fragment_reference'):
            from .single_hole_reference import verify_single_hole_continuity
            verify_single_hole_continuity(result['result'].get('reference_state_continuity'))
        if job.get('single_hole_multistart'):
            from .single_hole_multistart import verify_single_hole_root_selection
            verify_single_hole_root_selection(result['result'].get('reference_root_selection'),
                job['single_hole_multistart'],
                endpoint_energy=result['result']['energy_casscf_hartree'],
                source_energy=json.loads(source.read_text())['result']['energy_casscf_hartree'])
        if (result.get('source_checkpoint_sha256') == job['checkpoint_sha256']
                and result.get('source_result_sha256') == job['result_sha256']
                and result.get('replay_job') == job):
            return result
        raise ValueError('existing replay result is not force-qualified')

    from pyscf import lib, scf, mcpdft, symm
    from .reference_precision import force_qualified_endpoints
    from .reference_stability import qualify_internal_reference
    lib.num_threads(processors)
    original = source_packet
    inputs = original['input']
    if job.get('reuse_qualified_source') is True:
        from .reference_precision import verify_reference_force_precision
        import shutil
        verify_reference_force_precision(original['result']['reference_force_precision'])
        shutil.copy2(checkpoint, out/'reference.chk')
        reused = dict(original, replay_job=job, source_result_sha256=job['result_sha256'],
                      source_checkpoint_sha256=job['checkpoint_sha256'],
                      replayed_without_electronic_evaluation=True)
        (out/'result.tmp').write_text(json.dumps(reused, indent=2)+'\n')
        (out/'result.tmp').replace(result_file)
        return reused
    mol = lib.chkfile.load_mol(str(checkpoint))
    mol.verbose, mol.max_memory = 3, 12000
    if (list(inputs['atoms']) != [mol.atom_symbol(i) for i in range(mol.natm)]
            or mol.spin != int(inputs['multiplicity'])-1
            or not np.allclose(mol.atom_coords(unit='Angstrom'),
                               inputs['coordinates_angstrom'], atol=1.e-8, rtol=0)):
        raise ValueError('checkpoint differs from the fixed electronic geometry/spin')
    mf = scf.ROHF(mol) if mol.spin else scf.RHF(mol)
    saved = lib.chkfile.load(str(checkpoint), 'scf')
    if not isinstance(saved, dict):
        raise ValueError('the parent SCF checkpoint is required for replay')
    mf.__dict__.update(saved)
    mf.converged, mf.chkfile = True, None
    stability = original['result'].get('reference_internal_stability')
    if not isinstance(stability, dict) or stability.get('internally_stable') is not True:
        mf, stability = qualify_internal_reference(mf)

    destination = out/'reference.chk'
    orbital_source = (checkpoint if job.get('single_hole_multistart') else
                      destination if destination.exists() else checkpoint)
    ncas = int(lib.chkfile.load(str(orbital_source), 'mcscf/ncas'))
    nelecas = tuple(map(int, lib.chkfile.load(str(orbital_source), 'mcscf/nelecas')))
    mo = lib.chkfile.load(str(orbital_source), 'pdft/mo_coeff')
    if mo is None:
        mo = lib.chkfile.load(str(orbital_source), 'mcscf/mo_coeff')
    ci = lib.chkfile.load(str(orbital_source), 'mcscf/ci')
    if ci is None:
        if ncas == 2 and nelecas == (2, 1):
            from .single_hole_reference import restore_single_hole_ci
            ci = restore_single_hole_ci(lib.chkfile.load(str(orbital_source), 'mcscf/casdm1'))
        elif ncas != 1:
            raise ValueError('a saved CI vector is required for a multiconfigurational replay')
        else:
            ci = np.ones((1, 1))
    mc = mcpdft.CASSCF(mf, inputs['ontop_functional'], ncas, nelecas,
                       grids_level=int(inputs.get('grids_level', 4)))
    if mol.symmetry:
        labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mo)
        mo = lib.tag_array(mo, orbsym=np.asarray(labels))
        mc.fcisolver.orbsym = np.asarray(labels)[mc.ncore:mc.ncore+mc.ncas]
        if ncas == 1:
            mc.fcisolver.wfnsym = int(labels[mc.ncore]) if sum(nelecas)%2 else 0
    mc.mo_coeff, mc.ci = mo, ci
    mc.e_mcscf = float(lib.chkfile.load(str(orbital_source), 'pdft/e_mcscf')
                      if lib.chkfile.load(str(orbital_source), 'pdft/e_mcscf') is not None
                      else lib.chkfile.load(str(orbital_source), 'mcscf/e_tot'))
    mc.e_tot = float(mc.energy_tot(mo_coeff=mo, ci=ci)[0])
    if orbital_source == checkpoint and abs(mc.e_tot-original['result']['energy_pdft_hartree']) > 1.e-8:
        raise ValueError('saved orbitals do not reproduce the original MC-PDFT energy')
    state_definition = job.get('degenerate_fragment_reference')
    seed_file = out/'state_seed.json'
    if state_definition and ncas == 2 and not seed_file.exists():
        from .single_hole_reference import verify_single_hole_continuity
        prior_state = verify_single_hole_continuity(
            original['result'].get('reference_state_continuity'))
        seed_file.write_text(json.dumps(prior_state['fixed_seed'], indent=2)+'\n')
    if state_definition and ncas == 1:
        from pyscf import gto, fci
        from .single_hole_reference import linear_pi_pair, single_hole_seed
        pair_checkpoint = Path(state_definition['checkpoint'])
        if _sha(pair_checkpoint) != state_definition['sha256']:
            raise ValueError('isolated electronic-state reference changed')
        fragment = lib.chkfile.load_mol(str(pair_checkpoint))
        fragment_mo = lib.chkfile.load(str(pair_checkpoint), 'mcscf/mo_coeff')
        fragment_core = int(lib.chkfile.load(str(pair_checkpoint), 'mcscf/ncore'))
        indices = np.asarray(state_definition['fragment_atoms_zero_based'])
        if (indices.ndim != 1 or indices.dtype.kind not in 'iu'
                or len(set(indices)) != len(indices) or np.any(indices < 0)
                or np.any(indices >= mol.natm)
                or fragment.natm != len(indices)
                or not np.array_equal(fragment.atom_charges(), mol.atom_charges()[indices])
                or nelecas != (1, 0)):
            raise ValueError('declared Pi fragment and single-open-orbital reference required')
        fragment, pair = linear_pi_pair(fragment, fragment_mo[:, fragment_core],
                                        mol.atom_coords()[indices])
        projection = mo.T@gto.intor_cross('int1e_ovlp', mol, fragment)@pair
        labels = (symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mo)
                  if mol.symmetry else None)
        expanded_mo, expanded_ci, seed = single_hole_seed(
            mo, int(mc.ncore), projection, orbital_symmetry=labels)
        if mol.symmetry:
            labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, expanded_mo)
            expanded_mo = lib.tag_array(expanded_mo, orbsym=np.asarray(labels))
        expanded = mcpdft.CASSCF(mf, inputs['ontop_functional'], 2, (2, 1),
                                 grids_level=int(inputs.get('grids_level', 4)))
        if mol.symmetry:
            expanded.fcisolver.wfnsym = seed['source_open_symmetry']
            expanded.fcisolver.orbsym = np.asarray(labels)[expanded.ncore:expanded.ncore+2]
        expanded.mo_coeff, expanded.ci = expanded_mo, expanded_ci
        h1, core_energy = expanded.get_h1eff(expanded_mo)
        h2 = expanded.get_h2eff(expanded_mo)
        expanded.e_cas = fci.direct_spin1.energy(h1, h2, expanded_ci, 2, (2, 1))
        expanded.e_mcscf = float(core_energy+expanded.e_cas)
        expanded.compute_pdft_energy_(dump_chk=False)
        errors = [float(expanded.e_mcscf-mc.e_mcscf), float(expanded.e_tot-mc.e_tot)]
        if np.max(abs(np.asarray(errors))) > 1.e-8:
            raise ValueError('one-hole representation changed the source electronic energies')
        seed.update(seed_energy_differences_hartree=errors,
                    isolated_reference_sha256=state_definition['sha256'],
                    source_active_pair=expanded_mo[:, expanded.ncore:expanded.ncore+2].tolist())
        seed_file.write_text(json.dumps(seed, indent=2)+'\n')
        mc = expanded
    elif state_definition and (ncas != 2 or nelecas != (2, 1) or not seed_file.exists()):
        raise ValueError('a resumed state-following point needs its fixed one-hole mapping')
    root_selection = None
    if job.get('single_hole_multistart'):
        from .single_hole_multistart import select_single_hole_seed
        from .single_hole_reference import single_hole_seed
        if not state_definition or mc.ncas != 2:
            raise ValueError('electronic multistart requires the declared single-hole pair')
        # A new root search always starts from its immutable source. Its own
        # per-seed checkpoints resume any interrupted native optimization.
        selected, root_selection = select_single_hole_seed(
            mc, out/'root_search', **job['single_hole_multistart'])
        if (selected is None and original['result'].get('reference_state_continuity')
                and original['result'].get('reference_force_precision')):
            from .reference_precision import verify_reference_force_precision
            from .single_hole_reference import verify_single_hole_continuity
            import shutil
            verify_reference_force_precision(original['result']['reference_force_precision'])
            verify_single_hole_continuity(original['result']['reference_state_continuity'])
            shutil.copy2(checkpoint, destination)
            values = dict(original['result'], reference_root_selection=root_selection)
            from .single_hole_multistart import verify_single_hole_root_selection
            verify_single_hole_root_selection(root_selection, job['single_hole_multistart'],
                endpoint_energy=values['energy_casscf_hartree'],
                source_energy=original['result']['energy_casscf_hartree'])
            reused = dict(original, result=values, replay_job=job,
                          source_result_sha256=job['result_sha256'],
                          source_checkpoint_sha256=job['checkpoint_sha256'],
                          replayed_without_electronic_evaluation=False,
                          endpoint_forces_reused=True)
            (out/'result.tmp').write_text(json.dumps(reused, indent=2)+'\n')
            (out/'result.tmp').replace(result_file)
            return reused
        # A newly expanded legacy seed also needs the force qualification when
        # none of the finite native searches lowers its electronic energy.
        if selected is not None:
            mf = selected.undo_soscf()
            order = np.r_[np.flatnonzero(mf.mo_occ == 2),
                          np.flatnonzero(mf.mo_occ == 1), np.flatnonzero(mf.mo_occ == 0)]
            selected_mo = np.asarray(mf.mo_coeff)[:, order]
            closed = int(np.count_nonzero(mf.mo_occ == 2))
            source_pair = np.asarray(json.loads(seed_file.read_text())['source_active_pair'])
            labels = (symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, selected_mo)
                      if mol.symmetry else None)
            expanded_mo, expanded_ci, selected_seed = single_hole_seed(
                selected_mo, closed, selected_mo.T@mf.get_ovlp()@source_pair,
                orbital_symmetry=labels)
            mc._scf = mf
            if mol.symmetry:
                labels = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, expanded_mo)
                expanded_mo = lib.tag_array(expanded_mo, orbsym=np.asarray(labels))
                mc.fcisolver.orbsym = np.asarray(labels)[mc.ncore:mc.ncore+2]
                mc.fcisolver.wfnsym = selected_seed['source_open_symmetry']
            mc.mo_coeff, mc.ci = expanded_mo, expanded_ci
            mc.e_mcscf, mc.e_cas, mc.ci = mc.casci(expanded_mo, ci0=expanded_ci)
            if abs(float(mc.e_mcscf)-root_selection['selected_energy_hartree']) > 1.e-8:
                raise ValueError('selected determinant and its single-hole Hamiltonian disagree')
            mc.compute_pdft_energy_(dump_chk=False)
        if destination.exists():
            resumed_mol = lib.chkfile.load_mol(str(destination))
            if (not np.array_equal(resumed_mol.atom_charges(), mol.atom_charges())
                    or not np.allclose(resumed_mol.atom_coords(), mol.atom_coords(), atol=1.e-10, rtol=0)
                    or resumed_mol.spin != mol.spin or resumed_mol.groupname != mol.groupname
                    or int(lib.chkfile.load(str(destination), 'mcscf/ncas')) != 2):
                raise ValueError('interrupted lower-root checkpoint differs from the fixed problem')
            mc.mo_coeff = lib.chkfile.load(str(destination), 'mcscf/mo_coeff')
            mc.ci = lib.chkfile.load(str(destination), 'mcscf/ci')
            if mc.ci is None:
                from .single_hole_reference import restore_single_hole_ci
                mc.ci = restore_single_hole_ci(lib.chkfile.load(str(destination), 'mcscf/casdm1'))
            mc.e_mcscf, mc.e_cas, mc.ci = mc.casci(mc.mo_coeff, ci0=mc.ci)
            mc.compute_pdft_energy_(dump_chk=False)
    completed_resume = job.get('qualified_resume')
    if completed_resume:
        from .single_hole_reference import restore_single_hole_ci
        from .reference_precision import verify_reference_force_precision, _stationarity
        import shutil
        resume_checkpoint = Path(completed_resume['checkpoint'])
        resume_packet = Path(completed_resume['endpoint_packet'])
        if (_sha(resume_checkpoint) != completed_resume['checkpoint_sha256']
                or _sha(resume_packet) != completed_resume['endpoint_packet_sha256']):
            raise ValueError('completed state-following checkpoint or endpoint packet changed')
        resume_mol = lib.chkfile.load_mol(str(resume_checkpoint))
        if (not state_definition or resume_mol.spin != mol.spin
                or resume_mol.groupname != mol.groupname
                or not np.array_equal(resume_mol.atom_charges(), mol.atom_charges())
                or not np.allclose(resume_mol.atom_coords(), mol.atom_coords(), atol=1.e-10, rtol=0)
                or int(lib.chkfile.load(str(resume_checkpoint), 'mcscf/ncas')) != 2
                or tuple(lib.chkfile.load(str(resume_checkpoint), 'mcscf/nelecas')) != (2, 1)):
            raise ValueError('completed checkpoint is not the same declared one-hole electronic problem')
        mc.mo_coeff = lib.chkfile.load(str(resume_checkpoint), 'mcscf/mo_coeff')
        mc.ci = lib.chkfile.load(str(resume_checkpoint), 'mcscf/ci')
        if mc.ci is None:
            mc.ci = restore_single_hole_ci(lib.chkfile.load(str(resume_checkpoint), 'mcscf/casdm1'))
        mc.e_mcscf = float(lib.chkfile.load(str(resume_checkpoint), 'pdft/e_mcscf'))
        mc.compute_pdft_energy_(dump_chk=False)
        packet = json.loads(resume_packet.read_text())
        energies, gradients = np.asarray(packet['energies']), np.asarray(packet['gradients'])
        proof = verify_reference_force_precision(packet['proof'])
        if (energies.shape != (2,) or gradients.shape != (2, mol.natm, 3)
                or not np.all(np.isfinite(gradients))
                or np.max(abs(energies-[mc.e_tot, mc.e_mcscf])) > 1.e-8
                or _stationarity(mc) > 1.e-6):
            raise ValueError('completed endpoints do not match their stationary checkpoint')
        mc.converged = True
        shutil.copy2(resume_checkpoint, destination)
    mc.chkfile = str(destination)
    if not completed_resume:
        if state_definition:
            from .single_hole_reference import force_qualified_single_hole_endpoints
            energies, gradients, proof = force_qualified_single_hole_endpoints(mc)
        else:
            energies, gradients, proof = force_qualified_endpoints(mc)
    lib.chkfile.save(str(destination), 'mcscf/ci', np.asarray(mc.ci))
    if root_selection and energies[1] > root_selection['selected_energy_hartree']+1.e-8:
        raise ValueError('force refinement lost the selected lower electronic reference')
    lib.chkfile.save(str(destination), 'scf', dict(e_tot=mf.e_tot,
        mo_coeff=np.asarray(mf.mo_coeff), mo_occ=np.asarray(mf.mo_occ),
        mo_energy=np.asarray(mf.mo_energy)))
    if _sha(source) != job['result_sha256'] or _sha(checkpoint) != job['checkpoint_sha256']:
        raise RuntimeError('reference replay modified its original source')
    values = dict(original['result'])
    if root_selection is not None:
        values['reference_root_selection'] = root_selection
    values.update(energy_pdft_hartree=float(energies[0]),
        energy_casscf_hartree=float(energies[1]),
        gradient_pdft_hartree_per_bohr=gradients[0].tolist(),
        gradient_casscf_hartree_per_bohr=gradients[1].tolist(),
        casscf_converged=bool(mc.converged), gradient_response_converged=True,
        gradient_response=proof['gradient_response'], reference_force_precision=proof,
        reference_internal_stability=stability,
        pyscf_version=__import__('pyscf').__version__)
    if state_definition:
        seed = json.loads(seed_file.read_text())
        density = mc.fcisolver.make_rdm1(mc.ci, mc.ncas, mc.nelecas)
        occupations = np.linalg.eigvalsh(density)
        if not np.allclose(occupations, [1., 2.], atol=1.e-8, rtol=0):
            raise ValueError('the refined state is not an exact single-hole determinant')
        expected_energy, _, selected_ci = mc.casci(mc.mo_coeff, ci0=mc.ci)
        root_overlap = float(abs(np.vdot(np.asarray(selected_ci).ravel(), np.asarray(mc.ci).ravel()))**2)
        if abs(float(expected_energy)-energies[1]) > 1.e-8 or root_overlap < 1.-1.e-8:
            raise ValueError('reference differs from the declared lowest root in its symmetry sector')
        source_pair = np.asarray(seed['source_active_pair'])
        target_pair = mc.mo_coeff[:, mc.ncore:mc.ncore+mc.ncas]
        subspace = np.linalg.svd(source_pair.T@mf.get_ovlp()@target_pair, compute_uv=False)
        # A fully occupied active orbital may rotate into the closed core
        # without changing the determinant. Test pair coverage in the full
        # occupied-alpha space, independently of that redundant gauge.
        occupied_alpha = mc.mo_coeff[:, :mc.ncore+mc.ncas]
        coverage = np.linalg.svd(source_pair.T@mf.get_ovlp()@occupied_alpha, compute_uv=False)
        minimum_overlap = float(state_definition['minimum_pair_subspace_overlap'])
        if not 0 < minimum_overlap <= 1. or np.min(coverage) < minimum_overlap:
            raise ValueError('the optimized active subspace left the declared electronic pair')
        values['reference_state_continuity'] = dict(
            schema='matrix.pyscf.single_hole_continuity.v1', qualified=True,
            representation='exact two-orbital one-hole determinant',
            root=0, spatial_symmetry=mol.groupname,
            wfnsym=int(getattr(mc.fcisolver, 'wfnsym', 0) or 0),
            native_root_overlap_squared=root_overlap,
            natural_occupations=occupations.tolist(),
            active_pair_overlap_singular_values=subspace.tolist(),
            pair_occupied_alpha_overlap_singular_values=coverage.tolist(),
            minimum_pair_subspace_overlap=minimum_overlap,
            fixed_seed=seed)
        values['active_electrons'] = list(map(int, mc.nelecas))
        values['active_orbitals'] = int(mc.ncas)
        values['active_natural_occupations'] = occupations[::-1].tolist()
    if root_selection is not None:
        from .single_hole_multistart import verify_single_hole_root_selection
        verify_single_hole_root_selection(root_selection, job['single_hole_multistart'],
            endpoint_energy=values['energy_casscf_hartree'],
            source_energy=original['result']['energy_casscf_hartree'])
    result = dict(input=inputs, result=values, replay_job=job,
                  source_result_sha256=job['result_sha256'],
                  source_checkpoint_sha256=job['checkpoint_sha256'],
                  precision_implementation_sha256=_sha(Path(__file__).with_name('reference_precision.py')))
    temporary = out/'result.tmp'
    temporary.write_text(json.dumps(result, indent=2)+'\n')
    temporary.replace(result_file)
    return result

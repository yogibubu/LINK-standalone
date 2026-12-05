"""Two-channel localized SP2 spin SCF using the resident sparse GFN2 owners."""

from dataclasses import dataclass

import numpy as np

from . import calculator as api
from .density_solver import sparse_closed_shell_density
from .gradients import energy_weighted_density_from_fock_sparse
from .localized_solver import SparseSymmetricMatrix
from .scc import electronic_entropy_energy, shell_charges_sparse
from .sparse_diis import SparseDIIS
from .sparse_observables import sparse_mayer_bond_orders
from .spin_polarized import spin_energy_and_potential


def _channel_entropy(channel_spectra, temperature_kelvin):
    if not channel_spectra:
        return 0.0
    occupations = [channel_spectra[c]["occupations"] for c in (0, 1)]
    length = max(map(len, occupations))
    # Independent adaptive Ritz windows need not have equal rank. The shared
    # native entropy owner expects equal vector lengths; omitted virtuals have
    # zero occupation in the certified retained representation. Never pad by
    # repeating a frontier occupation or alter either channel electron count.
    padded = [np.pad(f, (0, length - len(f))) for f in occupations]
    return electronic_entropy_energy(*padded, temperature_kelvin)


def _scale(matrix, factor):
    return SparseSymmetricMatrix(matrix.size, matrix.rows, matrix.columns, factor * matrix.values)


def _join(matrices):
    size = matrices[0].size
    return SparseSymmetricMatrix(
        2 * size,
        np.concatenate((matrices[0].rows, matrices[1].rows + size)),
        np.concatenate((matrices[0].columns, matrices[1].columns + size)),
        np.concatenate((matrices[0].values, matrices[1].values)),
    )


def _split(matrix):
    size = matrix.size // 2
    first, second = matrix.rows < size, matrix.rows >= size
    return (
        SparseSymmetricMatrix(
            size, matrix.rows[first], matrix.columns[first], matrix.values[first]
        ),
        SparseSymmetricMatrix(
            size, matrix.rows[second] - size, matrix.columns[second] - size, matrix.values[second]
        ),
    )


@dataclass(frozen=True)
class SparseSpinPolarizedGFN2Result:
    energy_hartree: float
    charges_electron: np.ndarray
    bond_orders: object
    spin_populations: np.ndarray
    density_alpha: SparseSymmetricMatrix
    density_beta: SparseSymmetricMatrix
    fock_alpha: SparseSymmetricMatrix
    fock_beta: SparseSymmetricMatrix
    overlap: SparseSymmetricMatrix
    iterations: int
    density_residual: float
    energy_residual_hartree: float
    spin_energy_hartree: float
    spin_parameter_sha256: str
    gradient: np.ndarray | None
    truncation_bound: float
    projector_alpha: SparseSymmetricMatrix
    projector_beta: SparseSymmetricMatrix
    channel_spectra: list | None = None
    electronic_quality: dict | None = None
    converged: bool = True
    density_solver: str = "unrestricted-sparse-sp2"

    @property
    def gradient_computed(self):
        return self.gradient is not None

    @property
    def gradient_hartree_per_bohr(self):
        if self.gradient is None:
            raise RuntimeError("sparse spin gradient was not requested")
        return self.gradient

    @property
    def density(self):
        return self.density_alpha.scaled_add(self.density_beta)[0]


def evaluate_sparse_spin(calculator, xyz, *, compute_gradient, compute_bond_orders):
    base = calculator.base
    mode = calculator._effective_spin_density_solver
    if base.temperature_kelvin != 0.0 and mode != "sparse-eigsh":
        raise ValueError("sparse spin SP2 requires an explicit zero-temperature occupation model")
    coordinates = np.asarray(xyz, dtype=float) * api.ANGSTROM_TO_BOHR
    model = base._model_sparse(coordinates, locality_policy=calculator.sparse_locality_policy)
    basis, domains, partition = model.basis, model.domains, model.partition
    size = model.overlap.size
    electrons = int(round(sum(partition.reference_population) - base.charge))
    unpaired = base.multiplicity - 1
    if electrons < unpaired or (electrons - unpaired) % 2:
        raise ValueError("sparse spin electron count and multiplicity are inconsistent")
    counts = ((electrons + unpaired) // 2, (electrons - unpaired) // 2)
    if max(counts) > size:
        raise ValueError("not enough sparse spin orbitals")
    policy = base.solver_policy
    threshold = policy.sparse_truncation_threshold
    truncation_bound = 0.0

    channel_spectra = {}

    def build(fock, occupied, channel):
        nonlocal truncation_bound
        if mode == "sparse-eigsh":
            from .spin_fermi_sparse import sparse_fermi_projector

            orthogonal, discarded = model.orthogonalizer.congruence(
                fock, domains, threshold=threshold
            )
            projector, spectrum = sparse_fermi_projector(
                orthogonal,
                domains,
                occupied,
                base.temperature_kelvin,
            )
            channel_spectra[channel] = spectrum
            truncation_bound = max(truncation_bound, discarded)
            return projector
        if occupied == 0:
            return SparseSymmetricMatrix(size, np.empty(0, int), np.empty(0, int), np.empty(0))
        if occupied == size:
            return SparseSymmetricMatrix(size, np.arange(size), np.arange(size), np.ones(size))
        result = sparse_closed_shell_density(
            fock,
            model.orthogonalizer,
            domains,
            occupied,
            tolerance=min(policy.purification_tolerance, 1.0e-11),
            maximum_iterations=max(policy.maximum_purification_iterations, 200),
            truncation_threshold=threshold,
            build_ao_density=False,
        )
        if not result.converged:
            raise RuntimeError("a spin-channel SP2 projector failed its idempotency certificate")
        truncation_bound = max(truncation_bound, result.accumulated_truncation_bound)
        return result.orthogonal_projector

    # A bounded atomic SAD guess avoids purifying the metallic bare core
    # Hamiltonian. The final spin channels still undergo certified SP2.
    from scipy.optimize import brentq

    shell = np.asarray(partition.orbital_shell)
    degeneracy = np.bincount(shell, minlength=partition.nshells)
    reference = 0.5 * np.asarray(partition.reference_population)[shell] / degeneracy[shell]
    projectors = []
    for occupied in counts:
        if occupied in {0, size}:
            values = np.full(size, float(occupied == size))
        else:
            shift = brentq(
                lambda value: np.clip(reference + value, 0.0, 1.0).sum() - occupied,
                -1.0,
                1.0,
                xtol=1.0e-14,
            )
            values = np.clip(reference + shift, 0.0, 1.0)
        projectors.append(SparseSymmetricMatrix(size, np.arange(size), np.arange(size), values))
    if calculator._reuse_density:
        from .spin_scf_control import transport_sparse_guess

        transported = transport_sparse_guess(calculator, xyz)
        if transported is not None:
            projectors = transported
    initial_ao = getattr(calculator, "_initial_ao_seed", None)
    if initial_ao is not None:
        from .spin_sparse_response import csr, packed

        overlap = csr(model.overlap)
        x = csr(model.orthogonalizer)
        # X S D S X is the orthogonal projector in the new AO gauge.
        projectors = [
            packed(
                x
                @ overlap
                @ csr(SparseSymmetricMatrix.from_dense(d, domains, threshold=0.0))
                @ overlap
                @ x
            )
            for d in initial_ao
        ]
        calculator._initial_ao_seed = None
    resume_state = calculator._resume_state
    if resume_state is not None:
        projectors = resume_state["projectors"]
        if len(projectors) != 2 or any(p.size != size for p in projectors):
            raise ValueError("invalid sparse spin checkpoint dimensions")
        if any(abs(p.trace() - n) > 1.0e-6 for p, n in zip(projectors, counts, strict=True)):
            raise ValueError("sparse checkpoint does not conserve channel counts")
    interaction = api.shell_interaction_operator(coordinates, partition)
    solvent_static = 0.0
    if base.alpb_parameters is not None:
        if not isinstance(interaction, np.ndarray):
            raise ValueError("ALPB spin presently requires the dense shell electrostatic kernel")
        solvent, solvent_static = api.alpb_scc_interaction_matrix_hartree(
            coordinates,
            base._atomic_number_array,
            base.alpb_parameters,
        )
        owners = np.asarray(partition.shell_atom)
        interaction = interaction + solvent[np.ix_(owners, owners)]
    operators = api.prepare_sparse_cumulative_multipole_operators(
        model.integrals,
        coordinates,
        basis.spherical_atom,
        compact=True,
    )
    radius = base._base_multipole_radii + (5 - base._base_multipole_radii) / (
        1 + np.exp(-4 * (model.coordination - base._valence_coordination - 1.2))
    )
    anisotropic = api.AnisotropicParameters(
        radius,
        np.array([element.dipole_xc for element in base._element_values]),
        np.array([element.quadrupole_xc for element in base._element_values]),
    )
    geometry = api.prepare_anisotropic_geometry_sparse(coordinates, anisotropic, cutoff_bohr=64.0)
    cn, _ = api.d4_coordination_sparse(
        coordinates,
        api._covalent_radii()[base._atomic_number_array - 1],
        base._electronegativities,
        cutoff_bohr=40.0,
    )
    prepared = api.prepare_d4_geometry_sparse(
        coordinates, cn, base._d4_models, base._d4_parameters, cutoff_bohr=50.0
    )
    neutral = api.d4_two_body_sparse(np.zeros(len(xyz)), prepared, base._d4_parameters)
    parameters = base._d4_parameters
    atm = api.atm_three_body_energy_gradient_sparse(
        coordinates, neutral, cutoff_bohr=25.0, s9=parameters.s9, a1=parameters.a1, a2=parameters.a2
    )
    constant = (
        api.repulsion_energy_sparse(base.atomic_numbers, coordinates, model.atom_parameters)
        + atm.energy_hartree
        + solvent_static
    )
    from .spin_profile import SpinCouplingModel

    spin_model = SpinCouplingModel(calculator, xyz, partition)
    spin_blocks = spin_model.blocks
    orbital_shell = np.asarray(partition.orbital_shell)

    def state(projectors):
        average = _scale(projectors[0].scaled_add(projectors[1])[0], 0.5)
        shell_q, multipoles = api.sparse_orthogonal_observables(
            average, model.orthogonalizer, domains, partition, operators, base._valence
        )
        densities = [
            model.orthogonalizer.congruence(p, domains, threshold=threshold)[0] for p in projectors
        ]
        shell_spin = shell_charges_sparse(
            densities[1], model.overlap, partition
        ) - shell_charges_sparse(densities[0], model.overlap, partition)
        spin_energy, potential = spin_energy_and_potential(shell_spin, spin_blocks)
        if hasattr(interaction, "evaluate"):
            evaluation = interaction.evaluate(shell_q, compute_gradient=False)
            quadratic, quadratic_energy = evaluation.potential, evaluation.energy_hartree
        else:
            quadratic = interaction @ shell_q
            quadratic_energy = 0.5 * float(shell_q @ quadratic)
        aes, qpot, mupot, thetapot = api.anisotropic_energy_and_moment_potentials(
            multipoles, coordinates, anisotropic, geometry=geometry
        )
        d4 = api.d4_two_body_sparse(multipoles.charges, prepared, parameters)
        common = model.core.scaled_add(
            api.monopole_fock_sparse(
                model.overlap, shell_q, interaction, partition, potential_override=quadratic
            )
        )[0]
        common = common.scaled_add(
            api.anisotropic_fock_sparse(operators, qpot, mupot, thetapot, size=size)
        )[0]
        common = common.scaled_add(
            api.d4_fock_sparse(model.overlap, basis.spherical_atom, d4.charge_derivative_hartree)
        )[0]
        values = potential[orbital_shell]
        spin_fock = SparseSymmetricMatrix(
            size,
            model.overlap.rows,
            model.overlap.columns,
            0.5
            * (values[model.overlap.rows] + values[model.overlap.columns])
            * model.overlap.values,
        )
        focks = (common.scaled_add(spin_fock)[0], common.scaled_add(spin_fock, other_scale=-1)[0])
        total = densities[0].scaled_add(densities[1])[0]
        energy = (
            model.core.frobenius_inner(total)
            + api.monopole_energy(
                shell_q, interaction, partition, quadratic_energy_override=quadratic_energy
            )
            + aes
            + d4.energy_hartree
            + spin_energy
            + constant
        )
        return focks, energy, densities, shell_spin, potential, shell_q, multipoles, d4, spin_energy

    diis = SparseDIIS(maximum_size=8)
    if resume_state is not None:
        for fock, residual_matrix in zip(
            resume_state.get("diis_focks", []), resume_state.get("diis_residuals", []), strict=True
        ):
            diis.append(fock, residual_matrix)
    previous_energy = (
        np.inf if resume_state is None else resume_state.get("previous_energy", np.inf)
    )
    stationary = resume_state is not None and resume_state.get("stationary", False)
    first = 1 if resume_state is None else resume_state["iteration"] + 1
    if stationary:
        cached = resume_state["result"]
        channel_spectra = dict(enumerate(cached.channel_spectra or []))
        iteration, residual, energy_residual = (
            cached.iterations,
            cached.density_residual,
            cached.energy_residual_hartree,
        )
    for iteration in [] if stationary else range(first, first + base.maximum_scf_iterations):
        current = state(projectors)
        focks, energy = current[:2]
        output = [
            build(fock, count, channel)
            for channel, (fock, count) in enumerate(zip(focks, counts, strict=True))
        ]
        energy += _channel_entropy(channel_spectra, base.temperature_kelvin)
        residuals = [
            new.scaled_add(old, other_scale=-1)[0]
            for new, old in zip(output, projectors, strict=True)
        ]
        residual = max(
            new.maximum_absolute_difference(old)
            for new, old in zip(output, projectors, strict=True)
        )
        energy_residual = abs(energy - previous_energy)
        calculator.last_scf_diagnostics = dict(
            iteration=iteration, density_residual=residual, energy_residual_hartree=energy_residual
        )
        if (
            residual < min(base.scf_wavefunction_tolerance_electron, 1.0e-8)
            and energy_residual < 1.0e-10
        ):
            projectors = output
            break
        joined_residual = _join(residuals)
        diis.append(_join(focks), joined_residual)
        extrapolated = (
            _split(diis.extrapolate(threshold=threshold, relative_regularization=True))
            if iteration >= 3 and calculator._runtime_scf_control.get("mixer") != "linear"
            else focks
        )
        candidates = [
            build(fock, count, channel)
            for channel, (fock, count) in enumerate(zip(extrapolated, counts, strict=True))
        ]
        damping = calculator._runtime_scf_control.get("damping", 0.5)
        projectors = [
            old.scaled_add(new, self_scale=1 - damping, other_scale=damping, threshold=threshold)[0]
            for old, new in zip(projectors, candidates, strict=True)
        ]
        previous_energy = energy
        calculator._last_scf_state = dict(
            projectors=projectors, iteration=iteration, stationary=False
        )
        if calculator._active_checkpoint is not None:
            calculator._active_checkpoint.save(
                dict(
                    projectors=projectors,
                    iteration=iteration,
                    previous_energy=energy,
                    stationary=False,
                    diis_focks=diis.focks,
                    diis_residuals=diis.residuals,
                )
            )
    else:
        if not stationary:
            from .spin_scf_control import SpinSCFConvergenceError

            raise SpinSCFConvergenceError(
                f"sparse spin SCC failed its fixed point after {iteration} iterations"
            )
    focks, energy, densities, shell_spin, potential, shell_q, multipoles, d4, spin_energy = state(
        projectors
    )
    energy += _channel_entropy(channel_spectra, base.temperature_kelvin)
    total = densities[0].scaled_add(densities[1])[0]
    from types import SimpleNamespace
    from .response import SparseGFN2DensityResponseKernel

    common_kernel = SparseGFN2DensityResponseKernel(
        model.overlap,
        operators,
        partition,
        interaction,
        shell_q,
        multipoles,
        coordinates,
        anisotropic,
        geometry,
        prepared,
        np.asarray(basis.spherical_atom),
    )
    kernel_state = SimpleNamespace(
        **vars(common_kernel),
        d4_parameters=parameters,
        d4_models=base._d4_models,
        d4_coordination=cn,
        atm_charge_hessian=None,
    )
    exponential = np.exp(-4 * (model.coordination - base._valence_coordination - 1.2))
    calculator._sparse_response_context = dict(
        kernel=kernel_state,
        sparse_kernel=common_kernel,
        sparse_model=model,
        coordinates=coordinates,
        basis=basis,
        partition=partition,
        atom_parameters=model.atom_parameters,
        orbital_parameters=model.orbital_parameters,
        integrals=model.integrals,
        domains=domains,
        reference_density=total,
        sparse_operators=operators,
        overlap_sparse=model.overlap,
        shell_index=np.asarray(partition.orbital_shell),
        atom_index=np.asarray(basis.spherical_atom),
        pair_multiplicity=np.where(model.integrals.rows == model.integrals.columns, 1.0, 2.0),
        radius_derivative=4
        * (5 - base._base_multipole_radii)
        * exponential
        / (1 + exponential) ** 2,
        reference_d4=d4,
        atm_charge_geometry=None,
        pair_charge_radial=None,
        zeros=np.zeros_like(coordinates),
    )
    base._active_coordination = model.coordination
    spin = np.zeros(len(xyz))
    np.add.at(spin, np.asarray(partition.shell_atom), shell_spin)
    orders = None
    if compute_bond_orders:
        # The sparse Mayer owner takes one spin channel at a time. The
        # unrestricted total is 2*(M_alpha+M_beta), without densification.
        pairs = [
            sparse_mayer_bond_orders(d, model.overlap, basis.spherical_atom) for d in densities
        ]
        mapped = {}
        for matrix in pairs:
            for i, j, value in zip(matrix.rows, matrix.columns, matrix.values, strict=True):
                pair = tuple(sorted((int(i), int(j))))
                mapped[pair] = mapped.get(pair, 0.0) + 2 * float(value)
        ordered = sorted(mapped)
        orders = api.LazyAtomicPairMatrix(
            len(xyz),
            np.array([p[0] for p in ordered], int),
            np.array([p[1] for p in ordered], int),
            np.array([mapped[p] for p in ordered]),
        )
    gradient = None
    if compute_gradient:
        weights = [
            energy_weighted_density_from_fock_sparse(
                f, p, model.orthogonalizer, domains, threshold=threshold
            )[0]
            for f, p in zip(focks, projectors, strict=True)
        ]
        weighted = _scale(weights[0].scaled_add(weights[1])[0], 0.5)
        difference = densities[0].scaled_add(densities[1], other_scale=-1)[0]
        values = potential[orbital_shell]
        spin_pulay = SparseSymmetricMatrix(
            size,
            model.overlap.rows,
            model.overlap.columns,
            0.5
            * (values[model.overlap.rows] + values[model.overlap.columns])
            * difference.values_on(model.overlap.rows, model.overlap.columns),
        )
        weighted = weighted.scaled_add(spin_pulay, other_scale=-1)[0]
        gradient = api._analytic_gradient_pair_packed(
            density=total,
            weighted_density=weighted,
            basis=basis,
            coordinates=coordinates,
            atomic_numbers=base.atomic_numbers,
            atom_parameters=model.atom_parameters,
            orbital_parameters=model.orbital_parameters,
            partition=partition,
            shell_interaction=interaction,
            shell_q=shell_q,
            multipoles=multipoles,
            anisotropic_parameters=anisotropic,
            anisotropic_geometry=geometry,
            d4=d4,
            d4_parameters=parameters,
            neutral_d4=(neutral, atm),
            valence=base._valence,
            integrals=model.integrals,
            spherical_domains=domains,
            element_values=base._element_values,
            base_multipole_radii=base._base_multipole_radii,
            valence_coordination=base._valence_coordination,
            electronegativities=base._electronegativities,
            native_context=base._active_native_context,
            coordination_override=model.coordination,
        )
        if base.alpb_parameters is not None:
            gradient += api.alpb_fixed_charge_energy_gradient_hartree(
                coordinates, base._atomic_number_array, multipoles.charges, base.alpb_parameters
            )[1]
    if gradient is not None:
        gradient += spin_model.nuclear_gradient(shell_spin)
    calculator._last_scf_state = dict(projectors=projectors, iteration=iteration, stationary=False)
    return SparseSpinPolarizedGFN2Result(
        energy,
        multipoles.charges,
        orders,
        spin,
        densities[0],
        densities[1],
        focks[0],
        focks[1],
        model.overlap,
        iteration,
        residual,
        energy_residual,
        spin_energy,
        calculator.spin_parameter_sha256,
        gradient,
        truncation_bound,
        projector_alpha=projectors[0],
        projector_beta=projectors[1],
        channel_spectra=[channel_spectra[c] for c in (0, 1)] if channel_spectra else None,
        density_solver=(
            "unrestricted-sparse-eigsh" if mode == "sparse-eigsh" else "unrestricted-sparse-sp2"
        ),
    )

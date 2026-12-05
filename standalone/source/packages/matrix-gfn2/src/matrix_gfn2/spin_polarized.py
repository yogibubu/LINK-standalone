"""Collinear spGFN2 single points using the resident GFN2 functional.

The shell-local spin functional is E_spin = 1/2 m.T W m, with the pinned
tblite atomic constants (Neugebauer et al., doi:10.1002/jcc.27185).
Charge, multipole, dispersion and core terms retain their existing owners.
Analytic derivatives and ALPB reuse the resident functional owners. Localized
SP2 and sparse iterative diagonalization supply separate spin projectors.
"""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from hashlib import sha256
from importlib.resources import files
import json
from types import MappingProxyType

import numpy as np

from .calculator import (
    GFN2Calculator,
    _bond_orders,
    _diis_fock,
    _dense_route_memory_budget_bytes,
    _integral_route_memory_bytes,
)
from .external_dense_scf import prepare_native_dense_scf_function
from .scc import (
    electronic_entropy_energy,
    shell_charges,
    solve_generalized_symmetric,
    spin_fermi_occupations,
)


@lru_cache(maxsize=1)
def spin_parameter_profile():
    raw = files("matrix_gfn2").joinpath("data/spin_constants.json").read_bytes()
    payload = json.loads(raw)
    if (
        payload["schema"] != "matrix.gfn2.spin_constants.v1"
        or payload["units"] != "hartree"
        or payload["column_order"] != ["ss", "sp", "pp", "sd", "pd", "dd"]
    ):
        raise ValueError("unsupported GFN2 spin parameter table")
    payload["constants"] = MappingProxyType(
        {key: tuple(values) for key, values in payload["constants"].items()}
    )
    return MappingProxyType(payload), sha256(raw).hexdigest()


def shell_spin_coupling(atomic_numbers, parameters, partition):
    """Build atom-local shell blocks with the published angular indexing."""
    profile, _ = spin_parameter_profile()
    shells_by_atom = [[] for _ in atomic_numbers]
    for index, atom in enumerate(partition.shell_atom):
        shells_by_atom[atom].append(index)
    blocks = []
    for shells, number in zip(shells_by_atom, atomic_numbers, strict=True):
        angular = ["spd".index(shell.label[-1]) for shell in parameters.elements[number].shells]
        ss, sp, pp, sd, pd, dd = profile["constants"][str(number)]
        matrix = np.array([[ss, sp, sd], [sp, pp, pd], [sd, pd, dd]])
        blocks.append((np.asarray(shells, dtype=int), matrix[np.ix_(angular, angular)]))
    return tuple(blocks)


def spin_energy_and_potential(magnetization, blocks):
    """Evaluate the on-site quadratic functional and its shell derivative."""
    magnetization = np.asarray(magnetization, dtype=float)
    potential = np.zeros_like(magnetization)
    for shells, block in blocks:
        potential[shells] = block @ magnetization[shells]
    return float(0.5 * magnetization @ potential), potential


@dataclass(frozen=True)
class SpinPolarizedGFN2Result:
    energy_hartree: float
    charges_electron: np.ndarray
    bond_orders: np.ndarray
    spin_populations: np.ndarray
    density_alpha: np.ndarray
    density_beta: np.ndarray
    orbital_energies_alpha: np.ndarray
    orbital_energies_beta: np.ndarray
    alpha_occupations: np.ndarray
    beta_occupations: np.ndarray
    coefficients_alpha: np.ndarray
    coefficients_beta: np.ndarray
    iterations: int
    density_residual: float
    energy_residual_hartree: float
    spin_energy_hartree: float
    spin_parameter_sha256: str
    converged: bool = True
    density_solver: str = "unrestricted-diagonalization"
    gradient_computed: bool = False
    gradient: np.ndarray | None = None
    electronic_quality: dict | None = None
    orbital_gradient_maximum_hartree: float | None = None

    @property
    def density(self):
        return self.density_alpha + self.density_beta

    @property
    def gradient_hartree_per_bohr(self):
        if self.gradient is None:
            raise RuntimeError("spGFN2 gradient was not requested")
        return self.gradient


class SpinPolarizedGFN2Calculator:
    """Internal unrestricted GFN2 energies, populations and analytic derivatives.

    Default singlet initialization preserves the unpolarized solution. An
    explicit pair of initial density matrices can seed a broken-symmetry
    singlet; no random spin perturbation is introduced automatically.
    """

    def __init__(
        self,
        atoms,
        *,
        charge=0,
        multiplicity=1,
        sparse_locality_policy=None,
        spin_profile=None,
        **options,
    ):
        unsupported = {
            "nn_enabled",
            "nn_model_path",
            "onsite_profile",
            "electrostatic_profile",
            "symmetry_contract",
            "point_charges_electron",
            "point_charge_coordinates_angstrom",
        }
        if unsupported.intersection(options):
            raise ValueError("spGFN2 v1 supports the standard isolated dense molecular Hamiltonian")
        if options.get("density_solver", "auto") not in {
            "auto",
            "diagonalization",
            "sparse-sp2",
            "sparse-eigsh",
        }:
            raise ValueError(
                "spin solver must be auto, diagonalization, sparse-sp2 or sparse-eigsh"
            )
        if options.get("device", "cpu") not in {None, "cpu"}:
            raise ValueError("spGFN2 v1 is qualified on CPU only")
        if int(charge) != charge or int(multiplicity) != multiplicity or multiplicity < 1:
            raise ValueError("spGFN2 requires integral charge and positive multiplicity")
        options.setdefault("ao_pair_cutoff_bohr", 20.0)
        if options["ao_pair_cutoff_bohr"] is None:
            raise ValueError("the spin variant requires a shared explicit AO integral cutoff")
        temperature = float(options.get("temperature_kelvin", 300.0))
        if not np.isfinite(temperature) or temperature < 0:
            raise ValueError("spin electronic temperature must be finite and nonnegative")
        from .locality import LocalityPolicy

        self.sparse_locality_policy = (
            LocalityPolicy(buffer_hops=2)
            if sparse_locality_policy is None
            else LocalityPolicy(**sparse_locality_policy)
        )
        from .spin_profile import resolve_spin_profile

        self.spin_profile = resolve_spin_profile(spin_profile)
        self.spin_parameter_sha256 = (
            spin_parameter_profile()[1]
            if self.spin_profile is None
            else self.spin_profile.fingerprint
        )
        self.spin_density_solver = options.get("density_solver", "auto")
        base_options = dict(options)
        if self.spin_density_solver == "sparse-eigsh":
            base_options["density_solver"] = "sparse-sp2"
        self.base = GFN2Calculator(atoms, charge=charge, multiplicity=multiplicity, **base_options)
        self.atomic_numbers = self.base.atomic_numbers
        self.parameters = self.base.parameters
        self._checkpoint_options = dict(
            options, sparse_locality_policy=asdict(self.sparse_locality_policy)
        )
        if self.spin_profile is not None:
            self._checkpoint_options["spin_profile"] = self.spin_profile.to_dict()
        self._resume_state = None
        self._active_checkpoint = None
        self._geometry_reference = None
        self._geometry_reference_sparse = None
        self._last_dense_overlap = None
        self._runtime_scf_control = {}
        self._last_scf_state = None
        self._seed_transport_report = None
        self._reuse_density = True
        self._restart = None
        self.last_scf_diagnostics = {}

    def evaluate(
        self,
        coordinates_angstrom,
        *,
        checkpoint_path=None,
        resume=True,
        analyze_stability=False,
        follow_instability=False,
        recover_scf=False,
        reuse_density=True,
        **kwargs,
    ):
        from .spin_checkpoint import SpinCheckpoint
        from .spin_quality import electronic_quality, collinear_stability
        from .spin_scf_control import run_scf, remember_geometry, qualify_transport

        xyz = np.asarray(coordinates_angstrom, dtype=float)
        checkpoint = SpinCheckpoint(
            self,
            xyz,
            checkpoint_path,
            seed=kwargs.get("initial_density_matrices"),
            controls=dict(
                follow_instability=bool(follow_instability), recover_scf=bool(recover_scf)
            ),
        )
        saved = checkpoint.load() if resume else None
        if checkpoint_path is not None and saved is None:
            self._restart = None
        self._reuse_density = bool(reuse_density)
        self._seed_transport_report = None
        self._active_checkpoint = checkpoint
        self._resume_state = saved
        try:
            cached = None if saved is None else saved.get("result")
            gradient = kwargs.get("compute_gradient", True)
            orders = kwargs.get("compute_bond_orders", True)
            complete = cached is not None and (not gradient or cached.gradient_computed)
            complete = complete and (
                not orders
                or cached.bond_orders is not None
                and cached.bond_orders.shape == (len(xyz), len(xyz))
            )
            if kwargs.get("compute_cm5", False) or kwargs.get("collect_telemetry", False):
                raise ValueError("spGFN2 does not provide CM5 or restricted telemetry")
            attempts = []
            if complete:
                result = cached
                self._last_dense_overlap = saved.get("overlap")
            else:
                result, attempts = run_scf(self, xyz, kwargs, recover_scf=recover_scf)
            quality = result.electronic_quality or electronic_quality(
                result, self.base.temperature_kelvin
            )
            if attempts:
                quality = dict(
                    quality,
                    scf_recovery=dict(
                        attempts=attempts, accepted_temperature_kelvin=self.base.temperature_kelvin
                    ),
                )
            qualify_transport(self, result)
            if self._seed_transport_report is not None:
                quality = dict(quality, seed_transport=self._seed_transport_report)
            result = replace(result, electronic_quality=quality)
            checkpoint.save(dict(result=result, **self._stationary_checkpoint_state(result)))
            if (analyze_stability or follow_instability) and quality["stability"][
                "status"
            ] == "not_checked":
                quality = dict(quality, stability=collinear_stability(self, xyz, result))
                result = replace(result, electronic_quality=quality)
                checkpoint.save(dict(result=result, **self._stationary_checkpoint_state(result)))
            if (
                follow_instability
                and result.electronic_quality["stability"]["status"] == "unstable"
            ):
                result = self.relax_instability(xyz, result=result)
                checkpoint.save(dict(result=result, **self._stationary_checkpoint_state(result)))
            remember_geometry(self, xyz, result)
            return result
        finally:
            self._active_checkpoint = None
            self._resume_state = None
            self._runtime_scf_control = {}

    def _stationary_checkpoint_state(self, result):
        if result.density_solver.startswith("unrestricted-sparse-"):
            return dict(
                projectors=[result.projector_alpha, result.projector_beta],
                stationary=True,
                iteration=result.iterations,
            )
        return dict(
            density=np.array([result.density_alpha, result.density_beta]),
            overlap=self._last_dense_overlap,
            stationary=True,
            iteration=result.iterations,
        )

    def _evaluate(
        self,
        coordinates_angstrom,
        *,
        compute_cm5=False,
        compute_gradient=True,
        compute_bond_orders=True,
        collect_telemetry=False,
        initial_density_matrices=None,
    ):
        if compute_cm5 or collect_telemetry:
            raise ValueError("spGFN2 does not provide CM5 or the restricted-reference telemetry")
        xyz = np.asarray(coordinates_angstrom, dtype=float)
        if xyz.shape != (len(self.atomic_numbers), 3) or not np.isfinite(xyz).all():
            raise ValueError("spGFN2 coordinates must be finite natoms x 3")
        norbitals = self.base._basis_template.norbitals
        dense_bytes = _integral_route_memory_bytes(norbitals, 0)[0] + 256 * norbitals**2
        memory_budget = _dense_route_memory_budget_bytes()
        mode = self.spin_density_solver
        automatic_sparse = mode == "auto" and (
            dense_bytes > memory_budget
            or len(xyz) > 512
            or norbitals >= self.base.solver_policy.sparse_sp2_min_orbitals
        )
        if automatic_sparse:
            mode = "sparse-eigsh" if self.base.temperature_kelvin > 0 else "sparse-sp2"
        self._effective_spin_density_solver = mode
        if mode == "sparse-eigsh":
            electrons = sum(self.base._partition.reference_population) - self.base.charge
            occupied = int(round((electrons + self.base.multiplicity - 1) / 2))
            if 64 * norbitals * max(occupied, 1) > memory_budget:
                raise MemoryError(
                    "sparse spin Ritz-vector workspace exceeds the configured memory budget"
                )
        if mode in {"sparse-sp2", "sparse-eigsh"} or automatic_sparse:
            from .spin_sparse import evaluate_sparse_spin

            if initial_density_matrices is not None:
                raise ValueError("dense initial matrices cannot seed a localized sparse spin state")
            return evaluate_sparse_spin(
                self,
                xyz,
                compute_gradient=compute_gradient,
                compute_bond_orders=compute_bond_orders,
            )
        if dense_bytes > memory_budget:
            raise MemoryError("unrestricted dense GFN2 exceeds the configured memory budget")
        basis, overlap, core, partition, functional = prepare_native_dense_scf_function(
            self.base,
            xyz,
            complete_energy=True,
        )
        self._last_dense_overlap = overlap
        electrons = int(round(sum(partition.reference_population) - self.base.charge))
        unpaired = self.base.multiplicity - 1
        if electrons < unpaired or (electrons - unpaired) % 2:
            raise ValueError("spGFN2 electron count and multiplicity are inconsistent")
        counts = ((electrons + unpaired) // 2, (electrons - unpaired) // 2)
        if max(counts) > len(overlap):
            raise ValueError("not enough GFN2 orbitals for the requested spin state")
        from .spin_profile import SpinCouplingModel

        spin_model = SpinCouplingModel(self, xyz, partition)
        blocks = spin_model.blocks
        orbital_shell = np.asarray(partition.orbital_shell)
        shell_atom = np.asarray(partition.shell_atom)

        def solve(focks):
            spectra, orbitals, occupations, densities = [], [], [], []
            for count, fock in zip(counts, focks, strict=True):
                energies, coefficients = solve_generalized_symmetric(fock, overlap)
                # Reuse the canonical one-spin Fermi search by asking for
                # a fully polarized auxiliary count, including count zero.
                occupied = spin_fermi_occupations(
                    energies,
                    count,
                    multiplicity=count + 1,
                    temperature_kelvin=self.base.temperature_kelvin,
                )[0]
                spectra.append(energies)
                orbitals.append(coefficients)
                occupations.append(occupied)
                densities.append((coefficients * occupied) @ coefficients.T)
            return np.asarray(densities), spectra, orbitals, occupations

        def state(densities):
            total = densities[0] + densities[1]
            magnetization = shell_charges(densities[1], overlap, partition) - shell_charges(
                densities[0], overlap, partition
            )
            spin_energy, potential = spin_energy_and_potential(magnetization, blocks)
            ao_potential = potential[orbital_shell]
            spin_fock = 0.5 * (ao_potential[:, None] + ao_potential[None, :]) * overlap
            fock, energy = functional(total)
            return np.array([fock + spin_fock, fock - spin_fock]), energy + spin_energy, spin_energy

        resume_state = self._resume_state
        if resume_state is not None:
            initial_density_matrices = resume_state["density"]
        if initial_density_matrices is not None:
            density = np.array(initial_density_matrices, dtype=float, copy=True)
            if density.shape != (2, *overlap.shape) or not np.isfinite(density).all():
                raise ValueError(
                    "initial unrestricted density matrices have invalid dimensions or values"
                )
            if not np.allclose(density, density.transpose(0, 2, 1), atol=1.0e-12, rtol=0):
                raise ValueError("initial spin density matrices must be symmetric")
            if not np.allclose(
                np.einsum("sij,ij->s", density, overlap), counts, atol=1.0e-8, rtol=0
            ):
                raise ValueError("initial spin densities do not conserve channel electron counts")
        elif (
            self._reuse_density
            and self._geometry_reference is not None
            and not np.array_equal(xyz, self._geometry_reference[0])
        ):
            from .spin_scf_control import transport_dense_guess

            transported = transport_dense_guess(self, xyz, overlap, counts)
            density = transported if transported is not None else solve((core, core))[0]
        elif self._restart is not None and np.array_equal(xyz, self._restart[0]):
            density = self._restart[1].copy()
        else:
            density = solve((core, core))[0]
        history = [] if resume_state is None else resume_state.get("diis_focks", [])
        errors = [] if resume_state is None else resume_state.get("diis_errors", [])
        previous_energy = None if resume_state is None else resume_state.get("previous_energy")
        residual = energy_residual = np.inf
        density_tolerance = min(self.base.scf_wavefunction_tolerance_electron, 1.0e-8)
        energy_tolerance = min(self.base.scf_energy_tolerance_hartree, 1.0e-10)
        stationary = resume_state is not None and resume_state.get("stationary", False)
        orbital_minimum = None
        first = 1 if resume_state is None else resume_state["iteration"] + 1
        if stationary:
            cached = resume_state["result"]
            spectra = [cached.orbital_energies_alpha, cached.orbital_energies_beta]
            orbitals = [cached.coefficients_alpha, cached.coefficients_beta]
            occupations = [cached.alpha_occupations, cached.beta_occupations]
            iteration, residual, energy_residual = (
                cached.iterations,
                cached.density_residual,
                cached.energy_residual_hartree,
            )
        if not stationary and self._runtime_scf_control.get("mixer") == "orbital-minimization":
            from .spin_orbital_solver import minimize_spin_orbitals

            if self.base.temperature_kelvin != 0:
                raise ValueError("integer orbital minimization requires zero temperature")

            def save_orbitals(current, number):
                snapshot = dict(density=current, iteration=number, stationary=False,
                                orbital_optimizer=True)
                self._last_scf_state = snapshot
                if self._active_checkpoint is not None:
                    self._active_checkpoint.save(snapshot)

            orbital_minimum = minimize_spin_orbitals(
                state, overlap, counts, density,
                maximum_iterations=min(200, self.base.maximum_scf_iterations),
                checkpoint_callback=save_orbitals,
            )
            density, spectra, orbitals, occupations = (
                orbital_minimum[key] for key in ("density", "spectra", "orbitals", "occupations")
            )
            iteration = orbital_minimum["iterations"]
            residual, energy_residual = orbital_minimum["density_step"], orbital_minimum["energy_step"]
            self.last_scf_diagnostics = dict(
                iteration=iteration, density_residual=residual,
                energy_residual_hartree=energy_residual,
                solver="zero-temperature-orbital-minimization",
                physical_orbital_gradient_hartree=orbital_minimum["physical_gradient_maximum"],
                convergence_criterion="physical occupied-virtual energy gradient < 1e-6 Eh",
            )
            stationary = True
        for iteration in (
            [] if stationary else range(first, first + self.base.maximum_scf_iterations)
        ):
            focks, energy, _ = state(density)
            commutator = np.array(
                [f @ d @ overlap - overlap @ d @ f for f, d in zip(focks, density, strict=True)]
            )
            history.append(focks)
            errors.append(commutator.ravel())
            if len(history) > 8:
                del history[0]
                del errors[0]
            # A common metric scale preserves Pulay coefficients while
            # keeping the shared solver's regularization relative to the
            # residuals, including near a broken-symmetry fixed point.
            metric_scale = max(float(np.linalg.norm(error)) for error in errors)
            effective = (
                _diis_fock(history, [error / metric_scale for error in errors])
                if metric_scale > np.finfo(float).eps
                and self._runtime_scf_control.get("mixer") != "linear"
                else focks
            )
            output, spectra, orbitals, occupations = solve(effective)
            residual = float(np.max(np.abs(output - density)))
            free_energy = energy + electronic_entropy_energy(
                *occupations, self.base.temperature_kelvin
            )
            energy_residual = (
                np.inf if previous_energy is None else abs(free_energy - previous_energy)
            )
            self.last_scf_diagnostics = {
                "iteration": iteration,
                "density_residual": residual,
                "energy_residual_hartree": energy_residual,
                "commutator_residual": float(np.max(np.abs(commutator))),
            }
            if residual < density_tolerance and energy_residual < energy_tolerance:
                # Qualify the *unextrapolated* Fock fixed point before accepting.
                physical, spectra, orbitals, occupations = solve(focks)
                residual = float(np.max(np.abs(physical - density)))
                if residual < density_tolerance:
                    density = physical
                    break
            damping = self._runtime_scf_control.get("damping", 0.35 if iteration < 4 else 0.7)
            density = (1 - damping) * density + damping * output
            previous_energy = free_energy
            self._last_scf_state = dict(density=density, iteration=iteration, stationary=False)
            if self._active_checkpoint is not None:
                self._active_checkpoint.save(
                    dict(
                        density=density,
                        iteration=iteration,
                        previous_energy=previous_energy,
                        stationary=False,
                        diis_focks=history,
                        diis_errors=errors,
                    )
                )
        else:
            if not stationary:
                self._restart = (xyz.copy(), density.copy())
                from .spin_scf_control import SpinSCFConvergenceError

                raise SpinSCFConvergenceError(
                    f"spGFN2 unrestricted SCF did not converge in {iteration} iterations; "
                    f"density residual {residual:.3e}, energy residual {energy_residual:.3e} Eh"
                )
        _, energy, spin_energy = state(density)
        energy += electronic_entropy_energy(*occupations, self.base.temperature_kelvin)
        _, charges, _, _ = self.base._active_native_context.dense_observables(density.sum(axis=0))
        shell_spin = shell_charges(density[1], overlap, partition) - shell_charges(
            density[0], overlap, partition
        )
        spin = np.zeros(len(xyz))
        np.add.at(spin, shell_atom, shell_spin)
        orders = (
            _bond_orders(
                density.sum(axis=0),
                overlap,
                basis.spherical_atom,
                spin_densities=(density[0], density[1]),
            )
            if compute_bond_orders
            else np.empty((0, 0))
        )
        self._restart = (xyz.copy(), density.copy())
        self.last_scf_diagnostics["converged"] = True
        result = SpinPolarizedGFN2Result(
            float(energy),
            np.asarray(charges),
            orders,
            spin,
            density[0],
            density[1],
            spectra[0],
            spectra[1],
            occupations[0],
            occupations[1],
            orbitals[0],
            orbitals[1],
            iteration,
            residual,
            energy_residual,
            spin_energy,
            self.spin_parameter_sha256,
            density_solver=("unrestricted-orbital-minimization" if orbital_minimum is not None
                            else cached.density_solver if stationary
                            else "unrestricted-diagonalization"),
            orbital_gradient_maximum_hartree=(
                orbital_minimum["physical_gradient_maximum"] if orbital_minimum is not None
                else cached.orbital_gradient_maximum_hartree if stationary else None
            ),
            electronic_quality=(
                cached.electronic_quality if stationary and orbital_minimum is None else None
            ),
        )

        if compute_gradient:
            weighted = sum(
                (c * (f * e)) @ c.T for c, f, e in zip(orbitals, occupations, spectra, strict=True)
            )
            potential = spin_energy_and_potential(shell_spin, blocks)[1][orbital_shell]
            spin_pulay = 0.5 * (potential[:, None] + potential[None, :]) * (density[0] - density[1])
            gradient = functional.gradient(density.sum(axis=0), weighted - spin_pulay)
            gradient += spin_model.nuclear_gradient(shell_spin)
            result = replace(result, gradient=gradient, gradient_computed=True)
        self._last_scf_state = dict(density=density, iteration=iteration, stationary=False)
        return result

    def spin_parameter_gradient(self, coordinates_angstrom, *, result=None):
        """Hellmann-Feynman derivatives of the stationary Mermin free energy."""
        from .spin_profile import SpinCouplingModel
        from .scc import shell_charges_sparse

        if result is None:
            result = self.evaluate(coordinates_angstrom, compute_gradient=False)
        if not result.converged or result.spin_parameter_sha256 != self.spin_parameter_sha256:
            raise ValueError("spin sensitivities require a converged matching profile")
        model = SpinCouplingModel(self, coordinates_angstrom, self.base._partition)
        if result.density_solver.startswith("unrestricted-sparse-"):
            m = shell_charges_sparse(
                result.density_beta, result.overlap, self.base._partition
            ) - shell_charges_sparse(result.density_alpha, result.overlap, self.base._partition)
        else:
            reference = self._geometry_reference
            if reference is not None and np.array_equal(reference[0], coordinates_angstrom):
                overlap = reference[2]
            else:
                from .calculator import ANGSTROM_TO_BOHR

                overlap = self.base._model(
                    np.asarray(coordinates_angstrom) * ANGSTROM_TO_BOHR, relocate_basis=True
                )[1]
            m = shell_charges(result.density_beta, overlap, self.base._partition) - shell_charges(
                result.density_alpha, overlap, self.base._partition
            )
        return dict(
            parameter_order=["Fe.dd_offset_hartree", "Fe.dd_cn_amplitude_hartree"],
            gradient=model.parameter_gradient(m).tolist(),
            coordination=model.cn.tolist(),
            shell_magnetization=m.tolist(),
            profile_sha256=self.spin_parameter_sha256,
        )

    def load_geometry_reference(self, checkpoint_path):
        """Use a verified completed checkpoint as a guess source, never as new data."""
        from .spin_checkpoint import SpinCheckpoint
        from .spin_scf_control import remember_geometry

        with np.load(checkpoint_path, allow_pickle=False) as archive:
            identity = json.loads(str(archive["metadata"]))["identity"]
        if identity.get("purpose") != "scf":
            raise ValueError("a geometry guess requires an SCF checkpoint")
        xyz = np.asarray(identity["coordinates_angstrom"], dtype=float)
        checkpoint = SpinCheckpoint(
            self, xyz, checkpoint_path, controls=identity.get("execution_controls")
        )
        # The archived seed need not be available: only its converged result
        # is used as a guess. All model/source/state/array checks still apply.
        checkpoint.identity["initial_density_sha256"] = identity.get("initial_density_sha256")
        saved = checkpoint.load()
        if saved is None or not saved.get("stationary") or not saved.get("result").converged:
            raise ValueError("a geometry guess requires a completed converged checkpoint")
        self._last_dense_overlap = saved.get("overlap")
        remember_geometry(self, xyz, saved["result"])
        return dict(
            source_coordinates_angstrom=xyz.tolist(),
            energy_hartree=saved["result"].energy_hartree,
            properties_reused=False,
        )

    def relax_instability(
        self, coordinates_angstrom, *, result=None, maximum_steps=2, maximum_trials=4, step_size=0.2
    ):
        """Follow certified negative curvature with a finite electronic budget."""
        from .spin_quality import collinear_stability

        if not (1 <= maximum_steps <= 4 and 1 <= maximum_trials <= 8 and 0 < step_size <= 0.5):
            raise ValueError("invalid bounded spin instability-following budget")
        xyz = np.asarray(coordinates_angstrom, float)
        current = self.evaluate(xyz, analyze_stability=True) if result is None else result
        trials = []
        for stage in range(maximum_steps):
            report = collinear_stability(self, xyz, current)
            if report["status"] != "unstable" or len(trials) >= maximum_trials:
                break
            report, seed = collinear_stability(self, xyz, current, return_mode=True)
            candidates = []
            for sign in (1, -1):
                if len(trials) >= maximum_trials:
                    break
                calc = type(self)(
                    self.base.atoms,
                    charge=self.base.charge,
                    multiplicity=self.base.multiplicity,
                    **self._checkpoint_options,
                )
                calc._instability_seed = True
                try:
                    guess = seed(sign * step_size)
                    if current.density_solver.startswith("unrestricted-sparse-"):
                        # The instability diagnostic currently canonicalizes a
                        # budgeted sparse state; convert its *guess* explicitly.
                        calc._initial_ao_seed = guess
                        candidate = calc.evaluate(xyz, analyze_stability=True, recover_scf=True)
                    else:
                        candidate = calc.evaluate(
                            xyz,
                            initial_density_matrices=guess,
                            analyze_stability=True,
                            recover_scf=True,
                        )
                    trials.append(
                        dict(
                            stage=stage,
                            sign=sign,
                            converged=True,
                            energy_hartree=candidate.energy_hartree,
                            stability=candidate.electronic_quality["stability"]["status"],
                        )
                    )
                    if candidate.energy_hartree < current.energy_hartree - 1.0e-10:
                        candidates.append(candidate)
                except RuntimeError as error:
                    trials.append(dict(stage=stage, sign=sign, converged=False, error=str(error)))
            if not candidates:
                break
            current = min(candidates, key=lambda candidate: candidate.energy_hartree)
            if not current.density_solver.startswith("unrestricted-sparse-"):
                self._last_dense_overlap = calc._last_dense_overlap
        quality = dict(current.electronic_quality or {})
        quality["stability"] = collinear_stability(self, xyz, current)
        quality["instability_following"] = dict(
            trials=trials,
            maximum_trials=maximum_trials,
            maximum_steps=maximum_steps,
            resolved=quality["stability"]["status"] == "stable",
            sector="collinear_fixed_Nalpha_Nbeta",
        )
        return replace(current, electronic_quality=quality)

    def compare_multiplicities(
        self,
        coordinates_angstrom,
        multiplicities,
        *,
        checkpoint_directory=None,
        analyze_stability=False,
    ):
        """Explicit, bounded same-geometry free-energy comparison of spin sectors."""
        from pathlib import Path

        states = list(multiplicities)
        electrons = int(round(sum(self.base._partition.reference_population) - self.base.charge))
        nao = self.base._basis_template.norbitals
        if (
            not states
            or len(states) > 16
            or len(set(states)) != len(states)
            or any(
                int(m) != m
                or m < 1
                or m - 1 > electrons
                or (electrons - m + 1) % 2
                or (electrons + m - 1) // 2 > nao
                for m in states
            )
        ):
            raise ValueError("provide 1 to 16 distinct physically allowed multiplicities")
        options = dict(self._checkpoint_options)
        records = []
        for multiplicity in states:
            calc = type(self)(
                self.base.atoms, charge=self.base.charge, multiplicity=multiplicity, **options
            )
            path = (
                None
                if checkpoint_directory is None
                else Path(checkpoint_directory) / f"spin-{multiplicity}.npz"
            )
            try:
                result = calc.evaluate(
                    coordinates_angstrom, checkpoint_path=path, analyze_stability=analyze_stability
                )
                records.append(
                    dict(
                        multiplicity=multiplicity,
                        converged=True,
                        energy_hartree=result.energy_hartree,
                        electronic_quality=result.electronic_quality,
                    )
                )
            except RuntimeError as error:
                records.append(dict(multiplicity=multiplicity, converged=False, error=str(error)))
        qualified = [r for r in records if r["converged"]]
        minimum = min((r["energy_hartree"] for r in qualified), default=None)
        for record in qualified:
            record["relative_energy_hartree"] = record["energy_hartree"] - minimum
        return dict(
            schema="matrix.spin.sectors.v1",
            states=records,
            ordering_complete=len(qualified) == len(states),
            temperature_kelvin=self.base.temperature_kelvin,
            scope="requested multiplicities at fixed geometry; not a global spin search",
        )

    def hessian_operator(
        self, coordinates_angstrom, *, checkpoint_path=None, response_solver="auto"
    ):
        from .spin_hessian import SpinHessianOperator

        result = self.evaluate(coordinates_angstrom, checkpoint_path=checkpoint_path)
        if response_solver not in {"auto", "dense", "sparse"}:
            raise ValueError("spin response solver must be auto, dense or sparse")
        if response_solver == "sparse" or (
            response_solver == "auto" and result.density_solver.startswith("unrestricted-sparse-")
        ):
            from .spin_sparse_response import SparseSpinHessianOperator

            return SparseSpinHessianOperator(self, coordinates_angstrom, result)
        return SpinHessianOperator(self, coordinates_angstrom, result)

    def evaluate_hessian_vector_product(
        self, coordinates_angstrom, direction_bohr, *, checkpoint_path=None, response_solver="auto"
    ):
        return self.hessian_operator(
            coordinates_angstrom, checkpoint_path=checkpoint_path, response_solver=response_solver
        ).apply(direction_bohr)

    def evaluate_hessian(
        self,
        coordinates_angstrom,
        *,
        checkpoint_path=None,
        response_checkpoint_path=None,
        response_solver="auto",
    ):
        from .spin_hessian import analytic_spin_hessian

        result = self.evaluate(
            coordinates_angstrom, compute_gradient=True, checkpoint_path=checkpoint_path
        )
        return result, analytic_spin_hessian(
            self,
            coordinates_angstrom,
            result,
            checkpoint_path=response_checkpoint_path,
            response_solver=response_solver,
        )

    def evaluate_independent_hessian(self, coordinates_angstrom, *, workers=1):
        if workers != 1:
            raise ValueError("the coupled spin Hessian currently uses one response worker")
        return self.evaluate_hessian(coordinates_angstrom)

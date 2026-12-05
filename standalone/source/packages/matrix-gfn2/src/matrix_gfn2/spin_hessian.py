"""Complete analytic collinear-spin Hessian on the resident GFN2 functional.

The shared CPSCF and explicit nuclear kernels retain charge/multipole/D4/ALPB
ownership. Spin adds shell magnetization response, its explicit metric
derivative and the spin contribution to the Pulay density. No displaced SCF
points or nuclear finite differences enter this implementation.
"""

from dataclasses import dataclass

import numpy as np
from .sf_tda_gradient import _matrix_free_gmres

from .ground_state_response import GroundStateHessian
from .spin_polarized import spin_energy_and_potential


@dataclass(frozen=True)
class SpinPolarizedHessian(GroundStateHessian):
    method: str = "analytic-collinear-spin-finite-temperature-CPSCF"
    scf_density_solver: str = "unrestricted-diagonalization"
    response_solver: str = "matrix-free-dense-AO-CPSCF"
    canonicalization_error: float = 0.0


@dataclass(frozen=True)
class SpinDensityExpansion:
    """Rectangular expansion of the actual two-channel total density and W.

    This is a density expansion for shared functional contractions, not a
    restricted canonical wavefunction. The separate response problem below
    uses a direct sum of spin orbital spaces and forbids spin mixing.
    """

    atomic_numbers: tuple
    coordinates_bohr: np.ndarray
    overlap: np.ndarray
    coefficients: np.ndarray
    alpha_occupations: np.ndarray
    beta_occupations: np.ndarray
    orbital_energies_hartree: np.ndarray

    @property
    def nao(self):
        return len(self.overlap)


def _coupled_spin_response(result, ds, df, kernel, temperature_kelvin):
    """Analytic fixed-electron-count finite-temperature density response.

    Spectral divided differences include the Fermi derivative and the separate
    alpha/beta chemical-potential response. Integer, gapped occupations are
    recovered as the zero-temperature limit; degenerate fractional orbitals
    use the exact derivative limit rather than a denominator regularization.
    """
    from .scc import BOLTZMANN_HARTREE_PER_KELVIN

    orbitals = (result.coefficients_alpha, result.coefficients_beta)
    spectra = (result.orbital_energies_alpha, result.orbital_energies_beta)
    occupations = (result.alpha_occupations, result.beta_occupations)
    size = len(spectra[0])
    rows, columns = np.triu_indices(size)
    count = len(rows)
    thermal = BOLTZMANN_HARTREE_PER_KELVIN * temperature_kelvin
    susceptibilities = []
    for energies, occupied in zip(spectra, occupations, strict=True):
        derivative = -occupied * (1 - occupied) / thermal if thermal > 0 else np.zeros(size)
        gaps = energies[:, None] - energies[None, :]
        difference = occupied[:, None] - occupied[None, :]
        near = abs(gaps) < 1.0e-10
        if thermal <= 0 and np.any(near & (abs(difference) > 1.0e-10)):
            raise ValueError(
                "zero-temperature spin Hessian has an unresolved occupation degeneracy"
            )
        chi = np.divide(difference, gaps, out=np.zeros_like(gaps), where=~near)
        chi[near] = np.broadcast_to(0.5 * (derivative[:, None] + derivative[None, :]), gaps.shape)[
            near
        ]
        weighted = energies * occupied
        dweighted = occupied + energies * derivative
        chig = np.divide(
            weighted[:, None] - weighted[None, :], gaps, out=np.zeros_like(gaps), where=~near
        )
        chig[near] = np.broadcast_to(0.5 * (dweighted[:, None] + dweighted[None, :]), gaps.shape)[
            near
        ]
        susceptibilities.append((chi, chig, derivative))

    def response(fock_derivative, metric_derivative):
        densities, weights = [], []
        for c, e, f, (chi, chig, fp), dfock in zip(
            orbitals, spectra, occupations, susceptibilities, fock_derivative, strict=True
        ):
            metric = c.T @ metric_derivative @ c
            perturbation = c.T @ dfock @ c - 0.5 * (e[:, None] + e[None, :]) * metric
            dmu = float(fp @ np.diag(perturbation) / fp.sum()) if abs(fp.sum()) > 1.0e-30 else 0.0
            dp = chi * perturbation - 0.5 * (f[:, None] + f[None, :]) * metric
            dw = chig * perturbation - 0.5 * ((e * f)[:, None] + (e * f)[None, :]) * metric
            dp[np.diag_indices(size)] -= fp * dmu
            dw[np.diag_indices(size)] -= e * fp * dmu
            densities.append(c @ dp @ c.T)
            weights.append(c @ dw @ c.T)
        return np.array(densities), np.array(weights)

    def pack(matrices):
        return matrices[:, rows, columns].ravel()

    def unpack(vector):
        matrices = np.zeros((2, size, size))
        matrices[:, rows, columns] = vector.reshape(2, count)
        matrices[:, columns, rows] = vector.reshape(2, count)
        return matrices

    zero = np.zeros((size, size))

    def matvec(vector):
        density = unpack(vector)
        return vector - pack(response(kernel(density), zero)[0])

    density_response, weighted_response, residuals = [], [], []
    for metric, focks in zip(ds, df, strict=True):
        rhs = pack(response(focks, metric)[0])
        solution, residual, iterations = _matrix_free_gmres(
            matvec,
            rhs,
            tolerance=1.0e-12,
            maximum_iterations=min(200, 2 * count),
        )
        residual = float(np.linalg.norm(matvec(solution) - rhs))
        if residual > 1.0e-9:
            raise RuntimeError(
                f"spin CPSCF failed after {iterations} iterations; residual={residual:.3e}"
            )
        dp = unpack(solution)
        _, dw = response(focks + kernel(dp), metric)
        density_response.append(dp)
        weighted_response.append(dw)
        residuals.append(residual)
    return np.array(density_response), np.array(weighted_response), np.array(residuals)


@dataclass(frozen=True)
class SpinHessianVectorProduct:
    total: np.ndarray
    explicit: np.ndarray
    response: np.ndarray
    cpscf_residual: float


class SpinHessianOperator:
    """Analytic directional response with no Cartesian derivative tensor.

    The AO response remains dense and budgeted. Storage does not grow as
    3N times the squared AO dimension; sparse references are certified first.
    """

    def __init__(self, calculator, xyz, result):
        from .calculator import ANGSTROM_TO_BOHR, _dense_route_memory_budget_bytes

        self.calculator = calculator
        self.xyz = np.asarray(xyz, dtype=float)
        size = result.density_alpha.shape[0]
        required = 512 * size**2 + 16 * min(200, size * (size + 1)) * size**2
        if required > _dense_route_memory_budget_bytes():
            raise MemoryError("analytic spin directional response exceeds the memory budget")
        self.original_solver = result.density_solver
        self.canonicalization_error = 0.0
        if self.original_solver.startswith("unrestricted-sparse-"):
            result, self.canonicalization_error = canonicalize_sparse_response(
                calculator, xyz, result
            )
        self.result = result
        self.base = calculator.base
        coordinates = self.xyz * ANGSTROM_TO_BOHR
        model = self.base._model(coordinates, relocate_basis=True)
        self.overlap, self.partition = model[1], model[5]
        occupations = np.concatenate((result.alpha_occupations, result.beta_occupations))
        self.expansion = SpinDensityExpansion(
            self.base.atomic_numbers,
            coordinates,
            self.overlap,
            np.concatenate((result.coefficients_alpha, result.coefficients_beta), axis=1),
            occupations,
            np.zeros_like(occupations),
            np.concatenate((result.orbital_energies_alpha, result.orbital_energies_beta)),
        )
        self.context = self.base._prepare_density_response_gradient_context(self.expansion)
        self.shell = np.asarray(self.partition.orbital_shell)
        from .spin_profile import SpinCouplingModel

        self.spin_model = SpinCouplingModel(calculator, xyz, self.partition)
        self.blocks = self.spin_model.blocks
        self.difference = result.density_alpha - result.density_beta
        self.potential = self.coupling(self.shells(self.difference, self.overlap))
        weighted = sum(
            (c * (f * e)) @ c.T
            for c, f, e in (
                (
                    result.coefficients_alpha,
                    result.alpha_occupations,
                    result.orbital_energies_alpha,
                ),
                (result.coefficients_beta, result.beta_occupations, result.orbital_energies_beta),
            )
        )
        self.context["reference_weighted_density_override"] = (
            weighted - self.ao(self.potential) * self.difference
        )

    def shells(self, density, metric):
        values = np.zeros(self.partition.nshells)
        np.add.at(values, self.shell, np.sum(density * metric, axis=1))
        return values

    def coupling(self, values):
        return spin_energy_and_potential(values, self.blocks)[1]

    def ao(self, values):
        potential = values[self.shell]
        return 0.5 * (potential[:, None] + potential[None, :])

    def kernel(self, delta):
        common = self.context["kernel"](delta[0] + delta[1])
        spin = self.ao(self.coupling(self.shells(delta[0] - delta[1], self.overlap))) * self.overlap
        return np.array([common + spin, common - spin])

    def metric_vjp(self, weight):
        return self.base.density_response_coordinate_vjp(
            self.expansion,
            np.zeros_like(weight),
            -weight,
            _context=self.context,
        )

    def apply(self, direction_bohr):
        direction = np.asarray(direction_bohr, dtype=float)
        if direction.shape != self.xyz.shape or not np.isfinite(direction).all():
            raise ValueError("spin HVP direction must be finite natoms x 3")
        ds, df = self.base._ground_state_directional_derivative_matrices(
            self.expansion,
            direction,
            context=self.context,
        )
        metric_spin = self.shells(self.difference, ds)
        magnetization = self.shells(self.difference, self.overlap)
        profile_potential = self.spin_model.explicit_potential_direction(magnetization, direction)
        spin_df = (
            self.ao(self.coupling(metric_spin) + profile_potential) * self.overlap
            + self.ao(self.potential) * ds
        )
        dp, dw, residuals = _coupled_spin_response(
            self.result,
            ds[None],
            np.array([[df + spin_df, df - spin_df]]),
            self.kernel,
            self.base.temperature_kelvin,
        )
        explicit = self.base.ground_state_explicit_pair_hvp(
            self.expansion,
            direction,
            _context=self.context,
        ).total.copy()
        explicit += self.metric_vjp(
            self.ao(self.coupling(metric_spin) + profile_potential) * self.difference
        )
        explicit += self.spin_model.explicit_nuclear_hvp(magnetization, metric_spin, direction)
        response = self.base.density_response_coordinate_vjp(
            self.expansion,
            dp[0].sum(axis=0),
            dw[0].sum(axis=0),
            _context=self.context,
        )
        dspin = dp[0, 0] - dp[0, 1]
        response += self.metric_vjp(
            self.ao(self.potential) * dspin
            + self.ao(self.coupling(self.shells(dspin, self.overlap))) * self.difference
        )
        response += self.spin_model.density_nuclear_vjp(
            magnetization, self.shells(dspin, self.overlap)
        )
        return SpinHessianVectorProduct(
            explicit + response, explicit, response, float(residuals[0])
        )


def analytic_spin_hessian(
    calculator, coordinates_angstrom, result, *, checkpoint_path=None, response_solver="auto"
):
    from .calculator import _dense_route_memory_budget_bytes
    from .spin_checkpoint import SpinCheckpoint

    xyz = np.asarray(coordinates_angstrom, dtype=float)
    dimension = xyz.size
    if 24 * dimension**2 > _dense_route_memory_budget_bytes():
        raise MemoryError("Cartesian spin Hessian storage exceeds the memory budget")
    checkpoint = SpinCheckpoint(
        calculator,
        xyz,
        checkpoint_path,
        purpose="hessian",
        reference=result,
        controls=dict(response_solver=response_solver),
    )
    saved = checkpoint.load()
    explicit = np.zeros((dimension, dimension)) if saved is None else saved["explicit"]
    relaxation = np.zeros_like(explicit) if saved is None else saved["response"]
    residuals = np.zeros(dimension) if saved is None else saved["residuals"]
    completed = np.zeros(dimension, bool) if saved is None else saved["completed"]
    if response_solver not in {"auto", "dense", "sparse"}:
        raise ValueError("spin response solver must be auto, dense or sparse")
    sparse_response = response_solver == "sparse" or (
        response_solver == "auto" and result.density_solver.startswith("unrestricted-sparse-")
    )
    operator = None
    for coordinate in np.flatnonzero(~completed):
        if operator is None:
            if sparse_response:
                from .spin_sparse_response import SparseSpinHessianOperator

                operator = SparseSpinHessianOperator(calculator, xyz, result)
            else:
                operator = SpinHessianOperator(calculator, xyz, result)
        direction = np.zeros(dimension)
        direction[coordinate] = 1.0
        product = operator.apply(direction.reshape(xyz.shape))
        explicit[:, coordinate] = product.explicit.ravel()
        relaxation[:, coordinate] = product.response.ravel()
        residuals[coordinate] = product.cpscf_residual
        completed[coordinate] = True
        checkpoint.save(
            dict(
                explicit=explicit,
                response=relaxation,
                residuals=residuals,
                completed=completed,
                solver=operator.original_solver,
                canonicalization_error=operator.canonicalization_error,
            )
        )
    raw = explicit + relaxation
    hessian = 0.5 * (raw + raw.T)
    return SpinPolarizedHessian(
        hessian,
        0.5 * (explicit + explicit.T),
        0.5 * (relaxation + relaxation.T),
        float(np.max(abs(raw - raw.T), initial=0.0)),
        float(np.max(abs(hessian.reshape(*xyz.shape, *xyz.shape).sum(axis=2)), initial=0.0)),
        float(np.max(residuals, initial=0.0)),
        response_solver=(
            "sparse-AO-canonical-density-matrix-CPSCF"
            if sparse_response
            else "matrix-free-dense-AO-CPSCF"
        ),
        scf_density_solver=operator.original_solver if operator else saved["solver"],
        canonicalization_error=(
            operator.canonicalization_error if operator else saved["canonicalization_error"]
        ),
    )


def canonicalize_sparse_response(calculator, xyz, result):
    """Certify a sparse stationary state in the analytic AO response metric.

    No replacement SCF is run. The optional full Cartesian Hessian uses a
    dense AO response workspace, so its memory budget is checked before
    materializing sparse matrices. Failure of the projector/Fock match is
    reported rather than silently switching Hamiltonians or density solvers.
    """
    from .calculator import _dense_route_memory_budget_bytes, _integral_route_memory_bytes
    from .external_dense_scf import prepare_native_dense_scf_function
    from .scc import solve_generalized_symmetric, spin_fermi_occupations
    from .spin_polarized import SpinPolarizedGFN2Result

    size = result.overlap.size
    if (
        _integral_route_memory_bytes(size, 0)[0] + 256 * size**2
        > _dense_route_memory_budget_bytes()
    ):
        raise MemoryError("full analytic spin Hessian AO response exceeds the memory budget")
    overlap = result.overlap.to_dense()
    spectra, coefficients, occupations, densities = [], [], [], []
    for sparse_density, sparse_fock in (
        (result.density_alpha, result.fock_alpha),
        (result.density_beta, result.fock_beta),
    ):
        density = sparse_density.to_dense()
        count = int(round(np.sum(density * overlap)))
        energies, orbitals = solve_generalized_symmetric(sparse_fock.to_dense(), overlap)
        occupied = spin_fermi_occupations(
            energies,
            count,
            multiplicity=count + 1,
            temperature_kelvin=calculator.base.temperature_kelvin,
        )[0]
        canonical = (orbitals * occupied) @ orbitals.T
        spectra.append(energies)
        coefficients.append(orbitals)
        occupations.append(occupied)
        densities.append(canonical)
        if np.max(abs(canonical - density), initial=0.0) > 1.0e-7:
            raise ValueError(
                "sparse spin projector does not certify in the analytic response metric"
            )
    _, _, _, partition, functional = prepare_native_dense_scf_function(
        calculator.base, xyz, complete_energy=True
    )
    total, difference = densities[0] + densities[1], densities[0] - densities[1]
    shell = np.asarray(partition.orbital_shell)
    m = np.zeros(partition.nshells)
    np.add.at(m, shell, np.sum(difference * overlap, axis=1))
    from .spin_profile import SpinCouplingModel

    potential = spin_energy_and_potential(m, SpinCouplingModel(calculator, xyz, partition).blocks)[
        1
    ][shell]
    spin = 0.5 * (potential[:, None] + potential[None, :]) * overlap
    common = functional(total)[0]
    error = max(
        float(np.max(abs(common + spin - result.fock_alpha.to_dense()), initial=0.0)),
        float(np.max(abs(common - spin - result.fock_beta.to_dense()), initial=0.0)),
    )
    if error > 1.0e-7:
        raise ValueError(
            "sparse spin Fock does not certify against the analytic response functional"
        )
    return SpinPolarizedGFN2Result(
        result.energy_hartree,
        result.charges_electron,
        result.bond_orders,
        result.spin_populations,
        densities[0],
        densities[1],
        spectra[0],
        spectra[1],
        occupations[0],
        occupations[1],
        coefficients[0],
        coefficients[1],
        result.iterations,
        result.density_residual,
        result.energy_residual_hartree,
        result.spin_energy_hartree,
        result.spin_parameter_sha256,
        gradient_computed=result.gradient_computed,
        gradient=result.gradient,
    ), error

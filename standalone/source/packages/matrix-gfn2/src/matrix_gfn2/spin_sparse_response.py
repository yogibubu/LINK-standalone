"""Analytic spin CPSCF in sparse AO density matrices, without canonical orbitals.

Canonical density-matrix perturbation: differentiated SP2 at zero temperature
and recursive rational Fermi expansion at finite temperature. AO matrices stay
CSR/pair packed. Sparse fill and streamed factor solves are explicitly budgeted;
no claim of linear scaling is made when physical density matrices lose locality.
"""

from types import SimpleNamespace
import numpy as np
from scipy import sparse
from scipy.optimize import brentq
from scipy.special import expit
from scipy.sparse.linalg import splu

from .calculator import ANGSTROM_TO_BOHR, _dense_route_memory_budget_bytes
from .localized_solver import SparseSymmetricMatrix
from .scc import BOLTZMANN_HARTREE_PER_KELVIN
from .sf_tda_gradient import _matrix_free_gmres
from .spin_polarized import spin_energy_and_potential


def csr(matrix):
    off = matrix.rows != matrix.columns
    return sparse.coo_matrix(
        (
            np.r_[matrix.values, matrix.values[off]],
            (np.r_[matrix.rows, matrix.columns[off]], np.r_[matrix.columns, matrix.rows[off]]),
        ),
        shape=matrix.shape,
    ).tocsr()


def packed(matrix):
    lower = sparse.tril(0.5 * (matrix + matrix.T), format="csr")
    lower.eliminate_zeros()
    lower.sort_indices()
    upper = lower.tocoo()
    return SparseSymmetricMatrix(matrix.shape[0], upper.row, upper.col, upper.data)


def maximum(matrix):
    return float(np.max(abs(matrix.data), initial=0.0))


def sym(matrix):
    return (0.5 * (matrix + matrix.T)).tocsr()


def check_memory(*matrices, multiplier=1):
    required = multiplier * sum(
        m.data.nbytes + m.indices.nbytes + m.indptr.nbytes for m in matrices
    )
    if required > _dense_route_memory_budget_bytes():
        raise MemoryError("sparse spin response fill exceeds configured memory budget")


def streamed_solve(factor, right):
    """Solve sparse matrix RHS in at most eight dense columns, never an AO array."""
    n = right.shape[0]
    check_memory(right, multiplier=8)
    blocks = []
    for start in range(0, n, min(8, max(1, n // 2))):
        end = min(start + min(8, max(1, n // 2)), n)
        # Construct only an n x block RHS; even the small n=1 case is scalar.
        block = np.zeros((n, end - start))
        coo = right[:, start:end].tocoo()
        block[coo.row, coo.col] = coo.data
        solved = factor.solve(block)
        blocks.append(sparse.csr_matrix(solved))
    return sparse.hstack(blocks, format="csr")


class SparseOccupationDerivative:
    """Prepare and differentiate a fixed-count projector/Fermi matrix function."""

    def __init__(self, hamiltonian, count, temperature_kelvin, spectrum=None):
        self.h = sym(hamiltonian)
        n = self.h.shape[0]
        identity = sparse.eye(n, format="csr")
        self.identity = identity
        self.count = count
        self.temperature = temperature_kelvin
        self.steps = []
        self.initial_scale = 0.0
        if count in (0, n):
            self.density = identity * float(count == n)
            self.chemical_response = identity * 0.0
            return
        radius = np.asarray(abs(self.h).sum(axis=1)).ravel() - abs(self.h.diagonal())
        lower = float(np.min(self.h.diagonal() - radius)) - 1.0e-8
        upper = float(np.max(self.h.diagonal() + radius)) + 1.0e-8
        if temperature_kelvin == 0.0:
            self.initial_scale = -1 / (upper - lower)
            current = (upper * identity - self.h) / (upper - lower)
            for _ in range(300):
                square = current @ current
                branch = float(current.diagonal().sum()) > count
                self.steps.append((current, branch, None))
                current = square if branch else 2 * current - square
                current = sym(current)
                check_memory(current, *[s[0] for s in self.steps], multiplier=3)
                if (
                    maximum(current @ current - current) < 1.0e-12
                    and abs(current.diagonal().sum() - count) < 1.0e-9
                ):
                    break
            else:
                raise RuntimeError("sparse response projector has unresolved zero-temperature gap")
            self.density = current
            self.chemical_response = identity * 0.0
        else:
            if spectrum is None:
                raise ValueError(
                    "finite-temperature sparse response requires a certified SCF spectrum"
                )
            thermal = BOLTZMANN_HARTREE_PER_KELVIN * temperature_kelvin
            energies = np.asarray(spectrum["energies"])
            mu = brentq(
                lambda value: expit((value - energies) / thermal).sum() - count,
                lower - 100 * thermal,
                upper + 100 * thermal,
                xtol=1.0e-14,
            )
            # Logistic doubling error is O((beta*width/2**m)**2). This budget
            # gives <1e-12 scalar error before fixed-state certification below.
            repetitions = max(24, int(np.ceil(np.log2(max((upper - lower) / thermal, 1.0)))) + 12)
            if repetitions > 60:
                raise ValueError(
                    "finite-temperature sparse Fermi response requires too many recursions"
                )
            self.initial_scale = -1 / (thermal * 2.0 ** (repetitions + 2))
            current = 0.5 * identity + self.initial_scale * (self.h - mu * identity)
            for _ in range(repetitions):
                square = current @ current
                denominator = sym(2 * square - 2 * current + identity)
                check_memory(current, denominator, *[s[0] for s in self.steps], multiplier=3)
                factor = splu(denominator.tocsc())
                factor_bytes = sum(
                    x.data.nbytes + x.indices.nbytes + x.indptr.nbytes for x in (factor.L, factor.U)
                )
                if factor_bytes * repetitions > _dense_route_memory_budget_bytes():
                    raise MemoryError("sparse Fermi factor fill exceeds memory budget")
                following = sym(streamed_solve(factor, square))
                self.steps.append((current, following, factor))
                current = following
            self.density = current
            self.chemical_response = self._frechet(-identity)
        if abs(float(self.density.diagonal().sum()) - count) > 1.0e-7:
            raise RuntimeError("sparse occupation response does not conserve channel count")

    def _frechet(self, perturbation):
        tangent = self.initial_scale * perturbation
        for current, following, factor in self.steps:
            square_tangent = current @ tangent + tangent @ current
            if factor is None:
                tangent = square_tangent if following else 2 * tangent - square_tangent
            else:
                denominator_tangent = 2 * square_tangent - 2 * tangent
                tangent = streamed_solve(factor, square_tangent - denominator_tangent @ following)
            tangent = sym(tangent)
            check_memory(tangent, multiplier=12)
        return tangent

    def apply(self, perturbation):
        tangent = self._frechet(perturbation)
        if self.temperature == 0.0:
            p = self.density
            tangent = p @ tangent + tangent @ p - 2 * p @ tangent @ p
        trace = float(self.chemical_response.diagonal().sum())
        if trace > 1.0e-20:
            tangent = tangent - (float(tangent.diagonal().sum()) / trace) * self.chemical_response
        elif abs(float(tangent.diagonal().sum())) > 1.0e-8:
            raise RuntimeError("sparse fixed-count response has an uncertified chemical potential")
        return sym(tangent)


class SparseSpinHessianOperator:
    """Sparse matrix-function spin response and resident analytic nuclear HVP."""

    response_solver = "sparse-AO-canonical-density-matrix-CPSCF"

    def __init__(self, calculator, xyz, result):
        from .spin_sparse import evaluate_sparse_spin

        self.calculator, self.base = calculator, calculator.base
        self.xyz = np.asarray(xyz, float)
        self.original_solver = result.density_solver
        self.canonicalization_error = 0.0
        if not self.original_solver.startswith("unrestricted-sparse-"):
            raise ValueError("sparse response requires a sparse stationary reference")
        # Rebuild geometry owners from the persisted stationary projectors,
        # without electronic iterations or canonicalizing the sparse reference.
        previous = calculator._resume_state
        calculator._resume_state = dict(
            result=result,
            projectors=[result.projector_alpha, result.projector_beta],
            stationary=True,
            iteration=result.iterations,
        )
        calculator._effective_spin_density_solver = self.original_solver.removeprefix(
            "unrestricted-"
        )
        try:
            evaluate_sparse_spin(
                calculator, self.xyz, compute_gradient=False, compute_bond_orders=False
            )
        finally:
            calculator._resume_state = previous
        self.context = calculator._sparse_response_context
        self.model = self.context["sparse_model"]
        self.base._active_native_context = self.model.native_integral_context
        self.base._active_native_context.configure_core(
            self.base._orbital_metadata,
            self.base.atomic_numbers,
            self.base._atom_parameters,
            self.base._orbital_parameters,
        )
        self.x = csr(self.model.orthogonalizer)
        self.inverse = self.x @ self.x
        self.overlap = csr(self.model.overlap)
        self.densities = [csr(result.density_alpha), csr(result.density_beta)]
        self.focks = [csr(result.fock_alpha), csr(result.fock_beta)]
        self.hamiltonians = [sym(self.x @ f @ self.x) for f in self.focks]
        self.partition = self.model.partition
        self.shell = np.asarray(self.partition.orbital_shell)
        from .spin_profile import SpinCouplingModel

        self.spin_model = SpinCouplingModel(calculator, xyz, self.partition)
        self.blocks = self.spin_model.blocks
        self.difference = self.densities[0] - self.densities[1]
        self.potential = self.coupling(self.shells(self.difference, self.overlap))
        self.occupation = []
        for channel, h in enumerate(self.hamiltonians):
            count = int(round((self.densities[channel] @ self.overlap).diagonal().sum()))
            spectrum = None if result.channel_spectra is None else result.channel_spectra[channel]
            derivative = SparseOccupationDerivative(
                h, count, self.base.temperature_kelvin, spectrum
            )
            reconstructed = self.x @ derivative.density @ self.x
            error = maximum(reconstructed - self.densities[channel])
            if error > 1.0e-7:
                raise ValueError(f"sparse matrix-function reference mismatch: {error:.3e}")
            self.canonicalization_error = max(self.canonicalization_error, error)
            self.occupation.append(derivative)
        weighted = sum(
            (self.inverse @ f @ d + d @ f @ self.inverse) * 0.5
            for f, d in zip(self.focks, self.densities, strict=True)
        )
        self.context["reference_weighted_density_override"] = packed(
            weighted - self.ao_product(self.potential, self.difference)
        )
        self.state = SimpleNamespace(
            atomic_numbers=self.base.atomic_numbers,
            coordinates_bohr=self.xyz * ANGSTROM_TO_BOHR,
            nao=len(self.shell),
        )
        # Only integral-supported AO response entries affect the nonlinear
        # functional. Solve GMRES in that sparse pair space, then reconstruct
        # the complete sparse density response by the matrix-function action.
        self.rows, self.cols = self.model.domains.allowed_pair_arrays()
        if 16 * len(self.rows) * 201 > _dense_route_memory_budget_bytes():
            raise MemoryError("sparse spin Krylov workspace exceeds memory budget")

    def shells(self, density, metric):
        values = np.asarray(density.multiply(metric).sum(axis=1)).ravel()
        result = np.zeros(self.partition.nshells)
        np.add.at(result, self.shell, values)
        return result

    def coupling(self, magnetization):
        return spin_energy_and_potential(magnetization, self.blocks)[1]

    def ao_product(self, potential, matrix):
        coo = matrix.tocoo()
        v = potential[self.shell]
        return sparse.coo_matrix(
            (0.5 * (v[coo.row] + v[coo.col]) * coo.data, (coo.row, coo.col)), shape=matrix.shape
        ).tocsr()

    def kernel(self, densities):
        common = csr(self.context["sparse_kernel"](packed(densities[0] + densities[1])))
        spin = self.ao_product(
            self.coupling(self.shells(densities[0] - densities[1], self.overlap)), self.overlap
        )
        return [common + spin, common - spin]

    def independent_response(self, focks, ds):
        densities, weights = [], []
        for f, d, h, derivative, df in zip(
            self.focks, self.densities, self.hamiltonians, self.occupation, focks, strict=True
        ):
            perturbation = (
                self.x @ (df - 0.5 * (ds @ self.inverse @ f + f @ self.inverse @ ds)) @ self.x
            )
            dp = derivative.apply(sym(perturbation))
            density = self.x @ dp @ self.x - 0.5 * (self.inverse @ ds @ d + d @ ds @ self.inverse)
            weighted = self.x @ sym(h @ derivative.density) @ self.x
            dw = sym(perturbation @ derivative.density + h @ dp)
            dw = self.x @ dw @ self.x - 0.5 * (
                self.inverse @ ds @ weighted + weighted @ ds @ self.inverse
            )
            densities.append(sym(density))
            weights.append(sym(dw))
        return densities, weights

    def pack(self, matrices):
        return np.concatenate([np.asarray(m[self.rows, self.cols]).ravel() for m in matrices])

    def unpack(self, vector):
        arrays = vector.reshape(2, len(self.rows))
        return [
            csr(SparseSymmetricMatrix(len(self.shell), self.rows, self.cols, values))
            for values in arrays
        ]

    def metric_vjp(self, weight):
        zero = SparseSymmetricMatrix(
            len(self.shell), np.empty(0, int), np.empty(0, int), np.empty(0)
        )
        return self.base.density_response_coordinate_vjp(
            self.state, zero, packed(-weight), _context=self.context
        )

    def apply(self, direction_bohr):
        from .spin_hessian import SpinHessianVectorProduct

        direction = np.asarray(direction_bohr, float)
        if direction.shape != self.xyz.shape or not np.isfinite(direction).all():
            raise ValueError("spin HVP direction must be finite natoms x 3")
        ds, df = self.base._ground_state_directional_derivative_matrices_sparse(
            self.state, direction, context=self.context
        )
        ds, df = csr(ds), csr(df)
        metric_spin = self.shells(self.difference, ds)
        magnetization = self.shells(self.difference, self.overlap)
        profile_potential = self.spin_model.explicit_potential_direction(magnetization, direction)
        spin_df = self.ao_product(
            self.coupling(metric_spin) + profile_potential, self.overlap
        ) + self.ao_product(self.potential, ds)
        focks = [df + spin_df, df - spin_df]
        zero = sparse.csr_matrix(ds.shape)
        rhs = self.pack(self.independent_response(focks, ds)[0])

        def action(vector):
            return vector - self.pack(
                self.independent_response(self.kernel(self.unpack(vector)), zero)[0]
            )

        solution, _, iterations = _matrix_free_gmres(
            action, rhs, tolerance=1.0e-12, maximum_iterations=min(200, len(rhs))
        )
        residual = float(np.linalg.norm(action(solution) - rhs))
        if residual > 1.0e-9:
            raise RuntimeError(
                f"sparse spin CPSCF failed after {iterations} iterations; residual={residual:.3e}"
            )
        induced = self.kernel(self.unpack(solution))
        dp, dw = self.independent_response([a + b for a, b in zip(focks, induced, strict=True)], ds)
        # Validate the physical equation, not only the packed Krylov system.
        physical = self.pack(dp)
        if np.linalg.norm(physical - solution) > 1.0e-9:
            raise RuntimeError("sparse spin physical density response is uncertified")
        explicit = self.base.ground_state_explicit_pair_hvp(
            self.state, direction, _context=self.context
        ).total.copy()
        explicit += self.metric_vjp(
            self.ao_product(self.coupling(metric_spin) + profile_potential, self.difference)
        )
        explicit += self.spin_model.explicit_nuclear_hvp(magnetization, metric_spin, direction)
        response = self.base.density_response_coordinate_vjp(
            self.state, packed(dp[0] + dp[1]), packed(dw[0] + dw[1]), _context=self.context
        )
        dspin = dp[0] - dp[1]
        response += self.metric_vjp(
            self.ao_product(self.potential, dspin)
            + self.ao_product(self.coupling(self.shells(dspin, self.overlap)), self.difference)
        )
        response += self.spin_model.density_nuclear_vjp(
            magnetization, self.shells(dspin, self.overlap)
        )
        return SpinHessianVectorProduct(explicit + response, explicit, response, residual)

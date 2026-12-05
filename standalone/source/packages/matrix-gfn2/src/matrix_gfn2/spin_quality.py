"""Electronic diagnostics: convergence, fractional occupations and local stability."""

import numpy as np

from matrix_qm.xtb_population import scf_convergence_diagnostics

from .scc import BOLTZMANN_HARTREE_PER_KELVIN


def electronic_quality(result, temperature_kelvin):
    spin = np.asarray(result.spin_populations)
    absolute = float(abs(spin).sum())
    norm2 = float(spin @ spin)
    spectra = getattr(result, "channel_spectra", None)
    if spectra is None and hasattr(result, "alpha_occupations"):
        spectra = [
            dict(energies=e, occupations=f, omitted_occupation_bound=0.0)
            for e, f in (
                (result.orbital_energies_alpha, result.alpha_occupations),
                (result.orbital_energies_beta, result.beta_occupations),
            )
        ]
    channels = []
    for spectrum in spectra or []:
        energies, f = np.asarray(spectrum["energies"]), np.asarray(spectrum["occupations"])
        occupied, virtual = energies[f > 0.5], energies[f <= 0.5]
        gap = float(virtual.min() - occupied.max()) if len(occupied) and len(virtual) else None
        channels.append(
            dict(
                electron_count=float(f.sum()),
                frontier_gap_hartree=gap,
                fractional_orbitals=int(np.count_nonzero((f > 1.0e-8) & (f < 1 - 1.0e-8))),
                omitted_occupation_bound=float(spectrum["omitted_occupation_bound"]),
            )
        )
    quality = dict(
        schema="matrix.spin.quality.v1",
        temperature_kelvin=float(temperature_kelvin),
        energy_kind="Mermin_free_energy" if temperature_kelvin > 0 else "electronic_energy",
        density_residual=float(result.density_residual),
        energy_residual_hartree=float(result.energy_residual_hartree),
        net_spin_population=float(spin.sum()),
        absolute_spin_population=absolute,
        spin_participation_atoms=absolute**2 / norm2 if norm2 > 1.0e-24 else 0.0,
        channels=channels,
        stability=dict(status="not_checked", sector="collinear_fixed_Nalpha_Nbeta"),
    )
    quality["scf_convergence"] = scf_convergence_diagnostics(
        result.density_solver, quality, getattr(result, "orbital_gradient_maximum_hartree", None)
    )
    return quality


def collinear_stability(calculator, xyz, result, *, tolerance=1.0e-8, return_mode=False):
    """Lowest fixed-count Mermin curvature in the two-channel AO tangent space.

    Orbital rotations and finite-temperature diagonal occupation variations
    are included. This tests a local collinear minimum within fixed channel
    counts, not spin-flip stability or the global multiplicity ordering.
    """
    from .spin_hessian import SpinHessianOperator

    operator = SpinHessianOperator(calculator, xyz, result)
    if result.density_solver == "unrestricted-orbital-minimization":
        from .spin_orbital_solver import integer_orbital_stability

        return integer_orbital_stability(
            operator.result, operator.kernel, tolerance=tolerance, return_mode=return_mode
        )
    return fixed_count_spin_stability(
        operator.result,
        operator.kernel,
        calculator.base.temperature_kelvin,
        tolerance=tolerance,
        return_mode=return_mode,
        canonicalization_error=operator.canonicalization_error,
    )


def fixed_count_spin_stability(
    state,
    kernel,
    temperature_kelvin,
    *,
    tolerance=1.0e-8,
    return_mode=False,
    canonicalization_error=0.0,
    kinetic_preconditioner=False,
    eigen_tolerance=1.0e-10,
    maximum_eigen_iterations=None,
    restricted_singlet=False,
):
    """Shared fixed-count Mermin stability for any two-channel Fock Jacobian.

    The state supplies separate canonical orbitals, energies and occupations;
    the executor supplies its actual analytic density-to-Fock Jacobian. This
    keeps fractional-occupation stability independent of a particular backend.
    """
    from scipy.linalg import null_space
    from scipy.sparse.linalg import LinearOperator, eigsh, ArpackNoConvergence

    if restricted_singlet:
        for left, right in (
            (state.coefficients_alpha, state.coefficients_beta),
            (state.orbital_energies_alpha, state.orbital_energies_beta),
            (state.alpha_occupations, state.beta_occupations),
        ):
            if np.shape(left) != np.shape(right) or not np.allclose(left, right, atol=1e-12, rtol=0):
                raise ValueError("restricted singlet requires identical spin channels")
    sector = "restricted-singlet" if restricted_singlet else "collinear_fixed_Nalpha_Nbeta"
    thermal = BOLTZMANN_HARTREE_PER_KELVIN * temperature_kelvin
    channels = []
    total_dimension = 0
    for energies, f, c in (
        (state.orbital_energies_alpha, state.alpha_occupations, state.coefficients_alpha),
        (state.orbital_energies_beta, state.beta_occupations, state.coefficients_beta),
    ):
        gaps = energies[:, None] - energies[None, :]
        differences = f[:, None] - f[None, :]
        fp = -f * (1 - f) / thermal if thermal > 0 else np.zeros_like(f)
        chi = np.divide(differences, gaps, out=np.zeros_like(gaps), where=abs(gaps) >= 1.0e-10)
        near = abs(gaps) < 1.0e-10
        chi[near] = np.broadcast_to(0.5 * (fp[:, None] + fp[None, :]), gaps.shape)[near]
        if thermal == 0 and np.any(near & (abs(differences) > 1.0e-10)):
            return dict(
                status="inconclusive",
                reason="unresolved zero-temperature degeneracy",
                sector=sector,
            )
        rows, cols = np.where(np.triu(chi < -1.0e-10, 1))
        active = np.flatnonzero(fp < -1.0e-10)
        q = null_space(np.ones((1, len(active)))) if len(active) > 1 else np.empty((len(active), 0))
        dimension = len(rows) + q.shape[1]
        channels.append((rows, cols, -1 / chi[rows, cols], active, q, fp, c, dimension))
        total_dimension += dimension
    if total_dimension == 0:
        return dict(
            status="stable",
            lowest_curvature_hartree=None,
            residual=0.0,
            tangent_dimension=0,
            sector=sector,
        )

    def action(vector):
        densities, kinetic = [], []
        offset = 0
        for rows, cols, stiffness, active, q, fp, c, dim in channels:
            values = vector[offset : offset + dim]
            offset += dim
            matrix = np.zeros((len(c), len(c)))
            nr = len(rows)
            matrix[rows, cols] = values[:nr] / np.sqrt(2.0)
            matrix[cols, rows] = matrix[rows, cols]
            diagonal = q @ values[nr:]
            matrix[active, active] = diagonal
            densities.append(c @ matrix @ c.T)
            kinetic.append(
                np.concatenate((stiffness * values[:nr], q.T @ (-diagonal / fp[active])))
            )
        focks = kernel(np.array(densities))
        output = []
        for channel, fock, diagonal in zip(channels, focks, kinetic, strict=True):
            rows, cols, _, active, q, _, c, _ = channel
            mo = c.T @ fock @ c
            output.append(
                diagonal
                + np.concatenate((np.sqrt(2.0) * mo[rows, cols], q.T @ np.diag(mo)[active]))
            )
        return np.concatenate(output)

    physical_action = action
    if kinetic_preconditioner:
        transforms = []
        for rows, cols, stiffness, active, q, fp, c, dim in channels:
            if q.shape[1]:
                metric = q.T @ ((-1 / fp[active])[:, None] * q)
                e, v = np.linalg.eigh(metric)
                inverse = (v / np.sqrt(e)) @ v.T
            else:
                inverse = np.empty((0, 0))
            transforms.append((1 / np.sqrt(stiffness), inverse, dim))

        def precondition(vector):
            result = []
            offset = 0
            for scaling, inverse, dim in transforms:
                block = vector[offset : offset + dim]
                offset += dim
                result.append(
                    np.r_[scaling * block[: len(scaling)], inverse @ block[len(scaling) :]]
                )
            return np.concatenate(result)

        def action(vector):
            return precondition(physical_action(precondition(vector)))

    if restricted_singlet:
        total_dimension //= 2
        full_action = action

        def expand(vector):
            return np.concatenate((vector, vector)) / np.sqrt(2.0)

        def action(vector):
            result = full_action(expand(vector))
            return (result[:total_dimension] + result[total_dimension:]) / np.sqrt(2.0)

    try:
        if total_dimension == 1:
            value, vector = float(action(np.ones(1))[0]), np.ones(1)
        else:
            linear = LinearOperator((total_dimension, total_dimension), matvec=action, dtype=float)
            eigenvalues, vectors = eigsh(
                linear,
                k=1,
                which="SA",
                tol=eigen_tolerance,
                maxiter=(
                    max(200, 10 * total_dimension)
                    if maximum_eigen_iterations is None
                    else maximum_eigen_iterations
                ),
                ncv=min(total_dimension, 12) if kinetic_preconditioner else None,
                v0=np.sin(np.arange(total_dimension) + 1.0),
            )
            value, vector = float(eigenvalues[0]), vectors[:, 0]
        residual = float(np.linalg.norm(action(vector) - value * vector))
    except ArpackNoConvergence:
        return dict(
            status="inconclusive",
            reason="stability eigensolver did not converge",
            sector=sector,
        )
    status = (
        "unstable"
        if value + residual < -tolerance
        else ("stable" if value - residual > tolerance else "inconclusive")
    )
    report = dict(
        status=status,
        lowest_curvature_hartree=value,
        residual=residual,
        tangent_dimension=total_dimension,
        sector=sector,
        occupation_derivative_cutoff=1.0e-10,
        canonicalization_error=canonicalization_error,
    )

    if restricted_singlet:
        vector = expand(vector)
    if kinetic_preconditioner:
        report["lowest_preconditioned_curvature"] = report.pop("lowest_curvature_hartree")
        report["preconditioned_eigenpair_residual"] = report.pop("residual")
        report["stability_metric"] = "noninteracting-Mermin-congruence"
        vector = precondition(vector)
        report["mode_curvature_hartree"] = float(
            vector @ physical_action(vector) / (vector @ vector)
        )
    if not return_mode:
        return report

    def seed(amplitude):
        from scipy.linalg import expm

        densities = []
        offset = 0
        for channel, occupied in zip(
            channels, (state.alpha_occupations, state.beta_occupations), strict=True
        ):
            rows, cols, _, active, q, _, c, dim = channel
            values = vector[offset : offset + dim]
            offset += dim
            generator = np.zeros((len(c), len(c)))
            difference = occupied[cols] - occupied[rows]
            generator[rows, cols] = np.divide(
                values[: len(rows)] / np.sqrt(2.0),
                difference,
                out=np.zeros(len(rows)),
                where=abs(difference) > 1.0e-12,
            )
            generator[cols, rows] = -generator[rows, cols]
            norm = max(1.0, float(np.linalg.norm(generator)))
            rotated = c @ expm(amplitude * generator / norm)
            f = occupied.copy()
            diagonal = q @ values[len(rows) :]
            if len(diagonal):
                step = amplitude
                change = step * diagonal
                limits = np.ones(len(active))
                np.divide(1 - f[active], change, out=limits, where=change > 0)
                np.divide(-f[active], change, out=limits, where=change < 0)
                f[active] += min(1.0, 0.8 * float(limits.min(initial=1.0))) * change
            degenerate = abs(difference) <= 1.0e-12
            if np.any(degenerate):
                # At finite temperature an equal-occupation degenerate block
                # can polarize by changing its density eigenvalues. A pure
                # orbital rotation would leave that block unchanged.
                from scipy.optimize import brentq

                seed_matrix = np.diag(f)
                r, k = rows[degenerate], cols[degenerate]
                seed_matrix[r, k] += amplitude * values[: len(rows)][degenerate] / np.sqrt(2.0)
                seed_matrix[k, r] = seed_matrix[r, k]
                eigenvalues, eigenvectors = np.linalg.eigh(seed_matrix)
                number = float(occupied.sum())
                shift = brentq(
                    lambda x: np.clip(eigenvalues + x, 0.0, 1.0).sum() - number, -2.0, 2.0
                )
                f = np.clip(eigenvalues + shift, 0.0, 1.0)
                rotated = rotated @ eigenvectors
            densities.append((rotated * f) @ rotated.T)
        return tuple(densities)

    return report, seed

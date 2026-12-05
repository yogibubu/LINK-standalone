"""Bounded SCF recovery and metric-preserving guesses for geometry sequences."""

from hashlib import sha256
import numpy as np


class SpinSCFConvergenceError(RuntimeError):
    """Only iteration exhaustion may invoke the declared SCF recovery budget."""


def run_scf(calculator, xyz, kwargs, *, recover_scf=False):
    """Try the requested Hamiltonian first; accept only its target temperature."""
    attempts = []
    calculator._runtime_scf_control = (
        dict(mixer="orbital-minimization")
        if calculator.base.temperature_kelvin == 0
        and (calculator._resume_state or {}).get("orbital_optimizer")
        else dict(mixer="linear", damping=0.35)
        if getattr(calculator, "_instability_seed", False)
        else {}
    )
    try:
        result = calculator._evaluate(xyz, **kwargs)
        return result, attempts
    except SpinSCFConvergenceError as error:
        if not recover_scf:
            raise
        attempts.append(dict(strategy="original", converged=False, error=str(error)))
    target_temperature = calculator.base.temperature_kelvin
    state = calculator._last_scf_state
    if target_temperature == 0 and isinstance(state.get("density"), np.ndarray):
        calculator._resume_state = dict(state, stationary=False)
        calculator._runtime_scf_control = dict(mixer="orbital-minimization")
        try:
            result = calculator._evaluate(
                xyz, **{k: v for k, v in kwargs.items() if k != "initial_density_matrices"}
            )
            attempts.append(dict(strategy="orbital-minimization", converged=True,
                                 temperature_kelvin=0.0,
                                 diagnostics=calculator.last_scf_diagnostics))
            return result, attempts
        except SpinSCFConvergenceError as error:
            attempts.append(dict(strategy="orbital-minimization", converged=False, error=str(error)))
        finally:
            calculator._runtime_scf_control = {}
    for strategy in ("linear-damping", "annealed-diis"):
        state = calculator._last_scf_state
        if strategy == "annealed-diis":
            options = dict(calculator._checkpoint_options)
            options["temperature_kelvin"] = max(1200.0, 4 * target_temperature)
            options["maximum_scf_iterations"] = min(16, calculator.base.maximum_scf_iterations)
            warm = type(calculator)(
                calculator.base.atoms,
                charge=calculator.base.charge,
                multiplicity=calculator.base.multiplicity,
                **options,
            )
            warm._resume_state = dict(
                state,
                stationary=False,
                iteration=0,
                diis_focks=[],
                diis_errors=[],
                diis_residuals=[],
            )
            warm._runtime_scf_control = dict(mixer="linear", damping=0.25)
            try:
                warm._evaluate(xyz, compute_gradient=False, compute_bond_orders=False)
                state = warm._last_scf_state
            except SpinSCFConvergenceError:
                state = warm._last_scf_state
            attempts.append(
                dict(
                    strategy="annealing_seed",
                    temperature_kelvin=options["temperature_kelvin"],
                    accepted_as_result=False,
                    maximum_iterations=options["maximum_scf_iterations"],
                )
            )
        calculator._resume_state = dict(
            state,
            stationary=False,
            diis_focks=[],
            diis_errors=[],
            diis_residuals=[],
            previous_energy=None,
        )
        # Sparse SCF uses +inf rather than None for an absent previous energy.
        calculator._resume_state.pop("previous_energy", None)
        calculator._runtime_scf_control = dict(
            mixer="linear" if strategy == "linear-damping" else "diis",
            damping=0.2 if strategy == "linear-damping" else 0.5,
        )
        try:
            result = calculator._evaluate(
                xyz, **{k: v for k, v in kwargs.items() if k != "initial_density_matrices"}
            )
            attempts.append(
                dict(strategy=strategy, converged=True, temperature_kelvin=target_temperature)
            )
            return result, attempts
        except SpinSCFConvergenceError as error:
            attempts.append(
                dict(
                    strategy=strategy,
                    converged=False,
                    temperature_kelvin=target_temperature,
                    error=str(error),
                )
            )
        finally:
            calculator._runtime_scf_control = {}
    raise SpinSCFConvergenceError("bounded spin SCF recovery exhausted: " + repr(attempts))


def transport_dense_guess(calculator, xyz, overlap, counts):
    reference = calculator._geometry_reference
    if reference is None:
        return None
    previous_xyz, densities, old_overlap = reference
    if not eligible_geometry(previous_xyz, xyz):
        return None

    def power(matrix, exponent):
        values, vectors = np.linalg.eigh(matrix)
        if values.min() <= 1.0e-10:
            raise ValueError("spin density transport encountered a singular AO metric")
        return (vectors * values**exponent) @ vectors.T

    old_root, new_inverse = power(old_overlap, 0.5), power(overlap, -0.5)
    mapping = new_inverse @ old_root
    transported = np.array([mapping @ d @ mapping.T for d in densities])
    if not np.allclose(np.einsum("sij,ij->s", transported, overlap), counts, atol=1.0e-8):
        raise ValueError("transported spin densities do not conserve channel populations")
    calculator._transported_seed = transported
    calculator._seed_transport_report = dict(
        method="indexed-AO-Lowdin-metric-transport",
        maximum_displacement_angstrom=float(np.max(np.linalg.norm(xyz - previous_xyz, axis=1))),
        source_geometry_sha256=sha256(previous_xyz.tobytes()).hexdigest(),
        properties_reused=False,
        channel_counts=list(counts),
    )
    return transported


def eligible_geometry(previous, current):
    # This is a guess in the same indexed atom/AO gauge, not a transfer of
    # observables or a global rotation/permutation correspondence algorithm.
    return (
        previous.shape == current.shape
        and not np.array_equal(previous, current)
        and (float(np.max(np.linalg.norm(previous - current, axis=1))) <= 0.3)
    )


def remember_geometry(calculator, xyz, result):
    if result.density_solver.startswith("unrestricted-sparse-"):
        calculator._geometry_reference_sparse = (
            xyz.copy(),
            [result.projector_alpha, result.projector_beta],
        )
    elif calculator._last_dense_overlap is not None:
        calculator._geometry_reference = (
            xyz.copy(),
            np.array([result.density_alpha, result.density_beta]),
            calculator._last_dense_overlap.copy(),
        )


def transport_sparse_guess(calculator, xyz):
    reference = calculator._geometry_reference_sparse
    if reference is None or not eligible_geometry(reference[0], xyz):
        return None
    calculator._transported_seed = reference[1]
    calculator._seed_transport_report = dict(
        method="indexed-AO-orthogonal-projector-transport",
        maximum_displacement_angstrom=float(np.max(np.linalg.norm(xyz - reference[0], axis=1))),
        source_geometry_sha256=sha256(reference[0].tobytes()).hexdigest(),
        properties_reused=False,
    )
    return reference[1]


def qualify_transport(calculator, result):
    if calculator._seed_transport_report is None:
        return
    seed = calculator._transported_seed
    scores = []
    if result.density_solver.startswith("unrestricted-sparse-"):
        for previous, current in zip(
            seed, (result.projector_alpha, result.projector_beta), strict=True
        ):
            denominator = np.sqrt(
                previous.frobenius_inner(previous) * current.frobenius_inner(current)
            )
            scores.append(
                float(previous.frobenius_inner(current) / denominator)
                if denominator > 1.0e-20
                else 1.0
            )
    else:
        overlap = calculator._last_dense_overlap
        for previous, current in zip(
            seed, (result.density_alpha, result.density_beta), strict=True
        ):
            a, b = previous @ overlap, current @ overlap
            denominator = np.sqrt(np.trace(a @ a) * np.trace(b @ b))
            scores.append(float(np.trace(a @ b) / denominator) if denominator > 1.0e-20 else 1.0)
    calculator._seed_transport_report["density_overlap_by_channel"] = scores
    calculator._seed_transport_report["continuity"] = (
        "retained" if min(scores) >= 0.7 else "ambiguous"
    )
    calculator._seed_transport_report["continuity_threshold"] = 0.7

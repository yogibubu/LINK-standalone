"""Bounded zero-temperature orbital minimization of the resident spin energy.

This changes the nonlinear solver, never the Hamiltonian. Anti-symmetric
orbital exponentials preserve AO-metric orthogonality, integer occupations
and channel electron counts. The exact exponential Frechet derivative avoids
an approximate rotation gradient away from the origin of a chart.
"""

import numpy as np


class SpinOrbitalObjective:
    def __init__(self, state, overlap, counts, density):
        from scipy.linalg import eigh

        self.state, self.overlap, self.counts = state, overlap, tuple(counts)
        self.frames = tuple(eigh(d, overlap, type=2)[1][:, ::-1] for d in density)
        self.shapes = tuple((len(overlap) - n, n) for n in counts)
        self.sizes = tuple(a * b for a, b in self.shapes)
        self.dimension = sum(self.sizes)
        self.last = None
        self.last_vector = None
        self.last_gradient = None

    def evaluate(self, vector):
        from scipy.linalg import expm, expm_frechet

        if self.last_vector is not None and np.array_equal(vector, self.last_vector):
            return self.last["energy"], self.last_gradient.copy()
        orbitals, densities, rotations = [], [], []
        offset = 0
        for frame, count, shape, size in zip(self.frames, self.counts, self.shapes, self.sizes):
            block = vector[offset:offset + size].reshape(shape)
            offset += size
            rotation = np.zeros_like(self.overlap)
            rotation[count:, :count] = block
            rotation[:count, count:] = -block.T
            unitary = expm(rotation)
            c = frame @ unitary
            orbitals.append(c)
            densities.append(c[:, :count] @ c[:, :count].T)
            rotations.append((rotation, unitary))
        density = np.asarray(densities)
        focks, energy, _ = self.state(density)
        gradients, physical = [], []
        for frame, c, fock, count, (rotation, unitary) in zip(
            self.frames, orbitals, focks, self.counts, rotations
        ):
            mo_fock = frame.T @ fock @ frame
            derivative = 2 * mo_fock @ unitary
            derivative[:, count:] = 0
            adjoint = expm_frechet(rotation.T, derivative, compute_expm=False)
            gradients.append((adjoint[count:, :count] - adjoint[:count, count:].T).ravel())
            physical.append(2 * c[:, count:].T @ fock @ c[:, :count])
        self.last = dict(
            energy=float(energy), density=density, orbitals=orbitals,
            focks=focks, physical_gradient_maximum=max(
                (float(np.max(abs(g), initial=0)) for g in physical), default=0.0
            ),
        )
        self.last_vector, self.last_gradient = vector.copy(), np.concatenate(gradients)
        return float(energy), self.last_gradient.copy()


def minimize_spin_orbitals(state, overlap, counts, density, *, maximum_iterations=200,
                           checkpoint_callback=None):
    from scipy.linalg import eigh
    from scipy.optimize import minimize
    from .spin_scf_control import SpinSCFConvergenceError

    current_density = np.asarray(density)
    previous_density = current_density.copy()
    previous_energy = state(current_density)[1]
    diagnostics = dict(iterations=0, density_step=0.0, energy_step=0.0)
    messages = []

    def callback(vector):
        nonlocal previous_density, previous_energy
        objective.evaluate(scaling * vector)
        current = objective.last
        diagnostics.update(
            iterations=diagnostics["iterations"] + 1,
            density_step=float(np.max(abs(current["density"] - previous_density))),
            energy_step=abs(current["energy"] - previous_energy),
        )
        previous_density, previous_energy = current["density"].copy(), current["energy"]
        if checkpoint_callback is not None:
            checkpoint_callback(current["density"], diagnostics["iterations"])

    # Positive gap scaling improves conditioning without changing stationary
    # points. Two charts share one total iteration budget; recentering avoids
    # a singular exponential chart masquerading as physical convergence.
    for chart in range(2):
        objective = SpinOrbitalObjective(state, overlap, counts, current_density)
        initial = np.zeros(objective.dimension)
        objective.evaluate(initial)
        frames, scalings = [], []
        for c, fock, count in zip(objective.frames, objective.last["focks"], counts):
            mo = c.T @ fock @ c
            eo, uo = eigh(mo[:count, :count])
            ev, uv = eigh(mo[count:, count:])
            frames.append(np.column_stack((c[:, :count] @ uo, c[:, count:] @ uv)))
            scalings.append(1/np.sqrt(np.maximum(2*abs(ev[:, None]-eo), .02)).ravel())
        objective.frames = tuple(frames)
        objective.last_vector = None
        scaling = np.concatenate(scalings)
        objective.evaluate(initial)
        if objective.dimension and objective.last["physical_gradient_maximum"] >= 1e-8:
            budget = maximum_iterations-diagnostics["iterations"]
            if chart == 0:
                budget = max(1, (budget+1)//2)

            def scaled(vector):
                energy, gradient = objective.evaluate(scaling*vector)
                return energy, scaling*gradient

            optimized = minimize(
                scaled, initial, jac=True, method="L-BFGS-B", callback=callback,
                options=dict(maxiter=budget, maxfun=max(30, 30*budget), maxls=30,
                             gtol=1e-8, ftol=1e-15),
            )
            objective.evaluate(scaling*optimized.x)
            messages.append(str(optimized.message))
        current = objective.last
        current_density = current["density"]
        if current["physical_gradient_maximum"] < 1e-6 or diagnostics["iterations"] >= maximum_iterations:
            break
    message = "; ".join(messages) or "stationary initial orbitals"
    # Test the physical tangent, not merely the optimization chart gradient
    # or the optimizer's success flag. Exponential charts can become singular.
    if current["physical_gradient_maximum"] >= 1e-6:
        raise SpinSCFConvergenceError(
            "zero-T orbital minimization exhausted its budget: physical energy "
            f"gradient {current['physical_gradient_maximum']:.3e} Eh; {message}"
        )
    orbitals, spectra, occupations = [], [], []
    for c, fock, count in zip(current["orbitals"], current["focks"], counts):
        mo = c.T @ fock @ c
        occupied_e, occupied_c = eigh(mo[:count, :count])
        virtual_e, virtual_c = eigh(mo[count:, count:])
        orbitals.append(np.column_stack((c[:, :count] @ occupied_c, c[:, count:] @ virtual_c)))
        spectra.append(np.r_[occupied_e, virtual_e])
        occupations.append(np.r_[np.ones(count), np.zeros(len(overlap) - count)])
    return dict(
        density=current["density"], orbitals=orbitals, spectra=spectra,
        occupations=occupations, **diagnostics,
        physical_gradient_maximum=current["physical_gradient_maximum"],
        optimizer_message=message,
    )


def integer_orbital_stability(state, kernel, *, tolerance=1e-7,
                              restricted_singlet=False, return_mode=False):
    """True orbital Hessian, including non-Aufbau integer stationary states.

    Energy denominators are never divided out; exact orbital degeneracy does
    not remove a physical tangent direction. No occupation or spin-flip
    direction is included in this fixed-channel determinant test.
    """
    from scipy.linalg import expm
    from scipy.sparse.linalg import LinearOperator, eigsh, ArpackNoConvergence

    channels = []
    for c, f, e in (
        (state.coefficients_alpha, state.alpha_occupations, state.orbital_energies_alpha),
        (state.coefficients_beta, state.beta_occupations, state.orbital_energies_beta),
    ):
        if np.any(np.minimum(abs(f), abs(f-1)) > 1e-10):
            return dict(status="inconclusive", reason="noninteger zero-T occupations")
        occ, vir = np.flatnonzero(f > .5), np.flatnonzero(f < .5)
        channels.append((c, f, occ, vir, e[vir, None] - e[occ]))
    sizes = [len(o)*len(v) for _, _, o, v, _ in channels]
    full_dimension = sum(sizes)
    if not full_dimension:
        return dict(status="stable", tangent_dimension=0)
    if restricted_singlet and not (
        sizes[0] == sizes[1] and np.allclose(channels[0][0], channels[1][0], atol=1e-10)
    ):
        raise ValueError("restricted orbital stability requires a common orbital gauge")
    scale = np.concatenate([1 / np.sqrt(np.maximum(2 * abs(g).ravel(), 1e-3)) for *_, g in channels])

    def expand(v):
        return np.r_[v, v] / np.sqrt(2.) if restricted_singlet else v

    def physical(v):
        changes, blocks = [], []
        offset = 0
        for (c, _, occ, vir, gap), size in zip(channels, sizes):
            block = v[offset:offset+size].reshape(gap.shape)
            offset += size
            change = c[:, vir] @ block @ c[:, occ].T
            changes.append(change + change.T)
            blocks.append(block)
        focks = kernel(np.asarray(changes))
        return np.concatenate([
            (2*(gap*block + c[:, vir].T @ fock @ c[:, occ])).ravel()
            for (c, _, occ, vir, gap), block, fock in zip(channels, blocks, focks)
        ])

    def action(v):
        out = scale * physical(scale * expand(v))
        return (out[:sizes[0]] + out[sizes[0]:]) / np.sqrt(2.) if restricted_singlet else out

    dimension = sizes[0] if restricted_singlet else full_dimension
    try:
        if dimension == 1:
            vector, value = np.ones(1), float(action(np.ones(1))[0])
        else:
            values, vectors = eigsh(LinearOperator((dimension, dimension), matvec=action, dtype=float),
                                    k=1, which="SA", tol=1e-7, maxiter=100,
                                    ncv=min(12, dimension), v0=np.sin(np.arange(dimension)+1.))
            value, vector = float(values[0]), vectors[:, 0]
        residual = float(np.linalg.norm(action(vector)-value*vector))
    except ArpackNoConvergence:
        return dict(status="inconclusive", reason="orbital stability iteration budget")
    mode = scale * expand(vector)
    report = dict(
        status="unstable" if value+residual < -tolerance else
               "stable" if value-residual >= -tolerance else "inconclusive",
        sector="restricted-singlet" if restricted_singlet else "integer-collinear-fixed-count",
        tangent_dimension=dimension, lowest_preconditioned_curvature=value,
        preconditioned_eigenpair_residual=residual,
        mode_curvature_hartree=float(mode @ physical(mode)/(mode@mode)),
        curvature_tolerance=tolerance,
    )
    if not return_mode:
        return report

    def seed(amplitude):
        densities, offset = [], 0
        for (c, f, occ, vir, gap), size in zip(channels, sizes):
            rotation = np.zeros((len(f), len(f)))
            rotation[np.ix_(vir, occ)] = amplitude * mode[offset:offset+size].reshape(gap.shape)
            offset += size
            rotated = c @ expm(rotation-rotation.T)
            densities.append((rotated*f)@rotated.T)
        return tuple(densities)

    return report, seed

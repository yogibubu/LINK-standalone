"""Derive great-circle puckering landmarks and symmetry actions, without energies.

Ring indices are zero based. Operations are ORACLE permutation-inversion
operations, not graph automorphism guesses. A period derived here is allowed
by the Hamiltonian symmetry; the relaxed branch must also be equivariant.
"""
import math
import numpy as np

from .ring_reconstruction import _cp_fourier_rows


def analyze_puckering_circle(ring, plane, operations=(), *, parity_invariant=False):
    """Return serializable geometry seeds, group actions and allowed periods.

    ``q(t) = Q * plane @ (sin(t), cos(t))``. No molecule name, ring-specific
    angles or prescribed period is used. Atomic/isotope discrimination is
    owned by the supplied ORACLE operations. No energetic extremum is claimed.
    """
    ring = tuple(ring)
    n = len(ring)
    if n < 5 or len(set(ring)) != n:
        raise ValueError("a puckering circle needs at least five distinct ring atoms")
    b = np.asarray(_cp_fourier_rows(n))
    u = np.asarray(plane, dtype=float)
    if u.shape != (n-3, 2) or not np.all(np.isfinite(u)) or not np.allclose(u.T@u, np.eye(2), atol=1e-10):
        raise ValueError("the circle plane must have two orthonormal CP columns")
    # The complete CP sphere has dimension N-4. One chosen circle does not
    # represent the whole sphere for N >= 6.
    seeds = []
    def degrees(angle):
        value = float(np.degrees(angle)%360)
        return 0. if min(value, 360-value) < 1e-8 else value
    def landmark(label, vector, atoms):
        vector = np.asarray(vector, dtype=float)
        norm = np.linalg.norm(vector)
        if norm < 1e-10:
            return
        vector = vector/norm
        for side in (1, -1):
            q = side*vector
            a = u.T@q
            on_path = np.linalg.norm(q-u@a) < 1e-9
            seeds.append(dict(label=label, atoms_one_based=[i+1 for i in atoms],
                              side=side, cp_unit_vector=q.tolist(), on_selected_circle=bool(on_path),
                              theta_deg=degrees(np.arctan2(a[0], a[1])) if on_path else None))
    for j in range(n):
        landmark("envelope", b[:, j], (ring[j],))
    if n == 5:
        for j in range(n):
            landmark("twist", b[:, j]-b[:, (j+1)%n], (ring[j], ring[(j+1)%n]))
    if n == 6:
        landmark("chair", b@((-1.)**np.arange(n)), ring)
        for j in range(n//2):
            landmark("boat", b[:, j]+b[:, j+n//2], (ring[j], ring[j+n//2]))
        # Equatorial bisectors between neighboring boats are twist boats.
        for j in range(n//2):
            a = b[:, j]+b[:, j+n//2]
            c = b[:, (j+1)%n]+b[:, (j+1+n//2)%n]
            landmark("twist_boat", a-c, ())
    actions = []
    candidates = [(None, False)] + [(op, op.inverted) for op in operations]
    if parity_invariant:
        candidates += [(op, not inverted) for op, inverted in tuple(candidates)]
    positions = {atom: j for j, atom in enumerate(ring)}
    for op, inverted in candidates:
        permutation = tuple(range(n)) if op is None else tuple(positions.get(op.permutation[i], -1) for i in ring)
        if -1 in permutation:
            continue
        # A reversed cyclic order reverses the CP normal as well as indices.
        increments = {(permutation[(j+1)%n]-permutation[j])%n for j in range(n)}
        if increments not in ({1}, {n-1}):
            continue
        normal_sign = 1 if increments == {1} else -1
        pullback = np.argsort(permutation)
        representation = (-1 if inverted else 1)*normal_sign*(b[:, pullback]@b.T)
        a = u.T@representation@u
        if not np.allclose(representation@u, u@a, atol=1e-9):
            continue
        sign = 1 if np.linalg.det(a) > 0 else -1
        shift = float(np.arctan2(a[0, 1], a[1, 1])%(2*np.pi))
        if abs(shift-2*np.pi) < 1e-9:
            shift = 0.
        record = dict(sign=sign, shift_deg=degrees(shift),
                      ring_permutation_one_based=[ring[i]+1 for i in permutation], inverted=inverted)
        if record not in actions:
            actions.append(record)
    # Generate the finite translation subgroup, including products of two
    # reflections. Finite molecular operations must have rational angles.
    from fractions import Fraction
    translations = [Fraction(x['shift_deg']/360).limit_denominator(10000) for x in actions if x['sign'] == 1]
    reflections = [Fraction(x['shift_deg']/360).limit_denominator(10000) for x in actions if x['sign'] == -1]
    translations += [a-c for a in reflections for c in reflections]
    denominator = math.lcm(*(x.denominator for x in translations))
    numerator = math.gcd(denominator, *(int(x*denominator) for x in translations))
    period = 360*numerator/denominator
    fixed = sorted({round(degrees(np.radians(x['shift_deg']/2+k*180)), 10) for x in actions if x['sign'] == -1 for k in (0, 1)})
    return dict(schema="matrix.smith.puckering_circle_symmetry.v1", ring_size=n,
                ring_atoms_one_based=[i+1 for i in ring], cp_dimension=n-3,
                puckering_sphere_dimension=n-4, plane_sin_cos=u.tolist(),
                geometric_cycle_deg=360., symmetry_allowed_energy_period_deg=period,
                parity_invariant=parity_invariant, actions=actions,
                symmetry_forced_stationary_seeds_deg=fixed, landmarks=seeds,
                interpretation="Landmarks seed searches; symmetry-fixed points are stationary only for a smooth equivariant branch. Actual extrema require the potential and full stationary classification requires its physical Hessian.")


def fourier_profile_extrema(coefficients, *, period_deg, geometric_cycle_deg=360.):
    """Find all isolated extrema of a finite Fourier model by polynomial roots.

    Coefficients are (a0,a1,b1,...,aK,bK); the angular frequency follows
    the inferred energy period. No hand-picked angular brackets are used.
    This classifies the fitted one-dimensional profile, not the full PES.
    """
    c = np.asarray(coefficients, dtype=float)
    if c.ndim != 1 or len(c) < 3 or len(c)%2 != 1 or not np.all(np.isfinite(c)):
        raise ValueError("finite Fourier coefficients (a0,a1,b1,...,aK,bK) required")
    if not 0 < period_deg <= geometric_cycle_deg or abs(geometric_cycle_deg/period_deg-round(geometric_cycle_deg/period_deg)) > 1e-8:
        raise ValueError("the energy period must divide the positive geometric cycle")
    kmax = (len(c)-1)//2
    polynomial = np.zeros(2*kmax+1, dtype=complex)
    for k in range(1, kmax+1):
        ck = (c[2*k-1]-1j*c[2*k])/2
        polynomial[kmax+k] += 1j*k*ck
        polynomial[kmax-k] -= 1j*k*np.conj(ck)
    if np.max(abs(polynomial)) < 1e-14:
        raise ValueError("a constant profile has no isolated extrema")
    roots = np.polynomial.polynomial.polyroots(polynomial)
    phases = []
    for z in roots:
        if abs(abs(z)-1) < 1e-6:
            phase = float(np.angle(z)%(2*np.pi))
            if min(phase, 2*np.pi-phase) < 1e-7:
                phase = 0.
            if not any(abs(np.angle(np.exp(1j*(phase-other)))) < 1e-6 for other in phases):
                phases.append(phase)
    result = []
    for phase in sorted(phases):
        value = c[0]+sum(c[2*k-1]*np.cos(k*phase)+c[2*k]*np.sin(k*phase) for k in range(1, kmax+1))
        curvature = -sum(k*k*(c[2*k-1]*np.cos(k*phase)+c[2*k]*np.sin(k*phase)) for k in range(1, kmax+1))*(360/period_deg)**2
        classification = 'minimum on the constrained meridian' if curvature > 1e-8 else 'maximum on the constrained meridian' if curvature < -1e-8 else 'degenerate stationary point on the constrained meridian'
        for repeat in range(round(geometric_cycle_deg/period_deg)):
            result.append(dict(theta_deg=phase/(2*np.pi)*period_deg+repeat*period_deg,
                               energy_cm=float(value), curvature_cm_per_rad2=float(curvature),
                               classification=classification))
    return sorted(result, key=lambda row: row['theta_deg'])

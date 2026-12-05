"""Anchored one-, two- and three-coordinate ZAFF surfaces in individual internals."""
from dataclasses import asdict, dataclass
from itertools import combinations, product
from math import factorial

import numpy as np

from matrix_numerics.fourier_fit import fourier_roughness_weights, solve_fourier_least_squares, FOURIER_REGULARIZATION
from numpy.polynomial import polynomial as poly
from scipy.optimize import lsq_linear

from .sonic_variables import NaturalSonicVariable

SCHEMA = "matrix.zaff.incremental_internal.v1"


@dataclass(frozen=True)
class InternalCoordinate:
    identifier: str
    kind: str
    reference: float
    interval: tuple[float, float]
    degree: int = 4
    scale: float = 1.0
    switch: tuple[float, float] | None = None
    unit: str | None = None

    def __post_init__(self):
        if not self.identifier or self.kind not in {"inverse_distance", "cosine_angle", "periodic"}:
            raise ValueError("Each fit variable must identify one physical internal coordinate")
        if self.unit is None:
            object.__setattr__(self, "unit", "angstrom" if self.kind=="inverse_distance" else "radian")
        allowed_units={"angstrom","bohr"} if self.kind=="inverse_distance" else {"radian"}
        if self.unit not in allowed_units:
            raise ValueError("Coordinate units must match their physical family")
        lo, hi = self.interval
        if (not np.all(np.isfinite([lo, hi, self.reference, self.scale]))
                or not lo < self.reference < hi or self.scale <= 0
                or not isinstance(self.degree, int) or self.degree < 1):
            raise ValueError("Invalid coordinate interval, reference, scale or degree")
        if self.kind == "inverse_distance" and (lo <= 0 or self.degree % 2):
            raise ValueError("Distance coordinates require a positive interval and even degree")
        if self.kind == "cosine_angle" and not 0 < lo < hi < np.pi:
            raise ValueError("Angles use a regular interval inside (0, pi)")
        if self.kind == "periodic" and self.scale != 1.:
            raise ValueError("Fourier harmonics use physical torsion angles in radians")
        if self.kind == "periodic" and hi-lo > 2*np.pi+1e-10:
            raise ValueError("A torsion interval spans at most one period")
        if self.switch is not None:
            on, off = self.switch
            if self.kind != "inverse_distance" or not self.reference <= on < off:
                raise ValueError("A dissociation switch requires a distance and ordered radii")

    @property
    def feature_count(self):
        return 2*self.degree if self.kind == "periodic" else self.degree

    @property
    def orders(self):
        return tuple((i//2+1 if self.kind == "periodic" else i+1)
                     for i in range(self.feature_count))

    def contains(self, values):
        a = np.asarray(values)
        lo, hi = self.interval
        tolerance = 1e-12*max(1, abs(lo), abs(hi))
        return np.all(np.isfinite(a)) and np.all((a >= lo-tolerance) & (a <= hi+tolerance))

    def features(self, value, *, derivative=0, coupling=False):
        """Return physical-coordinate derivatives through fourth order."""
        if not isinstance(derivative, (int, np.integer)) or not 0 <= derivative <= 4:
            raise ValueError("Supported derivative orders are zero through four")
        if not self.contains(value):
            raise ValueError(f"Coordinate {self.identifier} leaves its acquired interval")
        variable = NaturalSonicVariable(self.kind, self.reference, self.scale)
        n = derivative
        if self.kind == "periodic":
            phase = value-self.reference
            series = []
            for harmonic in range(1, self.degree+1):
                for trigonometric in ("sin", "cos"):
                    jet = np.array([
                        harmonic**k*np.sin(harmonic*phase+k*np.pi/2)
                        if trigonometric == "sin" else
                        harmonic**k*np.cos(harmonic*phase+k*np.pi/2)
                        for k in range(n+1)
                    ])/np.array([factorial(k) for k in range(n+1)])
                    if trigonometric == "cos":
                        jet[0] -= 1.
                    series.append(jet)
        else:
            u = np.empty(n+1)
            u[0] = variable.forward(value)
            for k in range(1, n+1):
                if self.kind == "inverse_distance":
                    u[k] = (-1.)**k/(self.scale*value**(k+1))
                else:
                    u[k] = np.cos(value+k*np.pi/2)/(self.scale*factorial(k))
            series = [poly.polypow(u, degree)[:n+1] for degree in range(1, self.degree+1)]
        if coupling and self.switch is not None:
            on, off = self.switch
            switch = np.zeros(n+1)
            if value <= on:
                switch[0] = 1.
            elif value < off:
                t = np.zeros(n+1)
                t[0] = (value-on)/(off-on)
                if n:
                    t[1] = 1/(off-on)
                # Complement of the ninth-degree smoothstep, continuous through d^4.
                switch[0] = 1.
                for power, coefficient in ((5,-126),(6,420),(7,-540),(8,315),(9,-70)):
                    jet = poly.polypow(t, power)[:n+1]
                    switch[:len(jet)] += coefficient*jet
            series = [poly.polymul(jet, switch)[:n+1] for jet in series]
        return np.array([jet[n]*factorial(n) if len(jet)>n else 0. for jet in series])


def coordinate_permutation_group(coordinates, generators=(), maximum_order=192):
    """Close physical permutations, preserving every coordinate as an individual."""
    n = len(coordinates)
    identity = tuple(range(n))
    generators = tuple(tuple(g) for g in generators)
    for g in generators:
        if sorted(g) != list(identity):
            raise ValueError("Coordinate equivalences must be permutations")
        for i, j in enumerate(g):
            left, right = asdict(coordinates[i]), asdict(coordinates[j])
            left.pop("identifier")
            right.pop("identifier")
            if left != right:
                raise ValueError("Equivalent coordinates must share form, reference and domain")
    group = {identity}
    pending = [identity]
    while pending:
        p = pending.pop()
        for g in generators:
            new = tuple(p[g[i]] for i in range(n))
            if new not in group:
                if len(group) >= maximum_order:
                    raise ValueError("Declared coordinate-permutation group exceeds its budget")
                group.add(new)
                pending.append(new)
    return tuple(sorted(group))


@dataclass(frozen=True)
class IncrementalTerm:
    factors: tuple[tuple[int, int], ...]
    coefficient: float


class IncrementalPotential:
    """One energy surface; derivatives and interpolation use the same coefficients."""
    def __init__(self, coordinates, energy_reference, terms, *, permutations=(), provenance=None):
        self.coordinates = tuple(coordinates)
        self.permutations = coordinate_permutation_group(self.coordinates, permutations)
        if (not self.coordinates or len({c.identifier for c in self.coordinates}) != len(self.coordinates)
                or not np.isfinite(energy_reference)):
            raise ValueError("Unique individual coordinates and a finite origin are required")
        self.energy_reference = float(energy_reference)
        checked = []
        for term in terms:
            axes = [i for i, _ in term.factors]
            if (not 1 <= len(axes) <= 3 or axes != sorted(set(axes))
                    or any(not 0 <= i < len(self.coordinates) or not 0 <= k < self.coordinates[i].feature_count
                           for i, k in term.factors)
                    or not np.isfinite(term.coefficient)):
                raise ValueError("Invalid one-, two- or three-coordinate term")
            if len(axes)>1 and any(
                    self.coordinates[i].kind=="inverse_distance" and self.coordinates[i].switch is None
                    for i in axes):
                raise ValueError("Distance couplings require explicit dissociation switches")
            checked.append(term)
        if len({t.factors for t in checked}) != len(checked):
            raise ValueError("Duplicate incremental terms")
        coefficients = {t.factors:t.coefficient for t in checked}
        for factors, coefficient in coefficients.items():
            for permutation in self.permutations:
                image = tuple(sorted((permutation[i], k) for i, k in factors))
                if image not in coefficients or coefficients[image] != coefficient:
                    raise ValueError("Equivalent terms must share the same fitted parameter")
        self.terms = tuple(checked)
        self.provenance = dict(provenance or {})

    @property
    def reference(self):
        return np.array([c.reference for c in self.coordinates])

    def derivative(self, values, orders):
        values = np.asarray(values, dtype=float)
        orders = tuple(orders)
        if (values.shape != (len(self.coordinates),) or len(orders) != len(self.coordinates)
                or any(not isinstance(n, (int, np.integer)) or n < 0 for n in orders)
                or sum(orders)>4):
            raise ValueError("A physical-coordinate derivative through total degree four is required")
        for c, q in zip(self.coordinates, values, strict=True):
            if not c.contains(q):
                raise ValueError(f"Coordinate {c.identifier} leaves its acquired interval")
        active = set(np.flatnonzero(orders))
        value = self.energy_reference if not active else 0.
        cache = {}
        for term in self.terms:
            support = {i for i, _ in term.factors}
            if not active.issubset(support):
                continue
            contribution = term.coefficient
            for i, k in term.factors:
                key = (i, orders[i], len(term.factors)>1)
                if key not in cache:
                    cache[key] = self.coordinates[i].features(
                        values[i], derivative=orders[i], coupling=key[-1])
                contribution *= cache[key][k]
            value += contribution
        return float(value)

    def energy(self, values):
        return self.derivative(values, (0,)*len(self.coordinates))

    def gradient(self, values):
        n = len(self.coordinates)
        return np.array([self.derivative(values, tuple(int(k==i) for k in range(n)))
                         for i in range(n)])

    def hessian(self, values):
        n = len(self.coordinates)
        result = np.empty((n,n))
        for i in range(n):
            for j in range(i+1):
                degrees = np.zeros(n, dtype=int)
                degrees[i] += 1
                degrees[j] += 1
                result[i,j] = result[j,i] = self.derivative(values, degrees)
        return result

    def to_dict(self):
        return dict(schema=SCHEMA, coordinates=[asdict(c) for c in self.coordinates],
                    energy_reference=self.energy_reference,
                    terms=[dict(factors=[list(x) for x in t.factors], coefficient=t.coefficient)
                           for t in self.terms],
                    coordinate_permutations=[list(p) for p in self.permutations],
                    provenance=self.provenance)

    @classmethod
    def from_dict(cls, payload):
        if payload.get("schema") != SCHEMA:
            raise ValueError("Unsupported incremental ZAFF schema")
        coordinates = [InternalCoordinate(**{**c,"interval":tuple(c["interval"]),
                             "switch":tuple(c["switch"]) if c.get("switch") is not None else None})
                       for c in payload["coordinates"]]
        return cls(coordinates, payload["energy_reference"],
                   [IncrementalTerm(tuple(tuple(x) for x in t["factors"]),t["coefficient"])
                    for t in payload["terms"]],
                   permutations=payload["coordinate_permutations"],
                   provenance=payload.get("provenance"))

    def radial_limits(self):
        """Analytic individual dissociation limits; damped couplings vanish."""
        result = {}
        for i, c in enumerate(self.coordinates):
            if c.kind != "inverse_distance":
                continue
            u = -1/(c.reference*c.scale)
            result[c.identifier] = sum(t.coefficient*u**(t.factors[0][1]+1)
                                      for t in self.terms if len(t.factors)==1 and t.factors[0][0]==i)
        return result


@dataclass(frozen=True)
class CutSamples:
    coordinates: tuple[int, ...]
    values: np.ndarray
    energies: np.ndarray

    def arrays(self, axes):
        q = np.array(self.values, dtype=float, copy=True)
        e = np.array(self.energies, dtype=float, copy=True)
        support = tuple(self.coordinates)
        if (not 1 <= len(support) <= 3 or support != tuple(sorted(set(support)))
                or any(i<0 or i>=len(axes) for i in support)
                or q.ndim != 2 or q.shape[1] != len(support) or e.shape != (len(q),)
                or not len(q) or not np.all(np.isfinite(e))):
            raise ValueError("Invalid anchored cut samples")
        for k, i in enumerate(support):
            if not axes[i].contains(q[:,k]):
                raise ValueError("A fit point lies outside its declared acquired interval")
        return q, e


def _canonical(factors, group):
    return min(tuple(sorted((p[i], k) for i, k in factors)) for p in group)


def fit_incremental_potential(coordinates, energy_reference, samples, *,
                              coordinate_permutations=(), maximum_total_degree=4,
                              maximum_parameters=4096, maximum_samples=50000,
                              condition_limit=1e10, provenance=None):
    """Fit irreducible residuals in fixed order, sharing complete parameter orbits."""
    axes = tuple(coordinates)
    if (not isinstance(maximum_total_degree,int) or maximum_total_degree<3
            or not isinstance(maximum_parameters,int) or maximum_parameters<1
            or not isinstance(maximum_samples,int) or maximum_samples<1
            or not np.isfinite(condition_limit) or condition_limit<=1):
        raise ValueError("Explicit finite fit budgets and a positive degree are required")
    group = coordinate_permutation_group(axes, coordinate_permutations)
    blocks = {}
    total = 0
    for sample in samples:
        if sample.coordinates in blocks:
            raise ValueError("Each cut has one declared set of samples")
        q, e = sample.arrays(axes)
        blocks[sample.coordinates] = (q,e)
        total += len(e)
    if total>maximum_samples:
        raise ValueError("Incremental fit sample budget exceeded")
    if any((i,) not in blocks for i in range(len(axes))):
        raise ValueError("Every coordinate needs a one-coordinate cut")
    for support in blocks:
        for size in range(1,len(support)):
            if any(subset not in blocks for subset in combinations(support,size)):
                raise ValueError("A higher-order cut is missing its lower-order fits")
        for p in group:
            if tuple(sorted(p[i] for i in support)) not in blocks:
                raise ValueError("Sample supports must contain complete symmetry orbits")
    terms = []
    reports = []
    total_parameters = 0
    for degree in (1,2,3):
        cuts = {support:block for support,block in blocks.items() if len(support)==degree}
        if not cuts:
            continue
        features = {}
        for support in cuts:
            words = []
            for powers in product(*(range(axes[i].feature_count) for i in support)):
                if degree==1 or sum(axes[i].orders[k] for i,k in zip(support,powers))<=maximum_total_degree:
                    words.append(tuple(zip(support,powers)))
            features[support] = words
        keys = sorted({_canonical(word,group) for words in features.values() for word in words})
        total_parameters += len(keys)
        if total_parameters>maximum_parameters:
            raise ValueError("Incremental parameter budget exceeded")
        index = {key:i for i,key in enumerate(keys)}
        matrix, rhs = [], []
        lower = IncrementalPotential(axes,energy_reference,terms,permutations=group)
        for support, (q,e) in cuts.items():
            part = np.zeros((len(q),len(keys)))
            tables = [np.array([axes[i].features(value,coupling=degree>1) for value in q[:,k]])
                      for k,i in enumerate(support)]
            for word in features[support]:
                column = index[_canonical(word,group)]
                part[:,column] += np.prod([tables[k][:,feature] for k,(_,feature) in enumerate(word)],axis=0)
            full = np.broadcast_to(lower.reference,(len(q),len(axes))).copy()
            full[:,support] = q
            matrix.append(part)
            rhs.append(e-np.array([lower.energy(point) for point in full]))
        matrix, rhs = np.concatenate(matrix),np.concatenate(rhs)
        scale = np.linalg.norm(matrix,axis=0)
        if np.any(scale==0):
            raise ValueError("Fit samples leave an undetermined parameter")
        normalized = matrix/scale
        singular = np.linalg.svd(normalized,compute_uv=False)
        condition = singular[0]/singular[-1] if len(singular)>=len(keys) else np.inf
        if not np.isfinite(condition) or condition>condition_limit:
            raise ValueError("Incremental fit is underdetermined or ill-conditioned")
        waves = [[axes[i].orders[k] if axes[i].kind == "periodic" else 0
                  for i, k in key] for key in keys]
        penalty = fourier_roughness_weights(waves) / scale
        if degree==1:
            bounds = np.full(len(keys),-np.inf)
            for key,k in index.items():
                i,feature = key[0]
                if axes[i].kind=="inverse_distance" and feature==axes[i].degree-1:
                    bounds[k] = 0.
            if np.any(penalty):
                trial = solve_fourier_least_squares(normalized, rhs, penalty)
                if np.any(trial < bounds):
                    regularized = np.vstack((normalized, np.diag(np.sqrt(FOURIER_REGULARIZATION) * penalty)))
                    augmented_rhs = np.r_[rhs, np.zeros(len(keys))]
                else:
                    regularized = None
            else:
                regularized, augmented_rhs = normalized, rhs
            if regularized is not None:
                fit = lsq_linear(regularized, augmented_rhs, bounds=(bounds, np.inf),
                                 tol=1e-13, lsmr_tol=1e-13)
                if not fit.success:
                    raise ValueError("Radial constrained fit failed")
                trial = fit.x
            coefficients = trial / scale
        else:
            coefficients = (solve_fourier_least_squares(normalized, rhs, penalty) if np.any(penalty)
                            else np.linalg.lstsq(normalized, rhs, rcond=None)[0]) / scale
        for words in features.values():
            for word in words:
                terms.append(IncrementalTerm(word,float(coefficients[index[_canonical(word,group)]])))
        residual = matrix@coefficients-rhs
        reports.append(dict(order=degree,parameters=len(keys),samples=len(rhs),
                            maximum_error=float(np.max(abs(residual))),
                            rms_error=float(np.sqrt(np.mean(residual**2))),condition=float(condition)))
    model = IncrementalPotential(axes,energy_reference,terms,permutations=group,provenance=provenance)
    for i,c in enumerate(axes):
        if c.kind=="inverse_distance":
            leading = next(t.coefficient for t in model.terms if t.factors==((i,c.degree-1),))
            if leading<=0 or model.radial_limits()[c.identifier]<=0:
                raise ValueError("Fitted distance lacks a repulsive wall or positive dissociation limit")
    return model, tuple(reports)

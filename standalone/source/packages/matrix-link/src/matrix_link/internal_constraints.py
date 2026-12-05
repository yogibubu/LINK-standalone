"""Hard bond, angle and dihedral constraints in a local SONIC chart."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.linalg import null_space

from matrix_chem.primitive_coordinates import Primitive, eval_primitive, primitive_b_matrix


_KEYWORDS = {"distance": ("bond", 2), "angle": ("angle", 3), "dihedral": ("dihedral", 4)}


def read_internal_constraints(path: Path | str, atom_count: int) -> tuple[Primitive, ...]:
    source = Path(path)
    constraints = []
    for line_number, record in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
        content = record.partition("#")[0].strip(" \t")
        if not content:
            continue
        tokens = re.split(r"[ \t]+", content)
        error = f"Invalid constraint at line {line_number} in {source}"
        if len(tokens) < 2 or tokens[0] != "freeze" or tokens[1] not in _KEYWORDS:
            raise ValueError(error)
        kind, arity = _KEYWORDS[tokens[1]]
        if len(tokens) != arity + 2 or not all(re.fullmatch(r"[0-9]+", item) for item in tokens[2:]):
            raise ValueError(error)
        atoms = tuple(int(item) - 1 for item in tokens[2:])
        if min(atoms) < 0 or max(atoms) >= atom_count or len(set(atoms)) != arity:
            raise ValueError(error)
        primitive = Primitive(kind, min(atoms, atoms[::-1]))
        if primitive in constraints:
            raise ValueError(f"{error}: duplicate coordinate")
        constraints.append(primitive)
    if not constraints:
        raise ValueError(f"No constraints in {source}")
    return tuple(constraints)


@dataclass
class ConstrainedSonicChart:
    xyzin_path: Path
    definition: object
    indices: tuple[int, ...]
    reference: np.ndarray
    constraints: tuple
    scan_point: int = 0
    frozen_target_values: np.ndarray | None = None
    ring_reference: np.ndarray | None = None
    ring_edges: tuple = ()

    def __post_init__(self):
        self.base_reference, base_b = self._evaluate_base(self.reference)
        self.targets, fixed_b = self._evaluate_constraints(self.reference)
        if self.expressive:
            from matrix_smith.gic_input import coordinate_targets

            for index, target in enumerate(coordinate_targets(self.constraints, self.scan_point)):
                if target is not None:
                    self.targets[index] = target
                elif self.frozen_target_values is not None:
                    self.targets[index] = self.frozen_target_values[index]
        base_lift = self._lift(base_b)
        normals = fixed_b @ base_lift
        norms = np.linalg.norm(normals, axis=1)
        if np.any(norms < 1.e-10):
            raise ValueError("A constraint has no derivative in the active SONIC space")
        self.active_weights = null_space(normals / norms[:, None], rcond=1.e-5)
        if self.active_weights.shape[1] != len(self.indices) - len(self.constraints):
            raise ValueError("Dependent constraints in the active SONIC space")
        if not self.active_weights.shape[1]:
            raise ValueError("Constraints must leave at least one active SONIC coordinate")
        self.periodic = np.array([item.kind == "dihedral" for item in self.constraints])
        if self.expressive:
            from matrix_smith.gic_input import select_free_rows

            projected, _ = self.realize(np.zeros(self.active_weights.shape[1]), self.reference)
            self.base_reference, base_b = self._evaluate_base(projected)
            _, fixed_b = self._evaluate_constraints(projected)
            self.active_weights = select_free_rows(base_b, fixed_b, self._lift(base_b))

    @property
    def expressive(self):
        return hasattr(self.constraints[0], "expression")

    @staticmethod
    def _lift(rows):
        if not np.all(np.isfinite(rows)):
            raise ValueError("Nonfinite constrained SONIC Wilson matrix")
        norms = np.linalg.norm(rows, axis=1)
        if np.any(norms < 1.e-12):
            raise ValueError("Singular constrained SONIC Wilson matrix")
        scaled = rows / norms[:, None]
        left, singular, right = np.linalg.svd(scaled, full_matrices=False)
        if len(singular) != len(rows) or singular[-1] <= 1.e-8 * singular[0]:
            raise ValueError("Rank-deficient constrained SONIC Wilson matrix")
        return ((right.T / singular) @ left.T) / norms

    def _evaluate_base(self, xyz):
        from matrix_smith import evaluate_gic_subset

        return evaluate_gic_subset(self.definition, self.indices, coordinates_angstrom=xyz)

    def _evaluate_constraints(self, xyz):
        if self.expressive:
            from matrix_smith.gic_input import evaluate_expressions

            values, rows, _ = evaluate_expressions(
                tuple(item.expression for item in self.constraints), xyz,
            )
            return values, rows
        values = np.array([eval_primitive(item, xyz) for item in self.constraints])
        for item, value in zip(self.constraints, values, strict=True):
            if item.kind == "angle" and abs(np.sin(value)) < 1.e-9:
                raise ValueError("A linear or zero angle cannot be frozen as a scalar angle")
            if item.kind == "dihedral":
                bonds = np.diff(np.asarray(xyz)[list(item.atoms)], axis=0)
                for left, right in zip(bonds[:-1], bonds[1:], strict=True):
                    if np.linalg.norm(np.cross(left, right)) <= 1.e-9 * np.linalg.norm(left) * np.linalg.norm(right):
                        raise ValueError("Cannot freeze a dihedral with a collinear leg")
        rows = primitive_b_matrix(self.constraints, xyz)
        return values, rows

    def _augmented(self, xyz):
        base, base_b = self._evaluate_base(xyz)
        fixed, fixed_b = self._evaluate_constraints(xyz)
        residual = fixed - self.targets
        residual[self.periodic] = np.arctan2(np.sin(residual[self.periodic]), np.cos(residual[self.periodic]))
        base_lift = self._lift(base_b)
        fixed_b = (fixed_b @ base_lift) @ base_b
        return (
            np.r_[self.active_weights.T @ (base - self.base_reference), residual],
            np.vstack((self.active_weights.T @ base_b, fixed_b)),
        )

    def actual_q(self, xyz):
        values, _ = self._augmented(xyz)
        return values[:self.active_weights.shape[1]]

    def maps(self, xyz):
        _, rows = self._augmented(xyz)
        lift = self._lift(rows)[:, :self.active_weights.shape[1]]
        return lift, np.linalg.pinv(lift, rcond=1.e-8)

    def realize(self, target, start):
        from .internal_coordinates import nonlinear_internal_coordinate_step

        result = nonlinear_internal_coordinate_step(
            start, np.r_[target, np.zeros(len(self.constraints))], self._augmented, tolerance=1.e-10,
        )
        residual = float(np.max(np.abs(result.residual[-len(self.constraints):])))
        if not result.converged or residual > 1.e-9:
            raise RuntimeError(f"Constrained SONIC backtransformation failed (constraint residual {residual:.3g})")
        if self.ring_edges and not ring_edges_intact(result.coordinates_angstrom, self.ring_reference, self.ring_edges):
            raise RuntimeError("Ring scan trial rejected because a ring bond changed excessively")
        return result.coordinates_angstrom, {
            "method": "CONSTRAINED_SONIC",
            "constraint_max_residual": residual,
        }

    def hessian(self, xyz, *, pair_error_tolerance=None):
        from matrix_oracle import build_initial_hessian

        source = build_initial_hessian(
            self.xyzin_path, coordinates_angstrom=xyz, pair_error_tolerance=pair_error_tolerance,
        )
        lift, _ = self.maps(xyz)
        hv = np.column_stack([source.cartesian_action(column) for column in lift.T])
        result = lift.T @ hv
        return 0.5 * (result + result.T)


def read_constraint_spec(constraint_path, atom_count):
    constraint_path = Path(constraint_path)
    with constraint_path.open(encoding="utf-8") as source:
        expressive = source.readline().strip() == "coordinates version 1"
    point = 0
    if expressive:
        from matrix_smith.gic_input import read_coordinate_input

        constraints = read_coordinate_input(constraint_path, atom_count)
        if any(action.points for action in constraints):
            point = int(constraint_path.with_name("ESALC.SCAN_POINT").read_text().strip())
    else:
        constraints = read_internal_constraints(constraint_path, atom_count)
    return constraints, point


def ring_scan_indices(constraints):
    rows = tuple(i for i, action in enumerate(constraints)
                 if getattr(action, "points", 0) and action.expression.op == "pucker")
    edges = set()
    for i in rows:
        atoms = tuple(atom-1 for atom in constraints[i].expression.atoms)
        edges.update(tuple(sorted(pair)) for pair in zip(atoms, atoms[1:]+atoms[:1], strict=True))
    return rows, tuple(sorted(edges))


def ring_edges_intact(xyz, reference, edges):
    index = np.asarray(edges, dtype=int)
    ref = np.linalg.norm(reference[index[:, 0]]-reference[index[:, 1]], axis=1)
    actual = np.linalg.norm(xyz[index[:, 0]]-xyz[index[:, 1]], axis=1)
    return bool(np.all(ref > 1e-8) and np.all(abs(actual-ref) <= np.minimum(.15*ref, .20)))


def constrained_sonic_model(path, model, constraint_path, *, spec=None):
    from matrix_chem import read_xyzin_geometry
    from .optimizer import ANGSTROM_TO_BOHR, OptimizerCoordinateModel

    definition = model.sonic_definition
    reference = np.asarray(read_xyzin_geometry(path).coordinates_angstrom, dtype=float)
    constraints, point = read_constraint_spec(constraint_path, len(reference)) if spec is None else spec
    if hasattr(constraints[0], "expression"):
        # A geometric target may break the parent symmetry. Keep every
        # vibrational row before projecting onto the constraint tangent.
        indices = tuple(range(len(definition.gics)))
    else:
        lookup = {name: index for index, row in enumerate(definition.gics)
                  for name in (row.identifier, row.name) if name}
        indices = tuple(lookup[label] for label in model.labels)
    _, edges = ring_scan_indices(constraints)
    original, frozen = reference, None
    scan_reference = Path(constraint_path).with_name("ESALC.SCAN_REFERENCE")
    if edges and scan_reference.is_file():
        lines = scan_reference.read_text().splitlines()
        frozen = np.fromstring(lines[0], sep=" ")
        original = np.fromstring(lines[1], sep=" ").reshape(reference.shape) / ANGSTROM_TO_BOHR
        if frozen.shape != (len(constraints),) or not np.all(np.isfinite(frozen)) or not np.all(np.isfinite(original)):
            raise ValueError("Invalid ring scan reference")
    if edges and not ring_edges_intact(reference, original, edges):
        raise ValueError("Ring scan seed changed a ring bond excessively")
    runtime = ConstrainedSonicChart(Path(path), definition, indices, reference, constraints, point, frozen, original, edges)
    lift, _ = runtime.maps(reference)
    return OptimizerCoordinateModel(
        kind="constrained_sonic",
        labels=tuple(f"constrained-sonic-{index + 1}" for index in range(lift.shape[1])),
        directions_angstrom=lift.T,
        metric_diagonal=np.sum((lift * ANGSTROM_TO_BOHR)**2, axis=0),
        simple_chart_runtime=runtime,
    )

"""Coordinate expression derivatives and active-row selection for SMITH and LINK."""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np

from matrix_chem.primitive_coordinates import Primitive, eval_primitive, grad_primitive

from .coordinate_syntax import (
    _ANGSTROM, _PRIMITIVES, CoordinateAction as CoordinateAction, Expression as Expression,
    coordinate_targets as coordinate_targets, parse_coordinate_input as parse_coordinate_input,
    read_coordinate_input as read_coordinate_input, scan_point_count as scan_point_count,
)


def select_free_rows(base, fixed, lift):
    """Keep independent native rows after the measured constraints."""
    remaining = len(base) - len(fixed)
    if remaining < 1:
        raise ValueError("Constraints must leave at least one free coordinate")
    candidates = np.asarray(base) / np.linalg.norm(base, axis=1)[:, None]
    fixed_rows = (fixed @ lift) @ base

    def remove(rows, direction):
        for _ in range(2):
            rows -= (rows @ direction)[:, None] * direction

    for i, original in enumerate(fixed):
        norm = np.linalg.norm(fixed_rows[i])
        if norm <= 1e-8 * np.linalg.norm(original):
            raise ValueError("Dependent explicit GIC constraints")
        direction = fixed_rows[i] / norm
        remove(fixed_rows[i+1:], direction)
        remove(candidates, direction)
    selected = []
    for _ in range(remaining):
        norms = np.linalg.norm(candidates, axis=1)
        norms[selected] = 0.
        index = int(np.argmax(norms))
        if norms[index] < 1e-8:
            raise ValueError("Incomplete free SONIC basis after explicit GIC constraints")
        selected.append(index)
        remove(candidates, candidates[index] / norms[index])
    return np.eye(len(base))[:, selected]


def evaluate_expressions(expressions, coordinates_angstrom, *, second=False):
    """Return values in bohr/radians and Cartesian derivatives per angstrom."""
    xyz = np.asarray(coordinates_angstrom, dtype=float)
    size = xyz.size

    @lru_cache(maxsize=None)
    def visit(node):
        op = node.op
        if op == "literal":
            return node.literal, np.zeros(size), np.zeros((size, size)) if second else None
        if op in _PRIMITIVES:
            return _primitive(node, xyz, second)
        if op == "pucker":
            return _puckering_component(node, xyz, second)
        x, a, ax = visit(node.args[0])
        b = bx = None
        y = 0.
        if len(node.args) == 2:
            y, b, bx = visit(node.args[1])
        value, fx, fy, fxx, fxy, fyy = _partials(node, float(x), float(y))
        gradient = fx * a
        if b is not None:
            gradient = gradient + fy * b
        hessian = None
        if second:
            hessian = fx * ax + fxx * np.outer(a, a)
            if b is not None:
                ab = np.outer(a, b)
                hessian += fy * bx + fyy * np.outer(b, b) + fxy * (ab + ab.T)
        if not (math.isfinite(value) and np.all(np.isfinite(gradient))
                and (hessian is None or np.all(np.isfinite(hessian)))):
            raise ValueError(f"Nonfinite derivatives for {op}")
        return value, gradient, hessian

    rows = tuple(visit(expr) for expr in expressions)
    return (np.asarray([row[0] for row in rows]), np.asarray([row[1] for row in rows]),
            np.asarray([row[2] for row in rows]) if second else None)


def _puckering_component(node, xyz, second):
    from .ring_reconstruction import (
        _cp_fourier_rows, cremer_pople_cartesian_components, cremer_pople_cartesian_jacobian,
    )

    atoms = np.asarray(node.atoms) - 1
    ring = xyz[atoms]
    cols = (3*atoms[:, None] + np.arange(3)).ravel()
    component = int(node.literal)
    value = cremer_pople_cartesian_components(ring)[component]
    gradient = np.zeros(xyz.size)
    gradient[cols] = cremer_pople_cartesian_jacobian(ring)[component] / _ANGSTROM
    hessian = None
    if second:
        from matrix_zaff.primitive_second_derivative import _Jet2, _cross, _dot, _unit

        size = ring.size
        jets = np.array([_Jet2(v, np.eye(size)[i], np.zeros((size, size)))
                         for i, v in enumerate(ring.ravel())], object).reshape(-1, 3)
        phase = 2*np.pi*np.arange(len(atoms))/len(atoms)
        normal = _unit(_cross(np.sin(phase) @ jets, np.cos(phase) @ jets))
        jet = _dot(_cp_fourier_rows(len(atoms))[component] @ jets, normal)
        hessian = np.zeros((xyz.size, xyz.size))
        hessian[np.ix_(cols, cols)] = jet.hess / _ANGSTROM
    return value / _ANGSTROM, gradient, hessian


def _primitive(node, xyz, second):
    kind, function, _ = _PRIMITIVES[node.op]
    atoms, ref, mode = node.atoms, (), 0
    if function == "L":
        atoms, ref, mode = atoms[:3], (atoms[3],), -atoms[4]
    positions = tuple(i - 1 for i in atoms)
    local = Primitive(kind, positions, mode=mode, ref=tuple(i - 1 for i in ref))
    if function in {"A", "D"}:
        bonds = np.diff(xyz[list(positions)], axis=0)
        lengths = np.linalg.norm(bonds, axis=1)
        if np.any(lengths < 1e-8 * _ANGSTROM):
            raise ValueError(f"Coincident sites in {node.op}")
        unit = bonds / lengths[:, None]
        if np.any(np.linalg.norm(np.cross(unit[:-1], unit[1:]), axis=1) < 1e-5):
            raise ValueError(f"Singular {node.op}")
    if function == "U":
        center, p1, p2, out = xyz[list(positions)]
        normal = np.cross(p1-center, p2-center)
        norm = np.linalg.norm(normal) * np.linalg.norm(out-center)
        if norm < 1e-12 or abs((normal @ (out-center)) / norm) >= 1-1e-12:
            raise ValueError("Singular out_of_plane")
    if function == "L" and mode == -2:
        i, j, k = positions
        l = ref[0] - 1
        first = eval_primitive(Primitive("dihedral", (i, j, l, k)), xyz)
        second_angle = eval_primitive(Primitive("dihedral", (i, l, j, k)), xyz)
        delta = first - second_angle
        value = 0.5 * math.atan2(math.sin(delta), math.cos(delta))
    else:
        value = eval_primitive(local, xyz)
    if function == "R" and value < 1e-8 * _ANGSTROM:
        raise ValueError("Coincident sites in distance")
    sign_scale = 1 / _ANGSTROM if function == "R" else (-1. if function == "U" else 1.)
    gradient = grad_primitive(local, xyz).reshape(-1) * sign_scale
    curvature = None
    if second:
        from .models import GICPrimitive
        from matrix_zaff.primitive_second_derivative import analytic_primitive_second_derivative

        primitive = GICPrimitive("input", "input", kind, function, atoms,
                                 mode=mode, ref_atoms=ref)
        derivative = analytic_primitive_second_derivative(primitive, xyz)
        curvature = np.zeros((xyz.size, xyz.size))
        for i, j, v in derivative.entries:
            curvature[i, j] = sign_scale * v
    return sign_scale * value, gradient, curvature


def _partials(node, x, y):
    op = node.op
    if op == "+":
        return x+y, 1, 1, 0, 0, 0
    if op == "-":
        return x-y, 1, -1, 0, 0, 0
    if op == "neg":
        return -x, -1, 0, 0, 0, 0
    if op == "*":
        return x*y, y, x, 0, 1, 0
    try:
        if op == "/":
            return x/y, 1/y, -x/y**2, 0, -1/y**2, 2*x/y**3
        if op == "^":
            p = node.literal
            return x**p, p*x**(p-1) if p else 0, 0, p*(p-1)*x**(p-2) if p not in (0,1) else 0, 0, 0
        if op == "sqrt":
            value = math.sqrt(x)
            first = 0.5/value
            return value, first, 0, -0.5*first/x, 0, 0
        if op == "sin":
            value = math.sin(x)
            return value, math.cos(x), 0, -value, 0, 0
        if op == "cos":
            value = math.cos(x)
            return value, -math.sin(x), 0, -value, 0, 0
        if op == "exp":
            value = math.exp(x)
            return value, value, 0, value, 0, 0
        if op == "log":
            return math.log(x), 1/x, 0, -1/x**2, 0, 0
        if op == "atan2":
            r = x*x + y*y
            return math.atan2(x, y), y/r, -x/r, -2*x*y/r**2, (x*x-y*y)/r**2, 2*x*y/r**2
    except (ValueError, OverflowError, ZeroDivisionError) as error:
        raise ValueError(f"Undefined or singular coordinate operator {op}") from error
    raise ValueError(f"Unknown coordinate operator {op}")

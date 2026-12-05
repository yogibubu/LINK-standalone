"""Shared syntax for ESALC coordinate expressions, constraints and scans."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from pathlib import Path
import re


_ANGSTROM = 0.529177210903
_SCALAR = (0, 0)
_LENGTH = (1, 0)
_ANGLE = (0, 1)
_UNITS = {"angstrom": (1 / _ANGSTROM, _LENGTH), "bohr": (1., _LENGTH),
          "deg": (math.pi / 180, _ANGLE), "rad": (1., _ANGLE), "unitless": (1., _SCALAR)}
_PRIMITIVES = {"distance": ("bond", "R", 2), "angle": ("angle", "A", 3),
               "dihedral": ("dihedral", "D", 4), "out_of_plane": ("out_of_plane", "U", 4),
               "linear_bend": ("linear_bend", "L", 5)}
_NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:e[+-]?[0-9]+)?"
_IDENTIFIER = r"[a-z_][a-z0-9_]*"
_LITERAL = re.compile(rf"(?<![a-z0-9_.])({_NUMBER})[ \t]+({'|'.join(_UNITS)})\b")


@dataclass(frozen=True)
class Expression:
    op: str
    dimension: tuple[int, int] = _SCALAR
    args: tuple[Expression, ...] = ()
    literal: float = 0.0
    atoms: tuple[int, ...] = ()
    periodic: bool = False


@dataclass(frozen=True)
class CoordinateAction:
    name: str
    expression: Expression
    target: float | None = None
    scan_end: float | None = None
    points: int = 0
    axis: int = 0
    midpoint: float | None = None
    ring_components: int = 0

    @property
    def kind(self):
        return "dihedral" if self.expression.periodic else "expression"

    def target_at(self, point):
        if not self.points:
            return self.target
        if not 1 <= point <= self.points:
            raise ValueError(f"{self.name} requires a scan index in 1..{self.points}")
        fraction = (point - 1) / (self.points - 1)
        if self.midpoint is None:
            return self.target + fraction * (self.scan_end - self.target)
        if fraction <= .5:
            return self.target + 2*fraction*(self.midpoint-self.target)
        return self.midpoint + (2*fraction-1)*(self.scan_end-self.midpoint)


def _literal_integer(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        number = _literal_integer(node.operand)
        return -number if isinstance(node.op, ast.USub) else number
    raise ValueError("An index or exponent must be an integer literal")


def _compile(node, names, atom_count):
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return Expression("literal", literal=math.pi)
        if node.id in names:
            return names[node.id]
        raise ValueError(f"Unknown coordinate {node.id}")
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        if math.isfinite(float(node.value)):
            return Expression("literal", literal=float(node.value))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        arg = _compile(node.operand, names, atom_count)
        return Expression("neg", arg.dimension, (arg,)) if isinstance(node.op, ast.USub) else arg
    if isinstance(node, ast.BinOp):
        a = _compile(node.left, names, atom_count)
        if isinstance(node.op, ast.Pow):
            power = _literal_integer(node.right)
            if abs(power) > 16:
                raise ValueError("Integer exponents must be in -16..16")
            return Expression("^", tuple(d * power for d in a.dimension), (a,), literal=power)
        b = _compile(node.right, names, atom_count)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            if a.dimension != b.dimension:
                raise ValueError("Addition and subtraction require matching dimensions")
            return Expression("+" if isinstance(node.op, ast.Add) else "-", a.dimension, (a, b))
        if isinstance(node.op, (ast.Mult, ast.Div)):
            product = isinstance(node.op, ast.Mult)
            sign = 1 if product else -1
            dimension = tuple(x + sign * y for x, y in zip(a.dimension, b.dimension, strict=True))
            return Expression("*" if product else "/", dimension, (a, b))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        name = node.func.id
        if name == "__quantity" and len(node.args) == 2:
            raw, unit = node.args
            if (isinstance(raw, ast.Constant) and type(raw.value) in (float, int)
                    and isinstance(unit, ast.Name) and unit.id in _UNITS):
                scale, dimension = _UNITS[unit.id]
                value = raw.value * scale
                if math.isfinite(value):
                    return Expression("literal", dimension, literal=value)
        if name in _PRIMITIVES:
            _, _, arity = _PRIMITIVES[name]
            indices = tuple(_literal_integer(arg) for arg in node.args)
            if arity != len(indices):
                raise ValueError(f"{name} requires {arity} arguments")
            atoms = indices[:4] if name == "linear_bend" else indices
            if len(set(atoms)) != len(atoms) or not all(1 <= i <= atom_count for i in atoms):
                raise ValueError(f"Invalid atom indices for {name}")
            if name == "linear_bend" and indices[-1] not in (1, 2):
                raise ValueError("Linear-bend component must be 1 or 2")
            return Expression(name, _LENGTH if name == "distance" else _ANGLE,
                              atoms=indices, periodic=(name == "dihedral"))
        if name in {"sqrt", "sin", "cos", "exp", "log", "atan2"}:
            count = 2 if name == "atan2" else 1
            if len(node.args) != count:
                raise ValueError(f"{name} requires {count} arguments")
            args = tuple(_compile(arg, names, atom_count) for arg in node.args)
            dim = args[0].dimension
            if name == "sqrt" and not any(d % 2 for d in dim):
                return Expression(name, tuple(d // 2 for d in dim), args)
            if name in {"sin", "cos"} and dim in {_SCALAR, _ANGLE}:
                return Expression(name, _SCALAR, args)
            if name in {"exp", "log"} and dim == _SCALAR:
                return Expression(name, _SCALAR, args)
            if name == "atan2" and dim == args[1].dimension:
                return Expression(name, _ANGLE, args, periodic=True)
            raise ValueError(f"Invalid dimensions for {name}")
    raise ValueError("Unsupported coordinate expression")


def _target(raw, unit, dimension):
    if not re.fullmatch(rf"[+-]?{_NUMBER}", raw) or unit not in _UNITS:
        raise ValueError("Expected a finite value with an explicit unit")
    scale, actual = _UNITS[unit]
    value = float(raw) * scale
    if actual != dimension or not math.isfinite(value):
        raise ValueError("Target units do not match coordinate dimensions")
    return value


def read_coordinate_input(path: Path | str, atom_count: int) -> tuple[CoordinateAction, ...]:
    source = Path(path)
    return parse_coordinate_input(source.read_text(encoding="utf-8"), atom_count, source=str(source))


def parse_coordinate_input(
    text: str, atom_count: int, *, source: str = "ESALC.CONSTRAINTS",
) -> tuple[CoordinateAction, ...]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "coordinates version 1":
        raise ValueError("Expected coordinates version 1")
    names = {}
    rings = {}
    actions = []
    ended = False
    for number, line in enumerate(lines[1:], 2):
        content = line.partition("#")[0].strip().lower()
        if not content:
            continue
        try:
            if len(line) >= 4096 or ended:
                raise ValueError("Unexpected content after end or overlong line")
            if content == "end":
                ended = True
                continue
            if content.startswith("let "):
                name, separator, expression = content[4:].partition("=")
                name, expression = name.strip(), expression.strip()
                if (not separator or not re.fullmatch(_IDENTIFIER, name)
                        or len(name) > 64 or name in names or name in {"pi", "__quantity"}):
                    raise ValueError("Invalid or duplicate coordinate name")
                if ("**" in expression or "__" in expression
                        or not re.fullmatch(r"[a-z_0-9+*/^()., \t-]+", expression)):
                    raise ValueError("Invalid coordinate expression token")
                expression = _LITERAL.sub(r"__quantity(\1,\2)", expression).replace("^", "**")
                names[name] = _compile(ast.parse(expression, mode="eval").body, names, atom_count)
                continue
            if content.startswith("ring "):
                ring = re.fullmatch(rf"ring ({_IDENTIFIER})\s*=\s*\(([0-9, \t]+)\)", content)
                if ring is None or ring[1] in rings or len(ring[1]) > 56:
                    raise ValueError("Invalid or duplicate ring declaration")
                atoms = tuple(int(a) for a in ring[2].split(","))
                if (len(atoms) not in (4, 5, 6) or len(set(atoms)) != len(atoms)
                        or not all(1 <= a <= atom_count for a in atoms)):
                    raise ValueError("Specify four, five or six distinct atoms in ring order")
                suffixes = {4: ("q2",), 5: ("q2c", "q2s"), 6: ("q2c", "q2s", "q3")}[len(atoms)]
                labels = tuple(f"{ring[1]}_{suffix}" for suffix in suffixes)
                if any(label in names for label in labels):
                    raise ValueError("Duplicate puckering component name")
                rings[ring[1]] = labels
                for component, label in enumerate(labels):
                    names[label] = Expression("pucker", _LENGTH, literal=component, atoms=atoms)
                continue
            if content.startswith("ring_scan "):
                scan = re.fullmatch(
                    rf"ring_scan ({_IDENTIFIER}) from ({_IDENTIFIER})(?: via ({_IDENTIFIER}))?"
                    rf" to ({_IDENTIFIER}) amplitude ({_NUMBER}) (bohr|angstrom) points ([0-9]+)",
                    content,
                )
                if scan is None or scan[1] not in rings:
                    raise ValueError("Invalid ring_scan declaration")
                labels = rings[scan[1]]
                amplitude = _target(scan[5], scan[6], _LENGTH)
                count = int(scan[7])
                if amplitude <= 0 or count < 2 or (scan[3] and count % 2 == 0):
                    raise ValueError("Use positive amplitude and odd points when specifying via")
                first, last = [_ring_shape(len(labels), item) for item in (scan[2], scan[4])]
                middle = None if scan[3] is None else _ring_shape(len(labels), scan[3])
                waypoints = (first, last) if middle is None else (first, middle, last)
                for left, right in zip(waypoints, waypoints[1:]):
                    if sum(x*y for x,y in zip(left,right,strict=True)) < -1 + 1e-10:
                        raise ValueError("Opposite ring conformations require an explicit intermediate")
                axis = 1 + max((action.axis for action in actions), default=0)
                for i, label in enumerate(labels):
                    if any(item.expression is names[label] for item in actions):
                        raise ValueError("A ring_scan component already has an action")
                    actions.append(CoordinateAction(
                        label, names[label], amplitude*first[i], amplitude*last[i], count, axis,
                        None if middle is None else amplitude*middle[i], len(labels),
                    ))
                continue
            tokens = content.split()
            if len(tokens) < 2 or tokens[1] not in names:
                raise ValueError("Expected an action on a defined coordinate")
            name = tokens[1]
            expr = names[name]
            if any(existing.expression is expr for existing in actions):
                raise ValueError("Coordinate already has an action")
            if tokens[0] == "freeze" and len(tokens) == 2:
                action = CoordinateAction(name, expr)
            elif tokens[0] == "fix" and len(tokens) == 5 and tokens[2] == "=":
                action = CoordinateAction(name, expr, _target(tokens[3], tokens[4], expr.dimension))
            elif (len(tokens) == 11 and tokens[0] == "scan" and tokens[2] == "from"
                  and tokens[5] == "to" and tokens[8] == "points" and tokens[10] == "relaxed"):
                start = _target(tokens[3], tokens[4], expr.dimension)
                stop = _target(tokens[6], tokens[7], expr.dimension)
                if start == stop or not re.fullmatch("[0-9]+", tokens[9]) or int(tokens[9]) < 2:
                    raise ValueError("A relaxed scan needs distinct endpoints and at least two points")
                axis = 1 + max((action.axis for action in actions), default=0)
                action = CoordinateAction(name, expr, start, stop, int(tokens[9]), axis)
            else:
                raise ValueError("Expected freeze, fix or a one-axis relaxed scan")
            actions.append(action)
        except (ValueError, SyntaxError, OverflowError) as error:
            raise ValueError(f"{source}:{number}: {error}") from error
    if not ended or not actions:
        raise ValueError("Expected end and at least one action")
    return tuple(actions)


def scan_point_count(actions):
    axes = {action.axis: action.points for action in actions if action.points}
    return math.prod(axes.values()) if axes else 0


def coordinate_targets(actions, point=0):
    total = scan_point_count(actions)
    if total and not 1 <= point <= total:
        raise ValueError(f"Expected a grid index in 1..{total}")
    index = point - 1
    axes = {action.axis: action.points for action in actions if action.points}
    offsets = {0: 0}
    for axis, points in reversed(tuple(axes.items())):
        index, offset = divmod(index, points)
        offsets[axis] = offset + 1
    targets = [action.target_at(offsets[action.axis]) for action in actions]
    for i, action in enumerate(actions):
        if not action.ring_components or (i and actions[i-1].axis == action.axis):
            continue
        group = actions[i:i+action.ring_components]
        t = (offsets[action.axis]-1)/(action.points-1)
        left = tuple(a.target for a in group)
        right = tuple(a.scan_end for a in group)
        if action.midpoint is not None:
            middle = tuple(a.midpoint for a in group)
            left, right, t = (left, middle, 2*t) if t <= .5 else (middle, right, 2*t-1)
        targets[i:i+len(group)] = _ring_arc(left, right, t)
    return tuple(targets)


def _ring_arc(left, right, t):
    lnorm, rnorm = math.hypot(*left), math.hypot(*right)
    if lnorm and rnorm:
        cosine = sum(x*y for x,y in zip(left,right,strict=True))/(lnorm*rnorm)
        angle = math.acos(max(-1., min(1., cosine)))
        if 1e-8 < angle < math.pi-1e-8:
            radius = (1-t)*lnorm+t*rnorm
            a = math.sin((1-t)*angle)*radius/(lnorm*math.sin(angle))
            b = math.sin(t*angle)*radius/(rnorm*math.sin(angle))
            return tuple(a*x+b*y for x,y in zip(left,right,strict=True))
    return tuple((1-t)*x+t*y for x,y in zip(left,right,strict=True))


def _ring_shape(components, name):
    if name == "planar":
        return (0.0,)*components
    if components == 1 and name in {"pucker_up", "pucker_down"}:
        return (1 if name == "pucker_up" else -1,)
    if components == 3:
        if name in {"chair", "chair_up", "chair_down"}:
            return (0, 0, -1 if name == "chair_down" else 1)
        if name in {"boat", "boat_up", "boat_down"}:
            return (-1 if name == "boat_down" else 1, 0, 0)

    match = re.fullmatch(r"(chair|boat|twist_boat|envelope|twist)([1-6])(?:_(up|down))?", name)
    n = components + 3
    if components == 1 or match is None or int(match[2]) > n:
        raise ValueError(f"{name} is not available for this ring size")
    kind, index, side = match.groups()
    atom = int(index) - 1
    phase = 4*math.pi*atom/n
    target = [0.0]*components
    if kind == "chair" and n == 6:
        target[2] = (-1)**atom
    elif kind in {"boat", "twist_boat"} and n == 6:
        if kind == "twist_boat":
            phase += math.pi/6
        target[:2] = math.cos(phase), math.sin(phase)
    elif kind == "envelope":
        target[:2] = math.cos(phase), math.sin(phase)
        if n == 6:
            target[2] = (-1)**atom/math.sqrt(2)
    elif kind == "twist" and n == 5:
        neighbor = phase + 4*math.pi/n
        target[:] = math.cos(phase)-math.cos(neighbor), math.sin(phase)-math.sin(neighbor)
    else:
        raise ValueError(f"{name} is not available for this ring size")
    scale = (-1 if side == "down" else 1)/math.hypot(*target)
    return tuple(scale*value for value in target)

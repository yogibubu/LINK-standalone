"""Explicit, versioned Fe spin profiles and their analytic nuclear derivatives.

The default published atomic constants remain unchanged. An opt-in profile
adds a constant dd offset and optionally b*CN/(1+CN). This is one smooth energy
functional, including its SCC Fock, nuclear gradient and coupled Hessian terms.
"""

from dataclasses import dataclass
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
from functools import cached_property
import numpy as np


_BUILTIN_SPIN_PROFILES = {"fe-pbe0-tzvp": "MATRIX-Fe-spin-PBE0-TZVP-20261126"}


def available_spin_profiles() -> tuple[str, ...]:
    """Names of validated profiles shipped with MATRIX-spGFN2."""
    return tuple(_BUILTIN_SPIN_PROFILES)


@dataclass(frozen=True)
class SpinParameterProfile:
    identifier: str
    dd_offset_hartree: float = 0.0
    dd_cn_amplitude_hartree: float = 0.0
    status: str = "candidate"
    qualification_sha256: str | None = None
    schema: str = "matrix.gfn2.Fe-spin-profile.v1"

    def __post_init__(self):
        from .spin_polarized import spin_parameter_profile

        if self.schema != "matrix.gfn2.Fe-spin-profile.v1" or not self.identifier:
            raise ValueError("unsupported or unnamed spin parameter profile")
        if self.status not in {"candidate", "validated", "rejected"}:
            raise ValueError("unsupported spin profile qualification status")
        if self.qualification_sha256 is not None and (
            len(self.qualification_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.qualification_sha256)
        ):
            raise ValueError("invalid spin qualification fingerprint")
        if self.status == "validated" and self.qualification_sha256 is None:
            raise ValueError("validated spin profiles require qualification evidence")
        constants = spin_parameter_profile()[0]["constants"]["26"]
        endpoints = constants[5] + np.array(
            [self.dd_offset_hartree, self.dd_offset_hartree + self.dd_cn_amplitude_hartree]
        )
        if not np.isfinite(endpoints).all() or np.any(endpoints < -0.1) or np.any(endpoints >= 0.0):
            raise ValueError("Fe dd spin coupling must remain in [-0.1,0) Hartree for all CN")

    def to_dict(self):
        from .spin_polarized import spin_parameter_profile

        return dict(
            schema=self.schema,
            identifier=self.identifier,
            dd_offset_hartree=float(self.dd_offset_hartree),
            dd_cn_amplitude_hartree=float(self.dd_cn_amplitude_hartree),
            status=self.status,
            qualification_sha256=self.qualification_sha256,
            base_spin_parameter_sha256=spin_parameter_profile()[1],
            descriptor="resident-GFN2-CN24/(1+CN24)",
            element=26,
        )

    @property
    def fingerprint(self):
        scientific = self.to_dict()
        for field in ("identifier", "status", "qualification_sha256"):
            scientific.pop(field)
        return sha256(json.dumps(scientific, sort_keys=True, allow_nan=False).encode()).hexdigest()

    @classmethod
    def from_dict(cls, payload):
        from .spin_polarized import spin_parameter_profile

        payload = dict(payload)
        if (
            payload.pop("base_spin_parameter_sha256", spin_parameter_profile()[1])
            != spin_parameter_profile()[1]
        ):
            raise ValueError("spin profile belongs to different published atomic constants")
        if (
            payload.pop("descriptor", "resident-GFN2-CN24/(1+CN24)")
            != "resident-GFN2-CN24/(1+CN24)"
            or payload.pop("element", 26) != 26
        ):
            raise ValueError("unsupported spin-profile descriptor or element")
        return cls(**payload)


def resolve_spin_profile(value):
    if value is None:
        return None
    if isinstance(value, SpinParameterProfile):
        return value
    if isinstance(value, (str, Path)):
        name = str(value)
        if name in _BUILTIN_SPIN_PROFILES:
            resource = files("matrix_gfn2").joinpath("data", "spin_profiles", name)
            profile = SpinParameterProfile.from_dict(
                json.loads(resource.joinpath("profile.json").read_text(encoding="utf-8"))
            )
            qualification = json.loads(
                resource.joinpath("qualification.json").read_text(encoding="utf-8")
            )
            digest = sha256(
                json.dumps(qualification, sort_keys=True, allow_nan=False).encode()
            ).hexdigest()
            if (
                profile.identifier != _BUILTIN_SPIN_PROFILES[name]
                or profile.status != "validated"
                or digest != profile.qualification_sha256
                or qualification.get("validation_gate") is not True
                or qualification["plan"]["coefficients_hartree"]
                != [profile.dd_offset_hartree, profile.dd_cn_amplitude_hartree]
            ):
                raise ValueError(f"invalid bundled spin profile qualification: {name}")
            return profile
        value = json.loads(Path(value).read_text())
    return SpinParameterProfile.from_dict(value)


class SpinCouplingModel:
    """Single owner for W(CN), parameter sensitivities and coordinate chain rules."""

    def __init__(self, calculator, xyz, partition):
        from .spin_polarized import shell_spin_coupling
        from .calculator import ANGSTROM_TO_BOHR

        self.calculator = calculator
        self.partition = partition
        self.coordinates = np.asarray(xyz, float) * ANGSTROM_TO_BOHR
        self.radii = calculator.base._coordination_radii
        self.profile = calculator.spin_profile
        self.blocks = list(
            shell_spin_coupling(calculator.atomic_numbers, calculator.parameters, partition)
        )
        self.dd_shell = np.full(len(calculator.atomic_numbers), -1, int)
        for atom, (number, (shells, _)) in enumerate(
            zip(calculator.atomic_numbers, self.blocks, strict=True)
        ):
            if number == 26:
                for index, description in zip(
                    shells, calculator.parameters.elements[number].shells, strict=True
                ):
                    if description.label[-1] == "d":
                        self.dd_shell[atom] = index
        self.first = np.zeros(len(self.dd_shell))
        self.second = np.zeros(len(self.dd_shell))
        if self.profile is not None:
            for atom, ((indices, coupling), dshell) in enumerate(
                zip(self.blocks, self.dd_shell, strict=True)
            ):
                if dshell < 0:
                    continue
                matrix = coupling.copy()
                local = int(np.flatnonzero(indices == dshell)[0])
                offset = self.profile.dd_offset_hartree
                amplitude = self.profile.dd_cn_amplitude_hartree
                if amplitude:
                    cn = self.cn[atom]
                    offset += amplitude * cn / (1 + cn)
                    self.first[atom] = amplitude / (1 + cn) ** 2
                    self.second[atom] = -2 * amplitude / (1 + cn) ** 3
                matrix[local, local] += offset
                self.blocks[atom] = (indices, matrix)
        self.blocks = tuple(self.blocks)

    @cached_property
    def cn(self):
        from .calculator import gfn2_coordination_sparse

        if not np.any(self.dd_shell >= 0):
            return np.zeros(len(self.dd_shell))
        return gfn2_coordination_sparse(self.coordinates, self.radii, cutoff_bohr=24.0)[0]

    def d_population(self, magnetization):
        result = np.zeros(len(self.dd_shell))
        valid = self.dd_shell >= 0
        result[valid] = np.asarray(magnetization)[self.dd_shell[valid]]
        return result

    def cn_direction(self, direction):
        from .gradients import coordination_number_directional_derivative_sparse

        return coordination_number_directional_derivative_sparse(
            self.coordinates, direction, self.radii, cutoff_bohr=24.0
        )

    def coordinate_vjp(self, weights):
        from .gradients import coordination_response_gradient_sparse

        return coordination_response_gradient_sparse(
            weights, self.coordinates, self.radii, cutoff_bohr=24.0
        )

    def explicit_potential_direction(self, magnetization, direction):
        result = np.zeros(self.partition.nshells)
        if not np.any(self.first):
            return result
        values = self.first * self.d_population(magnetization) * self.cn_direction(direction)
        valid = self.dd_shell >= 0
        result[self.dd_shell[valid]] = values[valid]
        return result

    def nuclear_gradient(self, magnetization):
        if not np.any(self.first):
            return np.zeros_like(self.coordinates)
        return self.coordinate_vjp(0.5 * self.d_population(magnetization) ** 2 * self.first)

    def explicit_nuclear_hvp(self, magnetization, metric_magnetization, direction):
        from .gradients import coordination_response_hessian_vector_product_sparse

        if not np.any(self.first):
            return np.zeros_like(self.coordinates)
        m, dm = self.d_population(magnetization), self.d_population(metric_magnetization)
        weights = 0.5 * m * m * self.first
        fixed = coordination_response_hessian_vector_product_sparse(
            weights, self.coordinates, direction, self.radii, cutoff_bohr=24.0
        )
        return fixed + self.coordinate_vjp(
            m * dm * self.first + 0.5 * m * m * self.second * self.cn_direction(direction)
        )

    def density_nuclear_vjp(self, magnetization, density_magnetization):
        if not np.any(self.first):
            return np.zeros_like(self.coordinates)
        return self.coordinate_vjp(
            self.d_population(magnetization) * self.d_population(density_magnetization) * self.first
        )

    def parameter_gradient(self, magnetization):
        d = self.d_population(magnetization)
        return np.array([0.5 * np.sum(d * d), 0.5 * np.sum(d * d * self.cn / (1 + self.cn))])

"""Native xTB populations, kept separate from the APOC CM5 contract."""

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from matrix_core import read_sectioned_lines, replace_section, section_content


XTB_POPULATION_SCHEMA = "matrix.xtb.population.v1"
XTB_POPULATION_SECTION = "XTB_POPULATION"


@dataclass(frozen=True)
class XTBPopulationObservables:
    """SCC charges and Mulliken spin populations in a valence AO space.

    Mayer pairs use zero-based atom indices. Omitted pairs are exactly zero
    in the producing density representation, including localized truncation.
    These charges must never be relabelled as CM5 or Hirshfeld charges.
    """

    atomic_charges: np.ndarray
    bond_orders: dict[tuple[int, int], float]
    spin_populations: np.ndarray
    electron_count: float
    charge: int
    multiplicity: int
    density_solver: str = "diagonalization"
    spin_model: str = "Mulliken/restricted-spatial-orbitals"
    method: str = "MATRIX-GFN2"
    spin_parameter_sha256: str | None = None
    calculation_request: dict | None = None
    electronic_quality: dict | None = None

    def __post_init__(self):
        expected_spin = {
            "MATRIX-GFN2": "Mulliken/restricted-spatial-orbitals",
            "MATRIX-spGFN2": "Mulliken/unrestricted-collinear",
        }
        if self.method not in expected_spin or self.spin_model != expected_spin[self.method]:
            raise ValueError("xTB method and spin model disagree")
        if self.method == "MATRIX-spGFN2" and (
            not isinstance(self.spin_parameter_sha256, str)
            or len(self.spin_parameter_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.spin_parameter_sha256)
        ):
            raise ValueError(
                "spin-polarized populations require a pinned spin parameter fingerprint"
            )
        if (
            self.calculation_request is not None
            and self.calculation_request.get("method") != self.method
        ):
            raise ValueError("xTB request and population method disagree")
        if self.electronic_quality is not None:
            import json
            json.dumps(self.electronic_quality, allow_nan=False)
            if (self.method != "MATRIX-spGFN2"
                or self.electronic_quality.get("schema") != "matrix.spin.quality.v1"
                or self.electronic_quality.get("stability", {}).get("status")
                   not in {"not_checked", "stable", "unstable", "inconclusive"}):
                raise ValueError("invalid spin electronic quality contract")
        charges = np.array(self.atomic_charges, dtype=float, copy=True)
        spin = np.array(self.spin_populations, dtype=float, copy=True)
        if charges.ndim != 1 or not charges.size or spin.shape != charges.shape:
            raise ValueError("xTB charge and spin vectors must be complete per atom")
        if not np.isfinite(charges).all() or not np.isfinite(spin).all():
            raise ValueError("xTB populations must be finite")
        if not math.isfinite(self.electron_count) or self.electron_count < 0:
            raise ValueError("xTB valence electron count must be finite and nonnegative")
        if self.multiplicity < 1 or int(self.multiplicity) != self.multiplicity:
            raise ValueError("xTB multiplicity must be a positive integer")
        if int(self.charge) != self.charge:
            raise ValueError("xTB molecular charge must be integral")
        if abs(float(charges.sum()) - self.charge) > 1.0e-5:
            raise ValueError("xTB atomic charges do not conserve molecular charge")
        if abs(float(spin.sum()) - (self.multiplicity - 1)) > 1.0e-5:
            raise ValueError("xTB atomic spin populations do not conserve Nalpha-Nbeta")
        pairs = {}
        for (left, right), value in self.bond_orders.items():
            if not (0 <= left < right < charges.size) or not math.isfinite(value):
                raise ValueError("invalid xTB Mayer pair")
            if value != 0.0:
                pairs[left, right] = float(value)
        charges.setflags(write=False)
        spin.setflags(write=False)
        object.__setattr__(self, "atomic_charges", charges)
        object.__setattr__(self, "spin_populations", spin)
        object.__setattr__(self, "bond_orders", pairs)

    @property
    def natoms(self):
        return len(self.atomic_charges)

    @property
    def mayer_bond_orders(self):
        """Explicit dense materialization for consumers requiring a matrix."""
        matrix = np.zeros((self.natoms, self.natoms))
        for (left, right), value in self.bond_orders.items():
            matrix[left, right] = matrix[right, left] = value
        return matrix

    def to_dict(self, *, source=""):
        return {
            "schema": XTB_POPULATION_SCHEMA,
            "source": str(source),
            "method": self.method,
            "charge_model": "SCC",
            "bond_order_model": "Mayer",
            "spin_model": self.spin_model,
            "spin_parameter_sha256": self.spin_parameter_sha256,
            "calculation_request": self.calculation_request,
            "electronic_quality": self.electronic_quality,
            "electron_space": "XTB_VALENCE",
            "density_solver": self.density_solver,
            "atomic_charges": self.atomic_charges.tolist(),
            "spin_populations": self.spin_populations.tolist(),
            "electron_count": float(self.electron_count),
            "molecular_charge": int(self.charge),
            "multiplicity": int(self.multiplicity),
            "omitted_bond_orders": "ZERO_IN_PRODUCING_REPRESENTATION",
            "mayer_bond_orders": [
                [i + 1, j + 1, v] for (i, j), v in sorted(self.bond_orders.items())
            ],
        }


def xtb_population_from_dict(payload):
    if (
        payload.get("schema") != XTB_POPULATION_SCHEMA
        or payload.get("charge_model") != "SCC"
        or payload.get("bond_order_model") != "Mayer"
        or payload.get("method") not in {"MATRIX-GFN2", "MATRIX-spGFN2"}
        or payload.get("electron_space") != "XTB_VALENCE"
        or payload.get("omitted_bond_orders") != "ZERO_IN_PRODUCING_REPRESENTATION"
        or payload.get("spin_model")
        not in {"Mulliken/restricted-spatial-orbitals", "Mulliken/unrestricted-collinear"}
    ):
        raise ValueError("unsupported native xTB population contract")
    pairs = {}
    for i, j, value in payload["mayer_bond_orders"]:
        if int(i) != i or int(j) != j:
            raise ValueError("xTB pair indices must be integers")
        pair = (int(i) - 1, int(j) - 1)
        if pair in pairs:
            raise ValueError("repeated xTB Mayer pair")
        pairs[pair] = float(value)
    return XTBPopulationObservables(
        np.asarray(payload["atomic_charges"]),
        pairs,
        np.asarray(payload["spin_populations"]),
        float(payload["electron_count"]),
        payload["molecular_charge"],
        payload["multiplicity"],
        str(payload["density_solver"]),
        str(payload["spin_model"]),
        str(payload["method"]),
        payload.get("spin_parameter_sha256"),
        payload.get("calculation_request"),
        payload.get("electronic_quality"),
    )


def write_xtb_population_section(path, observables, *, source):
    import json

    target = Path(path)
    replace_section(
        target,
        XTB_POPULATION_SECTION,
        [json.dumps(observables.to_dict(source=source), sort_keys=True)],
    )
    return target


def scf_convergence_diagnostics(solver, quality, orbital_gradient=None):
    """Name the SCF measure, including for previously serialized results."""
    residual = quality.get("density_residual")
    if solver == "unrestricted-orbital-minimization":
        if orbital_gradient is None:
            for attempt in reversed(quality.get("scf_recovery", {}).get("attempts", ())):
                if attempt.get("converged") and attempt.get("strategy") == "orbital-minimization":
                    orbital_gradient = attempt.get("diagnostics", {}).get("physical_orbital_gradient_hartree")
                    break
        return {
            "criterion": "occupied_virtual_energy_gradient",
            "orbital_gradient_maximum_hartree": orbital_gradient,
            "orbital_gradient_tolerance_hartree": 1e-6,
            "density_step_electron": residual,
        }
    return {
        "criterion": "density_fixed_point_and_energy_change",
        "density_fixed_point_residual_electron": residual,
        "energy_change_hartree": quality.get("energy_residual_hartree"),
    }


def read_xtb_population_section(path):
    import json

    lines = section_content(read_sectioned_lines(Path(path)), XTB_POPULATION_SECTION)
    if not lines:
        raise ValueError("missing native xTB population section")
    payload = json.loads("\n".join(lines))
    return xtb_population_from_dict(payload), str(payload.get("source", ""))

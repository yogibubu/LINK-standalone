from __future__ import annotations

from pathlib import Path
from collections.abc import Sequence

import numpy as np


GROUND_ANALYTIC_GRADIENT_METHODS = frozenset({"HF", "CCSD"})
EXCITED_ANALYTIC_GRADIENT_METHODS = frozenset({"CCSD"})
ENERGY_METHODS = frozenset({"HF", "CCS", "CC2", "CCSD", "CC3", "CCSD(T)", "CCSDT"})
EXCITED_STATE_METHODS = frozenset({"CCS", "CC2", "CCSD", "CC3", "CCSDT"})
EXCITED_STATE_SPINS = frozenset({"singlet", "triplet"})


def write_et_point_input(
    output: Path | str,
    atoms: Sequence[str],
    coordinates_angstrom,
    *,
    method: str = "HF",
    basis: str = "cc-pVDZ",
    charge: int = 0,
    multiplicity: int = 1,
    gradient: bool = True,
    memory_gb: int = 8,
    convergence: float = 1.0e-10,
    write_molden: bool = False,
    electronic_state: int = 0,
    excited_states: int | None = None,
    state_spin: str = "singlet",
    freeze_core: bool = False,
) -> Path:
    """Write an eT ground- or excited-state energy/gradient point calculation.

    ``electronic_state`` is zero for the ground state and one-based for an
    excited root.  ``excited_states`` controls the size of the requested root
    manifold and is automatically raised to include the selected root.
    """

    coords = np.asarray(coordinates_angstrom, dtype=float)
    if coords.shape != (len(atoms), 3):
        raise ValueError("eT coordinates must have shape natoms x 3")
    method_name = str(method).strip().upper().replace(" ", "")
    if method_name not in ENERGY_METHODS:
        raise ValueError(
            "the MATRIX eT energy contract supports HF, CCS, CC2, CCSD, CC3, "
            "CCSD(T), and CCSDT"
        )
    state = int(electronic_state)
    if state < 0:
        raise ValueError("electronic_state must be zero or a positive one-based root")
    spin = str(state_spin).strip().casefold()
    if spin not in EXCITED_STATE_SPINS:
        raise ValueError("eT state_spin must be singlet or triplet")
    nstates = max(state, int(excited_states or state))
    if state > 0 and method_name not in EXCITED_STATE_METHODS:
        raise ValueError(f"eT excited-state energies are not enabled for {method_name}")
    analytic_methods = (
        EXCITED_ANALYTIC_GRADIENT_METHODS if state > 0 else GROUND_ANALYTIC_GRADIENT_METHODS
    )
    if gradient and method_name not in analytic_methods:
        target = "excited-state" if state > 0 else "ground-state"
        raise ValueError(
            f"eT analytical gradients for the {target} are not enabled for {method_name}"
        )
    if gradient and state > 0 and method_name == "CCSD" and freeze_core:
        raise ValueError(
            "eT EOM-CCSD analytical gradients are not supported with frozen core; "
            "use energy-only evaluation with LINK numerical gradients"
        )
    if int(multiplicity) < 1:
        raise ValueError("multiplicity must be positive")
    threshold = f"{float(convergence):.3e}".replace("e", "d")
    lines = [
        "- system",
        f"   charge: {int(charge)}",
        f"   multiplicity: {int(multiplicity)}",
        "",
        "- memory",
        f"   available: {max(1, int(memory_gb))}",
        "",
        "- method",
        "   hf",
    ]
    if method_name != "HF":
        lines.append(f"   {method_name.lower()}")
    if freeze_core and method_name != "HF":
        lines.extend(["", "- active space", "   freeze core"])
    lines.extend(
        [
            "",
            "- solver scf",
            "   algorithm: scf-diis",
            f"   energy threshold: {threshold}",
            f"   residual threshold: {threshold}",
        ]
    )
    if gradient:
        lines.append(f"   gradient response threshold: {threshold}")
    lines.append("   write orbitals")
    if write_molden:
        lines.append("   write molden")
    if method_name != "HF":
        lines.extend(
            [
                "",
                "- solver cholesky",
                f"   threshold: {threshold}",
                "",
                "- solver cc gs",
                f"   residual threshold: {threshold}",
                f"   energy threshold: {threshold}",
                "",
            ]
        )
    if state > 0:
        lines.extend(
            [
                "",
                "- solver cc es",
                f"   {spin} states: {nstates}",
                f"   residual threshold: {threshold}",
                f"   energy threshold: {threshold}",
                "   right eigenvectors",
            ]
        )
        if gradient:
            lines.append("   left eigenvectors")
    if gradient and method_name == "CCSD":
        lines.extend(["", "- solver cc multipliers", f"   threshold: {threshold}"])
    if gradient and state > 0:
        lines.extend(
            [
                "",
                "- solver cc response",
                f"   gradient response threshold: {threshold}",
                "",
                "- do",
                "   response",
                "",
                "- cc response",
                "   molecular gradient",
                f"   initial states: {{{state}}}",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "- do",
                (
                    "   excited state"
                    if state > 0
                    else ("   mean value" if gradient and method_name == "CCSD" else "   ground state")
                ),
            ]
        )
    if gradient and state == 0:
        lines.extend(
            [
                "",
                "- cc mean value" if method_name == "CCSD" else "- hf mean value",
                "   molecular gradient",
            ]
        )
    lines.extend(["", "- geometry", f"basis: {basis}"])
    for atom, xyz in zip(atoms, coords, strict=True):
        lines.append(
            f" {str(atom):<3s} {float(xyz[0]): .12f} {float(xyz[1]): .12f} {float(xyz[2]): .12f}"
        )
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target

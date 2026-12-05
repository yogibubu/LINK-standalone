"""Excited-state tracking and UV--Vis spectra owned by MATRIX ET."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Mapping

import numpy as np


HARTREE_TO_EV = 27.211386245988
EV_NM = 1239.8419843320026
UV_VIS_SCHEMA = "matrix.et.uv_vis.v1"


@dataclass(frozen=True)
class ExcitedState:
    state_id: str
    energy_ev: float
    oscillator_strength: float
    spin: str = "singlet"
    character: np.ndarray | None = None
    assignment: str = ""
    provenance: Mapping[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class StateMatch:
    reference_state: str
    target_state: str
    character_overlap: float
    ambiguous: bool


@dataclass(frozen=True)
class UVVisSpectrum:
    states: tuple[ExcitedState, ...]
    wavelength_nm: np.ndarray
    intensity: np.ndarray
    broadening_ev: float
    environment: Mapping[str, object]
    state_matches: tuple[StateMatch, ...] = ()
    uncertainty_ev: tuple[float, ...] = ()
    schema: str = UV_VIS_SCHEMA


def track_excited_states(
    reference: list[ExcitedState] | tuple[ExcitedState, ...],
    target: list[ExcitedState] | tuple[ExcitedState, ...],
    *,
    minimum_overlap: float = 0.70,
    ambiguity_gap: float = 0.05,
) -> tuple[StateMatch, ...]:
    if len(reference) != len(target) or not reference:
        raise ValueError("state tracking requires equally sized non-empty manifolds")
    if any(state.character is None for state in (*reference, *target)):
        raise ValueError("state tracking requires normalized state-character vectors")
    left = _normalized_rows([state.character for state in reference])
    right = _normalized_rows([state.character for state in target])
    if left.shape != right.shape:
        raise ValueError("state-character vectors must share one representation")
    overlap = np.abs(left @ right.T)
    available = set(range(len(target)))
    matches = []
    for row, state in enumerate(reference):
        ranked = sorted(available, key=lambda col: (-overlap[row, col], col))
        selected = ranked[0]
        best = float(overlap[row, selected])
        second = float(overlap[row, ranked[1]]) if len(ranked) > 1 else 0.0
        ambiguous = best < minimum_overlap or best - second < ambiguity_gap
        matches.append(StateMatch(state.state_id, target[selected].state_id, best, ambiguous))
        available.remove(selected)
    if any(match.ambiguous for match in matches):
        labels = ", ".join(match.reference_state for match in matches if match.ambiguous)
        raise ValueError(f"ambiguous excited-state identity: {labels}")
    return tuple(matches)


def build_uv_vis_spectrum(
    states: list[ExcitedState] | tuple[ExcitedState, ...],
    *,
    broadening_ev: float = 0.15,
    wavelength_min_nm: float = 120.0,
    wavelength_max_nm: float = 900.0,
    step_nm: float = 0.5,
    environment: Mapping[str, object] | None = None,
    state_matches: tuple[StateMatch, ...] = (),
    uncertainty_ev: tuple[float, ...] = (),
) -> UVVisSpectrum:
    manifold = tuple(states)
    if not manifold or broadening_ev <= 0.0 or step_nm <= 0.0:
        raise ValueError("UV-Vis spectrum requires states and positive resolution")
    if any(state.energy_ev <= 0.0 or state.oscillator_strength < 0.0 for state in manifold):
        raise ValueError("excitation energies must be positive and oscillator strengths non-negative")
    wavelength = np.arange(wavelength_min_nm, wavelength_max_nm + 0.5 * step_nm, step_nm)
    energy_grid = EV_NM / wavelength
    sigma = broadening_ev / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    intensity = np.zeros_like(wavelength)
    for state in manifold:
        intensity += state.oscillator_strength * np.exp(
            -0.5 * ((energy_grid - state.energy_ev) / sigma) ** 2
        )
    scale = float(np.max(intensity))
    if scale > 0.0:
        intensity /= scale
    return UVVisSpectrum(
        states=manifold,
        wavelength_nm=wavelength,
        intensity=intensity,
        broadening_ev=float(broadening_ev),
        environment=dict(environment or {"model": "gas"}),
        state_matches=state_matches,
        uncertainty_ev=tuple(float(value) for value in uncertainty_ev),
    )


def write_uv_vis_csv(path: Path | str, spectrum: UVVisSpectrum) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = ["wavelength_nm,intensity"]
    lines.extend(
        f"{x:.8g},{y:.12g}" for x, y in zip(spectrum.wavelength_nm, spectrum.intensity)
    )
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _normalized_rows(vectors) -> np.ndarray:
    array = np.asarray(vectors, dtype=float)
    if array.ndim != 2:
        raise ValueError("state-character vectors must be nonzero rows")
    norms = np.linalg.norm(array, axis=1)
    if np.any(norms <= 0.0):
        raise ValueError("state-character vectors must be nonzero rows")
    return array / norms[:, None]


__all__ = [
    "ExcitedState",
    "StateMatch",
    "UVVisSpectrum",
    "UV_VIS_SCHEMA",
    "build_uv_vis_spectrum",
    "track_excited_states",
    "write_uv_vis_csv",
]

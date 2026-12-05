from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping, Sequence
import re

import numpy as np

from matrix_numerics import (
    DEFAULT_FINITE_DIFFERENCE_STENCIL,
    normalize_finite_difference_stencil,
)

from .jobs import run_et_job
from .writers import write_et_point_input


BOHR_TO_ANGSTROM = 0.52917721092
_GROUND_ENERGY_RE = re.compile(
    r"(?:Final ground state(?: CCSD\(T\)| CCSD)? energy \(a\.u\.\):|Total energy:)\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)"
)
_EXCITATION_ENERGY_RE = re.compile(
    r"^\s*Energy \(Hartree\):\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[DEde][-+]?\d+)?)\s*$",
    re.MULTILINE,
)
_GRADIENT_STATE_RE = re.compile(r"Molecular gradient .* for state\s+(\d+)", re.IGNORECASE)


@dataclass(frozen=True)
class ETPointResult:
    path: Path
    energy_hartree: float
    ground_energy_hartree: float
    excitation_energy_hartree: float | None
    excitation_energies_hartree: tuple[float, ...]
    electronic_state: int
    state_spin: str
    gradient_hartree_per_bohr: np.ndarray | None
    gradient_mode: str
    normal_termination: bool
    execution: dict[str, object]


ET_STATE_VECTOR_REPRESENTATION = "et-eom-cc-right-amplitudes.v1"


def read_et_state_vector(path: Path | str) -> tuple[float, np.ndarray]:
    """Read one native eT right-response-vector restart file."""

    source = Path(path)
    raw = source.read_bytes()
    if len(raw) < 12:
        raise ValueError(f"eT state-vector file is truncated: {source}")
    count = int(np.frombuffer(raw[:4], dtype="<i4", count=1)[0])
    energy = float(np.frombuffer(raw[4:12], dtype="<f8", count=1)[0])
    vector = np.frombuffer(raw[12:], dtype="<f8").copy()
    if count <= 0 or vector.size != count:
        raise ValueError(
            f"eT state-vector size mismatch in {source}: header {count}, data {vector.size}"
        )
    if not np.all(np.isfinite(vector)) or np.linalg.norm(vector) <= np.finfo(float).tiny:
        raise ValueError(f"eT state-vector file contains invalid amplitudes: {source}")
    return energy, vector


def read_et_state_vectors(
    restart_dir: Path | str,
    *,
    state_spin: str = "singlet",
) -> tuple[tuple[int, float, np.ndarray, Path], ...]:
    """Read the complete saved eT excited-state manifold in root order."""

    root = Path(restart_dir)
    spin = str(state_spin).strip().casefold()
    records = []
    for source in sorted(root.glob(f"r_{spin}_[0-9][0-9][0-9]*")):
        try:
            state_id = int(source.name.split("_")[2])
        except (IndexError, ValueError) as exc:
            raise ValueError(f"invalid eT state-vector filename: {source.name}") from exc
        energy, vector = read_et_state_vector(source)
        records.append((state_id, energy, vector, source))
    return tuple(records)


def evaluate_et_point(
    workdir: Path | str,
    atoms: Sequence[str],
    coordinates_angstrom,
    *,
    method: str = "HF",
    basis: str = "cc-pVDZ",
    charge: int = 0,
    multiplicity: int = 1,
    executable: str | None = None,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
    extra_args: Sequence[str] = (),
    gradient_mode: str = "analytic",
    numerical_step_bohr: float = 1.0e-3,
    numerical_stencil: str = DEFAULT_FINITE_DIFFERENCE_STENCIL,
    workers: int = 1,
    memory_gb: int = 8,
    electronic_state: int = 0,
    excited_states: int | None = None,
    state_spin: str = "singlet",
    freeze_core: bool = False,
    capture_state_vectors: bool = False,
) -> ETPointResult:
    """Evaluate an eT LINK point with analytical or numerical gradients."""

    target = Path(workdir)
    target.mkdir(parents=True, exist_ok=True)
    coords = np.asarray(coordinates_angstrom, dtype=float)
    if coords.shape != (len(atoms), 3):
        raise ValueError("eT point geometry must have shape natoms x 3")
    mode = str(gradient_mode).strip().casefold()
    if mode not in {"analytic", "numerical", "energy"}:
        raise ValueError("eT gradient_mode must be analytic, numerical or energy")
    numerical_stencil = normalize_finite_difference_stencil(numerical_stencil)
    state = int(electronic_state)
    spin = str(state_spin).strip().casefold()
    base, ground_energy, excitation_energy, excitation_energies, state_archive = _run_energy_or_gradient(
        target / "reference",
        atoms,
        coords,
        method=method,
        basis=basis,
        charge=charge,
        multiplicity=multiplicity,
        executable=executable,
        timeout=timeout,
        env=env,
        extra_args=extra_args,
        gradient=(mode == "analytic"),
        memory_gb=memory_gb,
        electronic_state=state,
        excited_states=excited_states,
        state_spin=spin,
        freeze_core=freeze_core,
        capture_state_vectors=bool(capture_state_vectors and state > 0),
    )
    if mode == "analytic":
        gradient = _read_et_gradient(
            _et_gradient_path(target / "reference", "et"), electronic_state=state
        )
    elif mode == "numerical":
        gradient = _numerical_gradient(
            target,
            atoms,
            coords,
            method=method,
            basis=basis,
            charge=charge,
            multiplicity=multiplicity,
            executable=executable,
            timeout=timeout,
            env=env,
            extra_args=extra_args,
            step_bohr=numerical_step_bohr,
            stencil=numerical_stencil,
            workers=workers,
            reference_energy=base,
            memory_gb=memory_gb,
            electronic_state=state,
            excited_states=excited_states,
            state_spin=spin,
            freeze_core=freeze_core,
        )
    else:
        gradient = None
    displaced_count = (
        coords.size
        * (2 if str(numerical_stencil).strip().casefold() == "central" else 1)
        if mode == "numerical"
        else 0
    )
    return ETPointResult(
        path=target / "reference" / "et.out",
        energy_hartree=float(base),
        ground_energy_hartree=float(ground_energy),
        excitation_energy_hartree=(
            None if excitation_energy is None else float(excitation_energy)
        ),
        excitation_energies_hartree=tuple(float(value) for value in excitation_energies),
        electronic_state=state,
        state_spin=spin,
        gradient_hartree_per_bohr=(
            None if gradient is None else np.asarray(gradient, dtype=float).reshape(-1)
        ),
        gradient_mode=mode,
        normal_termination=True,
        execution={
            "backend": "et",
            "electronic_state": state,
            "state_spin": spin,
            "excited_states": max(state, int(excited_states or state)),
            "freeze_core": bool(freeze_core),
            "state_fingerprint_representation": (
                ET_STATE_VECTOR_REPRESENTATION if state_archive is not None else ""
            ),
            "state_fingerprint_file": str(state_archive or ""),
            "ground_energy_hartree": float(ground_energy),
            "state_ids": list(range(1, len(excitation_energies) + 1)),
            "excitation_energies_hartree": [float(value) for value in excitation_energies],
            "gradient_mode": mode,
            "numerical_gradient_step_bohr": (
                float(numerical_step_bohr) if mode == "numerical" else None
            ),
            "numerical_gradient_stencil": (
                str(numerical_stencil).strip().casefold() if mode == "numerical" else None
            ),
            "energy_evaluations": 1 + displaced_count,
            "gradient_evaluations": int(gradient is not None),
            "hessian_evaluations": 0,
            "fd_displacements": displaced_count,
            "workers": max(1, int(workers)),
        },
    )


def _run_energy_or_gradient(
    workdir: Path,
    atoms: Sequence[str],
    coordinates: np.ndarray,
    **settings,
) -> tuple[float, float, float | None, tuple[float, ...], Path | None]:
    gradient = bool(settings.pop("gradient"))
    electronic_state = int(settings.pop("electronic_state"))
    capture_state_vectors = bool(settings.pop("capture_state_vectors", False))
    state_spin = str(settings.pop("state_spin"))
    input_path = write_et_point_input(
        workdir / "et.inp",
        atoms,
        coordinates,
        method=settings.pop("method"),
        basis=settings.pop("basis"),
        charge=settings.pop("charge"),
        multiplicity=settings.pop("multiplicity"),
        gradient=gradient,
        memory_gb=settings.pop("memory_gb"),
        electronic_state=electronic_state,
        excited_states=settings.pop("excited_states"),
        state_spin=state_spin,
        freeze_core=settings.pop("freeze_core"),
    )
    extra_args = tuple(settings.pop("extra_args", ()))
    if capture_state_vectors:
        extra_args = (*extra_args, "--save-restart-dir", str(workdir))
    run = run_et_job(workdir, input_path=input_path, extra_args=extra_args, **settings)
    if run.success is not True:
        raise RuntimeError(run.message)
    total, ground, excitation = _read_et_energy(
        run.output_path, electronic_state=electronic_state
    )
    excitation_energies = _read_et_excitation_energies(run.output_path)
    archive = None
    if capture_state_vectors:
        restart_dir = workdir / f"{run.output_path.stem}_restart_files"
        vectors = read_et_state_vectors(restart_dir, state_spin=state_spin)
        if len(vectors) != len(excitation_energies):
            raise RuntimeError(
                "eT state tracking needs one saved response vector for every computed root"
            )
        archive = workdir / "et_state_fingerprints.npz"
        np.savez_compressed(
            archive,
            state_ids=np.asarray([item[0] for item in vectors], dtype=int),
            excitation_energies_hartree=np.asarray([item[1] for item in vectors], dtype=float),
            vectors=np.vstack([item[2] for item in vectors]),
            representation=np.asarray([ET_STATE_VECTOR_REPRESENTATION]),
        )
    return total, ground, excitation, excitation_energies, archive


def _numerical_gradient(
    root: Path,
    atoms: Sequence[str],
    coordinates: np.ndarray,
    *,
    step_bohr: float,
    stencil: str,
    workers: int,
    reference_energy: float,
    **settings,
) -> np.ndarray:
    step = float(step_bohr)
    if step <= 0.0:
        raise ValueError("numerical eT gradient step must be positive")
    scheme = str(stencil).strip().casefold()
    if scheme not in {"central", "forward"}:
        raise ValueError("numerical eT gradient stencil must be central or forward")
    tasks: list[tuple[int, int, np.ndarray]] = []
    flattened = coordinates.reshape(-1)
    for index in range(flattened.size):
        signs = (-1, 1) if scheme == "central" else (1,)
        for sign in signs:
            displaced = flattened.copy()
            displaced[index] += sign * step * BOHR_TO_ANGSTROM
            tasks.append((index, sign, displaced.reshape(coordinates.shape)))

    def evaluate(task: tuple[int, int, np.ndarray]) -> tuple[int, int, float]:
        index, sign, displaced = task
        energy = _run_energy_or_gradient(
            root / "numerical_gradient" / f"q{index:04d}_{sign:+d}",
            atoms,
            displaced,
            gradient=False,
            **settings,
        )
        return index, sign, energy[0]

    energies: dict[tuple[int, int], float] = {}
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as executor:
        for index, sign, energy in executor.map(evaluate, tasks):
            energies[(index, sign)] = energy
    gradient = np.empty(flattened.size, dtype=float)
    for index in range(flattened.size):
        if scheme == "central":
            gradient[index] = (energies[(index, 1)] - energies[(index, -1)]) / (2.0 * step)
        else:
            gradient[index] = (energies[(index, 1)] - reference_energy) / step
    return gradient


def _read_et_energy(
    path: Path | str, *, electronic_state: int = 0
) -> tuple[float, float, float | None]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    matches = tuple(_GROUND_ENERGY_RE.finditer(text))
    if not matches:
        raise ValueError(f"no final eT energy found in {path}")
    ground = float(matches[-1].group(1).replace("D", "E").replace("d", "e"))
    state = int(electronic_state)
    if state == 0:
        return ground, ground, None
    excitations = _read_et_excitation_energies(path)
    if len(excitations) < state:
        raise ValueError(
            f"eT output {path} contains {len(excitations)} excitation energies, "
            f"cannot select state {state}"
        )
    excitation = excitations[state - 1]
    return ground + excitation, ground, excitation


def _read_et_excitation_energies(path: Path | str) -> tuple[float, ...]:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return tuple(
        float(match.group(1).replace("D", "E").replace("d", "e"))
        for match in _EXCITATION_ENERGY_RE.finditer(text)
    )


def _read_et_gradient(path: Path | str, *, electronic_state: int = 0) -> np.ndarray:
    source = Path(path)
    if not source.is_file():
        raise ValueError(f"eT analytical-gradient file is missing: {source}")
    blocks: dict[int, list[list[float]]] = {}
    unlabelled: list[list[float]] = []
    current_state: int | None = None
    for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
        state_match = _GRADIENT_STATE_RE.search(line)
        if state_match is not None:
            current_state = int(state_match.group(1))
            blocks.setdefault(current_state, [])
            continue
        fields = line.split()
        if len(fields) < 5:
            continue
        try:
            int(fields[0])
            row = [float(item.replace("D", "E")) for item in fields[-3:]]
            if current_state is None:
                unlabelled.append(row)
            else:
                blocks[current_state].append(row)
        except ValueError:
            continue
    state = int(electronic_state)
    values = blocks.get(state, unlabelled if not blocks else [])
    if not values:
        available = ", ".join(str(item) for item in sorted(blocks)) or "unlabelled"
        raise ValueError(
            f"no Cartesian gradient for state {state} found in {source}; available: {available}"
        )
    return np.asarray(values, dtype=float)


def _et_gradient_path(workdir: Path, input_stem: str) -> Path:
    """Resolve the basename-derived gradient file written by released eT versions."""

    canonical = workdir / f"{input_stem}.molecular_gradient.out"
    if canonical.is_file():
        return canonical
    # Early MATRIX mocks and a few locally wrapped launchers used the program
    # name rather than the input basename.  Accept that spelling only as a
    # migration fallback; production eT writes the canonical path above.
    legacy = workdir / "eT.molecular_gradient.out"
    return legacy if legacy.is_file() else canonical

"""Portable configuration for the public ORACLE interface."""

from __future__ import annotations

from dataclasses import dataclass
import os
import math
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class OraclePaths:
    """User-selected directories; no checkout-specific paths are assumed."""

    data_dir: Path | None = None
    cache_dir: Path | None = None
    work_dir: Path | None = None


@dataclass(frozen=True)
class OracleSymmetryConfig:
    distance_angstrom: float = 1.0e-3
    inertia_relative: float = 1.0e-3
    max_rotation_order: int = 6


@dataclass(frozen=True)
class OraclePopulationConfig:
    method: str = "auto"
    basis: str | None = None
    density_solver: str = "auto"
    temperature_kelvin: float = 300.
    solvent: str | None = None
    analyze_stability: bool = False
    spin_profile: str | Path | None = None


@dataclass(frozen=True)
class OracleConfig:
    paths: OraclePaths = OraclePaths()
    symmetry: OracleSymmetryConfig = OracleSymmetryConfig()
    source: Path | None = None
    population: OraclePopulationConfig = OraclePopulationConfig()


def load_oracle_config(path: Path | None = None) -> OracleConfig:
    """Load TOML configuration with environment variables taking precedence."""
    selected = _config_path(path)
    payload: dict[str, object] = {}
    if selected is not None:
        if not selected.is_file():
            raise FileNotFoundError(f"ORACLE configuration does not exist: {selected}")
        payload = tomllib.loads(selected.read_text(encoding="utf-8"))

    path_values = _mapping(payload.get("paths"))
    symmetry_values = _mapping(payload.get("symmetry"))
    paths = OraclePaths(
        data_dir=_configured_path("ORACLE_DATA_DIR", path_values.get("data_dir")),
        cache_dir=_configured_path("ORACLE_CACHE_DIR", path_values.get("cache_dir")),
        work_dir=_configured_path("ORACLE_WORK_DIR", path_values.get("work_dir")),
    )
    symmetry = OracleSymmetryConfig(
        distance_angstrom=_positive_float(
            "symmetry.distance_angstrom",
            symmetry_values.get("distance_angstrom", 1.0e-3),
        ),
        inertia_relative=_positive_float(
            "symmetry.inertia_relative",
            symmetry_values.get("inertia_relative", 1.0e-3),
        ),
        max_rotation_order=_positive_int(
            "symmetry.max_rotation_order",
            symmetry_values.get("max_rotation_order", 6),
        ),
    )
    population = _mapping(payload.get("population"))
    unknown = population.keys() - OraclePopulationConfig.__dataclass_fields__.keys()
    if unknown:
        raise ValueError(f"unknown ORACLE population settings: {', '.join(sorted(unknown))}")
    method = str(population.get("method", "auto")).strip().casefold()
    if method not in {"auto", "matrix-gfn2", "matrix-spgfn2", "pbe0", "mp2"}:
        raise ValueError("population.method must be auto, matrix-gfn2, matrix-spgfn2, pbe0 or mp2")
    basis = population.get("basis")
    solver = str(population.get("density_solver", "auto")).strip().casefold()
    if solver not in {"auto", "diagonalization", "sparse-sp2", "sparse-eigsh"}:
        raise ValueError("population.density_solver must be auto, diagonalization, sparse-sp2 or sparse-eigsh")
    temperature = float(population.get("temperature_kelvin", 300.))
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("population.temperature_kelvin must be finite and nonnegative")
    solvent = population.get("solvent")
    stability = population.get("analyze_stability", False)
    if not isinstance(stability, bool):
        raise ValueError("population.analyze_stability must be boolean")
    return OracleConfig(paths=paths, symmetry=symmetry, source=selected,
                        population=OraclePopulationConfig(method, None if basis is None else str(basis),
                                                          solver, temperature, None if solvent is None else str(solvent), stability,
                                                          spin_profile_selection(population.get("spin_profile"), selected.parent if selected else Path.cwd())))


def spin_profile_selection(value: object, base: Path) -> str | Path | None:
    """Resolve manifest-relative JSON paths while preserving bundled names."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("spin profile selection must be a name or a JSON path")
    from matrix_gfn2.spin_profile import available_spin_profiles

    value = value.strip()
    if value in available_spin_profiles():
        return value
    if Path(value).suffix.casefold() != ".json":
        raise ValueError(f"unknown ORACLE spin profile: {value}")
    return (base / Path(value).expanduser()).resolve()


def oracle_config_template() -> str:
    return """# ORACLE paths are selected by the installer or user.
[paths]
data_dir = "/path/to/oracle-data"
cache_dir = "/path/to/oracle-cache"
work_dir = "/path/to/oracle-work"

[symmetry]
distance_angstrom = 0.001
inertia_relative = 0.001
max_rotation_order = 6

[population]
method = "auto"  # matrix-gfn2, matrix-spgfn2, pbe0, mp2; auto preserves saved populations
# basis = "def2-TZVP"  # explicit basis required for MP2
density_solver = "auto"  # sparse-sp2 uses zero temperature for the spin variant
temperature_kelvin = 300.0
# solvent = "water"  # resident ALPB
# spin_profile = "fe-pbe0-tzvp"  # matrix-spgfn2 only
"""


def write_oracle_config_template(path: Path, *, overwrite: bool = False) -> Path:
    target = Path(path).expanduser()
    if target.exists() and not overwrite:
        raise FileExistsError(f"refusing to overwrite existing configuration: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(oracle_config_template(), encoding="utf-8")
    return target


def _config_path(path: Path | None) -> Path | None:
    if path is not None:
        return Path(path).expanduser().resolve()
    value = os.environ.get("ORACLE_CONFIG", "").strip()
    return Path(value).expanduser().resolve() if value else None


def _configured_path(environment_name: str, value: object) -> Path | None:
    selected = os.environ.get(environment_name, "").strip() or str(value or "").strip()
    return Path(selected).expanduser().resolve() if selected else None


def _mapping(value: object) -> dict[str, object]:
    return dict(value) if isinstance(value, dict) else {}


def _positive_float(name: str, value: object) -> float:
    converted = float(value)
    if converted <= 0.0:
        raise ValueError(f"{name} must be positive")
    return converted


def _positive_int(name: str, value: object) -> int:
    converted = int(value)
    if converted < 1:
        raise ValueError(f"{name} must be at least one")
    return converted

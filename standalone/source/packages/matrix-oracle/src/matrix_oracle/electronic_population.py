"""ORACLE-owned electronic population and H-bond calibration workflows.

ORACLE defines the calculation, caching, fragmentation and synthesis
contracts.  Electronic-structure packages are replaceable executors beneath
that contract; importing ORACLE never requires a particular executor.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from matrix_chem.topology.elements import atomic_number
from matrix_core import (
    ElectronicObservableCompleteness,
    ElectronicObservableKind,
    ElectronicObservableOwner,
    ElectronicObservableProvenance,
    atomic_json_write,
)
from matrix_qm import QMPopulationObservables, population_observables_from_dict
from matrix_qm.xtb_population import XTBPopulationObservables, xtb_population_from_dict

from .electrostatics import standard_cm5_mayer_request
from .hbond_charge_response import HydrogenBondResponseCalibration
from .hbond_training import (
    HydrogenBondTrainingGeometry,
    fit_training_geometry_cm5,
    standard_hbond_training_complexes,
    build_hbond_training_geometry,
)


ORACLE_POPULATION_CALCULATION_SCHEMA = "matrix.oracle.population_calculation.v1"
ORACLE_POPULATION_CACHE_VERSION = "oracle-population-cache-v3"
ORACLE_HBOND_TRAINING_SCHEMA = "matrix.oracle.hbond_training.v1"
ORACLE_ELECTRONEGATIVITY_PROVENANCE = ElectronicObservableProvenance(
    owner=ElectronicObservableOwner.ORACLE,
    observable=ElectronicObservableKind.ELECTRONEGATIVITY_ESTIMATE,
    completeness=ElectronicObservableCompleteness.FALLBACK_COMPLETE,
    source="ORACLE electronegativity estimate",
)
ORACLE_PAULING_PROVENANCE = ElectronicObservableProvenance(
    owner=ElectronicObservableOwner.ORACLE,
    observable=ElectronicObservableKind.PAULING_ESTIMATE,
    completeness=ElectronicObservableCompleteness.FALLBACK_COMPLETE,
    source="ORACLE Pauling estimate",
)


@lru_cache(maxsize=1)
def _native_executor_identity():
    from matrix_gfn2 import _gfn2_native
    from matrix_gfn2.spin_checkpoint import gfn2_source_sha256

    return {
        "source_sha256": gfn2_source_sha256(),
        "native_sha256": sha256(Path(_gfn2_native.__file__).read_bytes()).hexdigest(),
        "oracle_source_sha256": _oracle_executor_source_sha256(),
    }


@lru_cache(maxsize=1)
def _oracle_executor_source_sha256() -> str:
    return sha256(Path(__file__).read_bytes()).hexdigest()


def _distribution_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


class OraclePopulationBackend(Protocol):
    """Executor interface controlled by the ORACLE population workflow."""

    name: str

    def calculate(
        self,
        atoms: Sequence[str],
        coordinates_angstrom: np.ndarray,
        *,
        charge: int,
        multiplicity: int,
        request: dict[str, object],
    ) -> tuple[QMPopulationObservables | XTBPopulationObservables, float, bool]: ...


@dataclass(frozen=True)
class OraclePopulationCalculation:
    """One complete, explicitly typed electronic population calculation."""

    identifier: str
    atoms: tuple[str, ...]
    coordinates_angstrom: np.ndarray
    charge: int
    multiplicity: int
    request: dict[str, object]
    observables: QMPopulationObservables | XTBPopulationObservables
    energy_hartree: float
    backend: str
    cache_key: str
    converged: bool
    schema: str = ORACLE_POPULATION_CALCULATION_SCHEMA


@dataclass(frozen=True)
class OracleHydrogenBondTrainingResult:
    """Monomer/dimer calculations and fitted oriented contact rules."""

    monomers: tuple[OraclePopulationCalculation, ...]
    dimers: tuple[OraclePopulationCalculation, ...]
    geometries: tuple[HydrogenBondTrainingGeometry, ...]
    calibrations: tuple[HydrogenBondResponseCalibration, ...]
    population_level: str
    intramolecular_geometry_contract: str = "FIXED_RIGID_MONOMERS"
    schema: str = ORACLE_HBOND_TRAINING_SCHEMA


class PySCFOraclePopulationBackend:
    """Local PySCF executor for the ORACLE L0/L1 population contract."""

    name = "PySCF"

    def __init__(
        self,
        *,
        scf_grid_level: int = 4,
        population_grid_level: int = 4,
        threads: int | None = None,
    ) -> None:
        self.scf_grid_level = int(scf_grid_level)
        self.population_grid_level = int(population_grid_level)
        self.threads = None if threads is None else int(threads)

    def calculate(
        self,
        atoms: Sequence[str],
        coordinates_angstrom: np.ndarray,
        *,
        charge: int,
        multiplicity: int,
        request: dict[str, object],
    ) -> tuple[QMPopulationObservables, float, bool]:
        try:
            from pyscf import dft, gto, lib, mp, scf
            from matrix_pyscf import population_observables_from_pyscf
        except ImportError as exc:  # pragma: no cover - optional executor
            raise RuntimeError(
                "the local ORACLE population executor requires matrix-pyscf[runtime]"
            ) from exc
        if self.threads is not None:
            if self.threads < 1:
                raise ValueError("the PySCF thread count must be positive")
            lib.num_threads(self.threads)
        xyz = np.asarray(coordinates_angstrom, dtype=float)
        labels = tuple(str(atom) for atom in atoms)
        if xyz.shape != (len(labels), 3):
            raise ValueError("population coordinates must have shape (natoms, 3)")
        numbers = tuple(int(atomic_number(atom) or 0) for atom in labels)
        if not numbers or min(numbers) <= 0:
            raise ValueError("population calculation contains an unknown element")
        basis = str(request["basis"])
        molecule_kwargs: dict[str, object] = {
            "atom": [
                (atom, tuple(float(value) for value in coordinate))
                for atom, coordinate in zip(labels, xyz, strict=True)
            ],
            "basis": basis,
            "charge": int(charge),
            "spin": int(multiplicity) - 1,
            "unit": "Angstrom",
            "verbose": 0,
        }
        if str(request.get("pseudopotential", "")).startswith("def2-ECP"):
            # PySCF interprets a scalar ECP name as a request for every
            # element and consequently warns or fails for light atoms that
            # have no def2 pseudopotential.  Restrict the mapping to the
            # heavy centers covered by the ORACLE Rb--Rn contract.
            molecule_kwargs["ecp"] = _def2_ecp_mapping(labels, numbers, basis)
        mol = gto.M(**molecule_kwargs)
        method = str(request["method"]).upper()
        if method == "PBE0":
            mean_field = dft.RKS(mol) if multiplicity == 1 else dft.UKS(mol)
            mean_field.xc = "PBE0"
            mean_field.grids.level = self.scf_grid_level
            mean_field.conv_tol = 1.0e-10
            mean_field.max_cycle = 100
            energy = float(mean_field.kernel())
            density = mean_field.make_rdm1()
            converged = bool(mean_field.converged)
        elif method == "MP2":
            reference = scf.RHF(mol) if multiplicity == 1 else scf.UHF(mol)
            reference.conv_tol = 1.0e-10
            reference.max_cycle = 100
            reference.kernel()
            correlated = mp.MP2(reference)
            correlation_energy, _amplitudes = correlated.kernel()
            energy = float(reference.e_tot + correlation_energy)
            density = correlated.make_rdm1(ao_repr=True)
            converged = bool(reference.converged and correlated.converged)
        else:
            raise ValueError(f"unsupported ORACLE population method for PySCF: {method}")
        if not converged:
            raise RuntimeError("the ORACLE electronic population calculation did not converge")
        observables = population_observables_from_pyscf(
            mol,
            density,
            grid_level=self.population_grid_level,
        )
        return observables, energy, converged


class MatrixGFN2OraclePopulationBackend:
    """Internal standard GFN2 SCC/Mayer/Mulliken executor, without gradients."""

    name = "MATRIX-GFN2"

    def __init__(self, *, calculator_options=None, spin_polarized=False,
                 checkpoint_directory=None, analyze_stability=False, follow_instability=False, recover_scf=False):
        self.checkpoint_directory = None if checkpoint_directory is None else Path(checkpoint_directory)
        self.analyze_stability = bool(analyze_stability)
        self.follow_instability = bool(follow_instability)
        self.recover_scf = bool(recover_scf)
        self._calculators = {}
        if (self.analyze_stability or self.follow_instability or self.recover_scf) and not spin_polarized:
            raise ValueError("collinear spin stability requires matrix-spgfn2")
        self.spin_polarized = bool(spin_polarized)
        self.name = "MATRIX-spGFN2" if self.spin_polarized else "MATRIX-GFN2"
        self.calculator_options = dict(calculator_options or {})
        if self.spin_polarized:
            self.calculator_options.setdefault("ao_pair_cutoff_bohr", 20.)
        if "spin_profile" in self.calculator_options:
            if not self.spin_polarized:
                raise ValueError("a spin profile requires matrix-spgfn2")
            from matrix_gfn2.spin_profile import resolve_spin_profile

            profile = resolve_spin_profile(self.calculator_options.pop("spin_profile"))
            if profile is not None:
                self.calculator_options["spin_profile"] = profile.to_dict()
        try:
            json.dumps(self.calculator_options, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError("GFN2 execution settings must be finite JSON-compatible values") from exc
        forbidden = {"charge", "multiplicity", "nn_overlay", "nn_enabled", "nn_model_path",
                     "onsite_profile", "electrostatic_profile", "symmetry_contract"}
        if forbidden.intersection(self.calculator_options):
            raise ValueError("population state and symmetry cannot be overridden by calculator options")

    def population_request(self, *, accuracy_level, basis, atomic_numbers):
        if accuracy_level not in {"L0", "XTB"} or basis is not None:
            raise ValueError("native GFN2 populations use XTB, without an orbital-basis override")
        spin_profile = None
        if self.spin_polarized:
            from matrix_gfn2.spin_polarized import spin_parameter_profile

            from matrix_gfn2.spin_profile import resolve_spin_profile
            profile = resolve_spin_profile(self.calculator_options.get("spin_profile"))
            spin_profile = spin_parameter_profile()[1] if profile is None else profile.fingerprint
        return {
            "schema": "matrix.oracle.xtb_population_request.v1",
            "task": "single_point_population",
            "accuracy_level": "XTB",
            "method": self.name, "basis": "GFN2-valence",
            "charge_model": "SCC", "bond_order_model": "Mayer",
            "spin_model": ("Mulliken/unrestricted-collinear" if self.spin_polarized
                           else "Mulliken/restricted-spatial-orbitals"),
            "spin_parameter_sha256": spin_profile,
            "sparse_spin_contract": ({"occupation_model": "FIXED_CHANNEL_FERMI_EIGSH_OR_ZERO_TEMPERATURE_SP2",
                                      "stability_requested": self.analyze_stability,
                                      "follow_instability": self.follow_instability,
                                      "recover_scf": self.recover_scf,
                                      "geometry_guess": "indexed-AO-metric-transport-v1",
                                      "default_algebra_buffer_hops": 2} if self.spin_polarized else None),
            "executor_settings": self.calculator_options,
            "executor_identity": dict(_native_executor_identity()),
            "environment": {key: value for key, value in sorted(os.environ.items())
                            if key.startswith("MATRIX_GFN2_")},
        }

    def calculate(self, atoms, coordinates_angstrom, *, charge, multiplicity, request):
        from matrix_gfn2 import GFN2Calculator
        from matrix_gfn2.sparse_observables import LazyAtomicPairMatrix

        expected = self.population_request(
            accuracy_level="XTB", basis=None, atomic_numbers=(),
        )
        if request != expected:
            raise ValueError("GFN2 executor received a different population request")
        calculator_class = GFN2Calculator
        if self.spin_polarized:
            from matrix_gfn2 import SpinPolarizedGFN2Calculator

            calculator_class = SpinPolarizedGFN2Calculator
        key = (tuple(atoms), int(charge), int(multiplicity), json.dumps(self.calculator_options, sort_keys=True))
        calculator = self._calculators.get(key) if self.spin_polarized else None
        if calculator is None:
            calculator = calculator_class(
                atoms, charge=charge, multiplicity=multiplicity, **self.calculator_options,
            )
            if self.spin_polarized:
                if len(self._calculators) >= 1:
                    del self._calculators[next(iter(self._calculators))]
                self._calculators[key] = calculator
        execution = {}
        if self.spin_polarized:
            execution["analyze_stability"] = self.analyze_stability
            execution["follow_instability"] = self.follow_instability
            execution["recover_scf"] = self.recover_scf
            if self.checkpoint_directory is not None:
                electronic_request = dict(request)
                # SCF checkpoints carry a portable source identity. Population
                # cache entries also distinguish native builds.
                electronic_request["executor_identity"] = {
                    "source_sha256": request["executor_identity"]["source_sha256"],
                }
                contract = dict(electronic_request["sparse_spin_contract"])
                contract.pop("stability_requested", None)
                electronic_request["sparse_spin_contract"] = contract
                identity = json.dumps(dict(atoms=list(atoms), xyz=np.asarray(coordinates_angstrom).tolist(),
                                           charge=charge, multiplicity=multiplicity, request=electronic_request),
                                      sort_keys=True, allow_nan=False)
                execution["checkpoint_path"] = self.checkpoint_directory / (sha256(identity.encode()).hexdigest() + '.npz')
        result = calculator.evaluate(
            coordinates_angstrom, compute_cm5=False,
            compute_gradient=False, collect_telemetry=False, **execution,
        )
        if not result.converged or result.spin_populations is None:
            raise RuntimeError("GFN2 population calculation did not return a converged spin state")
        orders = result.bond_orders
        if isinstance(orders, LazyAtomicPairMatrix):
            pairs = {
                tuple(sorted((int(i), int(j)))): float(v)
                for i, j, v in zip(orders.rows, orders.columns, orders.values, strict=True)
                if i != j and v != 0.0
            }
        else:
            pairs = {
                (i, j): float(orders[i, j])
                for i in range(len(atoms)) for j in range(i+1, len(atoms))
                if orders[i, j] != 0.0
            }
        electron_count = sum(
            shell.reference_occupation
            for number in calculator.atomic_numbers
            for shell in calculator.parameters.elements[number].shells
        ) - charge
        observables = XTBPopulationObservables(
            result.charges_electron, pairs, result.spin_populations,
            float(electron_count), charge, multiplicity, result.density_solver,
            spin_model=request["spin_model"], method=self.name,
            spin_parameter_sha256=request["spin_parameter_sha256"],
            calculation_request=dict(request),
            electronic_quality=getattr(result, "electronic_quality", None),
        )
        return observables, result.energy_hartree, result.converged


class OracleElectronicPopulationWorkflow:
    """Execute and cache the electronic work selected by ORACLE."""

    def __init__(
        self,
        backend: OraclePopulationBackend,
        *,
        cache_directory: Path | str | None = None,
        default_accuracy_level: str = "L0",
    ) -> None:
        self.default_accuracy_level = default_accuracy_level
        self.backend = backend
        self.cache_directory = (
            None if cache_directory is None else Path(cache_directory)
        )
        self._memory_cache: dict[str, dict[str, object]] = {}

    def calculate(
        self,
        identifier: str,
        atoms: Sequence[str],
        coordinates_angstrom: np.ndarray,
        *,
        charge: int = 0,
        multiplicity: int = 1,
        accuracy_level: str | None = None,
        basis: str | None = None,
    ) -> OraclePopulationCalculation:
        labels = tuple(str(atom) for atom in atoms)
        xyz = np.asarray(coordinates_angstrom, dtype=float)
        numbers = tuple(int(atomic_number(atom) or 0) for atom in labels)
        request_builder = getattr(self.backend, "population_request", standard_cm5_mayer_request)
        request = request_builder(
            accuracy_level=str(accuracy_level or self.default_accuracy_level).upper(),
            atomic_numbers=numbers,
            basis=basis,
        )
        if isinstance(self.backend, PySCFOraclePopulationBackend):
            request["executor_identity"] = {
                name: _distribution_version(name) for name in ("pyscf", "matrix-pyscf")
            }
            request["executor_identity"]["oracle_source_sha256"] = _oracle_executor_source_sha256()
            request["executor_settings"] = {
                "scf_grid_level": self.backend.scf_grid_level,
                "population_grid_level": self.backend.population_grid_level,
                "threads": self.backend.threads,
            }
        if xyz.shape != (len(labels), 3) or not np.isfinite(xyz).all():
            raise ValueError("population coordinates must be finite natoms x 3")
        if not labels or min(numbers) <= 0:
            raise ValueError("population calculation contains an unknown element")
        if int(charge) != charge or int(multiplicity) != multiplicity or multiplicity < 1:
            raise ValueError("population charge and multiplicity must be integral, multiplicity positive")
        key = _population_cache_key(
            labels,
            xyz,
            charge=int(charge),
            multiplicity=int(multiplicity),
            request=request,
            backend=self.backend.name,
        )
        cached = self._read_cache(key)
        if cached is not None:
            if cached.get("request") != request:
                raise ValueError("ORACLE population cache request does not match the calculation")
            restored = _restore_population(cached["observables"])
            _validate_population_state(restored, len(labels), int(charge), int(multiplicity))
            return OraclePopulationCalculation(
                identifier=str(identifier),
                atoms=labels,
                coordinates_angstrom=xyz.copy(),
                charge=int(charge),
                multiplicity=int(multiplicity),
                request=request,
                observables=restored,
                energy_hartree=float(cached["energy_hartree"]),
                backend=str(cached["backend"]),
                cache_key=key,
                converged=bool(cached["converged"]),
            )
        observables, energy, converged = self.backend.calculate(
            labels,
            xyz,
            charge=int(charge),
            multiplicity=int(multiplicity),
            request=request,
        )
        if not converged or not np.isfinite(energy):
            raise RuntimeError("ORACLE refuses to cache unconverged electronic populations")
        _validate_population_state(observables, len(labels), int(charge), int(multiplicity))
        calculation = OraclePopulationCalculation(
            identifier=str(identifier),
            atoms=labels,
            coordinates_angstrom=xyz.copy(),
            charge=int(charge),
            multiplicity=int(multiplicity),
            request=request,
            observables=observables,
            energy_hartree=float(energy),
            backend=self.backend.name,
            cache_key=key,
            converged=bool(converged),
        )
        self._write_cache(calculation)
        return calculation
    def _cache_path(self, key: str) -> Path | None:
        if self.cache_directory is None:
            return None
        return self.cache_directory / f"{key}.json"

    def _read_cache(self, key: str) -> dict[str, object] | None:
        cached = self._memory_cache.get(key)
        if cached is not None:
            return cached
        path = self._cache_path(key)
        if path is None or not path.is_file():
            return None
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("schema") != ORACLE_POPULATION_CALCULATION_SCHEMA
            or payload.get("cache_version") != ORACLE_POPULATION_CACHE_VERSION
            or payload.get("cache_key") != key
            or payload.get("backend") != self.backend.name
            or payload.get("converged") is not True
            or not np.isfinite(float(payload.get("energy_hartree", float("nan"))))
        ):
            raise ValueError(f"invalid ORACLE population cache record: {path}")
        self._memory_cache[key] = payload
        return payload

    def _write_cache(self, calculation: OraclePopulationCalculation) -> None:
        payload = {
            "schema": calculation.schema,
            "cache_version": ORACLE_POPULATION_CACHE_VERSION,
            "identifier": calculation.identifier,
            "cache_key": calculation.cache_key,
            "backend": calculation.backend,
            "energy_hartree": calculation.energy_hartree,
            "converged": calculation.converged,
            "request": calculation.request,
            "observables": calculation.observables.to_dict(
                source=f"ORACLE/{calculation.backend}"
            ),
        }
        path = self._cache_path(calculation.cache_key)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            atomic_json_write(path, payload)
        self._memory_cache[calculation.cache_key] = payload


def _validate_population_state(observables, natoms, charge, multiplicity):
    if observables.natoms != natoms or abs(float(observables.charge)-charge) > 1.e-8:
        raise ValueError("electronic populations do not match the requested atom count or charge")
    if isinstance(observables, XTBPopulationObservables) and observables.multiplicity != multiplicity:
        raise ValueError("native xTB populations do not match the requested multiplicity")
    spin = observables.spin_populations
    if spin is None:
        if multiplicity != 1:
            raise ValueError("open-shell populations require a complete atomic spin vector")
    elif abs(float(np.sum(spin))-(multiplicity-1)) > 1.e-5:
        raise ValueError("electronic populations do not conserve the requested total spin")


def _restore_population(payload):
    if payload.get("schema") == "matrix.xtb.population.v1":
        return xtb_population_from_dict(payload)
    return population_observables_from_dict(payload)


def create_population_workflow(*, method="matrix-gfn2", cache_directory=None,
                               threads=None, calculator_options=None, checkpoint_directory=None,
                               analyze_stability=False, follow_instability=False, recover_scf=False):
    """Select native GFN2 or a standard PBE0/MP2 executor explicitly.

    PBE0/MP2 requests retain the existing L0/L1 semantics. Native GFN2 uses
    its own XTB level and does not enter CM5 calibration workflows.
    """
    selected = str(method).strip().casefold()
    if selected in {"matrix-gfn2", "gfn2", "xtb", "matrix-spgfn2"}:
        backend = MatrixGFN2OraclePopulationBackend(
            calculator_options=calculator_options, spin_polarized=selected == "matrix-spgfn2",
            checkpoint_directory=(checkpoint_directory if checkpoint_directory is not None else
                                  Path(cache_directory) / 'spin-checkpoints' if cache_directory is not None else None),
            analyze_stability=analyze_stability, follow_instability=follow_instability, recover_scf=recover_scf,
        )
    elif selected in {"pbe0", "mp2"}:
        if calculator_options or checkpoint_directory is not None or analyze_stability or follow_instability or recover_scf:
            raise ValueError("GFN2 options cannot be used with a PySCF executor")
        backend = PySCFOraclePopulationBackend(threads=threads)
    else:
        raise ValueError(f"unsupported ORACLE population method: {method}")
    return OracleElectronicPopulationWorkflow(
        backend, cache_directory=cache_directory,
        default_accuracy_level="L1" if selected == "mp2" else "L0",
    )


def create_portable_l0_population_workflow(
    *,
    cache_directory: Path | str | None = None,
    threads: int | None = None,
) -> OracleElectronicPopulationWorkflow:
    """Create ORACLE's architecture-neutral local L0 population executor.

    PySCF is used as a CPU backend on every supported MATRIX architecture.
    Hardware identity does not change the scientific request or the 60-heavy-
    atom whole-molecule policy; ``threads`` is only an execution resource.
    """

    return OracleElectronicPopulationWorkflow(
        PySCFOraclePopulationBackend(threads=threads),
        cache_directory=cache_directory,
    )


def run_standard_hbond_training(
    workflow: OracleElectronicPopulationWorkflow,
    *,
    accuracy_level: str = "L0",
    basis: str | None = None,
) -> OracleHydrogenBondTrainingResult:
    """Calculate five monomers and twenty rigid reference dimers in ORACLE."""

    if isinstance(workflow.backend, MatrixGFN2OraclePopulationBackend):
        raise ValueError("standard H-bond calibration requires CM5; native SCC is a separate model")

    from .hbond_training import standard_hbond_training_molecules

    catalogue = standard_hbond_training_molecules()
    monomer_by_name: dict[str, OraclePopulationCalculation] = {}
    for name, molecule in catalogue.items():
        monomer_by_name[name] = workflow.calculate(
            f"monomer__{name}",
            molecule.atoms,
            molecule.coordinates_angstrom,
            accuracy_level=accuracy_level,
            basis=basis,
        )
    dimers: list[OraclePopulationCalculation] = []
    geometries: list[HydrogenBondTrainingGeometry] = []
    calibrations: list[HydrogenBondResponseCalibration] = []
    for specification in standard_hbond_training_complexes():
        geometry = build_hbond_training_geometry(specification)
        from .hbond_training import audit_hbond_training_geometry

        audit = audit_hbond_training_geometry(geometry)
        if not audit.passed:
            raise ValueError(
                f"H-bond training geometry failed chemical preflight: {audit}"
            )
        calculation = workflow.calculate(
            f"dimer__{specification.identifier}",
            geometry.atoms,
            geometry.coordinates_angstrom,
            accuracy_level=accuracy_level,
            basis=basis,
        )
        donor = monomer_by_name[specification.donor_molecule]
        acceptor = monomer_by_name[specification.acceptor_molecule]
        calibration = fit_training_geometry_cm5(
            geometry,
            calculation.observables.cm5_charges,
            donor.observables.cm5_charges,
            acceptor.observables.cm5_charges,
            reference_mayer_bond_order=float(
                calculation.observables.mayer_bond_orders[
                    geometry.hydrogen, geometry.acceptor
                ]
            ),
            population_level=(
                f"{calculation.request['accuracy_level']}:"
                f"{calculation.request['method']}/{calculation.request['basis']}"
            ),
        )
        dimers.append(calculation)
        geometries.append(geometry)
        calibrations.append(calibration)
    first = next(iter(monomer_by_name.values()))
    return OracleHydrogenBondTrainingResult(
        monomers=tuple(monomer_by_name.values()),
        dimers=tuple(dimers),
        geometries=tuple(geometries),
        calibrations=tuple(calibrations),
        population_level=(
            f"{first.request['accuracy_level']}:"
            f"{first.request['method']}/{first.request['basis']}"
        ),
    )


def write_hbond_training_result(
    result: OracleHydrogenBondTrainingResult,
    path: Path | str,
) -> Path:
    """Write the compact fitted library; raw populations stay in the cache."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": result.schema,
        "population_level": result.population_level,
        "intramolecular_geometry_contract": result.intramolecular_geometry_contract,
        "monomers": [
            {
                "identifier": item.identifier,
                "cache_key": item.cache_key,
                "energy_hartree": item.energy_hartree,
            }
            for item in result.monomers
        ],
        "dimers": [
            {
                "identifier": calculation.identifier,
                "cache_key": calculation.cache_key,
                "energy_hartree": calculation.energy_hartree,
                "hydrogen_acceptor_distance_angstrom": geometry.hydrogen_acceptor_distance_angstrom,
                "dha_angle_degrees": geometry.dha_angle_degrees,
            }
            for calculation, geometry in zip(
                result.dimers, result.geometries, strict=True
            )
        ],
        "calibrations": [
            {
                **calibration.to_record(),
                "donor_molecule": geometry.specification.donor_molecule,
                "acceptor_molecule": geometry.specification.acceptor_molecule,
            }
            for calibration, geometry in zip(
                result.calibrations, result.geometries, strict=True
            )
        ],
    }
    atomic_json_write(target, payload)
    return target


def _population_cache_key(
    atoms: tuple[str, ...],
    coordinates_angstrom: np.ndarray,
    *,
    charge: int,
    multiplicity: int,
    request: dict[str, object],
    backend: str,
) -> str:
    payload = {
        "cache_version": ORACLE_POPULATION_CACHE_VERSION,
        "atoms": atoms,
        "coordinates_angstrom": np.asarray(
            coordinates_angstrom, dtype=float
        ).round(12).tolist(),
        "charge": int(charge),
        "multiplicity": int(multiplicity),
        "request": request,
        "backend": str(backend),
    }
    return sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _def2_ecp_mapping(
    labels: Sequence[str],
    atomic_numbers: Sequence[int],
    basis: str,
) -> dict[str, str]:
    """Return the element-specific PySCF ECP map for the Rb--Rn contract."""

    if len(labels) != len(atomic_numbers):
        raise ValueError("ECP labels and atomic numbers must have the same length")
    return {
        str(label): str(basis)
        for label, number in zip(labels, atomic_numbers, strict=True)
        if 37 <= int(number) <= 86
    }


__all__ = [
    "ORACLE_HBOND_TRAINING_SCHEMA",
    "ORACLE_POPULATION_CALCULATION_SCHEMA",
    "ORACLE_POPULATION_CACHE_VERSION",
    "OracleElectronicPopulationWorkflow",
    "OracleHydrogenBondTrainingResult",
    "OraclePopulationBackend",
    "OraclePopulationCalculation",
    "PySCFOraclePopulationBackend",
    "create_portable_l0_population_workflow",
    "create_population_workflow",
    "MatrixGFN2OraclePopulationBackend",
    "run_standard_hbond_training",
    "write_hbond_training_result",
]

from __future__ import annotations

from pathlib import Path
from collections.abc import Callable, Sequence
from dataclasses import replace
import shutil
from threading import Lock

from matrix_engines import QMGeometryResult, optimize_and_hessian, write_opt_hessian_manifest
from .points import evaluate_et_point


def run_et_opt_hessian(
    workdir: Path | str,
    atoms: Sequence[str],
    coordinates_angstrom,
    *,
    executable: str = "eT_launch.py",
    method: str = "HF",
    basis: str = "STO-3G",
    max_iterations: int = 30,
    gradient_tolerance: float = 1.0e-4,
    hessian_step_bohr: float = 1.0e-3,
    route: str = "native",
    link_sonic_evaluate: Callable | None = None,
    hessian_workers: int = 1,
    timeout: float | None = 600.0,
    cleanup_failed_points: bool = True,
) -> QMGeometryResult:
    """Run eT Opt+Hessian directly or through a LINK+SONIC evaluator."""
    if route not in {"native", "link-sonic"}:
        raise ValueError("route must be 'native' or 'link-sonic'")
    if route == "link-sonic":
        if link_sonic_evaluate is None:
            raise ValueError("LINK+SONIC route requires link_sonic_evaluate")
        result = optimize_and_hessian(
            coordinates_angstrom,
            link_sonic_evaluate,
            max_iterations=max_iterations,
            gradient_tolerance=gradient_tolerance,
            hessian_step_bohr=hessian_step_bohr,
            hessian_workers=hessian_workers,
        )
        manifest = write_opt_hessian_manifest(workdir, result, backend="et", route=route, settings={"method": method, "basis": basis, "hessian_workers": hessian_workers})
        return replace(result, manifest_path=manifest)
    root = Path(workdir).resolve(); root.mkdir(parents=True, exist_ok=True)
    counter = {"value": 0}
    counter_lock = Lock()
    def evaluate(coords):
        with counter_lock:
            counter["value"] += 1
            target = root / f"point-{counter['value']:04d}"
        try:
            result = evaluate_et_point(target, atoms, coords, method=method, basis=basis, executable=executable, timeout=timeout, gradient_mode="analytic", memory_gb=8)
            if result.gradient_hartree_per_bohr is None:
                raise RuntimeError("eT returned no analytic gradient")
            return result.energy_hartree, result.gradient_hartree_per_bohr
        except Exception:
            if cleanup_failed_points:
                shutil.rmtree(target, ignore_errors=True)
            raise
    result = optimize_and_hessian(coordinates_angstrom, evaluate, max_iterations=max_iterations, gradient_tolerance=gradient_tolerance, hessian_step_bohr=hessian_step_bohr, hessian_workers=hessian_workers)
    manifest = write_opt_hessian_manifest(root, result, backend="et", route=route, settings={"method": method, "basis": basis, "hessian_workers": hessian_workers, "timeout_s": timeout})
    return replace(result, manifest_path=manifest)

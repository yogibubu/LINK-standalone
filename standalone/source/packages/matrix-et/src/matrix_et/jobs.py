from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

from matrix_core import CalculationLaunchAuthorization, CalculationResources

from matrix_engines import (
    ExternalQMJobStatus,
    ExternalQMProgramSpec,
    ExternalQMRunResult,
    external_qm_job_status,
    run_external_qm_job,
)


ET_SPEC = ExternalQMProgramSpec(
    name="eT",
    default_executable="eT_launch.py",
    env_var="MATRIX_ET_EXE",
    input_candidates=("et.inp", "eT.inp", "input.inp"),
    output_suffix=".out",
    normal_markers=("eT terminated successfully!",),
    error_markers=("ERROR", "Error termination", "Traceback"),
    pid_file="et.pid",
)


def et_job_status(
    workdir: Path | str,
    *,
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
) -> ExternalQMJobStatus:
    return external_qm_job_status(
        workdir,
        ET_SPEC,
        input_path=input_path,
        output_path=output_path,
    )


def run_et_job(
    workdir: Path | str,
    *,
    executable: str | None = None,
    input_path: Path | str | None = None,
    output_path: Path | str | None = None,
    background: bool = False,
    timeout: float | None = None,
    env: Mapping[str, str] | None = None,
    extra_args: Sequence[str] = (),
    resources: CalculationResources | None = None,
    launch_authorization: CalculationLaunchAuthorization | None = None,
) -> ExternalQMRunResult:
    return run_external_qm_job(
        workdir,
        ET_SPEC,
        executable=executable,
        input_path=input_path,
        output_path=output_path,
        background=background,
        timeout=timeout,
        env=env,
        extra_args=extra_args,
        resources=resources,
        launch_authorization=launch_authorization,
    )

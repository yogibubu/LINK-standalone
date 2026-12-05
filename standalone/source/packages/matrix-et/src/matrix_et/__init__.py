"""MATRIX adapter for the eT electronic-structure program."""

from .jobs import ET_SPEC, et_job_status, run_et_job
from .points import (
    ETPointResult,
    ET_STATE_VECTOR_REPRESENTATION,
    evaluate_et_point,
    read_et_state_vector,
    read_et_state_vectors,
)
from .parsers import ET_OUTPUT_FORMAT, read_et_output_geometry
from .writers import write_et_point_input
from .spectroscopy import (
    ExcitedState,
    StateMatch,
    UVVisSpectrum,
    UV_VIS_SCHEMA,
    build_uv_vis_spectrum,
    track_excited_states,
    write_uv_vis_csv,
)


def run_et_opt_hessian(*args, **kwargs):
    """Load the optional native eT optimization bridge only when requested."""

    from .optimization import run_et_opt_hessian as implementation

    return implementation(*args, **kwargs)

__all__ = [
    "ETPointResult",
    "ET_STATE_VECTOR_REPRESENTATION",
    "ET_SPEC",
    "ET_OUTPUT_FORMAT",
    "et_job_status",
    "evaluate_et_point",
    "read_et_state_vector",
    "read_et_state_vectors",
    "read_et_output_geometry",
    "run_et_job",
    "write_et_point_input",
    "run_et_opt_hessian",
    "ExcitedState",
    "StateMatch",
    "UVVisSpectrum",
    "UV_VIS_SCHEMA",
    "build_uv_vis_spectrum",
    "track_excited_states",
    "write_uv_vis_csv",
]

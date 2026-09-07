from __future__ import annotations

from threading import Lock
from types import SimpleNamespace

import numpy as np
import pytest


def test_excited_state_tracking_keeps_initial_anchor_as_nonblocking_audit() -> None:
    from matrix_apoc import StateFingerprint
    from matrix_link import PointEvaluationResult
    from matrix_link.optimizer import GeometryEvaluationService, OptimizerEvaluation

    service = object.__new__(GeometryEvaluationService)
    service.backend = SimpleNamespace(
        electronic_state=1,
        state_tracking="apoc",
        state_tracking_minimum_overlap=0.70,
        state_tracking_ambiguity_margin=0.05,
        reuse_density_projection=False,
    )
    service._lock = Lock()
    service._state_reference = None
    service._state_anchor = None

    representation = "test-transition-density.v1"
    manifolds = {
        0: (
            StateFingerprint(1, np.asarray([1.0, 0.0]), representation, -9.90),
            StateFingerprint(2, np.asarray([0.0, 1.0]), representation, -9.80),
        ),
        1: (
            StateFingerprint(1, np.asarray([-0.6, 0.8]), representation, -9.91),
            StateFingerprint(2, np.asarray([0.8, 0.6]), representation, -9.82),
        ),
        2: (
            StateFingerprint(1, np.asarray([0.28, 0.96]), representation, -9.84),
            StateFingerprint(2, np.asarray([-0.96, 0.28]), representation, -9.93),
        ),
    }
    service._state_fingerprints = lambda result: manifolds[result.point_index]

    def follow(index: int) -> OptimizerEvaluation:
        result = service._follow_electronic_state(
            PointEvaluationResult(index, 0.0, energy_hartree=-10.0)
        )
        return OptimizerEvaluation(
            q=np.zeros(1),
            coordinates_angstrom=np.zeros((1, 3)),
            result=result,
        )

    initial = follow(0)
    assert initial.result.execution["state_anchor_overlap"] == pytest.approx(1.0)
    service.accept_electronic_state(initial)

    intermediate = follow(1)
    assert intermediate.result.execution["selected_electronic_state"] == 2
    service.accept_electronic_state(intermediate)

    final = follow(2)
    audit = final.result.execution
    assert audit["selected_electronic_state"] == 1
    assert audit["state_reference_id"] == 2
    assert audit["state_overlap"] == pytest.approx(0.8)
    assert audit["state_anchor_reference_id"] == 1
    assert audit["state_anchor_overlap"] == pytest.approx(0.28)
    assert audit["state_anchor_status"] == "available"
    assert audit["state_reference_policy"] == (
        "previous_accepted_with_initial_anchor_audit"
    )

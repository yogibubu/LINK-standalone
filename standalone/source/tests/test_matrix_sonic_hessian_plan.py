from types import SimpleNamespace

import numpy as np


def test_energy_hessian_uses_one_positive_point_for_non_total_irreps(monkeypatch, tmp_path):
    from matrix_link import sonic_hessian as module

    definition = SimpleNamespace(
        rank=2,
        point_group="D2h",
        gics=(
            SimpleNamespace(
                name="AgStr001", identifier="GIC001", family="STRETCH", irrep="Ag"
            ),
            SimpleNamespace(
                name="AuOuPl001", identifier="GIC002", family="OUT_OF_PLANE", irrep="Au"
            ),
        ),
    )
    monkeypatch.setattr(module, "read_gic_definition_from_xyzin", lambda _path: definition)

    plan = module.plan_sonic_hessian(tmp_path / "frozen.xyzin", property_source="energy")

    assert [point.key for point in plan.points] == [
        "center",
        "q001-minus",
        "q001-plus",
        "q002-plus",
    ]
    force_constants = module.sonic_hessian_from_energies(
        plan,
        {
            "center": 0.0,
            "q001-minus": 0.5 * 2.0 * 0.01**2,
            "q001-plus": 0.5 * 2.0 * 0.01**2,
            "q002-plus": 0.5 * 3.0 * 0.01**2,
        },
    )
    assert np.allclose(force_constants, np.diag((2.0, 3.0)))


def test_cartesian_gradient_hessian_keeps_both_sides_for_every_irrep(
    monkeypatch, tmp_path
):
    from matrix_link import sonic_hessian as module

    definition = SimpleNamespace(
        rank=1,
        point_group="D2h",
        gics=(
            SimpleNamespace(
                name="AuOuPl001", identifier="GIC001", family="OUT_OF_PLANE", irrep="Au"
            ),
        ),
    )
    monkeypatch.setattr(module, "read_gic_definition_from_xyzin", lambda _path: definition)

    plan = module.plan_sonic_hessian(
        tmp_path / "frozen.xyzin", property_source="cartesian-gradient"
    )

    assert [point.key for point in plan.points] == [
        "center",
        "q001-minus",
        "q001-plus",
    ]

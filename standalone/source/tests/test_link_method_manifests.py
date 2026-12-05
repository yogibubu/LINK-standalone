from pathlib import Path

import pytest

from matrix_link.protocol_manifest import (
    LINK_METHOD_MANIFEST_DIR,
    LINK_PROTOCOL_VERSION,
    load_link_optimizer_protocol,
    validate_method_manifest_collection,
    validate_runtime_optimizer_settings,
)


def test_all_qm_backend_method_manifests_bind_to_frozen_link_protocol():
    repository_root = Path(__file__).resolve().parents[1]
    manifests = validate_method_manifest_collection(repository_root / LINK_METHOD_MANIFEST_DIR)
    assert len(manifests) == 11
    assert {payload["program"] for payload in manifests} == {
        "xTB",
        "ORCA",
        "PySCF",
        "eT",
        "Gaussian",
        "Gaussian + MATRIX ZAFF",
        "PyFock",
    }
    assert all(
        payload["optimizer_protocol_version"] == LINK_PROTOCOL_VERSION for payload in manifests
    )
    assert all(payload["reuse_existing_link_algorithms"] is True for payload in manifests)
    assert all(payload["molecule_specific_optimizer_patches"] is False for payload in manifests)


def test_hessian_guess_and_physical_hessian_have_distinct_b_prime_contracts():
    contract = load_link_optimizer_protocol().payload["hessian_contract"]
    assert contract["external_initial_guess_transform"] == (
        "linear_congruence_without_B_prime_for_approximate_lower_level_seeds"
    )
    assert contract["external_initial_guess_B_prime"] == (
        "reserved_for_same_level_physical_Hessians_not_approximate_initial_preconditioners"
    )
    assert contract["physical_final_hessian_transform"] == (
        "exact_coordinate_transform_with_B_prime_for_curvilinear_SONIC"
    )
    assert contract["primitive_to_SONIC"] == (
        "physical_cartesian_tangent_congruence_without_coefficient_pseudoinverse"
    )
    assert contract["secant_preservation"] == ("mandatory_no_post_update_spectral_conditioning")
    assert contract["soft_stiff_decoupling"].startswith("forbidden_")
    assert contract["bad_model_reset"].endswith("never_metric_diagonal")


def test_transition_state_branching_contract_is_frozen_and_backend_independent():
    contract = load_link_optimizer_protocol().payload["transition_state_branching"]

    assert contract["coordinate_chart"] == (
        "independent_full_nonredundant_SYCART_all_irreps_per_branch"
    )
    assert contract["mode_resolution"] == ("group_projector_in_near_degenerate_imaginary_subspace")
    assert contract["restart"].startswith("atomic_orchestrator_checkpoint")
    assert "content_hashed_electronic_restart" in contract["restart"]
    assert contract["failure_policy"].startswith("fail_closed")


def test_higher_index_minimum_descent_contract_selects_order_parameter_orbits():
    contract = load_link_optimizer_protocol().payload["higher_index_minimum_descent"]

    assert "symmetry_inequivalent" in contract["degenerate_mode_policy"]
    assert contract["coordinate_chart"] == (
        "independent_full_nonredundant_SYCART_all_irreps_per_branch"
    )
    assert contract["sign_policy"].startswith("omit_a_signed_duplicate")
    assert contract["gradient_symmetry"].startswith("released_after")


def test_runtime_accepts_explicit_gdiis_experiment_controls():
    from matrix_link import OptimizerSettings

    validate_runtime_optimizer_settings(OptimizerSettings(gdiis_start=5))
    validate_runtime_optimizer_settings(OptimizerSettings(gdiis_history=5))
    with pytest.raises(ValueError, match="adaptive_fd_mode"):
        validate_runtime_optimizer_settings(OptimizerSettings(adaptive_fd_mode=False))
    for update in ("auto", "bfgs", "bofill", "bfgs_bofill"):
        validate_runtime_optimizer_settings(OptimizerSettings(hessian_update=update))
    with pytest.raises(ValueError, match="symmetrize_analytic_gradients"):
        validate_runtime_optimizer_settings(OptimizerSettings(symmetrize_analytic_gradients=False))


def test_runtime_accepts_general_coordinate_schedule_profiles():
    from matrix_link import OptimizerSettings

    for schedule in ("joint", "inter-intra-joint", "inter-intra-micro"):
        validate_runtime_optimizer_settings(OptimizerSettings(coordinate_schedule=schedule))


def test_runtime_accepts_declared_optional_line_search():
    from matrix_link import OptimizerSettings

    validate_runtime_optimizer_settings(OptimizerSettings(line_search_reductions=3))


@pytest.mark.parametrize("model", ("berny", "almloef"))
def test_runtime_accepts_external_optimizer_initial_hessian_models(model):
    from matrix_link import OptimizerSettings

    validate_runtime_optimizer_settings(OptimizerSettings(initial_hessian_model=model))


def test_geometry_seed_one_sided_profile_is_frozen_and_consistent():
    from matrix_link import OptimizerSettings

    settings = OptimizerSettings(
        convergence_profile="geometry_seed",
        prefer_analytic_gradient=False,
        fd_stencil_policy="one_sided_only",
    )
    validate_runtime_optimizer_settings(settings)
    assert settings.two_sided is False
    assert settings.one_sided_until_convergence is True
    assert settings.final_gradient_verification is False

from matrix_qm import default_initial_hessian_level


def test_default_initial_hessian_levels_follow_method_hierarchy() -> None:
    hybrid = default_initial_hessian_level("PBE0", "def2-TZVP")
    double_hybrid = default_initial_hessian_level("revDSD-PBEP86-D4", "def2-TZVP")
    coupled_cluster = default_initial_hessian_level("CCSD(T)", "cc-pVTZ")

    assert (hybrid.level, hybrid.method, hybrid.basis) == ("L0", "HF", "STO-3G")
    assert (double_hybrid.level, double_hybrid.method, double_hybrid.basis) == (
        "L1",
        "PBE0",
        "def2-SVP",
    )
    assert (
        coupled_cluster.level,
        coupled_cluster.method,
        coupled_cluster.basis,
    ) == ("L2", "MP2", "cc-pVTZ")

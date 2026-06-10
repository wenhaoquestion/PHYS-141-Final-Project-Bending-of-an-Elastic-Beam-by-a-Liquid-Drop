import numpy as np

from src.elastocapillary_solver import gamma_hat_from_l_over_lec, solve_pinned_contact, solve_shooting


def test_solver_smoke_moderate_case():
    solution = solve_shooting(Gamma=1.0, alpha=np.pi / 2.0, A=1.0, kappa=1.0, n_points=120, max_nfev=700)
    assert solution.success
    assert np.isfinite(solution.Theta)
    assert np.isfinite(solution.D)
    assert solution.D > 0.0
    assert solution.X > 0.0
    assert solution.scaled_residual_norm < 1.0e-4
    assert abs(solution.area_half - 0.5) < 1.0e-4


def test_solver_lower_meniscus_branch_has_signed_pressure():
    solution = solve_shooting(
        Gamma=1.0,
        alpha=np.deg2rad(120.0),
        A=1.0,
        kappa=1.0,
        n_points=80,
        max_nfev=1800,
        residual_tol=1.0e-3,
        meniscus_branch="lower",
    )
    assert solution.success
    assert solution.beta < 0.0
    assert solution.P < 0.0
    assert solution.scaled_residual_norm < 1.0e-3


def test_pinned_solver_smoke_py_fig4_scaling():
    solution = solve_pinned_contact(
        area_ratio=0.3,
        gamma_hat=gamma_hat_from_l_over_lec(3.4),
        n_points=100,
        max_nfev=350,
        residual_tol=1.0e-4,
    )
    assert solution.success
    assert np.isfinite(solution.tip_distance_ratio)
    assert 0.0 < solution.tip_distance_ratio <= 1.05
    assert abs(solution.D - 0.5) < 1.0e-4
    assert abs(solution.area_half - solution.A / 2.0) < 1.0e-4

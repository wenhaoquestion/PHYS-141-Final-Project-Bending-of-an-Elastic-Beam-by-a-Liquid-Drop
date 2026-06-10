#include "elastocapillary/constants.hpp"
#include "elastocapillary/solver.hpp"

#include <cassert>
#include <cmath>

int main() {
    const auto solution = elastocapillary::solve_shooting(
        1.0,
        elastocapillary::pi / 2.0,
        1.0,
        1.0,
        120,
        std::nullopt,
        elastocapillary::default_beta_min,
        1.0e-4,
        1200);

    assert(solution.success);
    assert(std::isfinite(solution.Theta()));
    assert(std::isfinite(solution.D()));
    assert(solution.D() > 0.0);
    assert(solution.X() > 0.0);
    assert(solution.scaled_residual_norm < 1.0e-4);
    assert(std::abs(solution.area_half - 0.5) < 1.0e-4);

    const auto asm_solution = elastocapillary::solve_shooting_backend(
        elastocapillary::SolverBackend::Assembly,
        1.0,
        elastocapillary::pi / 2.0,
        1.0,
        1.0,
        120,
        std::nullopt,
        elastocapillary::default_beta_min,
        1.0e-4,
        1200);

    assert(asm_solution.success);
    assert(std::abs(asm_solution.Theta() - solution.Theta()) < 1.0e-8);
    assert(std::abs(asm_solution.D() - solution.D()) < 1.0e-8);
    assert(std::abs(asm_solution.X() - solution.X()) < 1.0e-8);

    const auto lower_meniscus = elastocapillary::solve_shooting_backend(
        elastocapillary::SolverBackend::Assembly,
        1.0,
        120.0 * elastocapillary::pi / 180.0,
        1.0,
        1.0,
        80,
        std::nullopt,
        elastocapillary::default_beta_min,
        1.0e-3,
        1800,
        1.0e-7,
        1.0e-9,
        elastocapillary::MeniscusBranch::Lower);

    assert(lower_meniscus.success);
    assert(lower_meniscus.beta() < 0.0);
    assert(lower_meniscus.P() < 0.0);
    assert(lower_meniscus.scaled_residual_norm < 1.0e-3);

    const auto pinned = elastocapillary::solve_pinned_contact(
        0.3,
        elastocapillary::gamma_hat_from_l_over_lec(3.4),
        1.0,
        1.0,
        100,
        std::nullopt,
        elastocapillary::default_beta_min,
        1.0e-4,
        500);

    assert(pinned.success);
    assert(std::isfinite(pinned.tip_distance_ratio()));
    assert(pinned.tip_distance_ratio() > 0.0);
    assert(pinned.tip_distance_ratio() <= 1.05);
    assert(std::abs(pinned.D() - 0.5) < 1.0e-4);
    assert(std::abs(pinned.area_half - pinned.A / 2.0) < 1.0e-4);

    const auto asm_pinned = elastocapillary::solve_pinned_contact_backend(
        elastocapillary::SolverBackend::Assembly,
        0.3,
        elastocapillary::gamma_hat_from_l_over_lec(3.4),
        1.0,
        1.0,
        100,
        std::nullopt,
        elastocapillary::default_beta_min,
        1.0e-4,
        500);

    assert(asm_pinned.success);
    assert(std::abs(asm_pinned.tip_distance_ratio() - pinned.tip_distance_ratio()) < 1.0e-8);

    return 0;
}

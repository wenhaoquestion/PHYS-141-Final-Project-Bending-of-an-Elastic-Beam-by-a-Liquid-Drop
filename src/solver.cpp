#include "elastocapillary/solver.hpp"

#include "elastocapillary/constants.hpp"
#include "elastocapillary/geometry.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>

namespace elastocapillary {
namespace {

using Mat6 = std::array<std::array<double, 6>, 6>;

#if defined(ELASTOCAPILLARY_HAS_ARM64_ASM)
extern "C" void ode_rhs_arm64(const double* z, double P, double kappa, double* out);
extern "C" void dormand_prince_step_arm64(
    const double* y,
    double h,
    double P,
    double kappa,
    double* y5,
    double* error);
extern "C" void normal_equations_arm64(const double* jac, const double* residual, double* jtj, double* g);
#endif

thread_local SolverBackend active_backend = SolverBackend::Cpp;

struct BackendScope {
    explicit BackendScope(SolverBackend backend) : previous(active_backend) {
        active_backend = backend;
    }

    ~BackendScope() {
        active_backend = previous;
    }

    SolverBackend previous;
};

double degrees(double radians) {
    return radians * 180.0 / pi;
}

bool is_finite(double value) {
    return std::isfinite(value);
}

bool all_finite(const Vec6& values) {
    return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
}

bool all_finite(const Vec7& values) {
    return std::all_of(values.begin(), values.end(), [](double value) { return std::isfinite(value); });
}

double norm(const Vec6& values) {
    double total = 0.0;
    for (const double value : values) {
        total += value * value;
    }
    return std::sqrt(total);
}

double cost(const Vec6& values) {
    double total = 0.0;
    for (const double value : values) {
        total += value * value;
    }
    return 0.5 * total;
}

Vec6 filled6(double value) {
    Vec6 out{};
    out.fill(value);
    return out;
}

Vec6 residual_scale(double gamma, double A) {
    const double force = std::max(1.0, std::abs(gamma));
    const double pressure = std::max(1.0, std::abs(gamma) / std::max(std::sqrt(A), 1.0e-12));
    return Vec6{1.0, force, force, pressure, 1.0, std::max(1.0, A)};
}

Vec6 divide(const Vec6& lhs, const Vec6& rhs) {
    Vec6 out{};
    for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = lhs[i] / rhs[i];
    }
    return out;
}

Vec6 clip_vec(const Vec6& x, const Vec6& lo, const Vec6& hi) {
    Vec6 out{};
    for (std::size_t i = 0; i < x.size(); ++i) {
        out[i] = std::clamp(x[i], lo[i], hi[i]);
    }
    return out;
}

Vec7 add_scaled(const Vec7& y, const Vec7& k, double scale) {
    Vec7 out{};
    for (std::size_t i = 0; i < y.size(); ++i) {
        out[i] = y[i] + scale * k[i];
    }
    return out;
}

Vec7 combine(
    const Vec7& y,
    double h,
    const std::vector<std::pair<double, Vec7>>& terms) {
    Vec7 out = y;
    for (const auto& [coef, k] : terms) {
        for (std::size_t i = 0; i < out.size(); ++i) {
            out[i] += h * coef * k[i];
        }
    }
    return out;
}

struct RkStep {
    Vec7 y5{};
    Vec7 error{};
};

RkStep dormand_prince_step(double t, const Vec7& y, double h, double P, double kappa) {
#if defined(ELASTOCAPILLARY_HAS_ARM64_ASM)
    if (active_backend == SolverBackend::Assembly) {
        RkStep step{};
        dormand_prince_step_arm64(y.data(), h, P, kappa, step.y5.data(), step.error.data());
        return step;
    }
#endif
    const Vec7 k1 = ode_rhs(t, y, P, kappa);
    const Vec7 k2 = ode_rhs(t + h * (1.0 / 5.0), add_scaled(y, k1, h * (1.0 / 5.0)), P, kappa);
    const Vec7 k3 = ode_rhs(
        t + h * (3.0 / 10.0),
        combine(y, h, {{3.0 / 40.0, k1}, {9.0 / 40.0, k2}}),
        P,
        kappa);
    const Vec7 k4 = ode_rhs(
        t + h * (4.0 / 5.0),
        combine(y, h, {{44.0 / 45.0, k1}, {-56.0 / 15.0, k2}, {32.0 / 9.0, k3}}),
        P,
        kappa);
    const Vec7 k5 = ode_rhs(
        t + h * (8.0 / 9.0),
        combine(
            y,
            h,
            {{19372.0 / 6561.0, k1},
             {-25360.0 / 2187.0, k2},
             {64448.0 / 6561.0, k3},
             {-212.0 / 729.0, k4}}),
        P,
        kappa);
    const Vec7 k6 = ode_rhs(
        t + h,
        combine(
            y,
            h,
            {{9017.0 / 3168.0, k1},
             {-355.0 / 33.0, k2},
             {46732.0 / 5247.0, k3},
             {49.0 / 176.0, k4},
             {-5103.0 / 18656.0, k5}}),
        P,
        kappa);
    const Vec7 k7 = ode_rhs(
        t + h,
        combine(
            y,
            h,
            {{35.0 / 384.0, k1},
             {500.0 / 1113.0, k3},
             {125.0 / 192.0, k4},
             {-2187.0 / 6784.0, k5},
             {11.0 / 84.0, k6}}),
        P,
        kappa);

    Vec7 y5 = combine(
        y,
        h,
        {{35.0 / 384.0, k1},
         {500.0 / 1113.0, k3},
         {125.0 / 192.0, k4},
         {-2187.0 / 6784.0, k5},
         {11.0 / 84.0, k6}});
    Vec7 y4 = combine(
        y,
        h,
        {{5179.0 / 57600.0, k1},
         {7571.0 / 16695.0, k3},
         {393.0 / 640.0, k4},
         {-92097.0 / 339200.0, k5},
         {187.0 / 2100.0, k6},
         {1.0 / 40.0, k7}});
    Vec7 error{};
    for (std::size_t i = 0; i < error.size(); ++i) {
        error[i] = y5[i] - y4[i];
    }
    return {y5, error};
}

bool integrate_to(
    double& t,
    Vec7& y,
    double target,
    double P,
    double kappa,
    double rtol,
    double atol) {
    if (target <= t) {
        return true;
    }

    double h = std::min((target - t) / 8.0, 0.02);
    h = std::max(h, 1.0e-6);
    int steps = 0;
    while (t < target) {
        if (++steps > 100000) {
            return false;
        }
        h = std::min(h, target - t);
        const RkStep step = dormand_prince_step(t, y, h, P, kappa);
        if (!all_finite(step.y5) || !all_finite(step.error)) {
            return false;
        }

        double error_norm = 0.0;
        for (std::size_t i = 0; i < y.size(); ++i) {
            const double scale = atol + rtol * std::max(std::abs(y[i]), std::abs(step.y5[i]));
            error_norm = std::max(error_norm, std::abs(step.error[i]) / std::max(scale, 1.0e-30));
        }

        if (error_norm <= 1.0 || h <= 1.0e-12) {
            t += h;
            y = step.y5;
        }

        const double factor = (error_norm == 0.0)
            ? 5.0
            : std::clamp(0.9 * std::pow(error_norm, -0.2), 0.2, 5.0);
        h *= factor;
        if (h <= 1.0e-14) {
            return false;
        }
    }
    return true;
}

struct LeastSquaresResult {
    Vec6 x{};
    Vec6 residual{};
    double cost = std::numeric_limits<double>::infinity();
    double residual_norm = std::numeric_limits<double>::infinity();
    bool success = false;
    int nfev = 0;
};

std::optional<Vec6> solve_linear_system(Mat6 A, Vec6 b) {
    for (int i = 0; i < 6; ++i) {
        int pivot = i;
        double pivot_abs = std::abs(A[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)]);
        for (int row = i + 1; row < 6; ++row) {
            const double value = std::abs(A[static_cast<std::size_t>(row)][static_cast<std::size_t>(i)]);
            if (value > pivot_abs) {
                pivot_abs = value;
                pivot = row;
            }
        }
        if (pivot_abs < 1.0e-18) {
            return std::nullopt;
        }
        if (pivot != i) {
            std::swap(A[static_cast<std::size_t>(i)], A[static_cast<std::size_t>(pivot)]);
            std::swap(b[static_cast<std::size_t>(i)], b[static_cast<std::size_t>(pivot)]);
        }

        const double diag = A[static_cast<std::size_t>(i)][static_cast<std::size_t>(i)];
        for (int col = i; col < 6; ++col) {
            A[static_cast<std::size_t>(i)][static_cast<std::size_t>(col)] /= diag;
        }
        b[static_cast<std::size_t>(i)] /= diag;

        for (int row = 0; row < 6; ++row) {
            if (row == i) {
                continue;
            }
            const double factor = A[static_cast<std::size_t>(row)][static_cast<std::size_t>(i)];
            if (factor == 0.0) {
                continue;
            }
            for (int col = i; col < 6; ++col) {
                A[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] -=
                    factor * A[static_cast<std::size_t>(i)][static_cast<std::size_t>(col)];
            }
            b[static_cast<std::size_t>(row)] -= factor * b[static_cast<std::size_t>(i)];
        }
    }
    return b;
}

void compute_normal_equations(const std::array<Vec6, 6>& jac, const Vec6& r, Mat6& jtj, Vec6& g) {
#if defined(ELASTOCAPILLARY_HAS_ARM64_ASM)
    if (active_backend == SolverBackend::Assembly) {
        normal_equations_arm64(&jac[0][0], r.data(), &jtj[0][0], g.data());
        return;
    }
#endif
    jtj = Mat6{};
    g = Vec6{};
    for (int row = 0; row < 6; ++row) {
        for (int col = 0; col < 6; ++col) {
            g[static_cast<std::size_t>(col)] +=
                jac[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] *
                r[static_cast<std::size_t>(row)];
            for (int col2 = 0; col2 < 6; ++col2) {
                jtj[static_cast<std::size_t>(col)][static_cast<std::size_t>(col2)] +=
                    jac[static_cast<std::size_t>(row)][static_cast<std::size_t>(col)] *
                    jac[static_cast<std::size_t>(row)][static_cast<std::size_t>(col2)];
            }
        }
    }
}

LeastSquaresResult bounded_least_squares(
    const std::function<Vec6(const Vec6&)>& fun,
    const Vec6& initial_guess,
    const Vec6& lo,
    const Vec6& hi,
    int max_nfev,
    double residual_tol) {
    LeastSquaresResult result;
    Vec6 x = clip_vec(initial_guess, lo, hi);
    Vec6 r = fun(x);
    int nfev = 1;
    double c = cost(r);
    double lambda = 1.0e-3;

    result = {x, r, c, norm(r), norm(r) < residual_tol, nfev};

    while (nfev < max_nfev && norm(r) >= residual_tol) {
        std::array<Vec6, 6> jac{};
        for (int col = 0; col < 6 && nfev < max_nfev; ++col) {
            const std::size_t j = static_cast<std::size_t>(col);
            double step = 1.0e-6 * (std::abs(x[j]) + 1.0);
            step = std::max(step, 1.0e-8);
            Vec6 xp = x;
            Vec6 xm = x;
            const bool can_plus = x[j] + step <= hi[j];
            const bool can_minus = x[j] - step >= lo[j];
            if (can_plus && can_minus) {
                xp[j] += step;
                xm[j] -= step;
                const Vec6 rp = fun(xp);
                const Vec6 rm = fun(xm);
                nfev += 2;
                for (int row = 0; row < 6; ++row) {
                    jac[static_cast<std::size_t>(row)][j] =
                        (rp[static_cast<std::size_t>(row)] - rm[static_cast<std::size_t>(row)]) / (2.0 * step);
                }
            } else if (can_plus) {
                xp[j] += step;
                const Vec6 rp = fun(xp);
                ++nfev;
                for (int row = 0; row < 6; ++row) {
                    jac[static_cast<std::size_t>(row)][j] =
                        (rp[static_cast<std::size_t>(row)] - r[static_cast<std::size_t>(row)]) / step;
                }
            } else if (can_minus) {
                xm[j] -= step;
                const Vec6 rm = fun(xm);
                ++nfev;
                for (int row = 0; row < 6; ++row) {
                    jac[static_cast<std::size_t>(row)][j] =
                        (r[static_cast<std::size_t>(row)] - rm[static_cast<std::size_t>(row)]) / step;
                }
            }
        }

        Mat6 jtj{};
        Vec6 g{};
        compute_normal_equations(jac, r, jtj, g);

        bool accepted = false;
        Vec6 best_trial = x;
        Vec6 best_trial_residual = r;
        double best_trial_cost = c;

        for (int damping_attempt = 0; damping_attempt < 8 && nfev < max_nfev; ++damping_attempt) {
            Mat6 system = jtj;
            Vec6 rhs{};
            for (int i = 0; i < 6; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                const double diag_scale = std::max(system[idx][idx], 1.0);
                system[idx][idx] += lambda * diag_scale;
                rhs[idx] = -g[idx];
            }
            const std::optional<Vec6> delta_opt = solve_linear_system(system, rhs);
            if (!delta_opt) {
                lambda *= 10.0;
                continue;
            }
            const Vec6 delta = *delta_opt;
            double delta_norm = norm(delta);
            if (delta_norm < 1.0e-12 * (norm(x) + 1.0)) {
                result = {x, r, c, norm(r), norm(r) < residual_tol, nfev};
                return result;
            }

            double alpha = 1.0;
            for (int line_attempt = 0; line_attempt < 12 && nfev < max_nfev; ++line_attempt) {
                Vec6 trial = x;
                for (int i = 0; i < 6; ++i) {
                    const std::size_t idx = static_cast<std::size_t>(i);
                    trial[idx] = std::clamp(x[idx] + alpha * delta[idx], lo[idx], hi[idx]);
                }
                const Vec6 trial_residual = fun(trial);
                ++nfev;
                const double trial_cost = cost(trial_residual);
                if (trial_cost < best_trial_cost) {
                    best_trial = trial;
                    best_trial_residual = trial_residual;
                    best_trial_cost = trial_cost;
                }
                if (trial_cost < c) {
                    x = trial;
                    r = trial_residual;
                    c = trial_cost;
                    lambda = std::max(lambda * 0.3, 1.0e-12);
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }

            if (accepted) {
                break;
            }
            lambda = std::min(lambda * 10.0, 1.0e12);
        }

        if (!accepted && best_trial_cost < c) {
            x = best_trial;
            r = best_trial_residual;
            c = best_trial_cost;
            accepted = true;
        }

        const double rnorm = norm(r);
        if (rnorm < result.residual_norm) {
            result = {x, r, c, rnorm, rnorm < residual_tol, nfev};
        }
        if (!accepted) {
            break;
        }
    }

    const double final_norm = norm(r);
    if (final_norm < result.residual_norm) {
        result = {x, r, c, final_norm, final_norm < residual_tol, nfev};
    } else {
        result.nfev = nfev;
    }
    return result;
}

double small_gamma_slope(double alpha) {
    const double denominator = 3.0 * (alpha - std::sin(alpha) * std::cos(alpha));
    if (std::abs(denominator) < 1.0e-12) {
        return 1.0;
    }
    return std::pow(std::sin(alpha), 3.0) / denominator;
}

double beta_from_flat_pinned_area(double A, double half_length, double beta_min) {
    const double target = A / std::max(half_length * half_length, 1.0e-12);
    double lo = beta_min * 1.01;
    double hi = pi - beta_min * 1.01;
    double flo = circular_segment_factor(lo) - target;
    double fhi = circular_segment_factor(hi) - target;
    if (!std::isfinite(flo) || !std::isfinite(fhi) || flo * fhi > 0.0) {
        return std::clamp(1.5 * target, lo, hi);
    }
    for (int i = 0; i < 100; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double fmid = circular_segment_factor(mid) - target;
        if (std::abs(fmid) < 1.0e-13 || std::abs(hi - lo) < 1.0e-13) {
            return mid;
        }
        if (flo * fmid <= 0.0) {
            hi = mid;
            fhi = fmid;
        } else {
            lo = mid;
            flo = fmid;
        }
        (void)fhi;
    }
    return 0.5 * (lo + hi);
}

bool valid_signed_beta(double beta, double beta_min) {
    const double b = std::abs(beta);
    return b > beta_min && b < pi - beta_min;
}

double clamp_signed_beta(double beta, double beta_min) {
    const double sign = beta < 0.0 ? -1.0 : 1.0;
    const double b = std::clamp(std::abs(beta), beta_min * 1.01, pi - beta_min * 1.01);
    return sign * b;
}

Vec6 signed_meniscus_initial_guess(
    double Gamma,
    double alpha,
    double A,
    double kappa,
    double beta,
    double length_scale) {
    const double gamma = gamma_from_Gamma(Gamma, A, kappa);
    const double factor = std::max(std::abs(circular_segment_factor(beta)), 1.0e-12);
    const double flat_length = std::sqrt(std::max(A / factor, 1.0e-12));
    const double D = std::max(flat_length, length_scale);
    const double X_guess = std::max(D, 1.0e-12);
    const double P = gamma * std::sin(beta) / X_guess;
    const double theta_target = alpha - beta;
    const double m0 = 2.0 * theta_target / std::max(D, 1.0e-12);
    const double lam0 = gamma * std::cos(beta);
    const double mu0 = 0.0;
    return Vec6{m0, lam0, mu0, P, D, beta};
}

std::pair<Vec6, Vec6> bounds(double A, double kappa, double Gamma, double beta_min, MeniscusBranch meniscus_branch) {
    const double length = std::max(std::sqrt(A), 1.0);
    const double force = std::max(std::abs(gamma_from_Gamma(Gamma, A, kappa)), 1.0);
    double beta_lower = beta_min;
    double beta_upper = pi - beta_min;
    if (meniscus_branch == MeniscusBranch::Lower) {
        beta_lower = -pi + beta_min;
        beta_upper = -beta_min;
    } else if (meniscus_branch == MeniscusBranch::Auto) {
        beta_lower = -pi + beta_min;
    }
    Vec6 lower{
        -100.0 * force,
        -500.0 * force,
        -500.0 * force,
        -500.0 * force / length,
        1.0e-6 * length,
        beta_lower,
    };
    Vec6 upper{
        100.0 * force,
        500.0 * force,
        500.0 * force,
        500.0 * force / length,
        20.0 * length,
        beta_upper,
    };
    return {lower, upper};
}

std::pair<Vec6, Vec6> pinned_bounds(double gamma_hat, double rod_length, double kappa, double beta_min) {
    const double gamma = gamma_from_gamma_hat(gamma_hat, rod_length, kappa);
    const double force = std::max(std::abs(gamma), 1.0);
    const double half_length = 0.5 * rod_length;
    Vec6 lower{
        -200.0 * force,
        -1000.0 * force,
        -1000.0 * force,
        -1000.0 * force / std::max(rod_length, 1.0e-12),
        0.2 * half_length,
        -pi + beta_min,
    };
    Vec6 upper{
        200.0 * force,
        1000.0 * force,
        1000.0 * force,
        1000.0 * force / std::max(rod_length, 1.0e-12),
        2.5 * half_length,
        pi - beta_min,
    };
    return {lower, upper};
}

std::vector<Vec6> candidate_guesses(
    double Gamma,
    double alpha,
    double A,
    double kappa,
    double beta_min,
    const std::optional<Vec6>& initial_guess,
    MeniscusBranch meniscus_branch) {
    std::vector<Vec6> guesses;
    if (initial_guess) {
        guesses.push_back(*initial_guess);
    }

    const bool include_upper = meniscus_branch == MeniscusBranch::Upper || meniscus_branch == MeniscusBranch::Auto;
    const bool include_lower = meniscus_branch == MeniscusBranch::Lower || meniscus_branch == MeniscusBranch::Auto;
    const double length_scale = std::max(std::sqrt(A), 1.0);

    if (include_upper) {
        guesses.push_back(flat_initial_guess(Gamma, alpha, A, kappa, beta_min));
    }
    if (include_lower) {
        for (const double beta_seed : {-0.25, -0.50, -0.85, -1.20}) {
            const double beta = clamp_signed_beta(beta_seed, beta_min);
            guesses.push_back(signed_meniscus_initial_guess(Gamma, alpha, A, kappa, beta, length_scale));
            Vec6 longer = guesses.back();
            longer[4] *= 1.45;
            longer[0] *= 1.0 / 1.45;
            guesses.push_back(longer);
        }
    }

    if (!guesses.empty()) {
        Vec6 base = guesses.front();
        for (const double dbeta : {-0.25, -0.10, 0.10, 0.25}) {
            Vec6 guess = base;
            guess[5] = clamp_signed_beta(guess[5] + dbeta, beta_min);
            guesses.push_back(guess);
        }
        for (const double scale : {0.75, 1.25}) {
            Vec6 guess = base;
            guess[4] = std::max(guess[4] * scale, 1.0e-6);
            guesses.push_back(guess);
        }
    }

    const auto [lo, hi] = bounds(A, kappa, Gamma, beta_min, meniscus_branch);
    std::vector<Vec6> clean;
    for (const Vec6& guess : guesses) {
        Vec6 clipped{};
        for (std::size_t i = 0; i < clipped.size(); ++i) {
            clipped[i] = std::clamp(guess[i], lo[i] + 1.0e-12, hi[i] - 1.0e-12);
        }
        bool duplicate = false;
        for (const Vec6& existing : clean) {
            bool same = true;
            for (std::size_t i = 0; i < existing.size(); ++i) {
                if (std::round(existing[i] * 1.0e10) != std::round(clipped[i] * 1.0e10)) {
                    same = false;
                    break;
                }
            }
            if (same) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            clean.push_back(clipped);
        }
    }
    return clean;
}

std::vector<Vec6> pinned_candidate_guesses(
    double area_ratio,
    double gamma_hat,
    double rod_length,
    double kappa,
    double beta_min,
    const std::optional<Vec6>& initial_guess,
    bool wide) {
    std::vector<Vec6> guesses;
    if (initial_guess) {
        guesses.push_back(*initial_guess);
    }
    const Vec6 base = flat_pinned_initial_guess(area_ratio, gamma_hat, rod_length, kappa, beta_min);
    guesses.push_back(base);

    const double half_length = 0.5 * rod_length;
    const double gamma = gamma_from_gamma_hat(gamma_hat, rod_length, kappa);
    for (const double dbeta : {-0.45, -0.20, 0.20, 0.45}) {
        const double beta = clamp_signed_beta(base[5] + dbeta, beta_min);
        const double P = gamma * std::sin(beta) / half_length;
        guesses.push_back(Vec6{P * half_length / (2.0 * kappa), gamma * std::cos(beta), 0.0, P, half_length, beta});
    }
    if (wide) {
        for (int i = 0; i < 10; ++i) {
            const double beta_abs = 0.04 + (pi - 0.08) * static_cast<double>(i) / 9.0;
            for (const double beta : {beta_abs, -beta_abs}) {
                const double P = gamma * std::sin(beta) / half_length;
                guesses.push_back(Vec6{P * half_length / (2.0 * kappa), gamma * std::cos(beta), 0.0, P, half_length, beta});
                guesses.push_back(Vec6{-P * half_length / (2.0 * kappa), gamma * std::cos(beta), 0.0, P, half_length, beta});
            }
        }
    }

    const auto [lo, hi] = pinned_bounds(gamma_hat, rod_length, kappa, beta_min);
    std::vector<Vec6> clean;
    for (const Vec6& guess : guesses) {
        const Vec6 clipped = clip_vec(guess, lo, hi);
        bool duplicate = false;
        for (const Vec6& existing : clean) {
            bool same = true;
            for (std::size_t i = 0; i < existing.size(); ++i) {
                if (std::round(existing[i] * 1.0e10) != std::round(clipped[i] * 1.0e10)) {
                    same = false;
                    break;
                }
            }
            if (same) {
                duplicate = true;
                break;
            }
        }
        if (!duplicate) {
            clean.push_back(clipped);
        }
    }
    return clean;
}

std::optional<Vec6> raw_theta_branch_residual(
    const Vec6& unknowns,
    double alpha,
    double theta_target,
    double A,
    double kappa,
    double beta_min,
    double rtol = 1.0e-7,
    double atol = 1.0e-9) {
    const double m0 = unknowns[0];
    const double lam0 = unknowns[1];
    const double mu0 = unknowns[2];
    const double Gamma = unknowns[3];
    const double P = unknowns[4];
    const double D = unknowns[5];
    const double beta = alpha - theta_target;
    (void)m0;
    (void)lam0;
    (void)mu0;

    if (!valid_signed_beta(beta, beta_min) || Gamma <= 0.0 || D <= 0.0) {
        return std::nullopt;
    }
    const double gamma = gamma_from_Gamma(Gamma, A, kappa);
    const Vec6 shooting_unknowns{unknowns[0], unknowns[1], unknowns[2], P, D, beta};
    const auto integrated = integrate_from_unknowns(
        shooting_unknowns,
        Gamma,
        alpha,
        A,
        kappa,
        300,
        rtol,
        atol,
        false);
    if (!integrated) {
        return std::nullopt;
    }
    const Vec7& end = integrated->end;
    const double X = end[0];
    const double Theta = end[2];
    const double mD = end[3];
    const double lamD = end[4];
    const double muD = end[5];
    const double area_integral = end[6];
    if (X <= 1.0e-10 || !all_finite(end)) {
        return std::nullopt;
    }
    const double area_half = area_integral + 0.5 * X * X * circular_segment_factor(beta);
    return Vec6{
        mD,
        lamD - gamma * std::cos(beta),
        muD + gamma * std::sin(beta),
        P - gamma * std::sin(beta) / X,
        Theta - theta_target,
        area_half - A / 2.0,
    };
}

Vec6 scaled_theta_branch_residual(
    const Vec6& unknowns,
    double alpha,
    double theta_target,
    double A,
    double kappa,
    double beta_min) {
    const auto residual = raw_theta_branch_residual(unknowns, alpha, theta_target, A, kappa, beta_min);
    if (!residual) {
        return filled6(1.0e4);
    }
    const double Gamma = std::max(unknowns[3], 1.0);
    const double gamma = gamma_from_Gamma(Gamma, A, kappa);
    return divide(*residual, residual_scale(gamma, A));
}

}  // namespace

double ShootingSolution::m0() const {
    return unknowns[0];
}

double ShootingSolution::lambda0() const {
    return unknowns[1];
}

double ShootingSolution::mu0() const {
    return unknowns[2];
}

double ShootingSolution::P() const {
    return unknowns[3];
}

double ShootingSolution::D() const {
    return unknowns[4];
}

double ShootingSolution::beta() const {
    return unknowns[5];
}

double ShootingSolution::X() const {
    return x.empty() ? std::numeric_limits<double>::quiet_NaN() : x.back();
}

double ShootingSolution::Y() const {
    return y.empty() ? std::numeric_limits<double>::quiet_NaN() : y.back();
}

double ShootingSolution::Theta() const {
    return theta.empty() ? std::numeric_limits<double>::quiet_NaN() : theta.back();
}

double ShootingSolution::alpha_degrees() const {
    return degrees(alpha);
}

double ShootingSolution::beta_degrees() const {
    return degrees(beta());
}

double ShootingSolution::theta_degrees() const {
    return degrees(Theta());
}

double ThetaBranchPoint::alpha_degrees() const {
    return degrees(alpha);
}

double ThetaBranchPoint::theta_degrees() const {
    return degrees(theta_target);
}

double PinnedContactSolution::m0() const {
    return unknowns[0];
}

double PinnedContactSolution::lambda0() const {
    return unknowns[1];
}

double PinnedContactSolution::mu0() const {
    return unknowns[2];
}

double PinnedContactSolution::P() const {
    return unknowns[3];
}

double PinnedContactSolution::D() const {
    return unknowns[4];
}

double PinnedContactSolution::beta() const {
    return unknowns[5];
}

double PinnedContactSolution::X() const {
    return x.empty() ? std::numeric_limits<double>::quiet_NaN() : x.back();
}

double PinnedContactSolution::Y() const {
    return y.empty() ? std::numeric_limits<double>::quiet_NaN() : y.back();
}

double PinnedContactSolution::Theta() const {
    return theta.empty() ? std::numeric_limits<double>::quiet_NaN() : theta.back();
}

double PinnedContactSolution::tip_distance() const {
    return 2.0 * X();
}

double PinnedContactSolution::tip_distance_ratio() const {
    return tip_distance() / rod_length;
}

double PinnedContactSolution::l_over_lec() const {
    return std::sqrt(gamma_hat);
}

double PinnedContactSolution::beta_degrees() const {
    return degrees(beta());
}

double PinnedContactSolution::theta_degrees() const {
    return degrees(Theta());
}

double gamma_from_Gamma(double Gamma, double A, double kappa) {
    return Gamma * kappa / A;
}

double gamma_from_gamma_hat(double gamma_hat, double rod_length, double kappa) {
    return gamma_hat * kappa / (rod_length * rod_length);
}

double gamma_hat_from_l_over_lec(double l_over_lec) {
    return l_over_lec * l_over_lec;
}

bool assembly_backend_available() {
#if defined(ELASTOCAPILLARY_HAS_ARM64_ASM)
    return true;
#else
    return false;
#endif
}

const char* solver_backend_name(SolverBackend backend) {
    switch (backend) {
        case SolverBackend::Cpp:
            return "cpp";
        case SolverBackend::Assembly:
            return assembly_backend_available() ? "asm" : "asm-unavailable";
    }
    return "unknown";
}

const char* meniscus_branch_name(MeniscusBranch branch) {
    switch (branch) {
        case MeniscusBranch::Upper:
            return "upper";
        case MeniscusBranch::Lower:
            return "lower";
        case MeniscusBranch::Auto:
            return "auto";
    }
    return "unknown";
}

Vec7 ode_rhs(double, const Vec7& z, double P, double kappa) {
#if defined(ELASTOCAPILLARY_HAS_ARM64_ASM)
    if (active_backend == SolverBackend::Assembly) {
        Vec7 out{};
        ode_rhs_arm64(z.data(), P, kappa, out.data());
        return out;
    }
#endif
    const double x = z[0];
    const double theta = z[2];
    const double m = z[3];
    const double lam = z[4];
    const double mu = z[5];
    return Vec7{
        std::cos(theta),
        std::sin(theta),
        m,
        (-lam * std::sin(theta) + mu * std::cos(theta)) / kappa,
        P * std::sin(theta),
        -P * std::cos(theta),
        x * std::sin(theta),
    };
}

Vec6 flat_initial_guess(double Gamma, double alpha, double A, double kappa, double beta_min) {
    const double gamma = gamma_from_Gamma(Gamma, A, kappa);
    const double beta = std::clamp(alpha, beta_min, pi - beta_min);
    const double factor = circular_segment_factor(beta);
    const double x_contact = std::sqrt(std::max(A / std::max(factor, 1.0e-12), 1.0e-12));
    const double D = x_contact;
    const double P = gamma * std::sin(beta) / x_contact;
    const double m0 = P * D / (2.0 * kappa);
    const double lam0 = gamma * std::cos(beta);
    const double mu0 = 0.0;
    return Vec6{m0, lam0, mu0, P, D, beta};
}

Vec6 flat_pinned_initial_guess(double area_ratio, double gamma_hat, double rod_length, double kappa, double beta_min) {
    const double half_length = 0.5 * rod_length;
    const double A = std::max(area_ratio * rod_length * rod_length, 1.0e-12);
    const double gamma = gamma_from_gamma_hat(gamma_hat, rod_length, kappa);
    const double beta = beta_from_flat_pinned_area(A, half_length, beta_min);
    const double P = gamma * std::sin(beta) / half_length;
    const double m0 = P * half_length / (2.0 * kappa);
    const double lam0 = gamma * std::cos(beta);
    const double mu0 = 0.0;
    return Vec6{m0, lam0, mu0, P, half_length, beta};
}

Vec6 rescale_guess_for_gamma(const Vec6& guess, double old_Gamma, double new_Gamma) {
    Vec6 out = guess;
    if (old_Gamma > 0.0) {
        const double ratio = new_Gamma / old_Gamma;
        for (int i = 0; i < 4; ++i) {
            out[static_cast<std::size_t>(i)] *= ratio;
        }
    }
    return out;
}

std::optional<IntegrationResult> integrate_from_unknowns(
    const Vec6& unknowns,
    double,
    double,
    double,
    double kappa,
    int n_points,
    double rtol,
    double atol,
    bool dense) {
    if (!all_finite(unknowns)) {
        return std::nullopt;
    }
    const double P = unknowns[3];
    const double D = unknowns[4];
    const double beta = unknowns[5];
    if (D <= 0.0 || std::abs(beta) <= 1.0e-14 || std::abs(beta) >= pi) {
        return std::nullopt;
    }

    IntegrationResult result;
    double t = 0.0;
    Vec7 y{0.0, 0.0, 0.0, unknowns[0], unknowns[1], unknowns[2], 0.0};

    if (dense) {
        const int count = std::max(20, n_points);
        result.t.reserve(static_cast<std::size_t>(count));
        result.y.reserve(static_cast<std::size_t>(count));
        for (int i = 0; i < count; ++i) {
            const double target = D * static_cast<double>(i) / static_cast<double>(count - 1);
            if (!integrate_to(t, y, target, P, kappa, rtol, atol)) {
                return std::nullopt;
            }
            result.t.push_back(target);
            result.y.push_back(y);
        }
    } else {
        if (!integrate_to(t, y, D, P, kappa, rtol, atol)) {
            return std::nullopt;
        }
        result.t.push_back(D);
        result.y.push_back(y);
    }

    result.success = true;
    result.message = "Integration completed.";
    result.end = y;
    return result;
}

std::optional<Vec6> raw_residual(
    const Vec6& unknowns,
    double Gamma,
    double alpha,
    double A,
    double kappa,
    double beta_min,
    double rtol,
    double atol) {
    const double gamma = gamma_from_Gamma(Gamma, A, kappa);
    const double P = unknowns[3];
    const double D = unknowns[4];
    const double beta = unknowns[5];
    if (D <= 1.0e-10 || !valid_signed_beta(beta, beta_min)) {
        return std::nullopt;
    }
    const auto integrated = integrate_from_unknowns(unknowns, Gamma, alpha, A, kappa, 300, rtol, atol, false);
    if (!integrated) {
        return std::nullopt;
    }
    const Vec7& end = integrated->end;
    const double X = end[0];
    const double Theta = end[2];
    const double mD = end[3];
    const double lamD = end[4];
    const double muD = end[5];
    const double area_integral = end[6];
    if (X <= 1.0e-10 || !all_finite(end)) {
        return std::nullopt;
    }
    const double area_half = area_integral + 0.5 * X * X * circular_segment_factor(beta);
    return Vec6{
        mD,
        lamD - gamma * std::cos(beta),
        muD + gamma * std::sin(beta),
        P - gamma * std::sin(beta) / X,
        beta + Theta - alpha,
        area_half - A / 2.0,
    };
}

std::optional<Vec6> raw_pinned_residual(
    const Vec6& unknowns,
    double area_ratio,
    double gamma_hat,
    double rod_length,
    double kappa,
    double beta_min,
    double rtol,
    double atol) {
    const double half_length = 0.5 * rod_length;
    const double A = area_ratio * rod_length * rod_length;
    const double gamma = gamma_from_gamma_hat(gamma_hat, rod_length, kappa);
    const double Gamma = gamma * A / kappa;
    const double P = unknowns[3];
    const double D = unknowns[4];
    const double beta = unknowns[5];
    if (D <= 1.0e-10 || !valid_signed_beta(beta, beta_min)) {
        return std::nullopt;
    }
    const auto integrated = integrate_from_unknowns(unknowns, Gamma, 0.0, A, kappa, 300, rtol, atol, false);
    if (!integrated) {
        return std::nullopt;
    }
    const Vec7& end = integrated->end;
    const double X = end[0];
    const double mD = end[3];
    const double lamD = end[4];
    const double muD = end[5];
    const double area_integral = end[6];
    if (X <= 1.0e-10 || !all_finite(end)) {
        return std::nullopt;
    }
    const double area_half = area_integral + 0.5 * X * X * circular_segment_factor(beta);
    return Vec6{
        mD,
        lamD - gamma * std::cos(beta),
        muD + gamma * std::sin(beta),
        P - gamma * std::sin(beta) / X,
        D - half_length,
        area_half - A / 2.0,
    };
}

Vec6 scaled_residual(
    const Vec6& unknowns,
    double Gamma,
    double alpha,
    double A,
    double kappa,
    double beta_min,
    double rtol,
    double atol) {
    const double gamma = gamma_from_Gamma(Gamma, A, kappa);
    const auto residual = raw_residual(unknowns, Gamma, alpha, A, kappa, beta_min, rtol, atol);
    if (!residual) {
        Vec6 penalty = filled6(1.0e4);
        if (all_finite(unknowns)) {
            penalty[4] += is_finite(unknowns[5]) ? std::abs(unknowns[5] - alpha) : 1.0e3;
        }
        return penalty;
    }
    return divide(*residual, residual_scale(gamma, A));
}

Vec6 scaled_pinned_residual(
    const Vec6& unknowns,
    double area_ratio,
    double gamma_hat,
    double rod_length,
    double kappa,
    double beta_min,
    double rtol,
    double atol) {
    const double A = area_ratio * rod_length * rod_length;
    const double gamma = gamma_from_gamma_hat(gamma_hat, rod_length, kappa);
    const auto residual = raw_pinned_residual(unknowns, area_ratio, gamma_hat, rod_length, kappa, beta_min, rtol, atol);
    if (!residual) {
        Vec6 penalty = filled6(1.0e4);
        if (all_finite(unknowns)) {
            penalty[4] += std::abs(unknowns[4] - 0.5 * rod_length);
        }
        return penalty;
    }
    const Vec6 scale{
        1.0,
        std::max(1.0, std::abs(gamma)),
        std::max(1.0, std::abs(gamma)),
        std::max(1.0, std::abs(gamma) / std::max(rod_length, 1.0e-12)),
        std::max(1.0, rod_length),
        std::max(1.0, A),
    };
    return divide(*residual, scale);
}

ShootingSolution solve_shooting(
    double Gamma,
    double alpha,
    double A,
    double kappa,
    int n_points,
    const std::optional<Vec6>& initial_guess,
    double beta_min,
    double residual_tol,
    int max_nfev,
    double rtol,
    double atol,
    MeniscusBranch meniscus_branch) {
    Gamma = static_cast<double>(Gamma);
    alpha = static_cast<double>(alpha);
    A = static_cast<double>(A);
    kappa = static_cast<double>(kappa);
    const double gamma = gamma_from_Gamma(Gamma, A, kappa);
    const auto [lo, hi] = bounds(A, kappa, Gamma, beta_min, meniscus_branch);

    LeastSquaresResult best;
    for (const Vec6& guess : candidate_guesses(Gamma, alpha, A, kappa, beta_min, initial_guess, meniscus_branch)) {
        const LeastSquaresResult attempt = bounded_least_squares(
            [&](const Vec6& q) {
                return scaled_residual(q, Gamma, alpha, A, kappa, beta_min, rtol, atol);
            },
            guess,
            lo,
            hi,
            max_nfev,
            residual_tol);
        if (attempt.residual_norm < best.residual_norm) {
            best = attempt;
        }
        if (attempt.residual_norm < residual_tol) {
            break;
        }
    }

    Vec6 raw = filled6(std::numeric_limits<double>::quiet_NaN());
    if (const auto raw_opt = raw_residual(best.x, Gamma, alpha, A, kappa, beta_min, rtol, atol)) {
        raw = *raw_opt;
    }
    const Vec6 scaled = scaled_residual(best.x, Gamma, alpha, A, kappa, beta_min, rtol, atol);
    const double raw_norm = all_finite(raw) ? norm(raw) : std::numeric_limits<double>::infinity();
    const double scaled_norm = all_finite(scaled) ? norm(scaled) : std::numeric_limits<double>::infinity();
    bool success = best.success && scaled_norm < residual_tol;

    ShootingSolution solution;
    solution.gamma = gamma;
    solution.Gamma = Gamma;
    solution.alpha = alpha;
    solution.A = A;
    solution.kappa = kappa;
    solution.residual = raw;
    solution.scaled_residual = scaled;
    solution.residual_norm = raw_norm;
    solution.scaled_residual_norm = scaled_norm;
    solution.unknowns = best.x;
    solution.solver_cost = best.cost;
    solution.nfev = best.nfev;

    const auto integrated = integrate_from_unknowns(best.x, Gamma, alpha, A, kappa, n_points, rtol, atol, true);
    if (!integrated) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        solution.s = {0.0};
        solution.x = {nan};
        solution.y = {nan};
        solution.theta = {nan};
        solution.m = {nan};
        solution.lam = {nan};
        solution.mu = {nan};
        solution.area_integral = {nan};
        solution.area_half = nan;
        solution.success = false;
        solution.message = "ODE integration failed for the best shooting vector.";
        return solution;
    }

    solution.s = integrated->t;
    solution.x.reserve(integrated->y.size());
    solution.y.reserve(integrated->y.size());
    solution.theta.reserve(integrated->y.size());
    solution.m.reserve(integrated->y.size());
    solution.lam.reserve(integrated->y.size());
    solution.mu.reserve(integrated->y.size());
    solution.area_integral.reserve(integrated->y.size());
    for (const Vec7& state : integrated->y) {
        solution.x.push_back(state[0]);
        solution.y.push_back(state[1]);
        solution.theta.push_back(state[2]);
        solution.m.push_back(state[3]);
        solution.lam.push_back(state[4]);
        solution.mu.push_back(state[5]);
        solution.area_integral.push_back(state[6]);
    }
    const Vec7& end = integrated->end;
    solution.area_half = end[6] + 0.5 * end[0] * end[0] * circular_segment_factor(best.x[5]);
    solution.success = success;
    solution.message = success
        ? "Shooting converged."
        : "Shooting did not meet the residual tolerance; the returned state is the lowest-residual attempt and should be treated as failed.";
    return solution;
}

ShootingSolution solve_shooting_backend(
    SolverBackend backend,
    double Gamma,
    double alpha,
    double A,
    double kappa,
    int n_points,
    const std::optional<Vec6>& initial_guess,
    double beta_min,
    double residual_tol,
    int max_nfev,
    double rtol,
    double atol,
    MeniscusBranch meniscus_branch) {
    if (backend == SolverBackend::Assembly && !assembly_backend_available()) {
        backend = SolverBackend::Cpp;
    }
    BackendScope scope(backend);
    ShootingSolution solution = solve_shooting(
        Gamma,
        alpha,
        A,
        kappa,
        n_points,
        initial_guess,
        beta_min,
        residual_tol,
        max_nfev,
        rtol,
        atol,
        meniscus_branch);
    if (backend == SolverBackend::Assembly) {
        solution.message += " Assembly RHS backend used.";
    }
    return solution;
}

PinnedContactSolution solve_pinned_contact(
    double area_ratio,
    double gamma_hat,
    double rod_length,
    double kappa,
    int n_points,
    const std::optional<Vec6>& initial_guess,
    double beta_min,
    double residual_tol,
    int max_nfev,
    double rtol,
    double atol,
    bool wide_guesses) {
    area_ratio = static_cast<double>(area_ratio);
    gamma_hat = static_cast<double>(gamma_hat);
    rod_length = static_cast<double>(rod_length);
    kappa = static_cast<double>(kappa);
    const double A = area_ratio * rod_length * rod_length;
    const double gamma = gamma_from_gamma_hat(gamma_hat, rod_length, kappa);
    const double Gamma = gamma * A / kappa;
    const double half_length = 0.5 * rod_length;
    const auto [lo, hi] = pinned_bounds(gamma_hat, rod_length, kappa, beta_min);

    LeastSquaresResult best;
    for (const bool wide : {wide_guesses, true}) {
        for (const Vec6& guess : pinned_candidate_guesses(area_ratio, gamma_hat, rod_length, kappa, beta_min, initial_guess, wide)) {
            const LeastSquaresResult attempt = bounded_least_squares(
                [&](const Vec6& q) {
                    return scaled_pinned_residual(q, area_ratio, gamma_hat, rod_length, kappa, beta_min, rtol, atol);
                },
                guess,
                lo,
                hi,
                max_nfev,
                residual_tol);
            if (attempt.residual_norm < best.residual_norm) {
                best = attempt;
            }
            if (attempt.residual_norm < residual_tol) {
                break;
            }
        }
        if (best.residual_norm < residual_tol || wide) {
            break;
        }
    }

    Vec6 raw = filled6(std::numeric_limits<double>::quiet_NaN());
    if (const auto raw_opt = raw_pinned_residual(best.x, area_ratio, gamma_hat, rod_length, kappa, beta_min, rtol, atol)) {
        raw = *raw_opt;
    }
    const Vec6 scaled = scaled_pinned_residual(best.x, area_ratio, gamma_hat, rod_length, kappa, beta_min, rtol, atol);
    const double raw_norm = all_finite(raw) ? norm(raw) : std::numeric_limits<double>::infinity();
    const double scaled_norm = all_finite(scaled) ? norm(scaled) : std::numeric_limits<double>::infinity();
    bool success = best.success && scaled_norm < residual_tol;

    PinnedContactSolution solution;
    solution.area_ratio = area_ratio;
    solution.gamma_hat = gamma_hat;
    solution.rod_length = rod_length;
    solution.half_length = half_length;
    solution.gamma = gamma;
    solution.Gamma = Gamma;
    solution.A = A;
    solution.kappa = kappa;
    solution.residual = raw;
    solution.scaled_residual = scaled;
    solution.residual_norm = raw_norm;
    solution.scaled_residual_norm = scaled_norm;
    solution.unknowns = best.x;
    solution.solver_cost = best.cost;
    solution.nfev = best.nfev;

    const auto integrated = integrate_from_unknowns(best.x, Gamma, 0.0, A, kappa, n_points, rtol, atol, true);
    if (!integrated) {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        solution.s = {0.0};
        solution.x = {nan};
        solution.y = {nan};
        solution.theta = {nan};
        solution.m = {nan};
        solution.lam = {nan};
        solution.mu = {nan};
        solution.area_integral = {nan};
        solution.area_half = nan;
        solution.success = false;
        solution.message = "Pinned-contact ODE integration failed for the best shooting vector.";
        return solution;
    }

    solution.s = integrated->t;
    solution.x.reserve(integrated->y.size());
    solution.y.reserve(integrated->y.size());
    solution.theta.reserve(integrated->y.size());
    solution.m.reserve(integrated->y.size());
    solution.lam.reserve(integrated->y.size());
    solution.mu.reserve(integrated->y.size());
    solution.area_integral.reserve(integrated->y.size());
    for (const Vec7& state : integrated->y) {
        solution.x.push_back(state[0]);
        solution.y.push_back(state[1]);
        solution.theta.push_back(state[2]);
        solution.m.push_back(state[3]);
        solution.lam.push_back(state[4]);
        solution.mu.push_back(state[5]);
        solution.area_integral.push_back(state[6]);
    }
    const Vec7& end = integrated->end;
    solution.area_half = end[6] + 0.5 * end[0] * end[0] * circular_segment_factor(best.x[5]);
    solution.success = success;
    solution.message = success
        ? "Pinned-contact shooting converged."
        : "Pinned-contact shooting did not meet the residual tolerance; the returned state is the lowest-residual attempt and should be treated as failed.";
    return solution;
}

PinnedContactSolution solve_pinned_contact_backend(
    SolverBackend backend,
    double area_ratio,
    double gamma_hat,
    double rod_length,
    double kappa,
    int n_points,
    const std::optional<Vec6>& initial_guess,
    double beta_min,
    double residual_tol,
    int max_nfev,
    double rtol,
    double atol,
    bool wide_guesses) {
    if (backend == SolverBackend::Assembly && !assembly_backend_available()) {
        backend = SolverBackend::Cpp;
    }
    BackendScope scope(backend);
    PinnedContactSolution solution = solve_pinned_contact(
        area_ratio,
        gamma_hat,
        rod_length,
        kappa,
        n_points,
        initial_guess,
        beta_min,
        residual_tol,
        max_nfev,
        rtol,
        atol,
        wide_guesses);
    if (backend == SolverBackend::Assembly) {
        solution.message += " Assembly RHS backend used.";
    }
    return solution;
}

std::vector<ShootingSolution> continuation_scan(
    const std::vector<double>& gammas,
    const std::vector<double>& alphas,
    double A,
    double kappa,
    int n_points,
    double residual_tol,
    int max_nfev) {
    std::vector<ShootingSolution> all_solutions;
    for (const double alpha : alphas) {
        std::optional<Vec6> previous_guess = std::nullopt;
        std::optional<double> previous_gamma = std::nullopt;
        for (const double Gamma : gammas) {
            std::optional<Vec6> guess = std::nullopt;
            if (previous_guess && previous_gamma) {
                guess = rescale_guess_for_gamma(*previous_guess, *previous_gamma, Gamma);
            }
            ShootingSolution solution = solve_shooting(
                Gamma,
                alpha,
                A,
                kappa,
                n_points,
                guess,
                default_beta_min,
                residual_tol,
                max_nfev);
            if (solution.success) {
                previous_guess = solution.unknowns;
                previous_gamma = Gamma;
            }
            all_solutions.push_back(std::move(solution));
        }
    }
    return all_solutions;
}

Vec6 theta_branch_initial_guess(double alpha, double theta_target, double A, double kappa, double beta_min) {
    const double beta = clamp_signed_beta(alpha - theta_target, beta_min);
    const double slope = std::max(small_gamma_slope(alpha), 1.0e-4);
    const double Gamma = std::max(theta_target / slope, 1.0e-4);
    const double gamma = gamma_from_Gamma(Gamma, A, kappa);
    const double factor = std::abs(circular_segment_factor(beta));
    const double x_contact = std::sqrt(std::max(A / std::max(factor, 1.0e-12), 1.0e-12));
    const double D = x_contact;
    const double P = gamma * std::sin(beta) / x_contact;
    const double m0 = P * D / (2.0 * kappa);
    const double lam0 = gamma * std::cos(beta);
    const double mu0 = 0.0;
    return Vec6{m0, lam0, mu0, Gamma, P, D};
}

ThetaBranchPoint solve_theta_branch_point(
    double alpha,
    double theta_target,
    double A,
    double kappa,
    const std::optional<Vec6>& initial_guess,
    double beta_min,
    double residual_tol,
    int max_nfev) {
    const double beta = alpha - theta_target;
    const Vec6 lo{-120.0, -1200.0, -1200.0, 1.0e-8, -1000.0, 1.0e-6};
    const Vec6 hi{120.0, 1200.0, 1200.0, 100.0, 1000.0, 50.0};
    std::vector<Vec6> guesses;
    if (initial_guess) {
        guesses.push_back(*initial_guess);
    }
    guesses.push_back(theta_branch_initial_guess(alpha, theta_target, A, kappa, beta_min));

    LeastSquaresResult best;
    for (const Vec6& guess : guesses) {
        LeastSquaresResult attempt = bounded_least_squares(
            [&](const Vec6& q) {
                return scaled_theta_branch_residual(q, alpha, theta_target, A, kappa, beta_min);
            },
            guess,
            lo,
            hi,
            max_nfev,
            residual_tol);
        auto raw = raw_theta_branch_residual(attempt.x, alpha, theta_target, A, kappa, beta_min);
        double raw_norm = raw ? norm(*raw) : std::numeric_limits<double>::infinity();
        if (raw_norm >= residual_tol) {
            const LeastSquaresResult polished = bounded_least_squares(
                [&](const Vec6& q) {
                    const auto residual = raw_theta_branch_residual(q, alpha, theta_target, A, kappa, beta_min);
                    return residual ? *residual : filled6(1.0e4);
                },
                attempt.x,
                lo,
                hi,
                max_nfev,
                residual_tol);
            const auto polished_raw = raw_theta_branch_residual(polished.x, alpha, theta_target, A, kappa, beta_min);
            const double polished_norm = polished_raw ? norm(*polished_raw) : std::numeric_limits<double>::infinity();
            if (polished_norm < raw_norm) {
                attempt = polished;
                raw = polished_raw;
                raw_norm = polished_norm;
            }
        }
        LeastSquaresResult raw_ranked = attempt;
        raw_ranked.residual_norm = raw_norm;
        if (raw_norm < best.residual_norm) {
            best = raw_ranked;
        }
        if (raw_norm < residual_tol) {
            break;
        }
    }

    Vec6 raw = filled6(std::numeric_limits<double>::quiet_NaN());
    if (const auto raw_opt = raw_theta_branch_residual(best.x, alpha, theta_target, A, kappa, beta_min)) {
        raw = *raw_opt;
    }
    const double raw_norm = all_finite(raw) ? norm(raw) : std::numeric_limits<double>::infinity();
    const bool success = raw_norm < residual_tol;
    const double Gamma = best.x[3];
    return ThetaBranchPoint{
        alpha,
        theta_target,
        beta,
        Gamma,
        gamma_from_Gamma(Gamma, A, kappa),
        best.x[4],
        best.x[5],
        best.x[0],
        best.x[1],
        best.x[2],
        raw,
        raw_norm,
        success,
        success ? "Theta-parameterized branch point converged."
                : "Theta-parameterized branch point did not converge.",
    };
}

std::vector<ThetaBranchPoint> trace_theta_branch(
    double alpha,
    const std::vector<double>& theta_values,
    double A,
    double kappa,
    double residual_tol,
    int max_nfev) {
    std::vector<ThetaBranchPoint> points;
    std::optional<Vec6> previous_guess = std::nullopt;
    for (const double theta_target : theta_values) {
        ThetaBranchPoint point = solve_theta_branch_point(
            alpha,
            theta_target,
            A,
            kappa,
            previous_guess,
            default_beta_min,
            residual_tol,
            max_nfev);
        if (point.success) {
            previous_guess = Vec6{point.m0, point.lambda0, point.mu0, point.Gamma, point.P, point.D};
        }
        points.push_back(std::move(point));
    }
    return points;
}

std::vector<ThetaBranchPoint> trace_theta_branch_backend(
    SolverBackend backend,
    double alpha,
    const std::vector<double>& theta_values,
    double A,
    double kappa,
    double residual_tol,
    int max_nfev) {
    if (backend == SolverBackend::Assembly && !assembly_backend_available()) {
        backend = SolverBackend::Cpp;
    }
    BackendScope scope(backend);
    return trace_theta_branch(alpha, theta_values, A, kappa, residual_tol, max_nfev);
}

std::vector<PinnedContactSolution> trace_pinned_area_scan(
    const std::vector<double>& area_ratios,
    double gamma_hat,
    double rod_length,
    double kappa,
    int n_points,
    double residual_tol,
    int max_nfev) {
    std::vector<PinnedContactSolution> solutions;
    std::optional<Vec6> previous_guess = std::nullopt;
    for (const double area_ratio : area_ratios) {
        PinnedContactSolution solution = solve_pinned_contact(
            area_ratio,
            gamma_hat,
            rod_length,
            kappa,
            n_points,
            previous_guess,
            default_beta_min,
            residual_tol,
            max_nfev,
            2.0e-6,
            1.0e-8,
            !previous_guess.has_value());
        if (solution.success) {
            previous_guess = solution.unknowns;
        }
        solutions.push_back(std::move(solution));
    }
    return solutions;
}

std::vector<PinnedContactSolution> trace_pinned_area_scan_backend(
    SolverBackend backend,
    const std::vector<double>& area_ratios,
    double gamma_hat,
    double rod_length,
    double kappa,
    int n_points,
    double residual_tol,
    int max_nfev) {
    if (backend == SolverBackend::Assembly && !assembly_backend_available()) {
        backend = SolverBackend::Cpp;
    }
    BackendScope scope(backend);
    return trace_pinned_area_scan(area_ratios, gamma_hat, rod_length, kappa, n_points, residual_tol, max_nfev);
}

double neukirch_small_gamma_slope(double alpha) {
    const double denominator = 3.0 * (alpha - std::sin(alpha) * std::cos(alpha));
    if (std::abs(denominator) < 1.0e-12) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return std::pow(std::sin(alpha), 3.0) / denominator;
}

double neukirch_small_gamma_theta(double Gamma, double alpha) {
    return Gamma * neukirch_small_gamma_slope(alpha);
}

}  // namespace elastocapillary

#pragma once

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace elastocapillary {

constexpr double default_beta_min = 1.0e-5;

using Vec6 = std::array<double, 6>;
using Vec7 = std::array<double, 7>;

enum class SolverBackend {
    Cpp,
    Assembly,
};

enum class MeniscusBranch {
    Upper,
    Lower,
    Auto,
};

bool assembly_backend_available();
const char* solver_backend_name(SolverBackend backend);
const char* meniscus_branch_name(MeniscusBranch branch);

struct ShootingSolution {
    double gamma = 0.0;
    double Gamma = 0.0;
    double alpha = 0.0;
    double A = 1.0;
    double kappa = 1.0;
    bool success = false;
    std::string message;
    Vec6 residual{};
    Vec6 scaled_residual{};
    double residual_norm = 0.0;
    double scaled_residual_norm = 0.0;
    Vec6 unknowns{};
    std::vector<double> s;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> theta;
    std::vector<double> m;
    std::vector<double> lam;
    std::vector<double> mu;
    std::vector<double> area_integral;
    double area_half = 0.0;
    double solver_cost = 0.0;
    int nfev = 0;

    double m0() const;
    double lambda0() const;
    double mu0() const;
    double P() const;
    double D() const;
    double beta() const;
    double X() const;
    double Y() const;
    double Theta() const;
    double alpha_degrees() const;
    double beta_degrees() const;
    double theta_degrees() const;
};

struct ThetaBranchPoint {
    double alpha = 0.0;
    double theta_target = 0.0;
    double beta = 0.0;
    double Gamma = 0.0;
    double gamma = 0.0;
    double P = 0.0;
    double D = 0.0;
    double m0 = 0.0;
    double lambda0 = 0.0;
    double mu0 = 0.0;
    Vec6 residual{};
    double residual_norm = 0.0;
    bool success = false;
    std::string message;

    double alpha_degrees() const;
    double theta_degrees() const;
};

struct PinnedContactSolution {
    double area_ratio = 0.0;
    double gamma_hat = 0.0;
    double rod_length = 1.0;
    double half_length = 0.5;
    double gamma = 0.0;
    double Gamma = 0.0;
    double A = 0.0;
    double kappa = 1.0;
    bool success = false;
    std::string message;
    Vec6 residual{};
    Vec6 scaled_residual{};
    double residual_norm = 0.0;
    double scaled_residual_norm = 0.0;
    Vec6 unknowns{};
    std::vector<double> s;
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> theta;
    std::vector<double> m;
    std::vector<double> lam;
    std::vector<double> mu;
    std::vector<double> area_integral;
    double area_half = 0.0;
    double solver_cost = 0.0;
    int nfev = 0;

    double m0() const;
    double lambda0() const;
    double mu0() const;
    double P() const;
    double D() const;
    double beta() const;
    double X() const;
    double Y() const;
    double Theta() const;
    double tip_distance() const;
    double tip_distance_ratio() const;
    double l_over_lec() const;
    double beta_degrees() const;
    double theta_degrees() const;
};

double gamma_from_Gamma(double Gamma, double A = 1.0, double kappa = 1.0);
double gamma_from_gamma_hat(double gamma_hat, double rod_length = 1.0, double kappa = 1.0);
double gamma_hat_from_l_over_lec(double l_over_lec);
Vec7 ode_rhs(double s, const Vec7& z, double P, double kappa);
Vec6 flat_initial_guess(
    double Gamma,
    double alpha,
    double A = 1.0,
    double kappa = 1.0,
    double beta_min = default_beta_min);
Vec6 rescale_guess_for_gamma(const Vec6& guess, double old_Gamma, double new_Gamma);

struct IntegrationResult {
    bool success = false;
    std::string message;
    std::vector<double> t;
    std::vector<Vec7> y;
    Vec7 end{};
};

std::optional<IntegrationResult> integrate_from_unknowns(
    const Vec6& unknowns,
    double Gamma,
    double alpha,
    double A = 1.0,
    double kappa = 1.0,
    int n_points = 300,
    double rtol = 1.0e-7,
    double atol = 1.0e-9,
    bool dense = true);

std::optional<Vec6> raw_residual(
    const Vec6& unknowns,
    double Gamma,
    double alpha,
    double A = 1.0,
    double kappa = 1.0,
    double beta_min = default_beta_min,
    double rtol = 1.0e-7,
    double atol = 1.0e-9);

Vec6 scaled_residual(
    const Vec6& unknowns,
    double Gamma,
    double alpha,
    double A = 1.0,
    double kappa = 1.0,
    double beta_min = default_beta_min,
    double rtol = 1.0e-7,
    double atol = 1.0e-9);

ShootingSolution solve_shooting(
    double Gamma,
    double alpha,
    double A = 1.0,
    double kappa = 1.0,
    int n_points = 350,
    const std::optional<Vec6>& initial_guess = std::nullopt,
    double beta_min = default_beta_min,
    double residual_tol = 1.0e-5,
    int max_nfev = 1000,
    double rtol = 1.0e-7,
    double atol = 1.0e-9,
    MeniscusBranch meniscus_branch = MeniscusBranch::Upper);

ShootingSolution solve_shooting_backend(
    SolverBackend backend,
    double Gamma,
    double alpha,
    double A = 1.0,
    double kappa = 1.0,
    int n_points = 350,
    const std::optional<Vec6>& initial_guess = std::nullopt,
    double beta_min = default_beta_min,
    double residual_tol = 1.0e-5,
    int max_nfev = 1000,
    double rtol = 1.0e-7,
    double atol = 1.0e-9,
    MeniscusBranch meniscus_branch = MeniscusBranch::Upper);

std::vector<ShootingSolution> continuation_scan(
    const std::vector<double>& gammas,
    const std::vector<double>& alphas,
    double A = 1.0,
    double kappa = 1.0,
    int n_points = 250,
    double residual_tol = 1.0e-5,
    int max_nfev = 1000);

Vec6 theta_branch_initial_guess(
    double alpha,
    double theta_target,
    double A = 1.0,
    double kappa = 1.0,
    double beta_min = default_beta_min);

ThetaBranchPoint solve_theta_branch_point(
    double alpha,
    double theta_target,
    double A = 1.0,
    double kappa = 1.0,
    const std::optional<Vec6>& initial_guess = std::nullopt,
    double beta_min = default_beta_min,
    double residual_tol = 5.0e-5,
    int max_nfev = 700);

std::vector<ThetaBranchPoint> trace_theta_branch(
    double alpha,
    const std::vector<double>& theta_values,
    double A = 1.0,
    double kappa = 1.0,
    double residual_tol = 5.0e-5,
    int max_nfev = 700);

std::vector<ThetaBranchPoint> trace_theta_branch_backend(
    SolverBackend backend,
    double alpha,
    const std::vector<double>& theta_values,
    double A = 1.0,
    double kappa = 1.0,
    double residual_tol = 5.0e-5,
    int max_nfev = 700);

Vec6 flat_pinned_initial_guess(
    double area_ratio,
    double gamma_hat,
    double rod_length = 1.0,
    double kappa = 1.0,
    double beta_min = default_beta_min);

std::optional<Vec6> raw_pinned_residual(
    const Vec6& unknowns,
    double area_ratio,
    double gamma_hat,
    double rod_length = 1.0,
    double kappa = 1.0,
    double beta_min = default_beta_min,
    double rtol = 1.0e-7,
    double atol = 1.0e-9);

Vec6 scaled_pinned_residual(
    const Vec6& unknowns,
    double area_ratio,
    double gamma_hat,
    double rod_length = 1.0,
    double kappa = 1.0,
    double beta_min = default_beta_min,
    double rtol = 1.0e-7,
    double atol = 1.0e-9);

PinnedContactSolution solve_pinned_contact(
    double area_ratio,
    double gamma_hat,
    double rod_length = 1.0,
    double kappa = 1.0,
    int n_points = 260,
    const std::optional<Vec6>& initial_guess = std::nullopt,
    double beta_min = default_beta_min,
    double residual_tol = 1.0e-5,
    int max_nfev = 700,
    double rtol = 2.0e-6,
    double atol = 1.0e-8,
    bool wide_guesses = false);

PinnedContactSolution solve_pinned_contact_backend(
    SolverBackend backend,
    double area_ratio,
    double gamma_hat,
    double rod_length = 1.0,
    double kappa = 1.0,
    int n_points = 260,
    const std::optional<Vec6>& initial_guess = std::nullopt,
    double beta_min = default_beta_min,
    double residual_tol = 1.0e-5,
    int max_nfev = 700,
    double rtol = 2.0e-6,
    double atol = 1.0e-8,
    bool wide_guesses = false);

std::vector<PinnedContactSolution> trace_pinned_area_scan(
    const std::vector<double>& area_ratios,
    double gamma_hat,
    double rod_length = 1.0,
    double kappa = 1.0,
    int n_points = 220,
    double residual_tol = 1.0e-5,
    int max_nfev = 550);

std::vector<PinnedContactSolution> trace_pinned_area_scan_backend(
    SolverBackend backend,
    const std::vector<double>& area_ratios,
    double gamma_hat,
    double rod_length = 1.0,
    double kappa = 1.0,
    int n_points = 220,
    double residual_tol = 1.0e-5,
    int max_nfev = 550);

double neukirch_small_gamma_slope(double alpha);
double neukirch_small_gamma_theta(double Gamma, double alpha);

}  // namespace elastocapillary

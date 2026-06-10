#include "elastocapillary/constants.hpp"
#include "elastocapillary/solver.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using elastocapillary::pi;

double deg_to_rad(double degrees) {
    return degrees * pi / 180.0;
}

std::vector<double> linspace(double start, double stop, int n) {
    n = std::max(2, n);
    std::vector<double> values(static_cast<std::size_t>(n));
    const double step = (stop - start) / static_cast<double>(n - 1);
    for (int i = 0; i < n; ++i) {
        values[static_cast<std::size_t>(i)] = start + step * static_cast<double>(i);
    }
    return values;
}

std::string option_value(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        throw std::runtime_error(std::string("missing value for ") + argv[i]);
    }
    ++i;
    return argv[i];
}

struct Options {
    std::string command = "solve";
    double Gamma = 1.0;
    double alpha_deg = 90.0;
    double A = 1.0;
    double kappa = 1.0;
    double area_ratio = 0.3;
    double gamma_hat = 3.4 * 3.4;
    double rod_length = 1.0;
    int points = 350;
    double residual_tol = 1.0e-5;
    int max_nfev = 1200;
    int scan_n = 14;
    int fig4_points = 24;
    elastocapillary::SolverBackend solver = elastocapillary::SolverBackend::Cpp;
    elastocapillary::MeniscusBranch meniscus_branch = elastocapillary::MeniscusBranch::Upper;
    bool json = false;
    std::filesystem::path out = "current_solution.csv";
    std::filesystem::path out_dir = "results";
};

elastocapillary::SolverBackend parse_solver_backend(const std::string& value) {
    if (value == "cpp" || value == "c++") {
        return elastocapillary::SolverBackend::Cpp;
    }
    if (value == "asm" || value == "assembly") {
        return elastocapillary::SolverBackend::Assembly;
    }
    throw std::runtime_error("unknown solver backend: " + value);
}

elastocapillary::MeniscusBranch parse_meniscus_branch(const std::string& value) {
    if (value == "upper" || value == "positive") {
        return elastocapillary::MeniscusBranch::Upper;
    }
    if (value == "lower" || value == "concave-up" || value == "negative") {
        return elastocapillary::MeniscusBranch::Lower;
    }
    if (value == "auto") {
        return elastocapillary::MeniscusBranch::Auto;
    }
    throw std::runtime_error("unknown meniscus branch: " + value);
}

Options parse_options(int argc, char** argv) {
    Options options;
    if (argc >= 2 && argv[1][0] != '-') {
        options.command = argv[1];
    }
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i == 1 && arg == options.command) {
            continue;
        }
        if (arg == "--Gamma") {
            options.Gamma = std::stod(option_value(i, argc, argv));
        } else if (arg == "--alpha-deg") {
            options.alpha_deg = std::stod(option_value(i, argc, argv));
        } else if (arg == "--A") {
            options.A = std::stod(option_value(i, argc, argv));
        } else if (arg == "--kappa") {
            options.kappa = std::stod(option_value(i, argc, argv));
        } else if (arg == "--area-ratio") {
            options.area_ratio = std::stod(option_value(i, argc, argv));
        } else if (arg == "--gamma-hat") {
            options.gamma_hat = std::stod(option_value(i, argc, argv));
        } else if (arg == "--rod-length") {
            options.rod_length = std::stod(option_value(i, argc, argv));
        } else if (arg == "--points") {
            options.points = std::stoi(option_value(i, argc, argv));
        } else if (arg == "--residual-tol") {
            options.residual_tol = std::stod(option_value(i, argc, argv));
        } else if (arg == "--max-nfev") {
            options.max_nfev = std::stoi(option_value(i, argc, argv));
        } else if (arg == "--scan-n") {
            options.scan_n = std::stoi(option_value(i, argc, argv));
        } else if (arg == "--fig4-points") {
            options.fig4_points = std::stoi(option_value(i, argc, argv));
        } else if (arg == "--solver") {
            options.solver = parse_solver_backend(option_value(i, argc, argv));
        } else if (arg == "--meniscus") {
            options.meniscus_branch = parse_meniscus_branch(option_value(i, argc, argv));
        } else if (arg == "--json") {
            options.json = true;
        } else if (arg == "--out") {
            options.out = option_value(i, argc, argv);
        } else if (arg == "--out-dir") {
            options.out_dir = option_value(i, argc, argv);
        } else if (arg == "--help" || arg == "-h") {
            options.command = "help";
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    return options;
}

void print_help() {
    std::cout
        << "PHYS 141 elastocapillary C++ CLI\n\n"
        << "Commands:\n"
        << "  solve   Solve one shooting problem and write a trajectory CSV.\n"
        << "  scan    Run the same Gamma and theta-branch scans as the Python scripts.\n\n"
        << "  branch-scan  Trace theta(D) branches and optionally emit JSON.\n\n"
        << "  pinned-solve  Solve the fully wetted contact-pinned Py Fig. 4 problem.\n"
        << "  py-fig4-scan  Trace Py et al. Fig. 4-style pinned-contact branches.\n\n"
        << "Examples:\n"
        << "  ./elastocapillary_cli solve --Gamma 1 --alpha-deg 90 --out current_solution.csv\n"
        << "  ./elastocapillary_cli scan --out-dir results\n\n"
        << "Options:\n"
        << "  --Gamma VALUE          nondimensional surface tension for solve\n"
        << "  --alpha-deg VALUE      prescribed contact angle in degrees for solve\n"
        << "  --A VALUE              droplet cross-sectional area\n"
        << "  --kappa VALUE          bending rigidity\n"
        << "  --area-ratio VALUE     pinned scan S/L^2 value\n"
        << "  --gamma-hat VALUE      pinned scan gamma_gl L^2/kappa value\n"
        << "  --rod-length VALUE     full rod length L for pinned scans\n"
        << "  --points N             integration/CSV points for solve\n"
        << "  --residual-tol VALUE   nonlinear residual tolerance\n"
        << "  --max-nfev N           max residual evaluations per nonlinear solve\n"
        << "  --scan-n N             branch points per contact angle for branch-scan\n"
        << "  --fig4-points N        area points per panel for py-fig4-scan\n"
        << "  --solver cpp|asm       choose C++ or assembly-backed RHS solver\n"
        << "  --meniscus upper|lower|auto  choose the signed beta branch for solve\n"
        << "  --json                 write one JSON object to stdout\n"
        << "  --out PATH             solve CSV output path\n"
        << "  --out-dir DIR          scan output directory\n";
}

std::string json_escape(const std::string& input);

std::string branch_points_json(
    const std::vector<elastocapillary::ThetaBranchPoint>& points,
    elastocapillary::SolverBackend backend,
    double elapsed_ms) {
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"backend\":\"" << elastocapillary::solver_backend_name(backend) << "\","
        << "\"elapsed_ms\":" << elapsed_ms << ','
        << "\"points\":[";
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& point = points[i];
        if (i != 0) {
            out << ',';
        }
        out << '{'
            << "\"Gamma\":" << point.Gamma << ','
            << "\"gamma_gl\":" << point.gamma << ','
            << "\"alpha_rad\":" << point.alpha << ','
            << "\"alpha_deg\":" << point.alpha_degrees() << ','
            << "\"theta_D_rad\":" << point.theta_target << ','
            << "\"theta_D_deg\":" << point.theta_degrees() << ','
            << "\"beta_rad\":" << point.beta << ','
            << "\"beta_deg\":" << point.beta * 180.0 / pi << ','
            << "\"D\":" << point.D << ','
            << "\"P\":" << point.P << ','
            << "\"residual_norm\":" << point.residual_norm << ','
            << "\"success\":" << (point.success ? "true" : "false") << ','
            << "\"message\":\"" << json_escape(point.message) << "\""
            << '}';
    }
    out << "]}";
    return out.str();
}

std::string json_escape(const std::string& input) {
    std::ostringstream out;
    for (const char ch : input) {
        switch (ch) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << ch; break;
        }
    }
    return out.str();
}

std::string json_array(const std::vector<double>& values) {
    std::ostringstream out;
    out << std::setprecision(17) << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << ']';
    return out.str();
}

std::string json_array6(const elastocapillary::Vec6& values) {
    std::ostringstream out;
    out << std::setprecision(17) << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << ']';
    return out.str();
}

std::string solution_json(
    const elastocapillary::ShootingSolution& solution,
    elastocapillary::SolverBackend backend,
    elastocapillary::MeniscusBranch meniscus_branch,
    double elapsed_ms) {
    std::ostringstream out;
    out << std::setprecision(17);
    out << '{'
        << "\"backend\":\"" << elastocapillary::solver_backend_name(backend) << "\","
        << "\"meniscus_branch\":\"" << elastocapillary::meniscus_branch_name(meniscus_branch) << "\","
        << "\"assembly_available\":" << (elastocapillary::assembly_backend_available() ? "true" : "false") << ','
        << "\"success\":" << (solution.success ? "true" : "false") << ','
        << "\"message\":\"" << json_escape(solution.message) << "\","
        << "\"elapsed_ms\":" << elapsed_ms << ','
        << "\"Gamma\":" << solution.Gamma << ','
        << "\"gamma_gl\":" << solution.gamma << ','
        << "\"alpha_rad\":" << solution.alpha << ','
        << "\"A\":" << solution.A << ','
        << "\"kappa\":" << solution.kappa << ','
        << "\"alpha_deg\":" << solution.alpha_degrees() << ','
        << "\"beta_rad\":" << solution.beta() << ','
        << "\"beta_deg\":" << solution.beta_degrees() << ','
        << "\"theta_D_rad\":" << solution.Theta() << ','
        << "\"theta_D_deg\":" << solution.theta_degrees() << ','
        << "\"D\":" << solution.D() << ','
        << "\"x_D\":" << solution.X() << ','
        << "\"y_D\":" << solution.Y() << ','
        << "\"P\":" << solution.P() << ','
        << "\"area_half\":" << solution.area_half << ','
        << "\"residual_norm\":" << solution.residual_norm << ','
        << "\"scaled_residual_norm\":" << solution.scaled_residual_norm << ','
        << "\"unknowns\":" << json_array6(solution.unknowns) << ','
        << "\"residual\":" << json_array6(solution.residual) << ','
        << "\"scaled_residual\":" << json_array6(solution.scaled_residual) << ','
        << "\"trajectory\":{"
        << "\"s\":" << json_array(solution.s) << ','
        << "\"x\":" << json_array(solution.x) << ','
        << "\"y\":" << json_array(solution.y) << ','
        << "\"theta\":" << json_array(solution.theta) << ','
        << "\"m\":" << json_array(solution.m) << ','
        << "\"lambda\":" << json_array(solution.lam) << ','
        << "\"mu\":" << json_array(solution.mu) << ','
        << "\"area_integral\":" << json_array(solution.area_integral)
        << "}}";
    return out.str();
}

std::string pinned_solution_json(
    const elastocapillary::PinnedContactSolution& solution,
    elastocapillary::SolverBackend backend,
    double elapsed_ms) {
    std::ostringstream out;
    out << std::setprecision(17);
    out << '{'
        << "\"backend\":\"" << elastocapillary::solver_backend_name(backend) << "\","
        << "\"assembly_available\":" << (elastocapillary::assembly_backend_available() ? "true" : "false") << ','
        << "\"success\":" << (solution.success ? "true" : "false") << ','
        << "\"message\":\"" << json_escape(solution.message) << "\","
        << "\"elapsed_ms\":" << elapsed_ms << ','
        << "\"area_ratio\":" << solution.area_ratio << ','
        << "\"gamma_hat\":" << solution.gamma_hat << ','
        << "\"L_over_LEC\":" << solution.l_over_lec() << ','
        << "\"Gamma\":" << solution.Gamma << ','
        << "\"gamma_gl\":" << solution.gamma << ','
        << "\"rod_length\":" << solution.rod_length << ','
        << "\"A\":" << solution.A << ','
        << "\"kappa\":" << solution.kappa << ','
        << "\"beta_rad\":" << solution.beta() << ','
        << "\"beta_deg\":" << solution.beta_degrees() << ','
        << "\"theta_tip_rad\":" << solution.Theta() << ','
        << "\"theta_tip_deg\":" << solution.theta_degrees() << ','
        << "\"D\":" << solution.D() << ','
        << "\"x_tip\":" << solution.X() << ','
        << "\"y_tip\":" << solution.Y() << ','
        << "\"tip_distance\":" << solution.tip_distance() << ','
        << "\"tip_distance_ratio\":" << solution.tip_distance_ratio() << ','
        << "\"P\":" << solution.P() << ','
        << "\"area_half\":" << solution.area_half << ','
        << "\"residual_norm\":" << solution.residual_norm << ','
        << "\"scaled_residual_norm\":" << solution.scaled_residual_norm << ','
        << "\"unknowns\":" << json_array6(solution.unknowns) << ','
        << "\"residual\":" << json_array6(solution.residual) << ','
        << "\"scaled_residual\":" << json_array6(solution.scaled_residual) << ','
        << "\"trajectory\":{"
        << "\"s\":" << json_array(solution.s) << ','
        << "\"x\":" << json_array(solution.x) << ','
        << "\"y\":" << json_array(solution.y) << ','
        << "\"theta\":" << json_array(solution.theta) << ','
        << "\"m\":" << json_array(solution.m) << ','
        << "\"lambda\":" << json_array(solution.lam) << ','
        << "\"mu\":" << json_array(solution.mu) << ','
        << "\"area_integral\":" << json_array(solution.area_integral)
        << "}}";
    return out.str();
}

std::string pinned_points_json(
    const std::vector<elastocapillary::PinnedContactSolution>& points,
    elastocapillary::SolverBackend backend,
    double elapsed_ms) {
    std::ostringstream out;
    out << std::setprecision(17);
    out << "{\"backend\":\"" << elastocapillary::solver_backend_name(backend) << "\","
        << "\"elapsed_ms\":" << elapsed_ms << ','
        << "\"points\":[";
    for (std::size_t i = 0; i < points.size(); ++i) {
        const auto& point = points[i];
        if (i != 0) {
            out << ',';
        }
        out << '{'
            << "\"area_ratio\":" << point.area_ratio << ','
            << "\"gamma_hat\":" << point.gamma_hat << ','
            << "\"L_over_LEC\":" << point.l_over_lec() << ','
            << "\"Gamma\":" << point.Gamma << ','
            << "\"gamma_gl\":" << point.gamma << ','
            << "\"rod_length\":" << point.rod_length << ','
            << "\"tip_distance_ratio\":" << point.tip_distance_ratio() << ','
            << "\"tip_distance\":" << point.tip_distance() << ','
            << "\"theta_tip_rad\":" << point.Theta() << ','
            << "\"theta_tip_deg\":" << point.theta_degrees() << ','
            << "\"beta_rad\":" << point.beta() << ','
            << "\"beta_deg\":" << point.beta_degrees() << ','
            << "\"D\":" << point.D() << ','
            << "\"x_tip\":" << point.X() << ','
            << "\"y_tip\":" << point.Y() << ','
            << "\"P\":" << point.P() << ','
            << "\"residual_norm\":" << point.residual_norm << ','
            << "\"scaled_residual_norm\":" << point.scaled_residual_norm << ','
            << "\"success\":" << (point.success ? "true" : "false") << ','
            << "\"message\":\"" << json_escape(point.message) << "\""
            << '}';
    }
    out << "]}";
    return out.str();
}

void write_solution_csv(const elastocapillary::ShootingSolution& solution, const std::filesystem::path& path) {
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path());
    }
    std::ofstream out(path);
    out << std::setprecision(17);
    out << "s,x,y,theta,m,lambda,mu,area_integral\n";
    for (std::size_t i = 0; i < solution.s.size(); ++i) {
        out << solution.s[i] << ','
            << solution.x[i] << ','
            << solution.y[i] << ','
            << solution.theta[i] << ','
            << solution.m[i] << ','
            << solution.lam[i] << ','
            << solution.mu[i] << ','
            << solution.area_integral[i] << '\n';
    }
}

void write_scan_csv(
    const std::vector<elastocapillary::ShootingSolution>& solutions,
    const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    out << std::setprecision(17);
    out << "Gamma,gamma_gl,alpha_rad,alpha_deg,theta_D_rad,theta_D_deg,beta_rad,beta_deg,D,x_D,y_D,P,area_half,area_residual,residual_norm,scaled_residual_norm,success,message\n";
    for (const auto& sol : solutions) {
        out << sol.Gamma << ','
            << sol.gamma << ','
            << sol.alpha << ','
            << sol.alpha_degrees() << ','
            << sol.Theta() << ','
            << sol.theta_degrees() << ','
            << sol.beta() << ','
            << sol.beta_degrees() << ','
            << sol.D() << ','
            << sol.X() << ','
            << sol.Y() << ','
            << sol.P() << ','
            << sol.area_half << ','
            << (sol.area_half - sol.A / 2.0) << ','
            << sol.residual_norm << ','
            << sol.scaled_residual_norm << ','
            << (sol.success ? "True" : "False") << ','
            << '"' << sol.message << '"' << '\n';
    }
}

void write_branch_csv(
    const std::vector<elastocapillary::ThetaBranchPoint>& points,
    const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    out << std::setprecision(17);
    out << "Gamma,gamma_gl,alpha_rad,alpha_deg,theta_D_rad,theta_D_deg,beta_rad,beta_deg,D,P,residual_norm,success,message\n";
    for (const auto& point : points) {
        out << point.Gamma << ','
            << point.gamma << ','
            << point.alpha << ','
            << point.alpha_degrees() << ','
            << point.theta_target << ','
            << point.theta_degrees() << ','
            << point.beta << ','
            << point.beta * 180.0 / pi << ','
            << point.D << ','
            << point.P << ','
            << point.residual_norm << ','
            << (point.success ? "True" : "False") << ','
            << '"' << point.message << '"' << '\n';
    }
}

void write_pinned_csv(
    const std::vector<elastocapillary::PinnedContactSolution>& points,
    const std::filesystem::path& path) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path);
    out << std::setprecision(17);
    out << "area_ratio,gamma_hat,L_over_LEC,Gamma_gammaA_over_kappa,gamma_gl,rod_length,tip_distance_ratio,tip_distance,theta_tip_rad,theta_tip_deg,beta_rad,beta_deg,D,x_tip,y_tip,P,area_half,area_residual,residual_norm,scaled_residual_norm,success,message\n";
    for (const auto& point : points) {
        out << point.area_ratio << ','
            << point.gamma_hat << ','
            << point.l_over_lec() << ','
            << point.Gamma << ','
            << point.gamma << ','
            << point.rod_length << ','
            << point.tip_distance_ratio() << ','
            << point.tip_distance() << ','
            << point.Theta() << ','
            << point.theta_degrees() << ','
            << point.beta() << ','
            << point.beta_degrees() << ','
            << point.D() << ','
            << point.X() << ','
            << point.Y() << ','
            << point.P() << ','
            << point.area_half << ','
            << (point.area_half - point.A / 2.0) << ','
            << point.residual_norm << ','
            << point.scaled_residual_norm << ','
            << (point.success ? "True" : "False") << ','
            << '"' << point.message << '"' << '\n';
    }
}

void run_solve(const Options& options) {
    const auto start = std::chrono::steady_clock::now();
    const auto solution = elastocapillary::solve_shooting_backend(
        options.solver,
        options.Gamma,
        deg_to_rad(options.alpha_deg),
        options.A,
        options.kappa,
        options.points,
        std::nullopt,
        elastocapillary::default_beta_min,
        options.residual_tol,
        options.max_nfev,
        1.0e-7,
        1.0e-9,
        options.meniscus_branch);
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();

    if (options.json) {
        std::cout << solution_json(solution, options.solver, options.meniscus_branch, elapsed_ms) << '\n';
        return;
    }

    write_solution_csv(solution, options.out);

    std::cout << solution.message << '\n'
              << "solver=" << elastocapillary::solver_backend_name(options.solver) << '\n'
              << "meniscus=" << elastocapillary::meniscus_branch_name(options.meniscus_branch) << '\n'
              << "success=" << (solution.success ? "true" : "false") << '\n'
              << "Gamma=" << solution.Gamma << '\n'
              << "alpha_deg=" << solution.alpha_degrees() << '\n'
              << "beta_deg=" << solution.beta_degrees() << '\n'
              << "theta_D_deg=" << solution.theta_degrees() << '\n'
              << "D=" << solution.D() << '\n'
              << "x_D=" << solution.X() << '\n'
              << "y_D=" << solution.Y() << '\n'
              << "P=" << solution.P() << '\n'
              << "elapsed_ms=" << elapsed_ms << '\n'
              << "scaled_residual_norm=" << solution.scaled_residual_norm << '\n'
              << "wrote " << options.out << '\n';
}

void run_pinned_solve(const Options& options) {
    const auto start = std::chrono::steady_clock::now();
    const auto solution = elastocapillary::solve_pinned_contact_backend(
        options.solver,
        options.area_ratio,
        options.gamma_hat,
        options.rod_length,
        options.kappa,
        options.points,
        std::nullopt,
        elastocapillary::default_beta_min,
        options.residual_tol,
        options.max_nfev);
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();

    if (options.json) {
        std::cout << pinned_solution_json(solution, options.solver, elapsed_ms) << '\n';
        return;
    }

    std::cout << solution.message << '\n'
              << "solver=" << elastocapillary::solver_backend_name(options.solver) << '\n'
              << "success=" << (solution.success ? "true" : "false") << '\n'
              << "S_over_L2=" << solution.area_ratio << '\n'
              << "gamma_L2_over_kappa=" << solution.gamma_hat << '\n'
              << "L_over_LEC=" << solution.l_over_lec() << '\n'
              << "delta_over_L=" << solution.tip_distance_ratio() << '\n'
              << "beta_deg=" << solution.beta_degrees() << '\n'
              << "theta_tip_deg=" << solution.theta_degrees() << '\n'
              << "elapsed_ms=" << elapsed_ms << '\n'
              << "scaled_residual_norm=" << solution.scaled_residual_norm << '\n';
}

void run_scan(const Options& options) {
    std::vector<double> gammas = linspace(0.02, 7.0, 24);
    std::vector<double> alphas;
    for (const double alpha_deg : {30.0, 60.0, 90.0, 120.0, 150.0}) {
        alphas.push_back(deg_to_rad(alpha_deg));
    }

    const auto solutions = elastocapillary::continuation_scan(
        gammas,
        alphas,
        options.A,
        options.kappa,
        260,
        5.0e-5,
        options.max_nfev);
    const std::filesystem::path data_dir = options.out_dir / "data";
    write_scan_csv(solutions, data_dir / "thetaD_scan.csv");

    std::vector<elastocapillary::ThetaBranchPoint> branch_points;
    for (const double alpha_deg : {60.0, 75.0, 90.0, 105.0, 120.0, 130.0, 140.0}) {
        const double alpha = deg_to_rad(alpha_deg);
        const std::vector<double> theta_values = linspace(0.015, alpha - 0.05, 22);
        const auto points = elastocapillary::trace_theta_branch(
            alpha,
            theta_values,
            options.A,
            options.kappa,
            1.0e-4,
            options.max_nfev);
        branch_points.insert(branch_points.end(), points.begin(), points.end());
    }
    write_branch_csv(branch_points, data_dir / "thetaD_branch_scan.csv");

    const int converged = static_cast<int>(std::count_if(
        solutions.begin(),
        solutions.end(),
        [](const auto& solution) { return solution.success; }));
    const int branch_converged = static_cast<int>(std::count_if(
        branch_points.begin(),
        branch_points.end(),
        [](const auto& point) { return point.success; }));

    std::cout << "wrote " << (data_dir / "thetaD_scan.csv") << '\n'
              << "wrote " << (data_dir / "thetaD_branch_scan.csv") << '\n'
              << "converged scan points: " << converged << "/" << solutions.size() << '\n'
              << "converged branch points: " << branch_converged << "/" << branch_points.size() << '\n';
}

void run_py_fig4_scan(const Options& options) {
    std::vector<elastocapillary::PinnedContactSolution> points;
    const auto start = std::chrono::steady_clock::now();
    const std::vector<double> area_ratios = linspace(0.6, 0.02, options.fig4_points);
    for (const double l_over_lec : {3.4, 4.0}) {
        const double gamma_hat = elastocapillary::gamma_hat_from_l_over_lec(l_over_lec);
        const auto panel_points = elastocapillary::trace_pinned_area_scan_backend(
            options.solver,
            area_ratios,
            gamma_hat,
            options.rod_length,
            options.kappa,
            220,
            1.0e-4,
            options.max_nfev);
        points.insert(points.end(), panel_points.begin(), panel_points.end());
    }
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();

    if (options.json) {
        std::cout << pinned_points_json(points, options.solver, elapsed_ms) << '\n';
        return;
    }

    const std::filesystem::path data_dir = options.out_dir / "data";
    write_pinned_csv(points, data_dir / "py_fig4_pinned_scan.csv");
    const int converged = static_cast<int>(std::count_if(
        points.begin(),
        points.end(),
        [](const auto& point) { return point.success; }));
    std::cout << "solver=" << elastocapillary::solver_backend_name(options.solver) << '\n'
              << "wrote " << (data_dir / "py_fig4_pinned_scan.csv") << '\n'
              << "pinned points: " << converged << "/" << points.size() << '\n'
              << "elapsed_ms=" << elapsed_ms << '\n';
}

void run_branch_scan(const Options& options) {
    std::vector<elastocapillary::ThetaBranchPoint> branch_points;
    const auto start = std::chrono::steady_clock::now();
    for (const double alpha_deg : {60.0, 75.0, 90.0, 105.0, 120.0, 130.0, 140.0}) {
        const double alpha = deg_to_rad(alpha_deg);
        const std::vector<double> theta_values = linspace(0.015, alpha - 0.05, options.scan_n);
        const auto points = elastocapillary::trace_theta_branch_backend(
            options.solver,
            alpha,
            theta_values,
            options.A,
            options.kappa,
            1.0e-4,
            options.max_nfev);
        branch_points.insert(branch_points.end(), points.begin(), points.end());
    }
    const auto stop = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();

    if (options.json) {
        std::cout << branch_points_json(branch_points, options.solver, elapsed_ms) << '\n';
        return;
    }

    const int branch_converged = static_cast<int>(std::count_if(
        branch_points.begin(),
        branch_points.end(),
        [](const auto& point) { return point.success; }));
    std::cout << "solver=" << elastocapillary::solver_backend_name(options.solver) << '\n'
              << "branch points: " << branch_converged << "/" << branch_points.size() << '\n'
              << "elapsed_ms=" << elapsed_ms << '\n';
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.command == "help") {
            print_help();
            return 0;
        }
        if (options.command == "solve") {
            run_solve(options);
            return 0;
        }
        if (options.command == "pinned-solve") {
            run_pinned_solve(options);
            return 0;
        }
        if (options.command == "scan") {
            run_scan(options);
            return 0;
        }
        if (options.command == "py-fig4-scan") {
            run_py_fig4_scan(options);
            return 0;
        }
        if (options.command == "branch-scan") {
            run_branch_scan(options);
            return 0;
        }
        throw std::runtime_error("unknown command: " + options.command);
    } catch (const std::exception& exc) {
        std::cerr << "error: " << exc.what() << "\n\n";
        print_help();
        return 1;
    }
}

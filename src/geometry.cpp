#include "elastocapillary/geometry.hpp"

#include "elastocapillary/constants.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace elastocapillary {
namespace {

constexpr double beta_eps = 1.0e-8;

std::vector<double> linspace(double start, double stop, int n) {
    n = std::max(2, n);
    std::vector<double> values(static_cast<std::size_t>(n));
    if (n == 1) {
        values[0] = start;
        return values;
    }
    const double step = (stop - start) / static_cast<double>(n - 1);
    for (int i = 0; i < n; ++i) {
        values[static_cast<std::size_t>(i)] = start + step * static_cast<double>(i);
    }
    return values;
}

double sign_of_beta(double beta) {
    return beta < 0.0 ? -1.0 : 1.0;
}

}  // namespace

double circular_segment_factor(double beta) {
    if (std::abs(beta) < 1.0e-4) {
        const double b2 = beta * beta;
        return 2.0 * beta / 3.0 + 4.0 * beta * b2 / 45.0 + 4.0 * beta * b2 * b2 / 315.0;
    }
    const double sin_beta = std::sin(beta);
    return (beta - std::cos(beta) * sin_beta) / (sin_beta * sin_beta);
}

double circle_radius(double x_contact, double beta) {
    const double sin_beta = std::sin(std::abs(beta));
    if (std::abs(sin_beta) < beta_eps) {
        throw std::runtime_error("beta is too close to 0 or pi to compute a stable radius");
    }
    return x_contact / sin_beta;
}

double circular_segment_area_half(double x_contact, double beta) {
    return 0.5 * x_contact * x_contact * circular_segment_factor(beta);
}

double spherical_cap_area(double contact_radius, double beta) {
    const double b = std::abs(beta);
    const double r = circle_radius(contact_radius, beta);
    return 2.0 * pi * r * r * (1.0 - std::cos(b));
}

double spherical_cap_volume(double contact_radius, double beta) {
    const double b = std::abs(beta);
    const double r = circle_radius(contact_radius, beta);
    const double h = r * (1.0 - std::cos(b));
    return sign_of_beta(beta) * pi * h * h * (3.0 * r - h) / 3.0;
}

double axisymmetric_laplace_pressure(double gamma, double contact_radius, double beta) {
    return 2.0 * gamma * std::sin(beta) / contact_radius;
}

AxisymmetricCapGeometry axisymmetric_cap_geometry(double contact_radius, double beta, double gamma) {
    const double b = std::abs(beta);
    const double r = circle_radius(contact_radius, beta);
    AxisymmetricCapGeometry out;
    out.contact_radius = contact_radius;
    out.beta = beta;
    out.sphere_radius = r;
    out.signed_height = sign_of_beta(beta) * r * (1.0 - std::cos(b));
    out.surface_area = spherical_cap_area(contact_radius, beta);
    out.signed_volume = spherical_cap_volume(contact_radius, beta);
    out.laplace_pressure = axisymmetric_laplace_pressure(gamma, contact_radius, beta);
    return out;
}

std::pair<std::vector<double>, std::vector<double>> liquid_arc_points(
    double x_contact,
    double y_contact,
    double beta,
    int n) {
    const double r = circle_radius(x_contact, beta);
    const double b = std::abs(beta);
    const double orientation = sign_of_beta(beta);
    const double cy = y_contact - orientation * r * std::cos(b);
    const std::vector<double> phi = linspace(-b, b, std::max(8, n));
    std::vector<double> x_arc;
    std::vector<double> y_arc;
    x_arc.reserve(phi.size());
    y_arc.reserve(phi.size());
    for (const double p : phi) {
        x_arc.push_back(r * std::sin(p));
        y_arc.push_back(cy + orientation * r * std::cos(p));
    }
    return {x_arc, y_arc};
}

std::pair<std::vector<double>, std::vector<double>> mirror_right_half(
    const std::vector<double>& x_right,
    const std::vector<double>& y_right) {
    std::vector<double> x_left;
    std::vector<double> y_left;
    x_left.reserve(x_right.size());
    y_left.reserve(y_right.size());
    for (auto it = x_right.rbegin(); it != x_right.rend(); ++it) {
        x_left.push_back(-*it);
    }
    for (auto it = y_right.rbegin(); it != y_right.rend(); ++it) {
        y_left.push_back(*it);
    }
    return {x_left, y_left};
}

std::pair<std::vector<double>, std::vector<double>> full_wetted_beam(
    const std::vector<double>& x_right,
    const std::vector<double>& y_right) {
    auto [x_left, y_left] = mirror_right_half(x_right, y_right);
    std::vector<double> x_full = x_left;
    std::vector<double> y_full = y_left;
    if (x_right.size() > 1) {
        x_full.insert(x_full.end(), x_right.begin() + 1, x_right.end());
        y_full.insert(y_full.end(), y_right.begin() + 1, y_right.end());
    }
    return {x_full, y_full};
}

DryExtensions dry_extensions(
    double x_contact,
    double y_contact,
    double theta_contact,
    double wetted_half_length,
    double half_length,
    int n) {
    const double remaining = std::max(half_length - wetted_half_length, 0.0);
    const std::vector<double> t = linspace(0.0, remaining, std::max(2, n));
    DryExtensions out;
    out.x_right.reserve(t.size());
    out.y_right.reserve(t.size());
    for (const double value : t) {
        out.x_right.push_back(x_contact + value * std::cos(theta_contact));
        out.y_right.push_back(y_contact + value * std::sin(theta_contact));
    }
    out.x_left.reserve(out.x_right.size());
    out.y_left.reserve(out.y_right.size());
    for (auto it = out.x_right.rbegin(); it != out.x_right.rend(); ++it) {
        out.x_left.push_back(-*it);
    }
    for (auto it = out.y_right.rbegin(); it != out.y_right.rend(); ++it) {
        out.y_left.push_back(*it);
    }
    return out;
}

std::pair<std::vector<double>, std::vector<double>> droplet_fill_polygon(
    const std::vector<double>& x_right,
    const std::vector<double>& y_right,
    double beta,
    int n_arc) {
    const double x_contact = x_right.back();
    const double y_contact = y_right.back();
    auto [x_arc, y_arc] = liquid_arc_points(x_contact, y_contact, beta, n_arc);
    auto [x_beam, y_beam] = full_wetted_beam(x_right, y_right);
    std::vector<double> x_poly = x_arc;
    std::vector<double> y_poly = y_arc;
    for (auto it = x_beam.rbegin(); it != x_beam.rend(); ++it) {
        x_poly.push_back(*it);
    }
    for (auto it = y_beam.rbegin(); it != y_beam.rend(); ++it) {
        y_poly.push_back(*it);
    }
    return {x_poly, y_poly};
}

double half_area_from_solution(
    const std::vector<double>& x_right,
    const std::vector<double>& theta_right,
    const std::vector<double>& s_right,
    double beta) {
    double beam_area = 0.0;
    const std::size_t n = std::min({x_right.size(), theta_right.size(), s_right.size()});
    if (n >= 2) {
        for (std::size_t i = 0; i + 1 < n; ++i) {
            const double f0 = x_right[i] * std::sin(theta_right[i]);
            const double f1 = x_right[i + 1] * std::sin(theta_right[i + 1]);
            beam_area += 0.5 * (f0 + f1) * (s_right[i + 1] - s_right[i]);
        }
    }
    return beam_area + circular_segment_area_half(x_right.back(), beta);
}

}  // namespace elastocapillary

#pragma once

#include <utility>
#include <vector>

namespace elastocapillary {

struct DryExtensions {
    std::vector<double> x_left;
    std::vector<double> y_left;
    std::vector<double> x_right;
    std::vector<double> y_right;
};

struct AxisymmetricCapGeometry {
    double contact_radius = 0.0;
    double beta = 0.0;
    double sphere_radius = 0.0;
    double signed_height = 0.0;
    double surface_area = 0.0;
    double signed_volume = 0.0;
    double laplace_pressure = 0.0;
};

double circular_segment_factor(double beta);
double circle_radius(double x_contact, double beta);
double circular_segment_area_half(double x_contact, double beta);
double spherical_cap_area(double contact_radius, double beta);
double spherical_cap_volume(double contact_radius, double beta);
double axisymmetric_laplace_pressure(double gamma, double contact_radius, double beta);
AxisymmetricCapGeometry axisymmetric_cap_geometry(double contact_radius, double beta, double gamma);

std::pair<std::vector<double>, std::vector<double>> liquid_arc_points(
    double x_contact,
    double y_contact,
    double beta,
    int n = 240);

std::pair<std::vector<double>, std::vector<double>> mirror_right_half(
    const std::vector<double>& x_right,
    const std::vector<double>& y_right);

std::pair<std::vector<double>, std::vector<double>> full_wetted_beam(
    const std::vector<double>& x_right,
    const std::vector<double>& y_right);

DryExtensions dry_extensions(
    double x_contact,
    double y_contact,
    double theta_contact,
    double wetted_half_length,
    double half_length,
    int n = 80);

std::pair<std::vector<double>, std::vector<double>> droplet_fill_polygon(
    const std::vector<double>& x_right,
    const std::vector<double>& y_right,
    double beta,
    int n_arc = 240);

double half_area_from_solution(
    const std::vector<double>& x_right,
    const std::vector<double>& theta_right,
    const std::vector<double>& s_right,
    double beta);

}  // namespace elastocapillary

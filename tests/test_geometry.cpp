#include "elastocapillary/constants.hpp"
#include "elastocapillary/geometry.hpp"

#include <cassert>
#include <cmath>

namespace {

bool close(double a, double b, double atol = 1.0e-10, double rtol = 1.0e-10) {
    return std::abs(a - b) <= atol + rtol * std::max(std::abs(a), std::abs(b));
}

}  // namespace

int main() {
    using namespace elastocapillary;

    const double beta = pi / 4.0;
    const double x_contact = 0.75;
    assert(close(circle_radius(x_contact, beta), x_contact / std::sin(beta)));

    const double beta_arc = pi / 3.0;
    auto [x_arc, y_arc] = liquid_arc_points(0.8, 0.2, beta_arc, 80);
    assert(close(x_arc.front(), -0.8));
    assert(close(y_arc.front(), 0.2));
    assert(close(x_arc.back(), 0.8));
    assert(close(y_arc.back(), 0.2));

    auto [x_lower, y_lower] = liquid_arc_points(0.8, 0.2, -beta_arc, 80);
    assert(close(x_lower.front(), -0.8));
    assert(close(y_lower.front(), 0.2));
    assert(close(x_lower.back(), 0.8));
    assert(close(y_lower.back(), 0.2));
    assert(y_lower[y_lower.size() / 2] < 0.2);

    const double small_beta = 1.0e-6;
    assert(circular_segment_factor(pi / 2.0) > 0.0);
    assert(circular_segment_factor(-pi / 2.0) < 0.0);
    assert(close(circular_segment_factor(small_beta), 2.0 * small_beta / 3.0, 0.0, 1.0e-6));
    assert(circular_segment_area_half(1.2, pi / 2.0) > circular_segment_area_half(0.6, pi / 2.0));

    const auto cap = axisymmetric_cap_geometry(0.8, beta_arc, 1.5);
    const auto lower_cap = axisymmetric_cap_geometry(0.8, -beta_arc, 1.5);
    assert(cap.surface_area > 0.0);
    assert(cap.signed_volume > 0.0);
    assert(lower_cap.surface_area > 0.0);
    assert(lower_cap.signed_volume < 0.0);
    assert(close(lower_cap.laplace_pressure, -cap.laplace_pressure));

    return 0;
}

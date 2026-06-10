import numpy as np

from src.geometry import (
    axisymmetric_laplace_pressure,
    circle_radius,
    circular_segment_area_half,
    circular_segment_factor,
    liquid_arc_points,
    spherical_cap_area,
    spherical_cap_volume,
)


def test_circle_radius_matches_definition():
    beta = np.pi / 4.0
    x_contact = 0.75
    assert np.isclose(circle_radius(x_contact, beta), x_contact / np.sin(beta))


def test_arc_endpoints_are_contact_points():
    beta = np.pi / 3.0
    x_contact = 0.8
    y_contact = 0.2
    x_arc, y_arc = liquid_arc_points(x_contact, y_contact, beta, n=80)
    assert np.allclose([x_arc[0], y_arc[0]], [-x_contact, y_contact], atol=1.0e-10)
    assert np.allclose([x_arc[-1], y_arc[-1]], [x_contact, y_contact], atol=1.0e-10)


def test_negative_beta_arc_is_concave_up():
    beta = -np.pi / 3.0
    x_contact = 0.8
    y_contact = 0.2
    x_arc, y_arc = liquid_arc_points(x_contact, y_contact, beta, n=80)
    assert np.allclose([x_arc[0], y_arc[0]], [-x_contact, y_contact], atol=1.0e-10)
    assert np.allclose([x_arc[-1], y_arc[-1]], [x_contact, y_contact], atol=1.0e-10)
    assert y_arc[len(y_arc) // 2] < y_contact


def test_segment_area_factor_positive_and_small_angle_limit():
    small_beta = 1.0e-6
    assert circular_segment_factor(np.pi / 2.0) > 0.0
    assert circular_segment_factor(-np.pi / 2.0) < 0.0
    assert np.isclose(circular_segment_factor(small_beta), 2.0 * small_beta / 3.0, rtol=1.0e-6)
    assert circular_segment_area_half(1.2, np.pi / 2.0) > circular_segment_area_half(0.6, np.pi / 2.0)


def test_axisymmetric_cap_quantities_are_signed_by_beta():
    beta = np.pi / 3.0
    assert spherical_cap_area(0.8, beta) > 0.0
    assert spherical_cap_area(0.8, -beta) > 0.0
    assert spherical_cap_volume(0.8, beta) > 0.0
    assert spherical_cap_volume(0.8, -beta) < 0.0
    assert np.isclose(axisymmetric_laplace_pressure(1.5, 0.8, -beta), -axisymmetric_laplace_pressure(1.5, 0.8, beta))

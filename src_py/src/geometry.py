"""Geometry helpers for the symmetric 2D elastocapillary droplet model."""

from __future__ import annotations

import numpy as np


BETA_EPS = 1.0e-8


def _beta_sign(beta: float) -> float:
    return -1.0 if float(beta) < 0.0 else 1.0


def circular_segment_factor(beta: float | np.ndarray) -> float | np.ndarray:
    """Return (beta - cos(beta) sin(beta)) / sin(beta)^2.

    The expression has removable cancellation for beta close to zero.  The
    small-angle expansion is used there so scans that approach a flat meniscus
    remain numerically well behaved.
    """

    beta_arr = np.asarray(beta)
    out = (beta_arr - np.cos(beta_arr) * np.sin(beta_arr)) / np.sin(beta_arr) ** 2
    small = np.abs(beta_arr) < 1.0e-4
    if np.any(small):
        b = beta_arr[small]
        out = np.array(out, copy=True)
        out[small] = 2.0 * b / 3.0 + 4.0 * b**3 / 45.0 + 4.0 * b**5 / 315.0
    if np.isscalar(beta):
        return float(out)
    return out


def circle_radius(x_contact: float, beta: float) -> float:
    """Positive radius of the circular liquid-air interface."""

    sin_beta = np.sin(abs(beta))
    if abs(sin_beta) < BETA_EPS:
        raise ValueError("beta is too close to 0 or pi to compute a stable radius")
    return float(x_contact / sin_beta)


def circular_segment_area_half(x_contact: float, beta: float) -> float:
    """Signed right-half circular segment area relative to the contact chord."""

    return 0.5 * x_contact**2 * circular_segment_factor(beta)


def spherical_cap_area(contact_radius: float, beta: float) -> float:
    """Liquid-air surface area of an axisymmetric spherical cap."""

    b = abs(float(beta))
    r = circle_radius(contact_radius, beta)
    return float(2.0 * np.pi * r**2 * (1.0 - np.cos(b)))


def spherical_cap_volume(contact_radius: float, beta: float) -> float:
    """Signed spherical-cap volume relative to the contact disk."""

    b = abs(float(beta))
    r = circle_radius(contact_radius, beta)
    h = r * (1.0 - np.cos(b))
    return float(_beta_sign(beta) * np.pi * h**2 * (3.0 * r - h) / 3.0)


def axisymmetric_laplace_pressure(gamma: float, contact_radius: float, beta: float) -> float:
    """Signed Young-Laplace pressure for a spherical cap."""

    return float(2.0 * gamma * np.sin(beta) / contact_radius)


def liquid_arc_points(
    x_contact: float,
    y_contact: float,
    beta: float,
    n: int = 240,
) -> tuple[np.ndarray, np.ndarray]:
    """Return liquid-air arc points from left contact to right contact."""

    r = circle_radius(x_contact, beta)
    b = abs(float(beta))
    orientation = _beta_sign(beta)
    cy = y_contact - orientation * r * np.cos(b)
    phi = np.linspace(-b, b, max(8, int(n)))
    x_arc = r * np.sin(phi)
    y_arc = cy + orientation * r * np.cos(phi)
    return x_arc, y_arc


def mirror_right_half(
    x_right: np.ndarray,
    y_right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reflect a right-half curve across the vertical symmetry axis."""

    x_left = -np.asarray(x_right)[::-1]
    y_left = np.asarray(y_right)[::-1]
    return x_left, y_left


def full_wetted_beam(
    x_right: np.ndarray,
    y_right: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the full wetted beam from left contact point to right contact point."""

    x_left, y_left = mirror_right_half(x_right, y_right)
    x_full = np.concatenate([x_left, np.asarray(x_right)[1:]])
    y_full = np.concatenate([y_left, np.asarray(y_right)[1:]])
    return x_full, y_full


def dry_extensions(
    x_contact: float,
    y_contact: float,
    theta_contact: float,
    wetted_half_length: float,
    half_length: float,
    n: int = 80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Straight dry beam extensions on both sides of the wetted region."""

    remaining = max(float(half_length) - float(wetted_half_length), 0.0)
    t = np.linspace(0.0, remaining, max(2, int(n)))
    dx = t * np.cos(theta_contact)
    dy = t * np.sin(theta_contact)
    x_right = x_contact + dx
    y_right = y_contact + dy
    x_left = -x_right[::-1]
    y_left = y_right[::-1]
    return x_left, y_left, x_right, y_right


def droplet_fill_polygon(
    x_right: np.ndarray,
    y_right: np.ndarray,
    beta: float,
    n_arc: int = 240,
) -> tuple[np.ndarray, np.ndarray]:
    """Closed polygon for the droplet cross-section."""

    x_contact = float(x_right[-1])
    y_contact = float(y_right[-1])
    x_arc, y_arc = liquid_arc_points(x_contact, y_contact, beta, n=n_arc)
    x_beam, y_beam = full_wetted_beam(x_right, y_right)
    # Arc runs left to right; beam must close the polygon right to left.
    x_poly = np.concatenate([x_arc, x_beam[::-1]])
    y_poly = np.concatenate([y_arc, y_beam[::-1]])
    return x_poly, y_poly


def half_area_from_solution(
    x_right: np.ndarray,
    theta_right: np.ndarray,
    s_right: np.ndarray,
    beta: float,
) -> float:
    """Compute the right-half droplet area by quadrature plus segment area."""

    x = np.asarray(x_right)
    theta = np.asarray(theta_right)
    s = np.asarray(s_right)
    beam_area = np.trapz(x * np.sin(theta), s)
    return float(beam_area + circular_segment_area_half(float(x[-1]), beta))

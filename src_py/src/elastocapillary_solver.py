"""Numerical shooting solver for the 2D elastocapillary beam-droplet model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.integrate import solve_bvp, solve_ivp
from scipy.optimize import brentq, least_squares

from .geometry import circular_segment_factor


DEFAULT_BETA_MIN = 1.0e-5


@dataclass
class ShootingSolution:
    """Container for one solved or attempted elastocapillary equilibrium."""

    gamma: float
    Gamma: float
    alpha: float
    A: float
    kappa: float
    success: bool
    message: str
    residual: np.ndarray
    scaled_residual: np.ndarray
    residual_norm: float
    scaled_residual_norm: float
    unknowns: np.ndarray
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    m: np.ndarray
    lam: np.ndarray
    mu: np.ndarray
    area_integral: np.ndarray
    area_half: float
    solver_cost: float | None = None
    nfev: int | None = None

    @property
    def m0(self) -> float:
        return float(self.unknowns[0])

    @property
    def lambda0(self) -> float:
        return float(self.unknowns[1])

    @property
    def mu0(self) -> float:
        return float(self.unknowns[2])

    @property
    def P(self) -> float:
        return float(self.unknowns[3])

    @property
    def D(self) -> float:
        return float(self.unknowns[4])

    @property
    def beta(self) -> float:
        return float(self.unknowns[5])

    @property
    def X(self) -> float:
        return float(self.x[-1])

    @property
    def Y(self) -> float:
        return float(self.y[-1])

    @property
    def Theta(self) -> float:
        return float(self.theta[-1])

    @property
    def alpha_degrees(self) -> float:
        return float(np.degrees(self.alpha))

    @property
    def beta_degrees(self) -> float:
        return float(np.degrees(self.beta))

    @property
    def theta_degrees(self) -> float:
        return float(np.degrees(self.Theta))

    def as_unknown_guess(self) -> np.ndarray:
        return np.array(self.unknowns, dtype=float)


@dataclass
class ThetaBranchPoint:
    """One point on a theta-parameterized equilibrium branch."""

    alpha: float
    theta_target: float
    beta: float
    Gamma: float
    gamma: float
    P: float
    D: float
    m0: float
    lambda0: float
    mu0: float
    residual: np.ndarray
    residual_norm: float
    success: bool
    message: str

    @property
    def alpha_degrees(self) -> float:
        return float(np.degrees(self.alpha))

    @property
    def theta_degrees(self) -> float:
        return float(np.degrees(self.theta_target))


@dataclass
class PinnedContactSolution:
    """Solution for the fully wetted, contact-pinned rod used for Py et al. Fig. 4."""

    area_ratio: float
    gamma_hat: float
    rod_length: float
    half_length: float
    gamma: float
    Gamma: float
    A: float
    kappa: float
    success: bool
    message: str
    residual: np.ndarray
    scaled_residual: np.ndarray
    residual_norm: float
    scaled_residual_norm: float
    unknowns: np.ndarray
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    theta: np.ndarray
    m: np.ndarray
    lam: np.ndarray
    mu: np.ndarray
    area_integral: np.ndarray
    area_half: float
    solver_cost: float | None = None
    nfev: int | None = None

    @property
    def m0(self) -> float:
        return float(self.unknowns[0])

    @property
    def lambda0(self) -> float:
        return float(self.unknowns[1])

    @property
    def mu0(self) -> float:
        return float(self.unknowns[2])

    @property
    def P(self) -> float:
        return float(self.unknowns[3])

    @property
    def D(self) -> float:
        return float(self.unknowns[4])

    @property
    def beta(self) -> float:
        return float(self.unknowns[5])

    @property
    def X(self) -> float:
        return float(self.x[-1])

    @property
    def Y(self) -> float:
        return float(self.y[-1])

    @property
    def Theta(self) -> float:
        return float(self.theta[-1])

    @property
    def tip_distance(self) -> float:
        return float(2.0 * self.X)

    @property
    def tip_distance_ratio(self) -> float:
        return float(self.tip_distance / self.rod_length)

    @property
    def l_over_lec(self) -> float:
        return float(np.sqrt(self.gamma_hat))

    @property
    def beta_degrees(self) -> float:
        return float(np.degrees(self.beta))

    @property
    def theta_degrees(self) -> float:
        return float(np.degrees(self.Theta))

    def as_unknown_guess(self) -> np.ndarray:
        return np.array(self.unknowns, dtype=float)


def gamma_from_Gamma(Gamma: float, A: float = 1.0, kappa: float = 1.0) -> float:
    """Convert nondimensional Gamma = gamma_gl A / kappa to gamma_gl."""

    return float(Gamma) * float(kappa) / float(A)


def gamma_from_gamma_hat(gamma_hat: float, rod_length: float = 1.0, kappa: float = 1.0) -> float:
    """Convert gamma_hat = gamma_gl L^2 / kappa to gamma_gl."""

    return float(gamma_hat) * float(kappa) / float(rod_length) ** 2


def gamma_hat_from_l_over_lec(l_over_lec: float) -> float:
    """Return gamma_gl L^2/kappa from L/L_EC, with L_EC = sqrt(kappa/gamma_gl)."""

    return float(l_over_lec) ** 2


def ode_rhs(_s: float, z: np.ndarray, P: float, kappa: float) -> list[float]:
    """First-order augmented Euler-Lagrange system."""

    x, _y, theta, m, lam, mu, _area = z
    return [
        np.cos(theta),
        np.sin(theta),
        m,
        (-lam * np.sin(theta) + mu * np.cos(theta)) / kappa,
        P * np.sin(theta),
        -P * np.cos(theta),
        x * np.sin(theta),
    ]


def _residual_scale(gamma: float, A: float) -> np.ndarray:
    force = max(1.0, abs(gamma))
    pressure = max(1.0, abs(gamma) / max(np.sqrt(A), 1.0e-12))
    return np.array([1.0, force, force, pressure, 1.0, max(1.0, A)], dtype=float)


def flat_initial_guess(
    Gamma: float,
    alpha: float,
    A: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
) -> np.ndarray:
    """Small-deflection initial guess based on the rigid-substrate geometry."""

    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    beta = float(np.clip(alpha, beta_min, np.pi - beta_min))
    factor = circular_segment_factor(beta)
    x_contact = np.sqrt(max(A / max(factor, 1.0e-12), 1.0e-12))
    D = x_contact
    P = gamma * np.sin(beta) / x_contact
    m0 = P * D / (2.0 * kappa)
    lam0 = gamma * np.cos(beta)
    mu0 = 0.0
    return np.array([m0, lam0, mu0, P, D, beta], dtype=float)


def _beta_from_flat_pinned_area(A: float, half_length: float, beta_min: float) -> float:
    """Circular-cap beta for a flat fully wetted rod of fixed half length."""

    target = float(A) / max(float(half_length) ** 2, 1.0e-12)
    lo = beta_min * 1.01
    hi = np.pi - beta_min * 1.01
    try:
        return float(brentq(lambda beta: circular_segment_factor(beta) - target, lo, hi, maxiter=100))
    except ValueError:
        return float(np.clip(1.5 * target, lo, hi))


def flat_pinned_initial_guess(
    area_ratio: float,
    gamma_hat: float,
    rod_length: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
) -> np.ndarray:
    """Small-deflection initial guess for the fully wetted pinned-contact problem."""

    half_length = 0.5 * float(rod_length)
    A = float(area_ratio) * float(rod_length) ** 2
    gamma = gamma_from_gamma_hat(gamma_hat, rod_length=rod_length, kappa=kappa)
    beta = _beta_from_flat_pinned_area(max(A, 1.0e-12), half_length, beta_min)
    P = gamma * np.sin(beta) / half_length
    m0 = P * half_length / (2.0 * kappa)
    lam0 = gamma * np.cos(beta)
    mu0 = 0.0
    return np.array([m0, lam0, mu0, P, half_length, beta], dtype=float)


def _small_gamma_slope(alpha: float) -> float:
    denominator = 3.0 * (alpha - np.sin(alpha) * np.cos(alpha))
    if abs(denominator) < 1.0e-12:
        return 1.0
    return float(np.sin(alpha) ** 3 / denominator)


def _normalize_meniscus_branch(meniscus_branch: str) -> str:
    branch = str(meniscus_branch).lower().replace("_", "-")
    aliases = {
        "positive": "upper",
        "upper-cap": "upper",
        "negative": "lower",
        "concave-up": "lower",
        "lower-cap": "lower",
    }
    branch = aliases.get(branch, branch)
    if branch not in {"upper", "lower", "auto"}:
        raise ValueError("meniscus_branch must be 'upper', 'lower', or 'auto'")
    return branch


def _valid_signed_beta(beta: float, beta_min: float) -> bool:
    b = abs(float(beta))
    return beta_min < b < np.pi - beta_min


def _clip_signed_beta(beta: float, beta_min: float) -> float:
    sign = -1.0 if float(beta) < 0.0 else 1.0
    b = np.clip(abs(float(beta)), beta_min * 1.01, np.pi - beta_min * 1.01)
    return float(sign * b)


def _signed_meniscus_initial_guess(
    Gamma: float,
    alpha: float,
    A: float,
    kappa: float,
    beta: float,
    length_scale: float,
) -> np.ndarray:
    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    factor = max(abs(circular_segment_factor(beta)), 1.0e-12)
    flat_length = np.sqrt(max(A / factor, 1.0e-12))
    D = max(float(flat_length), float(length_scale))
    P = gamma * np.sin(beta) / max(D, 1.0e-12)
    theta_target = alpha - beta
    m0 = 2.0 * theta_target / max(D, 1.0e-12)
    lam0 = gamma * np.cos(beta)
    mu0 = 0.0
    return np.array([m0, lam0, mu0, P, D, beta], dtype=float)


def rescale_guess_for_gamma(
    guess: np.ndarray,
    old_Gamma: float,
    new_Gamma: float,
) -> np.ndarray:
    """Scale force-like unknowns during continuation."""

    out = np.array(guess, dtype=float)
    if old_Gamma > 0.0:
        ratio = new_Gamma / old_Gamma
        out[[0, 1, 2, 3]] *= ratio
    return out


def integrate_from_unknowns(
    unknowns: np.ndarray,
    Gamma: float,
    alpha: float,
    A: float = 1.0,
    kappa: float = 1.0,
    n_points: int = 300,
    rtol: float = 1.0e-7,
    atol: float = 1.0e-9,
    dense: bool = True,
) -> tuple[solve_ivp, np.ndarray] | None:
    """Integrate the ODE for a candidate shooting vector."""

    _m0, _lam0, _mu0, P, D, beta = np.asarray(unknowns, dtype=float)
    if not np.all(np.isfinite(unknowns)):
        return None
    if D <= 0.0 or abs(beta) <= 1.0e-14 or abs(beta) >= np.pi:
        return None
    if dense:
        t_eval = np.linspace(0.0, D, max(20, int(n_points)))
    else:
        t_eval = None
    z0 = np.array([0.0, 0.0, 0.0, unknowns[0], unknowns[1], unknowns[2], 0.0])
    sol = solve_ivp(
        lambda s, z: ode_rhs(s, z, P=P, kappa=kappa),
        (0.0, D),
        z0,
        method="DOP853",
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    if not sol.success or sol.y.shape[1] == 0:
        return None
    return sol, sol.y[:, -1]


def raw_residual(
    unknowns: np.ndarray,
    Gamma: float,
    alpha: float,
    A: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
    rtol: float = 1.0e-7,
    atol: float = 1.0e-9,
) -> np.ndarray | None:
    """Unscaled six-component shooting residual."""

    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    m0, lam0, mu0, P, D, beta = np.asarray(unknowns, dtype=float)
    _ = (m0, lam0, mu0)
    if D <= 1.0e-10 or not _valid_signed_beta(beta, beta_min):
        return None
    integrated = integrate_from_unknowns(
        unknowns,
        Gamma=Gamma,
        alpha=alpha,
        A=A,
        kappa=kappa,
        dense=False,
        rtol=rtol,
        atol=atol,
    )
    if integrated is None:
        return None
    _sol, end = integrated
    X, _Y, Theta, mD, lamD, muD, area_integral = end
    if X <= 1.0e-10 or not np.all(np.isfinite(end)):
        return None
    area_half = area_integral + 0.5 * X**2 * circular_segment_factor(beta)
    return np.array(
        [
            mD,
            lamD - gamma * np.cos(beta),
            muD + gamma * np.sin(beta),
            P - gamma * np.sin(beta) / X,
            beta + Theta - alpha,
            area_half - A / 2.0,
        ],
        dtype=float,
    )


def raw_pinned_residual(
    unknowns: np.ndarray,
    area_ratio: float,
    gamma_hat: float,
    rod_length: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
    rtol: float = 1.0e-7,
    atol: float = 1.0e-9,
) -> np.ndarray | None:
    """Unscaled shooting residual for the fully wetted contact-pinned rod.

    The unknown vector keeps the same layout as the free-contact solver,
    ``(m0, lambda0, mu0, P, D, beta)``, but here ``D`` is constrained to
    the fixed half rod length and the Young-Dupre contact-angle condition is
    deliberately not imposed.
    """

    rod_length = float(rod_length)
    half_length = 0.5 * rod_length
    A = float(area_ratio) * rod_length**2
    gamma = gamma_from_gamma_hat(gamma_hat, rod_length=rod_length, kappa=kappa)
    Gamma = gamma * A / float(kappa)
    _m0, _lam0, _mu0, P, D, beta = np.asarray(unknowns, dtype=float)
    if D <= 1.0e-10 or not _valid_signed_beta(beta, beta_min):
        return None
    integrated = integrate_from_unknowns(
        unknowns,
        Gamma=Gamma,
        alpha=0.0,
        A=A,
        kappa=kappa,
        dense=False,
        rtol=rtol,
        atol=atol,
    )
    if integrated is None:
        return None
    _sol, end = integrated
    X, _Y, _Theta, mD, lamD, muD, area_integral = end
    if X <= 1.0e-10 or not np.all(np.isfinite(end)):
        return None
    area_half = area_integral + 0.5 * X**2 * circular_segment_factor(beta)
    return np.array(
        [
            mD,
            lamD - gamma * np.cos(beta),
            muD + gamma * np.sin(beta),
            P - gamma * np.sin(beta) / X,
            D - half_length,
            area_half - A / 2.0,
        ],
        dtype=float,
    )


def scaled_residual(
    unknowns: np.ndarray,
    Gamma: float,
    alpha: float,
    A: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
    rtol: float = 1.0e-7,
    atol: float = 1.0e-9,
) -> np.ndarray:
    """Scaled shooting residual with finite penalties for invalid guesses."""

    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    residual = raw_residual(
        unknowns,
        Gamma=Gamma,
        alpha=alpha,
        A=A,
        kappa=kappa,
        beta_min=beta_min,
        rtol=rtol,
        atol=atol,
    )
    if residual is None:
        penalty = np.ones(6, dtype=float) * 1.0e4
        unknowns = np.asarray(unknowns, dtype=float)
        if np.all(np.isfinite(unknowns)) and unknowns.size == 6:
            penalty[4] += abs(unknowns[5] - alpha) if np.isfinite(unknowns[5]) else 1.0e3
        return penalty
    return residual / _residual_scale(gamma, A)


def _pinned_residual_scale(gamma: float, A: float, rod_length: float) -> np.ndarray:
    force = max(1.0, abs(gamma))
    pressure = max(1.0, abs(gamma) / max(rod_length, 1.0e-12))
    return np.array([1.0, force, force, pressure, max(1.0, rod_length), max(1.0, A)], dtype=float)


def scaled_pinned_residual(
    unknowns: np.ndarray,
    area_ratio: float,
    gamma_hat: float,
    rod_length: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
    rtol: float = 1.0e-7,
    atol: float = 1.0e-9,
) -> np.ndarray:
    """Scaled pinned-contact residual with finite penalties for invalid guesses."""

    A = float(area_ratio) * float(rod_length) ** 2
    gamma = gamma_from_gamma_hat(gamma_hat, rod_length=rod_length, kappa=kappa)
    residual = raw_pinned_residual(
        unknowns,
        area_ratio=area_ratio,
        gamma_hat=gamma_hat,
        rod_length=rod_length,
        kappa=kappa,
        beta_min=beta_min,
        rtol=rtol,
        atol=atol,
    )
    if residual is None:
        penalty = np.ones(6, dtype=float) * 1.0e4
        unknowns = np.asarray(unknowns, dtype=float)
        if np.all(np.isfinite(unknowns)) and unknowns.size == 6:
            penalty[4] += abs(unknowns[4] - 0.5 * rod_length)
        return penalty
    return residual / _pinned_residual_scale(gamma, A, rod_length)


def _raw_theta_branch_residual(
    unknowns: np.ndarray,
    alpha: float,
    theta_target: float,
    A: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
    rtol: float = 2.0e-5,
    atol: float = 1.0e-7,
) -> np.ndarray | None:
    """Residual for branch tracing with theta(D) prescribed and Gamma unknown."""

    m0, lam0, mu0, Gamma, P, D = np.asarray(unknowns, dtype=float)
    beta = alpha - theta_target
    if not _valid_signed_beta(beta, beta_min) or Gamma <= 0.0 or D <= 0.0:
        return None
    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    integrated = integrate_from_unknowns(
        np.array([m0, lam0, mu0, P, D, beta], dtype=float),
        Gamma=Gamma,
        alpha=alpha,
        A=A,
        kappa=kappa,
        dense=False,
        rtol=rtol,
        atol=atol,
    )
    if integrated is None:
        return None
    _sol, end = integrated
    X, _Y, Theta, mD, lamD, muD, area_integral = end
    if X <= 1.0e-10 or not np.all(np.isfinite(end)):
        return None
    area_half = area_integral + 0.5 * X**2 * circular_segment_factor(beta)
    return np.array(
        [
            mD,
            lamD - gamma * np.cos(beta),
            muD + gamma * np.sin(beta),
            P - gamma * np.sin(beta) / X,
            Theta - theta_target,
            area_half - A / 2.0,
        ],
        dtype=float,
    )


def _scaled_theta_branch_residual(
    unknowns: np.ndarray,
    alpha: float,
    theta_target: float,
    A: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
) -> np.ndarray:
    residual = _raw_theta_branch_residual(
        unknowns,
        alpha=alpha,
        theta_target=theta_target,
        A=A,
        kappa=kappa,
        beta_min=beta_min,
    )
    if residual is None:
        return np.ones(6, dtype=float) * 1.0e4
    Gamma = max(float(unknowns[3]), 1.0)
    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    return residual / _residual_scale(gamma, A)


def theta_branch_initial_guess(
    alpha: float,
    theta_target: float,
    A: float = 1.0,
    kappa: float = 1.0,
    beta_min: float = DEFAULT_BETA_MIN,
) -> np.ndarray:
    """Initial guess for theta-parameterized branch tracing."""

    beta = _clip_signed_beta(alpha - theta_target, beta_min)
    slope = max(_small_gamma_slope(alpha), 1.0e-4)
    Gamma = max(theta_target / slope, 1.0e-4)
    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    factor = abs(circular_segment_factor(beta))
    x_contact = np.sqrt(max(A / max(factor, 1.0e-12), 1.0e-12))
    D = x_contact
    P = gamma * np.sin(beta) / x_contact
    m0 = P * D / (2.0 * kappa)
    lam0 = gamma * np.cos(beta)
    mu0 = 0.0
    return np.array([m0, lam0, mu0, Gamma, P, D], dtype=float)


def solve_theta_branch_point(
    alpha: float,
    theta_target: float,
    A: float = 1.0,
    kappa: float = 1.0,
    initial_guess: np.ndarray | None = None,
    beta_min: float = DEFAULT_BETA_MIN,
    residual_tol: float = 5.0e-5,
    max_nfev: int = 700,
) -> ThetaBranchPoint:
    """Solve one point on the folded paper-style branch.

    This is complementary to ``solve_shooting``.  Instead of prescribing Gamma
    and solving for theta(D), it prescribes theta(D) and solves for Gamma.  That
    parameterization can pass through turning points in Gamma and therefore
    draws curves similar to Neukirch et al. Figure 3.
    """

    alpha = float(alpha)
    theta_target = float(theta_target)
    beta = alpha - theta_target
    lo = np.array([-120.0, -1200.0, -1200.0, 1.0e-8, -1000.0, 1.0e-6], dtype=float)
    hi = np.array([120.0, 1200.0, 1200.0, 100.0, 1000.0, 50.0], dtype=float)
    guesses: list[np.ndarray] = []
    if initial_guess is not None:
        guesses.append(np.asarray(initial_guess, dtype=float))
    guesses.append(theta_branch_initial_guess(alpha, theta_target, A=A, kappa=kappa, beta_min=beta_min))

    best_result = None
    best_norm = np.inf
    for guess in guesses:
        guess = np.clip(guess, lo + 1.0e-10, hi - 1.0e-10)
        result = least_squares(
            lambda q: _scaled_theta_branch_residual(
                q,
                alpha=alpha,
                theta_target=theta_target,
                A=A,
                kappa=kappa,
                beta_min=beta_min,
            ),
            guess,
            bounds=(lo, hi),
            x_scale="jac",
            ftol=1.0e-9,
            xtol=1.0e-9,
            gtol=1.0e-9,
            max_nfev=max_nfev,
        )
        raw = _raw_theta_branch_residual(
            result.x,
            alpha=alpha,
            theta_target=theta_target,
            A=A,
            kappa=kappa,
            beta_min=beta_min,
        )
        norm = float(np.linalg.norm(raw)) if raw is not None else np.inf
        if norm < best_norm:
            best_norm = norm
            best_result = result
        if norm < residual_tol:
            break

    assert best_result is not None
    raw = _raw_theta_branch_residual(
        best_result.x,
        alpha=alpha,
        theta_target=theta_target,
        A=A,
        kappa=kappa,
        beta_min=beta_min,
    )
    if raw is None:
        raw = np.full(6, np.nan)
    norm = float(np.linalg.norm(raw)) if np.all(np.isfinite(raw)) else np.inf
    success = bool(best_result.success and norm < residual_tol)
    Gamma = float(best_result.x[3])
    return ThetaBranchPoint(
        alpha=alpha,
        theta_target=theta_target,
        beta=beta,
        Gamma=Gamma,
        gamma=gamma_from_Gamma(Gamma, A=A, kappa=kappa),
        P=float(best_result.x[4]),
        D=float(best_result.x[5]),
        m0=float(best_result.x[0]),
        lambda0=float(best_result.x[1]),
        mu0=float(best_result.x[2]),
        residual=raw,
        residual_norm=norm,
        success=success,
        message="Theta-parameterized branch point converged." if success else "Theta-parameterized branch point did not converge.",
    )


def trace_theta_branch(
    alpha: float,
    theta_values: Iterable[float],
    A: float = 1.0,
    kappa: float = 1.0,
    residual_tol: float = 5.0e-5,
    max_nfev: int = 700,
) -> list[ThetaBranchPoint]:
    """Trace a folded branch by stepping through prescribed theta(D)."""

    points: list[ThetaBranchPoint] = []
    previous_guess: np.ndarray | None = None
    for theta_target in theta_values:
        point = solve_theta_branch_point(
            alpha=alpha,
            theta_target=float(theta_target),
            A=A,
            kappa=kappa,
            initial_guess=previous_guess,
            residual_tol=residual_tol,
            max_nfev=max_nfev,
        )
        points.append(point)
        if point.success:
            previous_guess = np.array([point.m0, point.lambda0, point.mu0, point.Gamma, point.P, point.D], dtype=float)
    return points


def _bounds(
    A: float,
    kappa: float,
    Gamma: float,
    beta_min: float,
    meniscus_branch: str = "upper",
) -> tuple[np.ndarray, np.ndarray]:
    branch = _normalize_meniscus_branch(meniscus_branch)
    length = max(np.sqrt(A), 1.0)
    force = max(abs(gamma_from_Gamma(Gamma, A=A, kappa=kappa)), 1.0)
    beta_lower = beta_min
    beta_upper = np.pi - beta_min
    if branch == "lower":
        beta_lower = -np.pi + beta_min
        beta_upper = -beta_min
    elif branch == "auto":
        beta_lower = -np.pi + beta_min
    lower = np.array(
        [-100.0 * force, -500.0 * force, -500.0 * force, -500.0 * force / length, 1.0e-6 * length, beta_lower],
        dtype=float,
    )
    upper = np.array(
        [100.0 * force, 500.0 * force, 500.0 * force, 500.0 * force / length, 20.0 * length, beta_upper],
        dtype=float,
    )
    return lower, upper


def _candidate_guesses(
    Gamma: float,
    alpha: float,
    A: float,
    kappa: float,
    beta_min: float,
    initial_guess: np.ndarray | ShootingSolution | None,
    meniscus_branch: str = "upper",
) -> list[np.ndarray]:
    branch = _normalize_meniscus_branch(meniscus_branch)
    guesses: list[np.ndarray] = []
    if initial_guess is not None:
        if isinstance(initial_guess, ShootingSolution):
            guesses.append(initial_guess.as_unknown_guess())
        else:
            guesses.append(np.asarray(initial_guess, dtype=float))

    include_upper = branch in {"upper", "auto"}
    include_lower = branch in {"lower", "auto"}
    length_scale = max(np.sqrt(A), 1.0)
    if include_upper:
        guesses.append(flat_initial_guess(Gamma, alpha, A=A, kappa=kappa, beta_min=beta_min))
    if include_lower:
        for beta_seed in (-0.25, -0.50, -0.85, -1.20):
            beta = _clip_signed_beta(beta_seed, beta_min)
            g = _signed_meniscus_initial_guess(Gamma, alpha, A, kappa, beta, length_scale)
            guesses.append(g)
            longer = g.copy()
            longer[4] *= 1.45
            longer[0] /= 1.45
            guesses.append(longer)

    if guesses:
        base = guesses[0].copy()
        for dbeta in (-0.25, -0.10, 0.10, 0.25):
            g = base.copy()
            g[5] = _clip_signed_beta(g[5] + dbeta, beta_min)
            guesses.append(g)
        for scale in (0.75, 1.25):
            g = base.copy()
            g[4] = max(g[4] * scale, 1.0e-6)
            guesses.append(g)

    clean: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    lo, hi = _bounds(A, kappa, Gamma, beta_min, meniscus_branch=branch)
    for guess in guesses:
        clipped = np.clip(np.asarray(guess, dtype=float), lo + 1.0e-12, hi - 1.0e-12)
        key = tuple(np.round(clipped, 10))
        if key not in seen:
            clean.append(clipped)
            seen.add(key)
    return clean


def _pinned_bounds(
    area_ratio: float,
    gamma_hat: float,
    rod_length: float,
    kappa: float,
    beta_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    A = max(float(area_ratio) * float(rod_length) ** 2, 1.0e-12)
    gamma = gamma_from_gamma_hat(gamma_hat, rod_length=rod_length, kappa=kappa)
    force = max(abs(gamma), 1.0)
    half_length = 0.5 * float(rod_length)
    lower = np.array(
        [-200.0 * force, -1000.0 * force, -1000.0 * force, -1000.0 * force / max(rod_length, 1.0e-12), 0.2 * half_length, -np.pi + beta_min],
        dtype=float,
    )
    upper = np.array(
        [200.0 * force, 1000.0 * force, 1000.0 * force, 1000.0 * force / max(rod_length, 1.0e-12), 2.5 * half_length, np.pi - beta_min],
        dtype=float,
    )
    _ = A
    return lower, upper


def _pinned_candidate_guesses(
    area_ratio: float,
    gamma_hat: float,
    rod_length: float,
    kappa: float,
    beta_min: float,
    initial_guess: np.ndarray | PinnedContactSolution | None,
    wide: bool,
) -> list[np.ndarray]:
    guesses: list[np.ndarray] = []
    if initial_guess is not None:
        if isinstance(initial_guess, PinnedContactSolution):
            guesses.append(initial_guess.as_unknown_guess())
        else:
            guesses.append(np.asarray(initial_guess, dtype=float))

    base = flat_pinned_initial_guess(area_ratio, gamma_hat, rod_length=rod_length, kappa=kappa, beta_min=beta_min)
    guesses.append(base)

    half_length = 0.5 * float(rod_length)
    gamma = gamma_from_gamma_hat(gamma_hat, rod_length=rod_length, kappa=kappa)
    beta_values = [base[5] + dbeta for dbeta in (-0.45, -0.20, 0.20, 0.45)]
    if wide:
        beta_values.extend(np.linspace(0.04, np.pi - 0.04, 10))
        beta_values.extend(-np.linspace(0.04, np.pi - 0.04, 10))
    for beta in beta_values:
        beta = _clip_signed_beta(beta, beta_min)
        P = gamma * np.sin(beta) / half_length
        for sign in (1.0, -1.0) if wide else (1.0,):
            guesses.append(np.array([sign * P * half_length / (2.0 * kappa), gamma * np.cos(beta), 0.0, P, half_length, beta], dtype=float))

    clean: list[np.ndarray] = []
    seen: set[tuple[float, ...]] = set()
    lo, hi = _pinned_bounds(area_ratio, gamma_hat, rod_length, kappa, beta_min)
    for guess in guesses:
        clipped = np.clip(np.asarray(guess, dtype=float), lo + 1.0e-12, hi - 1.0e-12)
        key = tuple(np.round(clipped, 10))
        if key not in seen:
            clean.append(clipped)
            seen.add(key)
    return clean


def solve_pinned_contact(
    area_ratio: float,
    gamma_hat: float,
    rod_length: float = 1.0,
    kappa: float = 1.0,
    n_points: int = 260,
    initial_guess: np.ndarray | PinnedContactSolution | None = None,
    beta_min: float = DEFAULT_BETA_MIN,
    residual_tol: float = 1.0e-5,
    max_nfev: int = 700,
    rtol: float = 2.0e-6,
    atol: float = 1.0e-8,
    wide_guesses: bool = False,
) -> PinnedContactSolution:
    """Solve the fully wetted contact-pinned rod used in Py et al. Figure 4.

    Inputs use the paper scaling: ``area_ratio = S/L^2`` and
    ``gamma_hat = gamma_gl L^2/kappa``, where ``L`` is the full rod length in
    Py et al.'s notation.  Internally the symmetric half rod has length
    ``D = L/2``.
    """

    area_ratio = float(area_ratio)
    gamma_hat = float(gamma_hat)
    rod_length = float(rod_length)
    kappa = float(kappa)
    A = area_ratio * rod_length**2
    gamma = gamma_from_gamma_hat(gamma_hat, rod_length=rod_length, kappa=kappa)
    Gamma = gamma * A / kappa
    half_length = 0.5 * rod_length
    lo, hi = _pinned_bounds(area_ratio, gamma_hat, rod_length, kappa, beta_min)

    best_result = None
    best_norm = np.inf
    for pass_wide in (wide_guesses, True):
        for guess in _pinned_candidate_guesses(area_ratio, gamma_hat, rod_length, kappa, beta_min, initial_guess, wide=pass_wide):
            result = least_squares(
                lambda q: scaled_pinned_residual(
                    q,
                    area_ratio=area_ratio,
                    gamma_hat=gamma_hat,
                    rod_length=rod_length,
                    kappa=kappa,
                    beta_min=beta_min,
                    rtol=rtol,
                    atol=atol,
                ),
                guess,
                bounds=(lo, hi),
                x_scale="jac",
                ftol=1.0e-9,
                xtol=1.0e-9,
                gtol=1.0e-9,
                max_nfev=max_nfev,
            )
            scaled = scaled_pinned_residual(
                result.x,
                area_ratio=area_ratio,
                gamma_hat=gamma_hat,
                rod_length=rod_length,
                kappa=kappa,
                beta_min=beta_min,
                rtol=rtol,
                atol=atol,
            )
            norm = float(np.linalg.norm(scaled))
            if norm < best_norm:
                best_norm = norm
                best_result = result
            if norm < residual_tol:
                break
        if best_norm < residual_tol or pass_wide:
            break

    assert best_result is not None
    unknowns = np.array(best_result.x, dtype=float)
    raw = raw_pinned_residual(
        unknowns,
        area_ratio=area_ratio,
        gamma_hat=gamma_hat,
        rod_length=rod_length,
        kappa=kappa,
        beta_min=beta_min,
        rtol=rtol,
        atol=atol,
    )
    if raw is None:
        raw = np.ones(6, dtype=float) * np.nan
    scaled = scaled_pinned_residual(
        unknowns,
        area_ratio=area_ratio,
        gamma_hat=gamma_hat,
        rod_length=rod_length,
        kappa=kappa,
        beta_min=beta_min,
        rtol=rtol,
        atol=atol,
    )
    raw_norm = float(np.linalg.norm(raw)) if np.all(np.isfinite(raw)) else np.inf
    scaled_norm = float(np.linalg.norm(scaled)) if np.all(np.isfinite(scaled)) else np.inf
    success = bool(best_result.success and scaled_norm < residual_tol)

    integrated = integrate_from_unknowns(
        unknowns,
        Gamma=Gamma,
        alpha=0.0,
        A=A,
        kappa=kappa,
        n_points=n_points,
        dense=True,
        rtol=rtol,
        atol=atol,
    )
    if integrated is None:
        s = np.array([0.0])
        arrays = [np.array([np.nan])] * 7
        area_half = np.nan
        success = False
        message = "Pinned-contact ODE integration failed for the best shooting vector."
    else:
        sol, end = integrated
        s = sol.t
        arrays = [sol.y[i] for i in range(7)]
        X = end[0]
        area_half = float(end[6] + 0.5 * X**2 * circular_segment_factor(unknowns[5]))
        if success:
            message = "Pinned-contact shooting converged."
        else:
            message = (
                "Pinned-contact shooting did not meet the residual tolerance; the returned "
                "state is the lowest-residual attempt and should be treated as failed."
            )

    return PinnedContactSolution(
        area_ratio=area_ratio,
        gamma_hat=gamma_hat,
        rod_length=rod_length,
        half_length=half_length,
        gamma=gamma,
        Gamma=Gamma,
        A=A,
        kappa=kappa,
        success=success,
        message=message,
        residual=raw,
        scaled_residual=scaled,
        residual_norm=raw_norm,
        scaled_residual_norm=scaled_norm,
        unknowns=unknowns,
        s=s,
        x=arrays[0],
        y=arrays[1],
        theta=arrays[2],
        m=arrays[3],
        lam=arrays[4],
        mu=arrays[5],
        area_integral=arrays[6],
        area_half=area_half,
        solver_cost=float(best_result.cost),
        nfev=int(best_result.nfev),
    )


def trace_pinned_area_scan(
    area_ratios: Iterable[float],
    gamma_hat: float,
    rod_length: float = 1.0,
    kappa: float = 1.0,
    n_points: int = 220,
    residual_tol: float = 1.0e-5,
    max_nfev: int = 550,
) -> list[PinnedContactSolution]:
    """Trace a pinned-contact branch by stepping through area ratios."""

    solutions: list[PinnedContactSolution] = []
    previous: PinnedContactSolution | None = None
    for area_ratio in area_ratios:
        solution = solve_pinned_contact(
            float(area_ratio),
            gamma_hat,
            rod_length=rod_length,
            kappa=kappa,
            n_points=n_points,
            initial_guess=previous,
            residual_tol=residual_tol,
            max_nfev=max_nfev,
            wide_guesses=previous is None,
        )
        solutions.append(solution)
        if solution.success:
            previous = solution
    return solutions


def solve_shooting(
    Gamma: float,
    alpha: float,
    A: float = 1.0,
    kappa: float = 1.0,
    n_points: int = 350,
    initial_guess: np.ndarray | ShootingSolution | None = None,
    beta_min: float = DEFAULT_BETA_MIN,
    residual_tol: float = 1.0e-5,
    max_nfev: int = 1000,
    rtol: float = 1.0e-7,
    atol: float = 1.0e-9,
    meniscus_branch: str = "upper",
) -> ShootingSolution:
    """Solve the free-contact elastocapillary problem by shooting."""

    alpha = float(alpha)
    Gamma = float(Gamma)
    A = float(A)
    kappa = float(kappa)
    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    lo, hi = _bounds(A, kappa, Gamma, beta_min, meniscus_branch=meniscus_branch)

    best_result = None
    best_norm = np.inf
    for guess in _candidate_guesses(Gamma, alpha, A, kappa, beta_min, initial_guess, meniscus_branch=meniscus_branch):
        result = least_squares(
            lambda q: scaled_residual(
                q,
                Gamma=Gamma,
                alpha=alpha,
                A=A,
                kappa=kappa,
                beta_min=beta_min,
                rtol=rtol,
                atol=atol,
            ),
            guess,
            bounds=(lo, hi),
            x_scale="jac",
            ftol=1.0e-10,
            xtol=1.0e-10,
            gtol=1.0e-10,
            max_nfev=max_nfev,
        )
        scaled = scaled_residual(
            result.x,
            Gamma=Gamma,
            alpha=alpha,
            A=A,
            kappa=kappa,
            beta_min=beta_min,
            rtol=rtol,
            atol=atol,
        )
        norm = float(np.linalg.norm(scaled))
        if norm < best_norm:
            best_norm = norm
            best_result = result
        if norm < residual_tol:
            break

    assert best_result is not None
    unknowns = np.array(best_result.x, dtype=float)
    raw = raw_residual(
        unknowns,
        Gamma=Gamma,
        alpha=alpha,
        A=A,
        kappa=kappa,
        beta_min=beta_min,
        rtol=rtol,
        atol=atol,
    )
    if raw is None:
        raw = np.ones(6, dtype=float) * np.nan
    scaled = scaled_residual(
        unknowns,
        Gamma=Gamma,
        alpha=alpha,
        A=A,
        kappa=kappa,
        beta_min=beta_min,
        rtol=rtol,
        atol=atol,
    )
    raw_norm = float(np.linalg.norm(raw)) if np.all(np.isfinite(raw)) else np.inf
    scaled_norm = float(np.linalg.norm(scaled)) if np.all(np.isfinite(scaled)) else np.inf
    success = bool(best_result.success and scaled_norm < residual_tol)

    integrated = integrate_from_unknowns(
        unknowns,
        Gamma=Gamma,
        alpha=alpha,
        A=A,
        kappa=kappa,
        n_points=n_points,
        dense=True,
        rtol=rtol,
        atol=atol,
    )
    if integrated is None:
        s = np.array([0.0])
        arrays = [np.array([np.nan])] * 7
        area_half = np.nan
        success = False
        message = "ODE integration failed for the best shooting vector."
    else:
        sol, end = integrated
        s = sol.t
        arrays = [sol.y[i] for i in range(7)]
        X = end[0]
        area_half = float(end[6] + 0.5 * X**2 * circular_segment_factor(unknowns[5]))
        if success:
            message = "Shooting converged."
        else:
            message = (
                "Shooting did not meet the residual tolerance; the returned state is the "
                "lowest-residual attempt and should be treated as failed."
            )

    return ShootingSolution(
        gamma=gamma,
        Gamma=Gamma,
        alpha=alpha,
        A=A,
        kappa=kappa,
        success=success,
        message=message,
        residual=raw,
        scaled_residual=scaled,
        residual_norm=raw_norm,
        scaled_residual_norm=scaled_norm,
        unknowns=unknowns,
        s=s,
        x=arrays[0],
        y=arrays[1],
        theta=arrays[2],
        m=arrays[3],
        lam=arrays[4],
        mu=arrays[5],
        area_integral=arrays[6],
        area_half=area_half,
        solver_cost=float(best_result.cost),
        nfev=int(best_result.nfev),
    )


def continuation_scan(
    gammas: Iterable[float],
    alphas: Iterable[float],
    A: float = 1.0,
    kappa: float = 1.0,
    n_points: int = 250,
    residual_tol: float = 1.0e-5,
    max_nfev: int = 1000,
) -> list[ShootingSolution]:
    """Scan Gamma values for each prescribed contact angle using continuation."""

    all_solutions: list[ShootingSolution] = []
    gammas_sorted = [float(g) for g in gammas]
    for alpha in alphas:
        previous: ShootingSolution | None = None
        previous_gamma: float | None = None
        for Gamma in gammas_sorted:
            if previous is not None and previous_gamma is not None:
                guess = rescale_guess_for_gamma(previous.as_unknown_guess(), previous_gamma, Gamma)
            else:
                guess = None
            solution = solve_shooting(
                Gamma,
                alpha,
                A=A,
                kappa=kappa,
                n_points=n_points,
                initial_guess=guess,
                residual_tol=residual_tol,
                max_nfev=max_nfev,
            )
            all_solutions.append(solution)
            if solution.success:
                previous = solution
                previous_gamma = Gamma
    return all_solutions


def solve_bvp_reference(
    Gamma: float,
    alpha: float,
    A: float = 1.0,
    kappa: float = 1.0,
    n_mesh: int = 160,
) -> solve_bvp:
    """Optional solve_bvp reference implementation for debugging.

    The main project results use ``solve_shooting``.  This helper keeps D and P
    in the unknown parameter vector and maps the physical interval to t in
    [0, 1].  It is intentionally conservative and is not used by default.
    """

    gamma = gamma_from_Gamma(Gamma, A=A, kappa=kappa)
    shooting_guess = flat_initial_guess(Gamma, alpha, A=A, kappa=kappa)
    m0, lam0, mu0, P0, D0, beta0 = shooting_guess
    t = np.linspace(0.0, 1.0, n_mesh)
    y_guess = np.zeros((7, n_mesh))
    y_guess[0] = D0 * t
    y_guess[2] = m0 * D0 * t * (1.0 - 0.5 * t)
    y_guess[3] = m0 * (1.0 - t)
    y_guess[4] = lam0
    y_guess[5] = mu0 - P0 * D0 * t
    y_guess[6] = 0.0

    def fun(_t: np.ndarray, z: np.ndarray, p: np.ndarray) -> np.ndarray:
        P, D, beta = p
        _ = beta
        out = np.empty_like(z)
        out[0] = D * np.cos(z[2])
        out[1] = D * np.sin(z[2])
        out[2] = D * z[3]
        out[3] = D * (-z[4] * np.sin(z[2]) + z[5] * np.cos(z[2])) / kappa
        out[4] = D * P * np.sin(z[2])
        out[5] = -D * P * np.cos(z[2])
        out[6] = D * z[0] * np.sin(z[2])
        return out

    def bc(za: np.ndarray, zb: np.ndarray, p: np.ndarray) -> np.ndarray:
        P, _D, beta = p
        X = zb[0]
        area_half = zb[6] + 0.5 * X**2 * circular_segment_factor(beta)
        return np.array(
            [
                za[0],
                za[1],
                za[2],
                zb[3],
                zb[4] - gamma * np.cos(beta),
                zb[5] + gamma * np.sin(beta),
                P - gamma * np.sin(beta) / X,
                beta + zb[2] - alpha,
                area_half - A / 2.0,
            ]
        )

    return solve_bvp(fun, bc, t, y_guess, p=np.array([P0, D0, beta0]), tol=1.0e-4)

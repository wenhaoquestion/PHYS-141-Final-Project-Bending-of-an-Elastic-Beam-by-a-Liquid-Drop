"""Run continuation scans for theta(D) versus Gamma."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src_py"))

from src.elastocapillary_solver import (  # noqa: E402
    continuation_scan,
    gamma_hat_from_l_over_lec,
    trace_pinned_area_scan,
    trace_theta_branch,
)


def solutions_to_dataframe(solutions) -> pd.DataFrame:
    rows = []
    for sol in solutions:
        rows.append(
            {
                "Gamma": sol.Gamma,
                "gamma_gl": sol.gamma,
                "alpha_rad": sol.alpha,
                "alpha_deg": sol.alpha_degrees,
                "theta_D_rad": sol.Theta,
                "theta_D_deg": sol.theta_degrees,
                "beta_rad": sol.beta,
                "beta_deg": sol.beta_degrees,
                "D": sol.D,
                "x_D": sol.X,
                "y_D": sol.Y,
                "P": sol.P,
                "area_half": sol.area_half,
                "area_residual": sol.area_half - sol.A / 2.0,
                "residual_norm": sol.residual_norm,
                "scaled_residual_norm": sol.scaled_residual_norm,
                "success": sol.success,
                "message": sol.message,
            }
        )
    return pd.DataFrame(rows)


def plot_scan(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for alpha_deg, group in df.groupby("alpha_deg"):
        ok = group[group["success"]]
        if not ok.empty:
            ax.plot(ok["Gamma"], ok["theta_D_rad"], marker="o", ms=3.5, lw=1.8, label=rf"$\alpha={alpha_deg:.0f}^\circ$")
    ax.set_xlabel(r"$\Gamma=\gamma_{gl}A/\kappa$")
    ax.set_ylabel(r"$\theta(D)$ [rad]")
    ax.set_title(r"Contact-point beam inclination from shooting")
    ax.set_xlim(0.0, 7.1)
    ax.set_ylim(0.0, 3.05)
    ax.text(
        0.98,
        0.04,
        "Paper-scale y-axis; nonconverged points are omitted.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="0.35",
    )
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=240)
    plt.close(fig)


def branch_points_to_dataframe(points) -> pd.DataFrame:
    rows = []
    for point in points:
        rows.append(
            {
                "Gamma": point.Gamma,
                "gamma_gl": point.gamma,
                "alpha_rad": point.alpha,
                "alpha_deg": point.alpha_degrees,
                "theta_D_rad": point.theta_target,
                "theta_D_deg": point.theta_degrees,
                "beta_rad": point.beta,
                "beta_deg": np.degrees(point.beta),
                "D": point.D,
                "P": point.P,
                "residual_norm": point.residual_norm,
                "success": point.success,
                "message": point.message,
            }
        )
    return pd.DataFrame(rows)


def pinned_solutions_to_dataframe(solutions) -> pd.DataFrame:
    rows = []
    for sol in solutions:
        rows.append(
            {
                "area_ratio": sol.area_ratio,
                "gamma_hat": sol.gamma_hat,
                "L_over_LEC": sol.l_over_lec,
                "Gamma_gammaA_over_kappa": sol.Gamma,
                "gamma_gl": sol.gamma,
                "rod_length": sol.rod_length,
                "tip_distance_ratio": sol.tip_distance_ratio,
                "tip_distance": sol.tip_distance,
                "theta_tip_rad": sol.Theta,
                "theta_tip_deg": sol.theta_degrees,
                "beta_rad": sol.beta,
                "beta_deg": sol.beta_degrees,
                "D": sol.D,
                "x_tip": sol.X,
                "y_tip": sol.Y,
                "P": sol.P,
                "area_half": sol.area_half,
                "area_residual": sol.area_half - sol.A / 2.0,
                "residual_norm": sol.residual_norm,
                "scaled_residual_norm": sol.scaled_residual_norm,
                "success": sol.success,
                "message": sol.message,
            }
        )
    return pd.DataFrame(rows)


def run_paper_style_branch_scan() -> pd.DataFrame:
    """Trace folded branches by prescribing theta(D), like the paper figure."""

    alpha_degrees = np.array([60.0, 75.0, 90.0, 105.0, 120.0, 130.0, 140.0])
    all_points = []
    for alpha_deg in alpha_degrees:
        alpha = np.deg2rad(alpha_deg)
        theta_values = np.linspace(0.015, alpha - 0.05, 22)
        all_points.extend(trace_theta_branch(alpha, theta_values, A=1.0, kappa=1.0, residual_tol=1.0e-4, max_nfev=650))
    return branch_points_to_dataframe(all_points)


def run_py_fig4_scan(n_area: int = 30) -> pd.DataFrame:
    """Run the fully wetted pinned-contact scan used for Py et al. Figure 4."""

    all_solutions = []
    area_ratios = np.linspace(0.6, 0.02, n_area)
    for l_over_lec in (3.4, 4.0):
        gamma_hat = gamma_hat_from_l_over_lec(l_over_lec)
        all_solutions.extend(
            trace_pinned_area_scan(
                area_ratios,
                gamma_hat,
                rod_length=1.0,
                kappa=1.0,
                n_points=220,
                residual_tol=1.0e-4,
                max_nfev=500,
            )
        )
    return pinned_solutions_to_dataframe(all_solutions)


def plot_paper_style_branches(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for alpha_deg, group in df.groupby("alpha_deg"):
        ok = group[group["success"]].sort_values("theta_D_rad")
        if ok.empty:
            continue
        ax.plot(ok["Gamma"], ok["theta_D_rad"], lw=2.0, label=rf"$\alpha={alpha_deg:.0f}^\circ$")
    ax.set_xlabel(r"$\Gamma=\gamma_{gl}A/\kappa$")
    ax.set_ylabel(r"$\theta(D)$ [rad]")
    ax.set_title(r"Folded equilibrium branches traced by prescribed $\theta(D)$")
    ax.set_xlim(0.0, 7.2)
    ax.set_ylim(0.0, 3.05)
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=240)
    plt.close(fig)


def plot_py_fig4_scan(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 7.3), sharex=True)
    panel_labels = {3.4: "(a)", 4.0: "(b)"}
    for ax, (l_over_lec, group) in zip(axes, df.groupby("L_over_LEC")):
        group = group.sort_values("area_ratio")
        ok = group[group["success"]].sort_values("area_ratio")
        failed = group[~group["success"]].sort_values("area_ratio")
        if not ok.empty:
            ax.plot(ok["area_ratio"], ok["tip_distance_ratio"], color="0.10", lw=2.0, label="pinned-contact shooting")
            ax.scatter(ok["area_ratio"], ok["tip_distance_ratio"], color="0.10", s=10)
        if not failed.empty:
            ax.scatter(
                failed["area_ratio"],
                failed["tip_distance_ratio"],
                facecolors="none",
                edgecolors="0.55",
                s=18,
                label="not converged",
            )
        ax.set_xlim(0.0, 0.6)
        ax.set_ylim(0.0, 1.02)
        ax.set_ylabel(r"$\delta/L$")
        ax.grid(alpha=0.24)
        ax.text(
            0.02,
            0.93,
            rf"{panel_labels.get(round(float(l_over_lec), 1), '')} $L/L_{{EC}}={l_over_lec:.1f}$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11,
        )
        if float(l_over_lec) < 3.7:
            ax.text(0.46, 0.88, "reopening branch", fontsize=8, color="0.35")
        else:
            ax.text(0.36, 0.76, "complete wrapping trend", fontsize=8, color="0.35")
        ax.legend(loc="lower right", fontsize=8, frameon=False)
    axes[-1].set_xlabel(r"$S/L^2$")
    fig.suptitle(r"Py et al. Figure 4-style pinned-contact scan")
    fig.tight_layout()
    fig.savefig(output_path, dpi=240)
    plt.close(fig)


def main() -> None:
    data_dir = PROJECT_ROOT / "results" / "data"
    figure_dir = PROJECT_ROOT / "results" / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    gammas = np.linspace(0.02, 7.0, 24)
    alpha_degrees = np.array([30.0, 60.0, 90.0, 120.0, 150.0])
    alphas = np.deg2rad(alpha_degrees)
    solutions = continuation_scan(gammas, alphas, A=1.0, kappa=1.0, n_points=260, residual_tol=5.0e-5, max_nfev=1000)
    df = solutions_to_dataframe(solutions)
    csv_path = data_dir / "thetaD_scan.csv"
    df.to_csv(csv_path, index=False)
    plot_scan(df, figure_dir / "thetaD_vs_Gamma_simple_gamma_scan.png")

    branch_df = run_paper_style_branch_scan()
    branch_csv_path = data_dir / "thetaD_branch_scan.csv"
    branch_df.to_csv(branch_csv_path, index=False)
    plot_paper_style_branches(branch_df, figure_dir / "thetaD_vs_Gamma.png")
    pinned_df = run_py_fig4_scan()
    pinned_csv_path = data_dir / "py_fig4_pinned_scan.csv"
    pinned_df.to_csv(pinned_csv_path, index=False)
    plot_py_fig4_scan(pinned_df, figure_dir / "py_fig4_pinned_scan.png")
    n_success = int(df["success"].sum())
    n_pinned_success = int(pinned_df["success"].sum())
    print(f"Saved {csv_path}")
    print(f"Saved {branch_csv_path}")
    print(f"Saved {pinned_csv_path}")
    print(f"Saved {figure_dir / 'thetaD_vs_Gamma.png'}")
    print(f"Saved {figure_dir / 'py_fig4_pinned_scan.png'}")
    print(f"Converged {n_success}/{len(df)} scan points.")
    print(f"Converged {n_pinned_success}/{len(pinned_df)} pinned Py-Fig.4 points.")


if __name__ == "__main__":
    main()

"""Generate figures and representative data for the LaTeX report."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src_py"))

from scripts.run_parameter_scan import (  # noqa: E402
    plot_py_fig4_scan,
    plot_paper_style_branches,
    plot_scan,
    run_py_fig4_scan,
    run_paper_style_branch_scan,
    solutions_to_dataframe,
)
from src.elastocapillary_solver import continuation_scan, solve_shooting  # noqa: E402
from src.geometry import droplet_fill_polygon, full_wetted_beam, liquid_arc_points  # noqa: E402
from src.paper_compare import extract_figure3_crop, extract_figure4_crop, neukirch_small_gamma_theta  # noqa: E402
from src.plotting import save_solution_2d_matplotlib, save_solution_3d_matplotlib  # noqa: E402


FIGURE_DIR = PROJECT_ROOT / "results" / "figures"
DATA_DIR = PROJECT_ROOT / "results" / "data"


def save_axisymmetric_structure_figure() -> Path:
    """Draw the polar-coordinate axisymmetric sheet and spherical cap geometry."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    rho_c = 1.0
    beta = np.deg2rad(62.0)
    sphere_radius = rho_c / np.sin(beta)
    z_contact = -0.18
    z_sheet_center = -0.02

    rho = np.linspace(0.0, rho_c, 180)
    z_sheet = z_sheet_center + (z_contact - z_sheet_center) * (rho / rho_c) ** 2
    z_cap = z_contact + np.sqrt(np.maximum(sphere_radius**2 - rho**2, 0.0)) - sphere_radius * np.cos(beta)

    phi = np.linspace(0.0, 2.0 * np.pi, 160)
    rr, pp = np.meshgrid(rho, phi)
    zz_sheet = z_sheet_center + (z_contact - z_sheet_center) * (rr / rho_c) ** 2
    zz_cap = z_contact + np.sqrt(np.maximum(sphere_radius**2 - rr**2, 0.0)) - sphere_radius * np.cos(beta)
    xx = rr * np.cos(pp)
    yy = rr * np.sin(pp)

    fig = plt.figure(figsize=(9.2, 4.4))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.18], wspace=0.08)
    ax2 = fig.add_subplot(grid[0, 0])
    ax3 = fig.add_subplot(grid[0, 1], projection="3d")

    ax2.fill_between(rho, z_sheet, z_cap, color="#9ed0f6", alpha=0.35, linewidth=0)
    ax2.plot(rho, z_cap, color="#0b5d8e", lw=2.6, label="liquid-air spherical cap")
    ax2.plot(rho, z_sheet, color="#1f77b4", lw=3.2, label="elastic sheet meridian")
    ax2.scatter([rho_c], [z_contact], color="#d1495b", s=32, zorder=5)
    ax2.plot([rho_c, rho_c], [z_contact, z_cap[-1]], color="0.55", lw=1.0, ls=":")
    ax2.annotate(
        r"contact circle $\rho_c$",
        xy=(rho_c, z_contact),
        xytext=(0.48, -0.48),
        arrowprops=dict(arrowstyle="->", lw=1.0, color="0.25"),
        fontsize=9,
    )
    ax2.annotate(
        r"$\beta$ controls signed cap curvature",
        xy=(rho_c * 0.92, z_cap[-1] + 0.02),
        xytext=(0.08, 0.42),
        arrowprops=dict(arrowstyle="->", lw=1.0, color="0.25"),
        fontsize=9,
    )
    ax2.annotate(
        r"rotate meridian about $z$ axis",
        xy=(0.18, z_sheet[20]),
        xytext=(0.05, -0.58),
        arrowprops=dict(arrowstyle="->", lw=1.0, color="0.25"),
        fontsize=9,
    )
    ax2.set_xlabel(r"radial coordinate $\rho$")
    ax2.set_ylabel(r"height $z$")
    ax2.set_title("Meridian in polar coordinates")
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlim(-0.03, 1.18)
    ax2.set_ylim(-0.68, 0.72)
    ax2.grid(alpha=0.18)
    ax2.legend(loc="upper left", fontsize=8, frameon=True)

    ax3.plot_surface(xx, yy, zz_cap, color="#78bde8", alpha=0.52, linewidth=0, antialiased=True)
    ax3.plot_surface(xx, yy, zz_sheet, color="#4062bb", alpha=0.78, linewidth=0, antialiased=True)

    ring_phi = np.linspace(0.0, 2.0 * np.pi, 220)
    ax3.plot(rho_c * np.cos(ring_phi), rho_c * np.sin(ring_phi), np.full_like(ring_phi, z_contact), color="#d1495b", lw=2.2)
    for angle in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False):
        ax3.plot(
            rho * np.cos(angle),
            rho * np.sin(angle),
            z_sheet,
            color="#1f77b4",
            lw=0.8,
            alpha=0.75,
        )

    verts = [[(0, 0, -0.62), (1.12, 0, -0.62), (1.12, 1.12, -0.62), (0, 1.12, -0.62)]]
    ax3.add_collection3d(Poly3DCollection(verts, facecolor="#eeeeee", alpha=0.22, edgecolor="none"))
    ax3.set_title("Axisymmetric 3D droplet")
    ax3.set_xlabel("$x$")
    ax3.set_ylabel("$y$")
    ax3.set_zlabel("$z$")
    ax3.view_init(elev=24, azim=-48)
    ax3.set_box_aspect((1.0, 1.0, 0.65))
    ax3.set_xlim(-1.08, 1.08)
    ax3.set_ylim(-1.08, 1.08)
    ax3.set_zlim(-0.65, 0.72)
    ax3.grid(False)

    fig.suptitle("Axisymmetric extension: a 2D elastic surface and a 3D spherical-cap droplet", y=0.98)
    path = FIGURE_DIR / "axisymmetric_sheet_structure.png"
    fig.savefig(path, dpi=260, bbox_inches="tight")
    plt.close(fig)
    return path


def save_example_shapes() -> list:
    """Generate single and multi-shape equilibrium figures."""

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    examples = [
        solve_shooting(0.2, np.deg2rad(90.0), n_points=360, max_nfev=900),
        solve_shooting(1.0, np.deg2rad(90.0), n_points=360, max_nfev=900),
        solve_shooting(2.0, np.deg2rad(90.0), n_points=360, max_nfev=900),
    ]
    good_examples = [sol for sol in examples if sol.success]
    if good_examples:
        save_solution_2d_matplotlib(good_examples[1 if len(good_examples) > 1 else 0], FIGURE_DIR / "equilibrium_shape_2d.png")
        save_solution_3d_matplotlib(good_examples[1 if len(good_examples) > 1 else 0], FIGURE_DIR / "extruded_3d_view.png")

    fig, axes = plt.subplots(1, len(good_examples), figsize=(4.1 * max(1, len(good_examples)), 3.5), squeeze=False)
    for ax, sol in zip(axes[0], good_examples):
        x_wet, y_wet = full_wetted_beam(sol.x, sol.y)
        x_arc, y_arc = liquid_arc_points(sol.X, sol.Y, sol.beta)
        x_poly, y_poly = droplet_fill_polygon(sol.x, sol.y, sol.beta)
        ax.fill(x_poly, y_poly, color="#9ed0f6", alpha=0.35)
        ax.plot(x_arc, y_arc, color="#0b5d8e", lw=2)
        ax.plot(x_wet, y_wet, color="#1f77b4", lw=2.6)
        ax.scatter([-sol.X, sol.X], [sol.Y, sol.Y], color="#d1495b", s=18)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(rf"$\Gamma={sol.Gamma:.1f}$, $\theta(D)={sol.Theta:.2f}$")
        ax.set_xlabel("$x$")
        ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("$y$")
    fig.suptitle(r"Equilibrium shapes for $\alpha=90^\circ$")
    fig.tight_layout()
    path = FIGURE_DIR / "example_shapes.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return good_examples


def save_contact_angle_shapes() -> list:
    """Show the effect of contact angle at a moderate Gamma."""

    alphas_deg = [60.0, 90.0, 120.0, 150.0]
    solutions = [solve_shooting(1.0, np.deg2rad(a), n_points=320, max_nfev=900, residual_tol=5.0e-5) for a in alphas_deg]
    good = [sol for sol in solutions if sol.success]
    fig, axes = plt.subplots(1, len(good), figsize=(3.6 * max(1, len(good)), 3.3), squeeze=False)
    for ax, sol in zip(axes[0], good):
        x_wet, y_wet = full_wetted_beam(sol.x, sol.y)
        x_arc, y_arc = liquid_arc_points(sol.X, sol.Y, sol.beta)
        x_poly, y_poly = droplet_fill_polygon(sol.x, sol.y, sol.beta)
        ax.fill(x_poly, y_poly, color="#9ed0f6", alpha=0.35)
        ax.plot(x_arc, y_arc, color="#0b5d8e", lw=2)
        ax.plot(x_wet, y_wet, color="#1f77b4", lw=2.6)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(rf"$\alpha={sol.alpha_degrees:.0f}^\circ$")
        ax.set_xlabel("$x$")
        ax.grid(alpha=0.2)
    if good:
        axes[0, 0].set_ylabel("$y$")
    fig.suptitle(r"Equilibrium shapes at $\Gamma=1$")
    fig.tight_layout()
    path = FIGURE_DIR / "contact_angle_shapes.png"
    fig.savefig(path, dpi=240)
    plt.close(fig)
    return good


def save_scan_and_comparison() -> pd.DataFrame:
    """Generate scan data, theta plot, and asymptotic comparison plot."""

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    gammas = np.linspace(0.02, 7.0, 24)
    alpha_degrees = np.array([30.0, 60.0, 90.0, 120.0, 150.0])
    solutions = continuation_scan(gammas, np.deg2rad(alpha_degrees), n_points=260, residual_tol=5.0e-5, max_nfev=1000)
    df = solutions_to_dataframe(solutions)
    df.to_csv(DATA_DIR / "thetaD_scan.csv", index=False)
    plot_scan(df, FIGURE_DIR / "thetaD_vs_Gamma_simple_gamma_scan.png")
    branch_df = run_paper_style_branch_scan()
    branch_df.to_csv(DATA_DIR / "thetaD_branch_scan.csv", index=False)
    plot_paper_style_branches(branch_df, FIGURE_DIR / "thetaD_vs_Gamma.png")
    pinned_df = run_py_fig4_scan()
    pinned_df.to_csv(DATA_DIR / "py_fig4_pinned_scan.csv", index=False)
    plot_py_fig4_scan(pinned_df, FIGURE_DIR / "py_fig4_pinned_scan.png")

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    asymptote_labeled = False
    for alpha_deg, group in branch_df.groupby("alpha_deg"):
        ok = group[group["success"]].sort_values("theta_D_rad")
        if ok.empty:
            continue
        ax.plot(ok["Gamma"], ok["theta_D_rad"], lw=1.8, label=rf"branch $\alpha={alpha_deg:.0f}^\circ$")
        small = ok[ok["Gamma"] <= min(1.2, ok["Gamma"].max())]
        if not small.empty:
            ax.plot(
                small["Gamma"],
                neukirch_small_gamma_theta(small["Gamma"].to_numpy(), np.deg2rad(alpha_deg)),
                ls="--",
                lw=1.1,
                color=ax.lines[-1].get_color(),
                alpha=0.75,
                label="Neukirch small-$\\Gamma$ slope" if not asymptote_labeled else None,
            )
            asymptote_labeled = True
    ax.set_xlabel(r"$\Gamma=\gamma_{gl}A/\kappa$")
    ax.set_ylabel(r"$\theta(D)$ [rad]")
    ax.set_title("Paper-style branch tracing with Neukirch et al. small-Gamma asymptotes")
    ax.set_xlim(0.0, 7.2)
    ax.set_ylim(0.0, 3.05)
    ax.text(
        0.98,
        0.04,
        r"Curves are traced by prescribing $\theta(D)$, so folds in $\Gamma$ are visible.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color="0.35",
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "comparison_asymptote.png", dpi=240)
    plt.close(fig)
    return df


def save_representative_table(solutions) -> None:
    rows = []
    for sol in solutions:
        rows.append(
            {
                "Gamma": sol.Gamma,
                "alpha_deg": sol.alpha_degrees,
                "theta_D_rad": sol.Theta,
                "beta_rad": sol.beta,
                "D": sol.D,
                "x_D": sol.X,
                "y_D": sol.Y,
                "P": sol.P,
                "scaled_residual_norm": sol.scaled_residual_norm,
                "success": sol.success,
            }
        )
    pd.DataFrame(rows).to_csv(DATA_DIR / "representative_values.csv", index=False)


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    axisym_path = save_axisymmetric_structure_figure()
    shape_examples = save_example_shapes()
    angle_examples = save_contact_angle_shapes()
    save_scan_and_comparison()
    save_representative_table(shape_examples + angle_examples)
    crop = extract_figure3_crop(PROJECT_ROOT / "1302.0192v1.pdf", FIGURE_DIR / "neukirch_figure3_crop.png")
    if crop is not None:
        print(f"Saved {crop}")
    else:
        print("Could not extract a local crop of Neukirch et al. Figure 3; report will use textual comparison.")
    py_crop = extract_figure4_crop(PROJECT_ROOT / "PhysRevLett.98.156103.pdf", FIGURE_DIR / "py_figure4_crop.png")
    if py_crop is not None:
        print(f"Saved {py_crop}")
    else:
        print("Could not extract a local crop of Py et al. Figure 4; report will use textual comparison.")
    print(f"Saved {axisym_path}")
    print(f"Saved figures in {FIGURE_DIR}")
    print(f"Saved data in {DATA_DIR}")


if __name__ == "__main__":
    main()

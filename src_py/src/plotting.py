"""Plotting utilities for elastocapillary beam-droplet solutions."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .elastocapillary_solver import ShootingSolution
from .geometry import (
    dry_extensions,
    droplet_fill_polygon,
    full_wetted_beam,
    liquid_arc_points,
)


BEAM_COLOR = "#1f77b4"
DRY_COLOR = "#7a7f87"
LIQUID_COLOR = "rgba(56, 149, 211, 0.28)"
ARC_COLOR = "#0b5d8e"
CONTACT_COLOR = "#d1495b"


def recommended_half_length(solution: ShootingSolution, half_length: float | None = None) -> float:
    """Choose a beam half length that visibly includes dry extensions."""

    if half_length is None or half_length <= solution.D:
        return max(1.5 * solution.D, solution.D + 0.5 * np.sqrt(solution.A))
    return float(half_length)


def solution_table(solution: ShootingSolution) -> dict[str, float | str | bool]:
    """Human-readable scalar output for apps and CSV metadata."""

    return {
        "success": solution.success,
        "message": solution.message,
        "Gamma": solution.Gamma,
        "gamma_gl": solution.gamma,
        "alpha_deg": solution.alpha_degrees,
        "beta_deg": solution.beta_degrees,
        "theta_D_deg": solution.theta_degrees,
        "D": solution.D,
        "x_D": solution.X,
        "y_D": solution.Y,
        "P": solution.P,
        "area_half": solution.area_half,
        "area_residual": solution.area_half - solution.A / 2.0,
        "residual_norm": solution.residual_norm,
        "scaled_residual_norm": solution.scaled_residual_norm,
        "nfev": solution.nfev if solution.nfev is not None else -1,
    }


def make_2d_plotly(
    solution: ShootingSolution,
    half_length: float | None = None,
    show_angles: bool = True,
    n_arc: int = 240,
) -> go.Figure:
    """Interactive 2D Plotly visualization of beam and droplet."""

    L = recommended_half_length(solution, half_length)
    x_wet, y_wet = full_wetted_beam(solution.x, solution.y)
    x_arc, y_arc = liquid_arc_points(solution.X, solution.Y, solution.beta, n=n_arc)
    x_poly, y_poly = droplet_fill_polygon(solution.x, solution.y, solution.beta, n_arc=n_arc)
    x_dry_l, y_dry_l, x_dry_r, y_dry_r = dry_extensions(
        solution.X,
        solution.Y,
        solution.Theta,
        solution.D,
        L,
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_poly,
            y=y_poly,
            mode="lines",
            fill="toself",
            fillcolor=LIQUID_COLOR,
            line=dict(color="rgba(56,149,211,0.0)"),
            name="liquid area",
            hoverinfo="skip",
        )
    )
    fig.add_trace(go.Scatter(x=x_arc, y=y_arc, mode="lines", line=dict(color=ARC_COLOR, width=3), name="liquid-air arc"))
    fig.add_trace(go.Scatter(x=x_wet, y=y_wet, mode="lines", line=dict(color=BEAM_COLOR, width=5), name="wetted beam"))
    fig.add_trace(go.Scatter(x=x_dry_l, y=y_dry_l, mode="lines", line=dict(color=DRY_COLOR, width=3, dash="dash"), name="dry beam"))
    fig.add_trace(go.Scatter(x=x_dry_r, y=y_dry_r, mode="lines", line=dict(color=DRY_COLOR, width=3, dash="dash"), showlegend=False))
    fig.add_trace(
        go.Scatter(
            x=[-solution.X, solution.X],
            y=[solution.Y, solution.Y],
            mode="markers",
            marker=dict(size=9, color=CONTACT_COLOR),
            name="contact points",
        )
    )

    if show_angles:
        scale = max(solution.X, solution.Y - np.nanmin(y_arc), 0.5)
        origin_x, origin_y = solution.X, solution.Y
        tangent_len = 0.22 * scale
        fig.add_trace(
            go.Scatter(
                x=[origin_x, origin_x + tangent_len * np.cos(solution.Theta)],
                y=[origin_y, origin_y + tangent_len * np.sin(solution.Theta)],
                mode="lines",
                line=dict(color="#293241", width=2),
                name="beam tangent",
            )
        )
        interface_angle = np.pi - solution.beta
        fig.add_trace(
            go.Scatter(
                x=[origin_x, origin_x + tangent_len * np.cos(interface_angle)],
                y=[origin_y, origin_y + tangent_len * np.sin(interface_angle)],
                mode="lines",
                line=dict(color="#e76f51", width=2),
                name="interface tangent",
            )
        )
        fig.add_annotation(
            x=origin_x,
            y=origin_y,
            text=f"beta={solution.beta_degrees:.1f} deg<br>theta(D)={solution.theta_degrees:.1f} deg<br>alpha={solution.alpha_degrees:.1f} deg",
            showarrow=True,
            arrowhead=2,
            ax=60,
            ay=-50,
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="rgba(0,0,0,0.15)",
        )

    fig.update_layout(
        title=dict(text="2D elastocapillary equilibrium", font=dict(size=15)),
        xaxis_title="x",
        yaxis_title="y",
        template="plotly_white",
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.98,
            xanchor="left",
            x=0.02,
            bgcolor="rgba(255,255,255,0.78)",
            bordercolor="rgba(0,0,0,0.08)",
            borderwidth=1,
            font=dict(size=10),
        ),
        margin=dict(l=10, r=10, t=48, b=10),
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


def make_3d_plotly(
    solution: ShootingSolution,
    half_length: float | None = None,
    width: float = 0.35,
    n_arc: int = 180,
) -> go.Figure:
    """Plotly 3D extrusion of the translationally invariant 2D solution."""

    L = recommended_half_length(solution, half_length)
    x_wet, y_wet = full_wetted_beam(solution.x, solution.y)
    x_dry_l, y_dry_l, x_dry_r, y_dry_r = dry_extensions(
        solution.X,
        solution.Y,
        solution.Theta,
        solution.D,
        L,
    )
    x_center = np.concatenate([x_dry_l[:-1], x_wet, x_dry_r[1:]])
    y_center = np.concatenate([y_dry_l[:-1], y_wet, y_dry_r[1:]])
    z_edges = np.array([-width / 2.0, width / 2.0])

    X_beam = np.vstack([x_center, x_center])
    Y_beam = np.vstack([y_center, y_center])
    Z_beam = np.vstack([np.full_like(x_center, z_edges[0]), np.full_like(x_center, z_edges[1])])

    x_arc, y_arc = liquid_arc_points(solution.X, solution.Y, solution.beta, n=n_arc)
    X_liquid = np.vstack([x_arc, x_arc])
    Y_liquid = np.vstack([y_arc, y_arc])
    Z_liquid = np.vstack([np.full_like(x_arc, z_edges[0]), np.full_like(x_arc, z_edges[1])])

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=X_liquid,
            y=Y_liquid,
            z=Z_liquid,
            colorscale=[[0, "#87c9f5"], [1, "#2a8ccf"]],
            opacity=0.45,
            showscale=False,
            name="extruded liquid-air surface",
        )
    )
    fig.add_trace(
        go.Surface(
            x=X_beam,
            y=Y_beam,
            z=Z_beam,
            colorscale=[[0, "#4062bb"], [1, "#29339b"]],
            opacity=0.92,
            showscale=False,
            name="elastic strip",
        )
    )
    fig.update_layout(
        title=dict(text="3D extrusion of the 2D solution", font=dict(size=15)),
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            aspectmode="data",
            camera=dict(eye=dict(x=1.6, y=-2.0, z=1.0)),
        ),
        margin=dict(l=0, r=0, t=55, b=0),
        template="plotly_white",
    )
    return fig


def make_axisymmetric_3d_plotly(
    solution: ShootingSolution,
    n_radial: int = 160,
    n_angular: int = 128,
) -> go.Figure:
    """Plotly 3D surface of the axisymmetric sheet and spherical-cap droplet.

    This is the polar-coordinate extension of the 1D strip solution: the
    right-half centerline is interpreted as a meridian ``rho=x(s), z=y(s)``
    and revolved about the vertical axis.
    """

    rho_sheet = np.asarray(solution.x, dtype=float)
    z_sheet = np.asarray(solution.y, dtype=float)
    mask = np.isfinite(rho_sheet) & np.isfinite(z_sheet) & (rho_sheet >= 0.0)
    rho_sheet = rho_sheet[mask]
    z_sheet = z_sheet[mask]
    if rho_sheet.size < 2 or solution.X <= 1.0e-10:
        rho_sheet = np.linspace(0.0, max(solution.X, 1.0e-3), 12)
        z_sheet = np.zeros_like(rho_sheet)

    order = np.argsort(rho_sheet)
    rho_sheet = rho_sheet[order]
    z_sheet = z_sheet[order]

    phi = np.linspace(0.0, 2.0 * np.pi, max(32, int(n_angular)))
    rho_grid, phi_grid = np.meshgrid(rho_sheet, phi)
    z_grid = np.tile(z_sheet, (phi.size, 1))

    X_sheet = rho_grid * np.cos(phi_grid)
    Y_sheet = rho_grid * np.sin(phi_grid)

    beta = float(solution.beta)
    beta_abs = max(abs(beta), 1.0e-5)
    orientation = -1.0 if beta < 0.0 else 1.0
    contact_radius = max(float(solution.X), 1.0e-9)
    sphere_radius = contact_radius / max(np.sin(beta_abs), 1.0e-9)
    sphere_center_z = float(solution.Y) - orientation * sphere_radius * np.cos(beta_abs)
    rho_cap = np.linspace(0.0, contact_radius, max(32, int(n_radial)))
    cap_height = np.sqrt(np.maximum(sphere_radius**2 - rho_cap**2, 0.0))
    z_cap = sphere_center_z + orientation * cap_height
    rho_cap_grid, phi_cap_grid = np.meshgrid(rho_cap, phi)
    z_cap_grid = np.tile(z_cap, (phi.size, 1))
    X_cap = rho_cap_grid * np.cos(phi_cap_grid)
    Y_cap = rho_cap_grid * np.sin(phi_cap_grid)

    ring_phi = np.linspace(0.0, 2.0 * np.pi, 240)
    ring_x = contact_radius * np.cos(ring_phi)
    ring_y = contact_radius * np.sin(ring_phi)
    ring_z = np.full_like(ring_phi, float(solution.Y))

    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=X_cap,
            y=Y_cap,
            z=z_cap_grid,
            colorscale=[[0, "#9ed0f6"], [1, "#2a8ccf"]],
            opacity=0.48,
            showscale=False,
            name="spherical liquid-air surface",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Surface(
            x=X_sheet,
            y=Y_sheet,
            z=z_grid,
            colorscale=[[0, "#4f6edb"], [1, "#22378a"]],
            opacity=0.86,
            showscale=False,
            name="axisymmetric elastic sheet",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=ring_x,
            y=ring_y,
            z=ring_z,
            mode="lines",
            line=dict(color=CONTACT_COLOR, width=5),
            name="contact circle",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=rho_sheet,
            y=np.zeros_like(rho_sheet),
            z=z_sheet,
            mode="lines",
            line=dict(color="#132a63", width=5),
            name="meridian",
        )
    )

    radial_span = max(contact_radius, np.nanmax(rho_sheet), 0.5)
    z_values = np.concatenate([z_sheet, z_cap])
    z_min = float(np.nanmin(z_values))
    z_max = float(np.nanmax(z_values))
    z_pad = max(0.15 * (z_max - z_min), 0.08)

    fig.update_layout(
        title=dict(text="Axisymmetric 3D sheet and spherical-cap droplet", font=dict(size=15)),
        scene=dict(
            xaxis_title="x",
            yaxis_title="y",
            zaxis_title="z",
            aspectmode="data",
            xaxis=dict(range=[-1.12 * radial_span, 1.12 * radial_span]),
            yaxis=dict(range=[-1.12 * radial_span, 1.12 * radial_span]),
            zaxis=dict(range=[z_min - z_pad, z_max + z_pad]),
            camera=dict(eye=dict(x=1.45, y=-1.9, z=1.05)),
        ),
        margin=dict(l=0, r=0, t=55, b=0),
        template="plotly_white",
    )
    return fig


def save_solution_2d_matplotlib(
    solution: ShootingSolution,
    output_path: str | Path,
    half_length: float | None = None,
    title: str | None = None,
) -> Path:
    """Save a publication-style 2D shape figure."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    L = recommended_half_length(solution, half_length)
    x_wet, y_wet = full_wetted_beam(solution.x, solution.y)
    x_arc, y_arc = liquid_arc_points(solution.X, solution.Y, solution.beta)
    x_poly, y_poly = droplet_fill_polygon(solution.x, solution.y, solution.beta)
    x_dry_l, y_dry_l, x_dry_r, y_dry_r = dry_extensions(solution.X, solution.Y, solution.Theta, solution.D, L)

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    ax.fill(x_poly, y_poly, color="#9ed0f6", alpha=0.35, linewidth=0)
    ax.plot(x_arc, y_arc, color="#0b5d8e", lw=2.4, label="liquid-air arc")
    ax.plot(x_wet, y_wet, color="#1f77b4", lw=3.0, label="wetted beam")
    ax.plot(x_dry_l, y_dry_l, color="#777777", lw=1.8, ls="--", label="dry beam")
    ax.plot(x_dry_r, y_dry_r, color="#777777", lw=1.8, ls="--")
    ax.scatter([-solution.X, solution.X], [solution.Y, solution.Y], color="#d1495b", zorder=5, label="contact")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(title or rf"$\Gamma={solution.Gamma:.2f}$, $\alpha={solution.alpha_degrees:.0f}^\circ$")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path


def save_solution_3d_matplotlib(
    solution: ShootingSolution,
    output_path: str | Path,
    half_length: float | None = None,
    width: float = 0.35,
) -> Path:
    """Save a static 3D extrusion figure with Matplotlib."""

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    L = recommended_half_length(solution, half_length)
    x_wet, y_wet = full_wetted_beam(solution.x, solution.y)
    x_dry_l, y_dry_l, x_dry_r, y_dry_r = dry_extensions(solution.X, solution.Y, solution.Theta, solution.D, L)
    x_center = np.concatenate([x_dry_l[:-1], x_wet, x_dry_r[1:]])
    y_center = np.concatenate([y_dry_l[:-1], y_wet, y_dry_r[1:]])
    x_arc, y_arc = liquid_arc_points(solution.X, solution.Y, solution.beta, n=120)

    z0, z1 = -width / 2.0, width / 2.0
    fig = plt.figure(figsize=(7.0, 4.8))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(x_center, np.full_like(x_center, z0), y_center, color="#283593", lw=2.5)
    ax.plot(x_center, np.full_like(x_center, z1), y_center, color="#283593", lw=2.5)
    for i in range(0, len(x_center), max(1, len(x_center) // 28)):
        ax.plot([x_center[i], x_center[i]], [z0, z1], [y_center[i], y_center[i]], color="#5c6bc0", lw=0.8)

    verts = []
    for i in range(len(x_arc) - 1):
        verts.append(
            [
                (x_arc[i], z0, y_arc[i]),
                (x_arc[i + 1], z0, y_arc[i + 1]),
                (x_arc[i + 1], z1, y_arc[i + 1]),
                (x_arc[i], z1, y_arc[i]),
            ]
        )
    liquid = Poly3DCollection(verts, facecolor="#75bdf0", edgecolor="#3c8dbc", alpha=0.38, linewidth=0.25)
    ax.add_collection3d(liquid)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$z$")
    ax.set_zlabel("$y$")
    ax.set_title("Translationally invariant 3D extrusion")
    ax.view_init(elev=22, azim=-58)
    ax.set_box_aspect((max(np.ptp(x_center), 1.0), width * 2.0, max(np.ptp(y_arc), 0.6)))
    fig.tight_layout()
    fig.savefig(output_path, dpi=220)
    plt.close(fig)
    return output_path

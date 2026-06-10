"""Streamlit interface with Python, C++, and assembly-backed solvers."""

from __future__ import annotations

import json
import math
import resource
import subprocess
import sys
import time
import tracemalloc
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
PY_SRC_ROOT = PROJECT_ROOT / "src_py"
if str(PY_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_SRC_ROOT))

from src.elastocapillary_solver import (  # noqa: E402
    gamma_hat_from_l_over_lec,
    solve_shooting as solve_python_shooting,
    trace_pinned_area_scan,
    trace_theta_branch,
)
from src.plotting import (  # noqa: E402
    make_axisymmetric_3d_plotly,
    make_2d_plotly,
    make_3d_plotly,
    save_solution_2d_matplotlib,
    solution_table,
)


CPP_EXE = PROJECT_ROOT / "build" / "elastocapillary_cli"
RESULTS_DATA = PROJECT_ROOT / "results" / "data"
RESULTS_FIGURES = PROJECT_ROOT / "results" / "figures"


def ru_maxrss_mb() -> float:
    """Return process peak resident set size in MB for the current platform."""

    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return value / (1024.0 * 1024.0)
    return value / 1024.0


def parse_time_l_maxrss(stderr: str) -> float | None:
    """Parse `/usr/bin/time -l` maximum resident set size into MB."""

    for line in stderr.splitlines():
        if "maximum resident set size" in line:
            raw = line.strip().split()[0]
            try:
                value = float(raw)
            except ValueError:
                return None
            if sys.platform == "darwin":
                return value / (1024.0 * 1024.0)
            return value / 1024.0
    return None


@dataclass
class SolveStats:
    backend: str
    solver_ms: float
    wall_ms: float
    peak_rss_mb: float | None
    python_alloc_peak_mb: float | None
    note: str = ""


class ExternalSolution:
    """Small adapter that looks like the original Python ShootingSolution."""

    def __init__(self, data: dict[str, Any]):
        self.backend = str(data["backend"])
        self.gamma = float(data["gamma_gl"])
        self.Gamma = float(data["Gamma"])
        self.alpha = float(data["alpha_rad"])
        self.A = float(data.get("A", 1.0))
        self.kappa = float(data.get("kappa", 1.0))
        self.success = bool(data["success"])
        self.message = str(data["message"])
        self.residual = np.array(data.get("residual", [math.nan] * 6), dtype=float)
        self.scaled_residual = np.array(data.get("scaled_residual", [math.nan] * 6), dtype=float)
        self.residual_norm = float(data["residual_norm"])
        self.scaled_residual_norm = float(data["scaled_residual_norm"])
        self.unknowns = np.array(data.get("unknowns", [math.nan] * 6), dtype=float)
        trajectory = data["trajectory"]
        self.s = np.array(trajectory["s"], dtype=float)
        self.x = np.array(trajectory["x"], dtype=float)
        self.y = np.array(trajectory["y"], dtype=float)
        self.theta = np.array(trajectory["theta"], dtype=float)
        self.m = np.array(trajectory["m"], dtype=float)
        self.lam = np.array(trajectory["lambda"], dtype=float)
        self.mu = np.array(trajectory["mu"], dtype=float)
        self.area_integral = np.array(trajectory["area_integral"], dtype=float)
        self.area_half = float(data["area_half"])
        self.solver_cost = None
        self.nfev = -1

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


def solve_with_python(
    Gamma: float,
    alpha_deg: float,
    A: float,
    kappa: float,
    n_points: int,
    residual_tol: float,
    max_nfev: int,
    meniscus_branch: str,
) -> tuple[Any, SolveStats]:
    tracemalloc.start()
    rss_before = ru_maxrss_mb()
    start = time.perf_counter()
    solution = solve_python_shooting(
        Gamma=Gamma,
        alpha=np.deg2rad(alpha_deg),
        A=A,
        kappa=kappa,
        n_points=n_points,
        residual_tol=residual_tol,
        max_nfev=max_nfev,
        meniscus_branch=meniscus_branch,
    )
    wall_ms = (time.perf_counter() - start) * 1000.0
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    rss_after = ru_maxrss_mb()
    stats = SolveStats(
        backend="Python SciPy",
        solver_ms=wall_ms,
        wall_ms=wall_ms,
        peak_rss_mb=max(rss_before, rss_after),
        python_alloc_peak_mb=peak / (1024.0 * 1024.0),
        note="Python runs in the Streamlit process, so RSS is process peak.",
    )
    return solution, stats


def solve_with_external(
    solver: str,
    Gamma: float,
    alpha_deg: float,
    A: float,
    kappa: float,
    n_points: int,
    residual_tol: float,
    max_nfev: int,
    meniscus_branch: str,
) -> tuple[ExternalSolution, SolveStats]:
    if not CPP_EXE.exists():
        raise RuntimeError("C++ executable is missing. Run: cmake -S . -B build && cmake --build build")

    command = [
        "/usr/bin/time",
        "-l",
        str(CPP_EXE),
        "solve",
        "--solver",
        solver,
        "--Gamma",
        str(Gamma),
        "--alpha-deg",
        str(alpha_deg),
        "--A",
        str(A),
        "--kappa",
        str(kappa),
        "--points",
        str(n_points),
        "--residual-tol",
        str(residual_tol),
        "--max-nfev",
        str(max_nfev),
        "--meniscus",
        meniscus_branch,
        "--json",
    ]
    start = time.perf_counter()
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    wall_ms = (time.perf_counter() - start) * 1000.0
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "external solver failed")
    data = json.loads(result.stdout)
    solution = ExternalSolution(data)
    stats = SolveStats(
        backend="Assembly RHS" if solver == "asm" else "C++",
        solver_ms=float(data["elapsed_ms"]),
        wall_ms=wall_ms,
        peak_rss_mb=parse_time_l_maxrss(result.stderr),
        python_alloc_peak_mb=None,
        note="Wall time includes subprocess startup; solver time is measured inside the C++ executable.",
    )
    return solution, stats


def solve_selected(
    solver_label: str,
    Gamma: float,
    alpha_deg: float,
    A: float,
    kappa: float,
    n_points: int,
    residual_tol: float,
    max_nfev: int,
    meniscus_branch: str,
) -> tuple[Any, SolveStats]:
    if solver_label == "Python (SciPy)":
        return solve_with_python(Gamma, alpha_deg, A, kappa, n_points, residual_tol, max_nfev, meniscus_branch)
    if solver_label == "C++":
        return solve_with_external("cpp", Gamma, alpha_deg, A, kappa, n_points, residual_tol, max_nfev, meniscus_branch)
    return solve_with_external("asm", Gamma, alpha_deg, A, kappa, n_points, residual_tol, max_nfev, meniscus_branch)


def solution_dataframe(solution: Any) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "s": solution.s,
            "x": solution.x,
            "y": solution.y,
            "theta": solution.theta,
            "m": solution.m,
            "lambda": solution.lam,
            "mu": solution.mu,
            "area_integral": solution.area_integral,
        }
    )


def branch_scan_dataframe(branch_points: list[Any]) -> pd.DataFrame:
    rows = []
    for point in branch_points:
        if isinstance(point, dict):
            rows.append(
                {
                    "Gamma": point["Gamma"],
                    "alpha_deg": point["alpha_deg"],
                    "theta_D_rad": point["theta_D_rad"],
                    "theta_D_deg": point["theta_D_deg"],
                    "beta_deg": point["beta_deg"],
                    "D": point["D"],
                    "pressure_P": point["P"],
                    "success": point["success"],
                    "residual_norm": point["residual_norm"],
                }
            )
        else:
            rows.append(
                {
                    "Gamma": point.Gamma,
                    "alpha_deg": point.alpha_degrees,
                    "theta_D_rad": point.theta_target,
                    "theta_D_deg": point.theta_degrees,
                    "beta_deg": np.degrees(point.beta),
                    "D": point.D,
                    "pressure_P": point.P,
                    "success": point.success,
                    "residual_norm": point.residual_norm,
                }
            )
    return pd.DataFrame(rows)


def pinned_scan_dataframe(points: list[Any]) -> pd.DataFrame:
    rows = []
    for point in points:
        if isinstance(point, dict):
            rows.append(
                {
                    "S_over_L2": point["area_ratio"],
                    "gamma_L2_over_kappa": point["gamma_hat"],
                    "L_over_LEC": point["L_over_LEC"],
                    "delta_over_L": point["tip_distance_ratio"],
                    "theta_tip_rad": point["theta_tip_rad"],
                    "beta_rad": point["beta_rad"],
                    "pressure_P": point["P"],
                    "success": point["success"],
                    "residual_norm": point["residual_norm"],
                }
            )
        else:
            rows.append(
                {
                    "S_over_L2": point.area_ratio,
                    "gamma_L2_over_kappa": point.gamma_hat,
                    "L_over_LEC": point.l_over_lec,
                    "delta_over_L": point.tip_distance_ratio,
                    "theta_tip_rad": point.Theta,
                    "beta_rad": point.beta,
                    "pressure_P": point.P,
                    "success": point.success,
                    "residual_norm": point.residual_norm,
                }
            )
    return pd.DataFrame(rows)


def make_branch_scan_plot(scan_df: pd.DataFrame, gamma_max: float) -> go.Figure:
    fig = go.Figure()
    chart_df = scan_df[scan_df["success"]].copy()
    for alpha_value, group in chart_df.groupby("alpha_deg"):
        group = group.sort_values("theta_D_rad")
        x_values: list[float | None] = []
        y_values: list[float | None] = []
        outside = False
        for row in group.itertuples():
            if row.Gamma <= gamma_max:
                if outside:
                    x_values.append(None)
                    y_values.append(None)
                    outside = False
                x_values.append(float(row.Gamma))
                y_values.append(float(row.theta_D_rad))
            else:
                outside = True
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=y_values,
                mode="lines+markers",
                name=f"alpha = {alpha_value:.0f} deg",
                line=dict(width=3),
                marker=dict(size=5),
            )
        )
    fig.update_layout(
        title="Folded equilibrium branches traced by prescribed theta(D)",
        xaxis_title="Gamma = gamma_gl A / kappa",
        yaxis_title="theta(D) [rad]",
        template="plotly_white",
        xaxis=dict(range=[0.0, gamma_max]),
        yaxis=dict(range=[0.0, 3.05]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=10, r=10, t=70, b=10),
    )
    return fig


def make_py_fig4_plot(scan_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    chart_df = scan_df[scan_df["success"]].copy()
    for l_over_lec, group in chart_df.groupby("L_over_LEC"):
        group = group.sort_values("S_over_L2")
        fig.add_trace(
            go.Scatter(
                x=group["S_over_L2"],
                y=group["delta_over_L"],
                mode="lines+markers",
                name=f"L/L_EC = {l_over_lec:.1f}",
                line=dict(width=3),
                marker=dict(size=5),
            )
        )
    fig.update_layout(
        title="Py et al. Fig. 4-style pinned-contact scan",
        xaxis_title="S/L^2",
        yaxis_title="delta/L",
        template="plotly_white",
        xaxis=dict(range=[0.0, 0.6]),
        yaxis=dict(range=[0.0, 1.02]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=10, r=10, t=70, b=10),
    )
    return fig


def run_python_branch_scan(n_theta: int, A: float, kappa: float, max_nfev: int) -> tuple[pd.DataFrame, SolveStats]:
    tracemalloc.start()
    rss_before = ru_maxrss_mb()
    start = time.perf_counter()
    branch_points = []
    for alpha_deg in (60.0, 75.0, 90.0, 105.0, 120.0, 130.0, 140.0):
        alpha = np.deg2rad(alpha_deg)
        theta_values = np.linspace(0.015, alpha - 0.05, n_theta)
        branch_points.extend(
            trace_theta_branch(
                alpha,
                theta_values,
                A=A,
                kappa=kappa,
                residual_tol=1.0e-4,
                max_nfev=max_nfev,
            )
        )
    wall_ms = (time.perf_counter() - start) * 1000.0
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    stats = SolveStats(
        backend="Python SciPy",
        solver_ms=wall_ms,
        wall_ms=wall_ms,
        peak_rss_mb=max(rss_before, ru_maxrss_mb()),
        python_alloc_peak_mb=peak / (1024.0 * 1024.0),
        note="Branch scan uses the Python theta-parameterized solver.",
    )
    return branch_scan_dataframe(branch_points), stats


def run_external_branch_scan(solver: str, n_theta: int, A: float, kappa: float, max_nfev: int) -> tuple[pd.DataFrame, SolveStats]:
    if not CPP_EXE.exists():
        raise RuntimeError("C++ executable is missing. Run: cmake -S . -B build && cmake --build build")
    command = [
        "/usr/bin/time",
        "-l",
        str(CPP_EXE),
        "branch-scan",
        "--solver",
        solver,
        "--scan-n",
        str(n_theta),
        "--A",
        str(A),
        "--kappa",
        str(kappa),
        "--max-nfev",
        str(max_nfev),
        "--json",
    ]
    start = time.perf_counter()
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    wall_ms = (time.perf_counter() - start) * 1000.0
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "external branch scan failed")
    data = json.loads(result.stdout)
    stats = SolveStats(
        backend="Assembly RHS" if solver == "asm" else "C++",
        solver_ms=float(data["elapsed_ms"]),
        wall_ms=wall_ms,
        peak_rss_mb=parse_time_l_maxrss(result.stderr),
        python_alloc_peak_mb=None,
        note="Branch scan ran in the native executable; wall time includes subprocess startup.",
    )
    return branch_scan_dataframe(data["points"]), stats


def run_selected_branch_scan(solver_label: str, n_theta: int, A: float, kappa: float, max_nfev: int) -> tuple[pd.DataFrame, SolveStats]:
    if solver_label == "Python (SciPy)":
        return run_python_branch_scan(n_theta, A, kappa, max_nfev)
    if solver_label == "C++":
        return run_external_branch_scan("cpp", n_theta, A, kappa, max_nfev)
    return run_external_branch_scan("asm", n_theta, A, kappa, max_nfev)


def run_python_py_fig4_scan(n_area: int, max_nfev: int) -> tuple[pd.DataFrame, SolveStats]:
    tracemalloc.start()
    rss_before = ru_maxrss_mb()
    start = time.perf_counter()
    area_ratios = np.linspace(0.6, 0.02, n_area)
    points = []
    for l_over_lec in (3.4, 4.0):
        points.extend(
            trace_pinned_area_scan(
                area_ratios,
                gamma_hat_from_l_over_lec(l_over_lec),
                rod_length=1.0,
                kappa=1.0,
                residual_tol=1.0e-4,
                max_nfev=max_nfev,
            )
        )
    wall_ms = (time.perf_counter() - start) * 1000.0
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    stats = SolveStats(
        backend="Python SciPy",
        solver_ms=wall_ms,
        wall_ms=wall_ms,
        peak_rss_mb=max(rss_before, ru_maxrss_mb()),
        python_alloc_peak_mb=peak / (1024.0 * 1024.0),
        note="Py Fig. 4 scan uses the Python pinned-contact solver.",
    )
    return pinned_scan_dataframe(points), stats


def run_external_py_fig4_scan(solver: str, n_area: int, max_nfev: int) -> tuple[pd.DataFrame, SolveStats]:
    if not CPP_EXE.exists():
        raise RuntimeError("C++ executable is missing. Run: cmake -S . -B build && cmake --build build")
    command = [
        "/usr/bin/time",
        "-l",
        str(CPP_EXE),
        "py-fig4-scan",
        "--solver",
        solver,
        "--fig4-points",
        str(n_area),
        "--max-nfev",
        str(max_nfev),
        "--json",
    ]
    start = time.perf_counter()
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=False)
    wall_ms = (time.perf_counter() - start) * 1000.0
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "external Py Fig. 4 scan failed")
    data = json.loads(result.stdout)
    stats = SolveStats(
        backend="Assembly RHS" if solver == "asm" else "C++",
        solver_ms=float(data["elapsed_ms"]),
        wall_ms=wall_ms,
        peak_rss_mb=parse_time_l_maxrss(result.stderr),
        python_alloc_peak_mb=None,
        note="Pinned-contact scan ran in the native executable; wall time includes subprocess startup.",
    )
    return pinned_scan_dataframe(data["points"]), stats


def run_selected_py_fig4_scan(solver_label: str, n_area: int, max_nfev: int) -> tuple[pd.DataFrame, SolveStats]:
    if solver_label == "Python (SciPy)":
        return run_python_py_fig4_scan(n_area, max_nfev)
    if solver_label == "C++":
        return run_external_py_fig4_scan("cpp", n_area, max_nfev)
    return run_external_py_fig4_scan("asm", n_area, max_nfev)


st.set_page_config(page_title="PHYS 141 Solver Selector", layout="wide")

with st.sidebar:
    st.header("Model controls")
    solver_label = st.selectbox("solver backend", ["Python (SciPy)", "C++", "Assembly RHS"], index=2)
    meniscus_branch = st.selectbox("meniscus branch", ["upper", "lower", "auto"], index=0)
    Gamma = st.slider("Gamma = gamma_gl A / kappa", min_value=0.01, max_value=8.0, value=1.0, step=0.01)
    alpha_deg = st.slider("contact angle alpha = signed beta + theta(D) (degrees)", 20.0, 170.0, 90.0, 1.0)
    A = st.number_input("droplet cross-sectional area A", min_value=0.05, max_value=5.0, value=1.0, step=0.05)
    kappa = st.number_input("bending rigidity kappa", min_value=0.05, max_value=10.0, value=1.0, step=0.05)
    n_points = st.slider("integration/plot points", min_value=80, max_value=900, value=350, step=10)
    residual_tol = st.select_slider(
        "solver residual tolerance",
        options=[1.0e-4, 5.0e-5, 1.0e-5, 5.0e-6],
        value=1.0e-5,
        format_func=lambda x: f"{x:.0e}",
    )
    max_nfev = st.number_input("max nonlinear evaluations", min_value=200, max_value=3000, value=1200, step=100)

    st.header("View controls")
    auto_length = st.checkbox("auto half beam length L", value=True)
    half_length = st.number_input("manual half beam length L", min_value=0.1, max_value=20.0, value=1.5, step=0.1, disabled=auto_length)
    view_3d_mode = st.selectbox("3D view mode", ["extruded strip", "axisymmetric sheet"], index=0)
    width_3d = st.slider("3D extrusion width", min_value=0.05, max_value=2.0, value=0.35, step=0.05)
    show_angles = st.checkbox("show angle annotations", value=True)

    st.header("Parameter scan")
    run_scan = st.checkbox("run theta(D) scan", value=False)
    scan_gamma_max = st.slider("scan maximum Gamma", 0.5, 8.0, 8.0, 0.25)
    scan_n = st.slider("branch points per angle", 6, 30, 14, 1)
    run_py_fig4 = st.checkbox("run Py Fig. 4 pinned scan", value=False)
    py_fig4_n = st.slider("Py Fig. 4 area points", 8, 30, 16, 1)


st.title("PHYS 141 Elastocapillary Solver Selector")
st.caption("Choose Python, C++, or the ARM64 assembly-backed C++ RHS kernel. Timing and memory are measured on each solve.")

with st.spinner(f"Solving with {solver_label}..."):
    solution, stats = solve_selected(solver_label, Gamma, alpha_deg, A, kappa, n_points, residual_tol, int(max_nfev), meniscus_branch)

if solution.success:
    st.success(solution.message)
else:
    st.warning(solution.message)

L_value = None if auto_length else half_length
left, right = st.columns([1.15, 0.85], gap="large")
with left:
    st.plotly_chart(make_2d_plotly(solution, half_length=L_value, show_angles=show_angles), width="stretch")
with right:
    if view_3d_mode == "axisymmetric sheet":
        st.plotly_chart(make_axisymmetric_3d_plotly(solution), width="stretch")
        st.info("Axisymmetric view rotates the right-half solution around the vertical axis and uses the signed-beta spherical cap.")
    else:
        st.plotly_chart(make_3d_plotly(solution, half_length=L_value, width=width_3d), width="stretch")
        st.info("Extruded-strip view is the translationally invariant 3D visualization of the 2D model.")

metrics = solution_table(solution)
metric_cols = st.columns(4)
metric_cols[0].metric("solver", stats.backend)
metric_cols[1].metric("solver time", f"{stats.solver_ms:.3f} ms")
metric_cols[2].metric("wall time", f"{stats.wall_ms:.3f} ms")
metric_cols[3].metric("peak RSS", "--" if stats.peak_rss_mb is None else f"{stats.peak_rss_mb:.2f} MB")

metric_cols = st.columns(4)
metric_cols[0].metric("Gamma", f"{metrics['Gamma']:.3f}")
metric_cols[1].metric("alpha", f"{metrics['alpha_deg']:.2f} deg")
metric_cols[2].metric("beta", f"{metrics['beta_deg']:.2f} deg")
metric_cols[3].metric("theta(D)", f"{metrics['theta_D_deg']:.2f} deg")

metric_cols = st.columns(4)
metric_cols[0].metric("D", f"{metrics['D']:.5f}")
metric_cols[1].metric("x(D)", f"{metrics['x_D']:.5f}")
metric_cols[2].metric("y(D)", f"{metrics['y_D']:.5f}")
metric_cols[3].metric("pressure P", f"{metrics['P']:.5f}")

metric_cols = st.columns(4)
metric_cols[0].metric("area residual", f"{metrics['area_residual']:.3e}")
metric_cols[1].metric("raw residual norm", f"{metrics['residual_norm']:.3e}")
metric_cols[2].metric("scaled residual norm", f"{metrics['scaled_residual_norm']:.3e}")
metric_cols[3].metric(
    "Python alloc peak",
    "--" if stats.python_alloc_peak_mb is None else f"{stats.python_alloc_peak_mb:.2f} MB",
)

with st.expander("Timing and memory notes"):
    st.write(
        {
            "backend": stats.backend,
            "solver_time_ms": stats.solver_ms,
            "wall_time_ms": stats.wall_ms,
            "peak_rss_mb": stats.peak_rss_mb,
            "python_alloc_peak_mb": stats.python_alloc_peak_mb,
            "note": stats.note,
        }
    )

with st.expander("Shooting residual vector and unknowns"):
    residual_df = pd.DataFrame(
        {
            "component": [
                "m(D)",
                "lambda(D) - gamma cos(beta)",
                "mu(D) + gamma sin(beta)",
                "P - gamma sin(beta)/x(D)",
                "signed beta + theta(D) - alpha",
                "area_half - A/2",
            ],
            "value": solution.residual,
            "scaled_value": solution.scaled_residual,
        }
    )
    st.dataframe(residual_df, width="stretch")
    unknown_df = pd.DataFrame(
        {
            "unknown": ["m0", "lambda0", "mu0", "P", "D", "beta"],
            "value": solution.unknowns,
        }
    )
    st.dataframe(unknown_df, width="stretch")

trajectory_df = solution_dataframe(solution)
csv_bytes = trajectory_df.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download current solution CSV",
    data=csv_bytes,
    file_name=f"solution_{stats.backend.lower().replace(' ', '_')}.csv",
    mime="text/csv",
)

save_cols = st.columns(2)
if save_cols[0].button("Save current CSV to results/data"):
    RESULTS_DATA.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DATA / f"current_solution_{stats.backend.lower().replace(' ', '_')}.csv"
    trajectory_df.to_csv(path, index=False)
    st.success(f"Saved {path}")
if save_cols[1].button("Save current 2D PNG to results/figures"):
    RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)
    path = save_solution_2d_matplotlib(
        solution,
        RESULTS_FIGURES / f"current_solution_{stats.backend.lower().replace(' ', '_')}_2d.png",
        half_length=L_value,
    )
    st.success(f"Saved {path}")

if run_scan:
    st.subheader("Parameter scan: theta(D) versus Gamma")
    st.caption(
        "This plot follows the original app: it prescribes theta(D), solves for Gamma, "
        "and can reveal folded equilibrium branches."
    )
    with st.spinner(f"Tracing folded branches with {solver_label}..."):
        scan_df, scan_stats = run_selected_branch_scan(solver_label, scan_n, A, kappa, int(max_nfev))

    scan_cols = st.columns(4)
    scan_cols[0].metric("scan solver", scan_stats.backend)
    scan_cols[1].metric("scan solver time", f"{scan_stats.solver_ms:.1f} ms")
    scan_cols[2].metric("scan wall time", f"{scan_stats.wall_ms:.1f} ms")
    scan_cols[3].metric("scan peak RSS", "--" if scan_stats.peak_rss_mb is None else f"{scan_stats.peak_rss_mb:.2f} MB")

    st.dataframe(scan_df, width="stretch")
    if not scan_df[scan_df["success"]].empty:
        st.plotly_chart(make_branch_scan_plot(scan_df, scan_gamma_max), width="stretch")
    failed = scan_df[~scan_df["success"]]
    if not failed.empty:
        st.warning(f"{len(failed)} branch points did not converge and are omitted from the curve plot.")

if run_py_fig4:
    st.subheader("Pinned full-wetting scan: comparison with Py et al. Fig. 4")
    st.caption(
        "This scan fixes the contact points at the rod tips and uses S/L^2 and "
        "gamma_gl L^2/kappa = (L/L_EC)^2, matching the PRL Figure 4 scaling."
    )
    with st.spinner(f"Tracing pinned-contact branches with {solver_label}..."):
        pinned_df, pinned_stats = run_selected_py_fig4_scan(solver_label, py_fig4_n, int(max_nfev))

    pinned_cols = st.columns(4)
    pinned_cols[0].metric("scan solver", pinned_stats.backend)
    pinned_cols[1].metric("scan solver time", f"{pinned_stats.solver_ms:.1f} ms")
    pinned_cols[2].metric("scan wall time", f"{pinned_stats.wall_ms:.1f} ms")
    pinned_cols[3].metric("scan peak RSS", "--" if pinned_stats.peak_rss_mb is None else f"{pinned_stats.peak_rss_mb:.2f} MB")

    st.dataframe(pinned_df, width="stretch")
    if not pinned_df[pinned_df["success"]].empty:
        st.plotly_chart(make_py_fig4_plot(pinned_df), width="stretch")
    failed = pinned_df[~pinned_df["success"]]
    if not failed.empty:
        st.warning(f"{len(failed)} pinned-contact points did not converge and are shown only in the table.")

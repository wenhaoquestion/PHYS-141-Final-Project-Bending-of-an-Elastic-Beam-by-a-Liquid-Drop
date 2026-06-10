#!/usr/bin/env python3
"""Benchmark Python, C++, and ARM64 assembly elastocapillary solvers.

The script measures solver time for the same free-contact shooting problem
across the three available backends.  Native C++/assembly timings use the
elapsed_ms reported by the CLI, so subprocess startup is not included in the
main comparison.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PY_SRC_ROOT = PROJECT_ROOT / "src_py"
if str(PY_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_SRC_ROOT))

from src.elastocapillary_solver import solve_shooting  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gamma", type=float, default=1.0, help="Gamma = gamma_gl A / kappa")
    parser.add_argument("--alpha-deg", type=float, default=90.0, help="Young-Dupre contact angle in degrees")
    parser.add_argument("--points", type=int, default=350, help="trajectory output points")
    parser.add_argument("--repeats", type=int, default=7, help="timed repeats per backend")
    parser.add_argument("--warmups", type=int, default=1, help="untimed warmup solves per backend")
    parser.add_argument("--max-nfev", type=int, default=1200, help="maximum nonlinear residual evaluations")
    parser.add_argument("--residual-tol", type=float, default=1.0e-5, help="solver residual tolerance")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "benchmarks",
        help="directory for CSV and PNG outputs",
    )
    return parser.parse_args()


def run_python(args: argparse.Namespace) -> tuple[float, bool, float]:
    start = time.perf_counter()
    solution = solve_shooting(
        Gamma=args.gamma,
        alpha=args.alpha_deg * 3.141592653589793 / 180.0,
        n_points=args.points,
        residual_tol=args.residual_tol,
        max_nfev=args.max_nfev,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms, bool(solution.success), float(solution.scaled_residual_norm)


def run_native(args: argparse.Namespace, backend: str) -> tuple[float, bool, float]:
    executable = PROJECT_ROOT / "build" / "elastocapillary_cli"
    if not executable.exists():
        raise FileNotFoundError(f"Missing native executable: {executable}")
    command = [
        str(executable),
        "solve",
        "--solver",
        backend,
        "--Gamma",
        str(args.gamma),
        "--alpha-deg",
        str(args.alpha_deg),
        "--points",
        str(args.points),
        "--residual-tol",
        str(args.residual_tol),
        "--max-nfev",
        str(args.max_nfev),
        "--json",
    ]
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True, check=True)
    data = json.loads(result.stdout)
    return float(data["elapsed_ms"]), bool(data["success"]), float(data["scaled_residual_norm"])


def benchmark(args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    backend_runners = {
        "Python SciPy": lambda: run_python(args),
        "C++": lambda: run_native(args, "cpp"),
        "ARM64 assembly": lambda: run_native(args, "asm"),
    }
    for backend, runner in backend_runners.items():
        for _ in range(max(0, args.warmups)):
            runner()
        for repeat in range(args.repeats):
            elapsed_ms, success, scaled_residual_norm = runner()
            rows.append(
                {
                    "backend": backend,
                    "repeat": repeat + 1,
                    "solver_ms": elapsed_ms,
                    "success": success,
                    "scaled_residual_norm": scaled_residual_norm,
                    "Gamma": args.gamma,
                    "alpha_deg": args.alpha_deg,
                    "points": args.points,
                }
            )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby("backend", sort=False)
        .agg(
            median_ms=("solver_ms", "median"),
            mean_ms=("solver_ms", "mean"),
            min_ms=("solver_ms", "min"),
            max_ms=("solver_ms", "max"),
            success_rate=("success", "mean"),
            median_scaled_residual=("scaled_residual_norm", "median"),
        )
        .reset_index()
    )
    python_median = float(summary.loc[summary["backend"] == "Python SciPy", "median_ms"].iloc[0])
    summary["speedup_vs_python"] = python_median / summary["median_ms"]
    cpp_median = float(summary.loc[summary["backend"] == "C++", "median_ms"].iloc[0])
    summary["speedup_vs_cpp"] = cpp_median / summary["median_ms"]
    return summary


def write_plot(summary: pd.DataFrame, args: argparse.Namespace, path: Path) -> None:
    colors = {
        "Python SciPy": "#68707a",
        "C++": "#147a83",
        "ARM64 assembly": "#c46a2b",
    }
    fig, (ax_time, ax_speedup) = plt.subplots(
        1,
        2,
        figsize=(10.8, 4.4),
        gridspec_kw={"width_ratios": [1.05, 1.0]},
    )
    labels = summary["backend"].tolist()
    x = range(len(labels))
    bar_colors = [colors.get(label, "#555555") for label in labels]

    bars = ax_time.bar(x, summary["median_ms"], color=bar_colors, width=0.62)
    ax_time.set_yscale("log")
    ax_time.set_xticks(list(x), labels, rotation=16, ha="right")
    ax_time.set_ylabel("median solver time [ms], log scale")
    ax_time.set_title("Native solvers remove Python overhead")
    ax_time.grid(axis="y", alpha=0.25, which="both")
    for bar, value in zip(bars, summary["median_ms"]):
        ax_time.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.08,
            f"{value:.2f} ms",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    native = summary[summary["backend"].isin(["C++", "ARM64 assembly"])]
    speed_labels = native["backend"].tolist()
    speed_values = native["speedup_vs_python"].tolist()
    bars = ax_speedup.bar(speed_labels, speed_values, color=[colors[label] for label in speed_labels], width=0.56)
    ax_speedup.axhline(1.0, color="#222222", lw=0.9)
    ax_speedup.set_ylabel("speedup vs Python median")
    ax_speedup.set_title("Same shooting problem, faster kernels")
    ax_speedup.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, speed_values):
        ax_speedup.text(
            bar.get_x() + bar.get_width() / 2,
            value * 1.02,
            f"{value:.1f}x",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

    subtitle = (
        f"Gamma={args.gamma:g}, alpha={args.alpha_deg:g} deg, "
        f"{args.points} output points, {args.repeats} timed repeats"
    )
    fig.suptitle("C++ and ARM64 Assembly Backend Timing", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.925, subtitle, ha="center", va="top", fontsize=9, color="#4b5563")
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(path, dpi=240)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = benchmark(args)
    summary = summarize(df)
    raw_path = args.out_dir / "backend_benchmark_raw.csv"
    summary_path = args.out_dir / "backend_benchmark_summary.csv"
    plot_path = args.out_dir / "backend_benchmark.png"
    df.to_csv(raw_path, index=False)
    summary.to_csv(summary_path, index=False)
    write_plot(summary, args, plot_path)

    print(f"Saved {raw_path}")
    print(f"Saved {summary_path}")
    print(f"Saved {plot_path}")
    print(summary.to_string(index=False, formatters={"speedup_vs_python": "{:.2f}".format}))


if __name__ == "__main__":
    main()

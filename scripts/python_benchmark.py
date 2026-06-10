#!/usr/bin/env python3
"""Benchmark the original Python shooting solver without editing that project."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project",
        default=str(Path(__file__).resolve().parents[1] / "src_py"),
        help="directory containing the Python 'src' package (default: ../src_py)",
    )
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--Gamma", type=float, default=1.0)
    parser.add_argument("--alpha-deg", type=float, default=90.0)
    parser.add_argument("--A", type=float, default=1.0)
    parser.add_argument("--kappa", type=float, default=1.0)
    parser.add_argument("--points", type=int, default=120)
    parser.add_argument("--max-nfev", type=int, default=1200)
    parser.add_argument("--residual-tol", type=float, default=1.0e-5)
    args = parser.parse_args()

    project = Path(args.project).resolve()
    sys.path.insert(0, str(project))

    try:
        import numpy as np
        from src.elastocapillary_solver import solve_shooting
    except Exception as exc:  # pragma: no cover - reports local env issues.
        print(
            json.dumps(
                {
                    "available": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        )
        return 0

    alpha = np.deg2rad(args.alpha_deg)
    runs = max(1, int(args.runs))

    try:
        solve_shooting(
            Gamma=args.Gamma,
            alpha=alpha,
            A=args.A,
            kappa=args.kappa,
            n_points=args.points,
            residual_tol=args.residual_tol,
            max_nfev=args.max_nfev,
        )

        timings_ms = []
        last_success = False
        last_residual = None
        for _ in range(runs):
            start = time.perf_counter()
            solution = solve_shooting(
                Gamma=args.Gamma,
                alpha=alpha,
                A=args.A,
                kappa=args.kappa,
                n_points=args.points,
                residual_tol=args.residual_tol,
                max_nfev=args.max_nfev,
            )
            timings_ms.append((time.perf_counter() - start) * 1000.0)
            last_success = bool(solution.success)
            last_residual = float(solution.scaled_residual_norm)
    except Exception as exc:  # pragma: no cover - reports solver/runtime issues.
        print(
            json.dumps(
                {
                    "available": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        )
        return 0

    print(
        json.dumps(
            {
                "available": True,
                "runs": runs,
                "avg_ms": sum(timings_ms) / len(timings_ms),
                "min_ms": min(timings_ms),
                "max_ms": max(timings_ms),
                "success": last_success,
                "scaled_residual_norm": last_residual,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

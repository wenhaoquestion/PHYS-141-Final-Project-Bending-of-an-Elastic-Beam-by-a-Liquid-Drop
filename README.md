# PHYS 141 Final Project: Elastocapillarity

This project solves the simplified two-dimensional elastocapillary beam-droplet model from Problem 3 of the PHYS 141 final project handout.  It contains three solver backends in one project:

- `Python (SciPy)`: the original solver in `src_py/src/`, used for derivation, testing, and visualization.
- `C++`: a C++17 shooting solver (`src/solver.cpp`, `src/geometry.cpp`).
- `Assembly`: the same C++ control logic, with the hottest kernels (ODE right-hand side, Dormand-Prince stage update, least-squares normal equations) implemented in ARM64 assembly (`src/ode_rhs_arm64.S`).

The Streamlit app (`app.py`) exposes a solver selector and reports timing plus memory information for each solve.  The LaTeX report lives in `report/`.

## Project Structure

```text
finalproject/
  app.py                      Streamlit interface (Python / C++ / assembly selector)
  requirements.txt
  CMakeLists.txt
  apps/
    elastocapillary_cli.cpp   command-line solver (JSON output, scans)
    elastocapillary_server.cpp  minimal HTTP demo server for the C++ solver
  include/elastocapillary/    C++ headers (constants, geometry, solver)
  src/
    geometry.cpp              C++ geometry helpers
    solver.cpp                C++ shooting and pinned-contact solvers
    ode_rhs_arm64.S           ARM64 assembly kernels
  src_py/
    src/                      Python package: solver, geometry, plotting, paper comparison
    tests/                    Python unit tests (pytest)
  scripts/
    generate_report_figures.py  reproduces all report figures
    run_parameter_scan.py       free-contact and Py-Figure-4 scan CSVs
    benchmark_backends.py       Python vs C++ vs assembly benchmark
    python_benchmark.py         standalone Python-solver timing helper
  tests/                      C++ unit tests (ctest)
  report/                     LaTeX final report (+ Chinese explanation)
  results/
    data/                     scan CSVs (Python outputs; cpp/ holds C++ CLI outputs)
    figures/                  report figures
    benchmarks/               backend benchmark CSVs and figure
  mathpart.tex / mathpart.pdf  separate math derivation notes
  1302.0192v1.pdf, PhysRevLett.98.156103.pdf   reference papers
  Pages from final project 2026.pdf            assignment handout
```

## Set Up the Python Environment

```bash
cd finalproject
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

## Build the Native Solvers

```bash
cmake -S . -B build
cmake --build build
ctest --test-dir build --output-on-failure
```

On Apple Silicon the assembly backend is enabled automatically; on other platforms the build falls back to pure C++.

## Run the Interactive App

```bash
.venv/bin/streamlit run app.py --server.port 8502
```

The app exposes controls for `Gamma = gamma_gl A / kappa`, the contact angle `alpha`, `A`, `kappa`, plotting resolution, beam half length, 3D extrusion width, CSV/PNG export, parameter scans, and the solver backend selector.

## Command-Line Solver

```bash
./build/elastocapillary_cli solve --solver asm --Gamma 1 --alpha-deg 90 --points 120 --json
./build/elastocapillary_cli branch-scan --solver asm --scan-n 14 --json
./build/elastocapillary_cli py-fig4-scan --solver asm --fig4-points 16 --json
./build/elastocapillary_cli pinned-solve --solver asm --area-ratio 0.3 --gamma-hat 11.56
```

Solver choices: `--solver cpp` or `--solver asm`.  The JSON output includes trajectory arrays, residuals, unknowns, and `elapsed_ms`.

## Generate Report Figures and Scan Data

```bash
.venv/bin/python scripts/generate_report_figures.py
.venv/bin/python scripts/run_parameter_scan.py
```

Figures go to `results/figures/`, tables and scan data to `results/data/`.

## Backend Benchmark

```bash
.venv/bin/python scripts/benchmark_backends.py --repeats 5 --warmups 1
```

It writes `results/benchmarks/backend_benchmark_{raw,summary}.csv` and `backend_benchmark.png`.  On the ARM64 machine used for the report, the representative solve (`Gamma = 1`, `alpha = 90 deg`, 350 output points) gave median solver times of about 14.42 ms for Python/SciPy, 6.38 ms for C++, and 0.84 ms for the assembly backend.

## Tests

```bash
ctest --test-dir build --output-on-failure   # C++ / assembly
.venv/bin/python -m pytest src_py/tests -q   # Python
```

## Report

The final report is `report/final_report.tex` (compile with `latexmk -pdf` inside `report/`).  A Chinese explanation is in `report/final_project_chinese_explanation.tex` (compiled with XeLaTeX).  `mathpart.tex` holds separate math derivation notes.

## Notes on the Assembly Backend

This is not a pure all-assembly nonlinear optimizer.  The assembly backend replaces the high-frequency kernels (`ode_rhs_arm64`, `dormand_prince_step_arm64`, `normal_equations_arm64`), while the adaptive step acceptance/rejection loop, bound handling, damping logic, and branch tracing remain in C++ for maintainability and correctness.  The pinned full-wetting solver used for the Py et al. Figure 4 comparison reuses the same C++/assembly ODE path.

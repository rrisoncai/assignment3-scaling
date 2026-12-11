"""IsoFLOPs scaling-law fits for Spring 2025 Assignment 3.

Run from the assignment directory:
    uv run python cs336_scaling/chinchilla_isoflops.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np
from scipy.optimize import curve_fit

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def line(x, slope, intercept):
    return slope * x + intercept


def main():
    data_path = Path(__file__).resolve().parents[1] / "data" / "isoflops_curves.json"
    with data_path.open() as f:
        runs = json.load(f)

    budgets = sorted({run["compute_budget"] for run in runs})
    print(f"Loaded {len(runs)} runs across {len(budgets)} compute budgets.")
    print(f"Example run: {runs[0]}")

    # Select the observed minimum rather than fitting each loss profile.
    best_runs = {}
    for run in runs:
        budget = run["compute_budget"]
        if budget not in best_runs or run["final_loss"] < best_runs[budget]["final_loss"]:
            best_runs[budget] = run

    for budget in budgets:
        run = best_runs[budget]
        N = run["parameters"]
        D = budget / (6 * N)
        print(f"C={budget:.2e}, N={N:.2e}, D={D:.2e}")

    # Fit power laws by minimizing squared residuals in log space.
    C = np.array(budgets, dtype=float)
    N = np.array([best_runs[c]["parameters"] for c in budgets])
    D = C / (6 * N)

    params_N, _ = curve_fit(line, np.log(C), np.log(N))
    a, log_A = params_N
    A = np.exp(log_A)

    params_D, _ = curve_fit(line, np.log(C), np.log(D))
    b, log_B = params_D
    B = np.exp(log_B)

    print(f"N = {A:.4e} * C^{a:.4f}")
    print(f"D = {B:.4e} * C^{b:.4f}")

    for budget in [1e23, 1e24]:
        print(f"C={budget:.2e}, N={A * budget**a:.2e}, D={B * budget**b:.2e}")

    output_dir = data_path.parents[1] / "results" / "chinchilla_isoflops"
    output_dir.mkdir(parents=True, exist_ok=True)
    fit_compute = np.geomspace(C.min(), C.max(), 200)
    extrapolated_compute = np.geomspace(C.max(), 1e24, 200)

    for name, values, coefficient, exponent, ylabel in [
        ("model_size", N, A, a, "Model parameters, N"),
        ("training_tokens", D, B, b, "Training tokens, D"),
    ]:
        fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
        ax.loglog(fit_compute, coefficient * fit_compute**exponent,
                  color="tab:blue", label=f"Power-law fit (exponent {exponent:.4f})")
        ax.loglog(extrapolated_compute, coefficient * extrapolated_compute**exponent,
                  "--", color="tab:blue", label="Extrapolation")
        ax.scatter(C, values, color="tab:orange", zorder=3,
                   label="Selected lowest-loss runs")
        ax.set(xlabel="Training compute, C (FLOPs)", ylabel=ylabel,
               title=f"Compute-optimal {name.replace('_', ' ')}")
        ax.grid(True, which="both", alpha=0.2)
        ax.legend()
        output_path = output_dir / f"{name}.png"
        fig.savefig(output_path, dpi=180)
        plt.close(fig)
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()

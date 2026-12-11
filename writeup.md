# CS336 Spring 2025 Assignment 3: Scaling Laws

This work follows the checked-in Spring 2025 handout and dataset.

## Problem: chinchilla_isoflops (5 points)

Status: completed.

Script: `cs336_scaling/chinchilla_isoflops.py`.
Input: `data/isoflops_curves.json` (72 runs, 9 compute budgets).
Run the analysis and regenerate both plots:

```sh
uv run python cs336_scaling/chinchilla_isoflops.py
```

### Method

For each of the nine compute budgets, select the run with the lowest final
training loss among the eight supplied runs. Use its parameter count as N_opt
and calculate D_opt = C / (6 N_opt). These are discrete observed minima, not
minima of fitted quadratic loss profiles.

Fit log(N_opt) = a log(C) + log(A) and log(D_opt) = b log(C) + log(B) with
SciPy's `curve_fit`, using natural logarithms and equal weights for the nine
points. The objective minimizes squared residuals in log space. Exponentiate
the intercepts to recover A and B, then evaluate the resulting power laws at
the target budgets.

The observations cover 6e18 through 3e21 FLOPs. Predictions at 1e23 and 1e24
are extrapolations on synthetic data, not measured training results. Dashed
lines indicate extrapolation beyond the largest observed budget.

### (a) Compute-optimal model size

The fitted law is approximately **N_opt = 1.1634 C^0.4687**.

| Compute (FLOPs) | Predicted parameters |
|---|---:|
| 1e23 | 7.01e10 (70.1 billion) |
| 1e24 | 2.06e11 (206 billion) |

![Model parameters versus training compute](results/chinchilla_isoflops/model_size.png)

### (b) Compute-optimal training tokens

The fitted law is approximately **D_opt = 0.14326 C^0.5313**.

| Compute (FLOPs) | Predicted training tokens |
|---|---:|
| 1e23 | 2.38e11 (238 billion) |
| 1e24 | 8.09e11 (809 billion) |

![Training tokens versus training compute](results/chinchilla_isoflops/training_tokens.png)

The exponents sum to approximately 1 and A B is approximately 1/6, consistent
with C = 6ND. This follows from deriving D from C and N and fitting both in
the same log space. Predictions use the full fitted coefficients; displayed
coefficients and results are rounded.

## Problem: scaling_laws (50 points)

Not started. Confirm access to the training API before planning experiments.
The 2025 handout specifies an experimental budget of 2e18 FLOPs and a target
training budget of 1e19 FLOPs. If using a different training setup for self-study,
document its version and budget explicitly.

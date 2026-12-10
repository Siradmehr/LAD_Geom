# Least Absolute Deviations without Smoothing: experiments

This repository holds the code for the simulations in *Least Absolute Deviations without Smoothing: Geometry and Computation at Statistical Accuracy* (R. Karimian).

## Setup

```bash
pip install -r requirements.txt
# optional, needed for the conquer rows in Section 7.10 and the scale check:
pip install git+https://github.com/WenxinZhou/conquer
```

## Reproducing the paper

Run both scripts from the repository root. They write CSV, JSON and PDF figures to `output/lad/experiments/`.

```bash
python experiments_lad.py         # Sections 7.2-7.7 (about 20 s)
python experiments_lad_extra.py   # Sections 7.6 (intercept), 7.8-7.11 (a few minutes)
```

All seeds are fixed, so the scripts reproduce the reported numbers. Wall-clock times are machine dependent. Exact LAD reference fits use the dual linear program, solved with HiGHS through `scipy.optimize.linprog`.

| Paper item | Script | Function |
|---|---|---|
| Table 1, Fig. 1 (statistical scaling) | `experiments_lad.py` | `experiment_scaling` |
| Figs. 2–5 (growth, convergence, aggressive steps, post-floor) | `experiments_lad.py` | `experiment_geometry_and_convergence` |
| Table 2, Fig. 6 (pilot) | `experiments_lad.py` | `experiment_pilot_initialization` |
| Table 3, Fig. 7 (dimension) | `experiments_lad.py` | `experiment_dimension_growth` |
| Table 4, Fig. 8 (matched smoothing) | `experiments_lad.py` | `experiment_smoothed_baseline` |
| Smoothing bias with intercept (Sec. 7.6) | `experiments_lad_extra.py` | `experiment_smoothing_intercept` |
| Table 5 (noise laws) | `experiments_lad.py` | `experiment_noise_robustness` |
| Score-norm stopping (Sec. 7.8, Figs. 9–10) | `experiments_lad_extra.py` | `experiment_score_stopping`, `experiment_score_trajectories`, `experiment_score_dimension` |
| Intercept design (Sec. 7.9) | `experiments_lad_extra.py` | `experiment_intercept` |
| Certifying other solvers (Sec. 7.10) | `experiments_lad_extra.py` | `experiment_certify_any_algorithm` |
| Anisotropic design (Sec. 7.11) | `experiments_lad_extra.py` | `experiment_anisotropic` |

`scripts/bench_scale.py` is the large-scale timing check (n = 10^5 and 5×10^5, d = 50). It compares early-stopped LAD against the dual LP and conquer. It is not reported in the paper, and the exact LP at n = 5×10^5 takes several minutes per fit.

## Core method

`experiments_lad_extra.armijo_score_stop(X, y, beta, threshold)` runs Armijo backtracking on the explicitly signed subgradient. It stops when `||g_n(beta)|| <= threshold`.

The computable threshold from the paper is `kappa * sqrt(trace(X'X/n)/n)`. The whitened variant is `||Sigma_hat^{-1/2} g|| <= kappa * sqrt(d/n)`.

To certify the output `b` of any solver, compute `np.linalg.norm(subgradient(X, y, b))` and compare it with the same threshold.

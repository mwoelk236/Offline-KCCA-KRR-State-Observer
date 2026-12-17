"""Case study 2: Example 9.2 of Sastry, y = x1, with and without disturbances.

Settings follow Section 3.5 of Woelk and Tang (Can. J. Chem. Eng., 2025):
i.i.d. input u ~ U[1.0, 1.1] under zero-order hold, sampling time 0.05 s,
horizon d = 40 and M = 8 canonical directions. The first 150 samples from
x(0) = 0 are discarded as the start-up transient.

The record is 2400 samples (120 s) instead of the 1200 used in the paper. With
1200 samples and a chronological split, the validation and test segments are
9 s long, of which the horizon d = 40 leaves 5 s each. Such short segments may
contain excursions not covered by the training data, and the selected model
then depended on the random seed. With 2400 samples the results are consistent
across seeds.

Variants
--------
nominal    : system (44), plus a continuous-time EKF benchmark (Section 3.5.2)
             with Q = I, R = 1, P(0) = I and x_hat(0) ~ N(0, I)
disturbed  : system (45) with unmeasured disturbances d1, d2 ~ N(0, 0.01^2),
             held constant over each sampling interval

Run from the repository root:  python examples/case2_sastry.py [nominal|disturbed]
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kcca_observer import run_offline_observer, simulate_zoh  # noqa: E402
from kcca_observer import plotting  # noqa: E402
from kcca_observer.ekf import continuous_ekf  # noqa: E402
from kcca_observer.systems import sastry, sastry_jacobian  # noqa: E402

SETTINGS = {"seed": 0, "dt": 0.05, "T": 2400, "burn_in": 150, "u_range": [1.0, 1.1],
            "x0": [0.0, 0.0], "d": 40, "M": 8, "split": [0.7, 0.15, 0.15],
            "disturbance_std": 0.01,
            "ekf": {"Q": "I2", "R": 1.0, "P0": "I2", "x0_hat": "N(0, I2)"}}

# Coarser than case 1 to keep the run time at a few minutes (N_train = 1600).
GRID = {"sigma": np.logspace(0.5, 2.5, 5), "nu": np.logspace(-1, 5, 4),
        "gamma": np.logspace(-5, -1, 5), "alpha": np.logspace(-8, -2, 4)}

ROOT = os.path.join(os.path.dirname(__file__), "..", "results")


def simulate(variant, s):
    rng = np.random.default_rng(s["seed"])
    n = s["T"] + s["burn_in"]
    u = rng.uniform(*s["u_range"], size=n)
    v = u
    if variant == "disturbed":
        d = rng.normal(0.0, s["disturbance_std"], size=(n, 2))
        v = np.column_stack([u, d])
    X = simulate_zoh(sastry, s["x0"], v, s["dt"])
    keep = slice(s["burn_in"], None)
    return u[keep], X[keep]


def run(variant):
    s = dict(SETTINGS, variant=variant)
    out = os.path.join(ROOT, f"case2_sastry_{variant}")
    u, X = simulate(variant, s)
    y = X[:, 0]

    res = run_offline_observer(u, y, X, s["d"], s["M"], GRID, ratios=s["split"])
    k_test = res["k"]["test"]

    extra = None
    if variant == "nominal":
        rng = np.random.default_rng(s["seed"] + 1)
        X_ekf = continuous_ekf(sastry, lambda x: x[0], sastry_jacobian,
                               lambda x: np.array([[1.0, 0.0]]), u, y, s["dt"],
                               x0_hat=rng.normal(size=2), P0=np.eye(2), Q=np.eye(2), R=1.0)
        x_ekf = X_ekf[k_test]
        ekf_rmse = np.sqrt(np.mean((res["x_true"]["test"] - x_ekf) ** 2, axis=0))
        extra = {"x_ekf": ekf_rmse.tolist(), "x_ekf_nrmse": (ekf_rmse / X.std(axis=0)).tolist()}
        plotting.ekf_comparison(k_test * s["dt"], res["x_true"]["test"],
                                res["x_pred"]["test"], x_ekf, out)

    summary = plotting.write_summary(res, s, out, extra)
    plotting.phase_portrait(X, out)
    plotting.observed_vs_true(res["x_true"]["train"], res["xi"]["train"], out)
    plotting.state_reconstruction(res["x_true"]["test"], res["x_pred"]["test"], out)
    plotting.output_prediction((k_test + 1) * s["dt"], res["y_true"]["test"],
                               res["y_pred"]["test"], out)

    r = summary["rmse"]["test"]
    hp = summary["hyperparameters_observer"]
    print(f"\n[{variant}] selected (sigma, nu, gamma, alpha) = "
          f"({hp['sigma']:.3g}, {hp['nu']:.3g}, {hp['gamma']:.3g}, {hp['alpha']:.3g})")
    print(f"Test RMSE y_(k+1)  = {r['y_next'][0]:.4g}   (NRMSE {r['y_next_nrmse'][0]:.4g})")
    print(f"Test RMSE x        = {np.round(r['x'], 6)}   (NRMSE {np.round(r['x_nrmse'], 4)})")
    if extra:
        print(f"EKF test RMSE x    = {np.round(extra['x_ekf'], 6)}   "
              f"(NRMSE {np.round(extra['x_ekf_nrmse'], 4)})")


if __name__ == "__main__":
    variants = sys.argv[1:] or ["nominal", "disturbed"]
    for v in variants:
        run(v)

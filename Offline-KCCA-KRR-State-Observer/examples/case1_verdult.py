"""Case study 1: second-order example of Verdult et al., y = x1.

Settings follow Section 3.4 of Woelk and Tang (Can. J. Chem. Eng., 2025):
sampling time 0.05 s, 600 samples, i.i.d. input u ~ U[-0.5, 0.5] under
zero-order hold, x(0) = 0, horizon d = 2 and M = 2 canonical directions.

Run from the repository root:  python examples/case1_verdult.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kcca_observer import run_offline_observer, simulate_zoh  # noqa: E402
from kcca_observer import plotting  # noqa: E402
from kcca_observer.systems import verdult  # noqa: E402

SETTINGS = {"seed": 0, "dt": 0.05, "T": 600, "u_range": [-0.5, 0.5], "x0": [0.0, 0.0],
            "d": 2, "M": 2, "split": [0.7, 0.15, 0.15]}

GRID = {"sigma": np.logspace(-1, 1.5, 11), "nu": np.logspace(-3, 5, 9),
        "gamma": np.logspace(-3, 1, 9), "alpha": np.logspace(-6, 0, 7)}

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "case1_verdult")


def main():
    s = SETTINGS
    rng = np.random.default_rng(s["seed"])
    u = rng.uniform(*s["u_range"], size=s["T"])
    X = simulate_zoh(verdult, s["x0"], u, s["dt"])
    y = X[:, 0]

    res = run_offline_observer(u, y, X, s["d"], s["M"], GRID, ratios=s["split"])
    summary = plotting.write_summary(res, s, OUT)

    plotting.phase_portrait(X, OUT)
    plotting.observed_vs_true(res["x_true"]["train"], res["xi"]["train"], OUT)
    plotting.state_reconstruction(res["x_true"]["test"], res["x_pred"]["test"], OUT)
    t_test = (res["k"]["test"] + 1) * s["dt"]
    plotting.output_prediction(t_test, res["y_true"]["test"], res["y_pred"]["test"], OUT)

    hp = summary["hyperparameters_observer"]
    r = summary["rmse"]["test"]
    print("\nSelected (sigma, nu, gamma, alpha) = "
          f"({hp['sigma']:.3g}, {hp['nu']:.3g}, {hp['gamma']:.3g}, {hp['alpha']:.3g})")
    print(f"Test RMSE y_(k+1)  = {r['y_next'][0]:.4g}   (NRMSE {r['y_next_nrmse'][0]:.4g})")
    print(f"Test RMSE x        = {np.round(r['x'], 4)}   (NRMSE {np.round(r['x_nrmse'], 4)})")


if __name__ == "__main__":
    main()

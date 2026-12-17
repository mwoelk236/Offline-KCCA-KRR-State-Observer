"""Case study 3: exothermic CSTR around its middle (unstable) equilibrium, y = x2.

Settings follow Section 3.6 of Woelk and Tang (Can. J. Chem. Eng., 2025):
u = 1.048 + delta with delta ~ U[-0.2, 0.2], sampling time 0.05, horizon
d = 40 and M = 8 canonical directions. States and input are expressed in
deviation coordinates about the middle equilibrium x* = (0.5088, 1.0777),
which is a saddle point, and the simulation starts at x(0) = x*. The first
150 samples are discarded.

Two deviations from the paper are made so that the data cover the region
around x*:
  - each input level is held for 20 samples (one time unit). With an i.i.d.
    input at every sample the excitation averages out, the trajectory leaves
    the saddle within a few time units and remains near one of the two stable
    equilibria. With the held input the reactor switches between both stable
    equilibria through the neighbourhood of x* about ten times.
  - the record is 2400 samples, as in case study 2.

Run from the repository root:  python examples/case3_cstr.py
"""

import os
import sys

import numpy as np
from scipy.optimize import fsolve

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kcca_observer import run_offline_observer, simulate_zoh  # noqa: E402
from kcca_observer import plotting  # noqa: E402
from kcca_observer.systems import cstr, CSTR_U_EQ  # noqa: E402

SETTINGS = {"seed": 0, "dt": 0.05, "T": 2400, "burn_in": 150, "u_eq": CSTR_U_EQ,
            "delta_range": [-0.2, 0.2], "input_hold": 20, "d": 40, "M": 8,
            "split": [0.7, 0.15, 0.15]}

GRID = {"sigma": np.logspace(0, 2.5, 6), "nu": np.logspace(-1, 5, 4),
        "gamma": np.logspace(-4, 0, 5), "alpha": np.logspace(-8, -2, 4)}

OUT = os.path.join(os.path.dirname(__file__), "..", "results", "case3_cstr")


def simulate(s):
    x_eq = fsolve(lambda x: cstr(x, s["u_eq"]), [0.51, 1.08])
    rng = np.random.default_rng(s["seed"])
    n = s["T"] + s["burn_in"]
    levels = rng.uniform(*s["delta_range"], size=n // s["input_hold"] + 1)
    delta = np.repeat(levels, s["input_hold"])[:n]
    X = simulate_zoh(cstr, x_eq, s["u_eq"] + delta, s["dt"])
    keep = slice(s["burn_in"], None)
    return delta[keep], X[keep] - x_eq, x_eq


def main():
    s = SETTINGS
    u, X, x_eq = simulate(s)
    s = dict(s, x_eq=x_eq.tolist())
    y = X[:, 1]

    res = run_offline_observer(u, y, X, s["d"], s["M"], GRID, ratios=s["split"])
    summary = plotting.write_summary(res, s, OUT)

    plotting.phase_portrait(X, OUT)
    plotting.observed_vs_true(res["x_true"]["train"], res["xi"]["train"], OUT)
    plotting.state_reconstruction(res["x_true"]["test"], res["x_pred"]["test"], OUT)
    t_test = (res["k"]["test"] + 1) * s["dt"]
    plotting.output_prediction(t_test, res["y_true"]["test"], res["y_pred"]["test"], OUT,
                               time_unit="-")

    hp = summary["hyperparameters_observer"]
    r = summary["rmse"]["test"]
    print("\nSelected (sigma, nu, gamma, alpha) = "
          f"({hp['sigma']:.3g}, {hp['nu']:.3g}, {hp['gamma']:.3g}, {hp['alpha']:.3g})")
    print(f"Test RMSE y_(k+1)  = {r['y_next'][0]:.4g}   (NRMSE {r['y_next_nrmse'][0]:.4g})")
    print(f"Test RMSE x        = {np.round(r['x'], 5)}   (NRMSE {np.round(r['x_nrmse'], 4)})")


if __name__ == "__main__":
    main()

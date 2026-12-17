"""Figures in the style of the case studies (true: black solid, estimate: red dashed)."""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "lines.linewidth": 1.2,
    "savefig.dpi": 300, "savefig.bbox": "tight", "mathtext.fontset": "cm",
})

TRUE = dict(color="k", ls="-", lw=1.0)
EST = dict(color="tab:red", ls="--", lw=1.2)


def save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(folder, f"{name}.{ext}"))
    plt.close(fig)


def phase_portrait(X, folder, name="state_trajectory"):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.plot(X[:, 0], X[:, 1], **TRUE)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    save(fig, folder, name)


def observed_vs_true(x, xi, folder, name="observed_states"):
    """xi_1 and xi_2 against (x_1, x_2), cf. the distribution figures of the paper."""
    fig = plt.figure(figsize=(8.0, 3.6))
    for m in range(2):
        ax = fig.add_subplot(1, 2, m + 1, projection="3d")
        ax.scatter(x[:, 0], x[:, 1], xi[:, m], s=6, c="tab:red", edgecolors="k", linewidths=0.2)
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        ax.set_zlabel(rf"$\xi_{m + 1}$")
        ax.set_title(f"({'ab'[m]})", fontsize=10)
    fig.tight_layout()
    save(fig, folder, name)


def state_reconstruction(x_true, x_pred, folder, name="state_reconstruction"):
    fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.plot(x_true[:, 0], x_true[:, 1], label=r"$x$", **TRUE)
    ax.plot(x_pred[:, 0], x_pred[:, 1], label=r"$\hat{x}$", **EST)
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.legend(frameon=False)
    save(fig, folder, name)


def output_prediction(t, y_true, y_pred, folder, name="output_prediction", time_unit="s"):
    fig, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.plot(t, y_true[:, 0], label=r"$y_{k+1}$", **TRUE)
    ax.plot(t, y_pred[:, 0], label=r"$\hat{y}_{k+1}$", **EST)
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel(rf"$t$ ({time_unit})")
    ax.set_ylabel(r"$y_{k+1}$")
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(fig, folder, name)


def ekf_comparison(t, x_true, x_kcca, x_ekf, folder, name="ekf_comparison", time_unit="s"):
    """True states against the KCCA-KRR reconstruction and the EKF estimate."""
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 4.4), sharex=True)
    for i, ax in enumerate(axes):
        ax.plot(t, x_true[:, i], label="True", **TRUE)
        ax.plot(t, x_kcca[:, i], label="KCCA-KRR", **EST)
        ax.plot(t, x_ekf[:, i], label="EKF", color="tab:blue", ls=":", lw=1.4)
        ax.set_ylabel(rf"$x_{i + 1}$")
    axes[0].legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    axes[-1].set_xlim(t[0], t[-1])
    axes[-1].set_xlabel(rf"$t$ ({time_unit})")
    fig.tight_layout()
    save(fig, folder, name)


def write_summary(result, settings, folder, extra_test_metrics=None):
    """Write hyperparameters, RMSE values and settings to summary.json.

    extra_test_metrics (e.g. benchmark RMSE values) are added to the test entry.
    """
    if extra_test_metrics:
        result["rmse"]["test"].update(extra_test_metrics)
    hp = {k: float(v) for k, v in result["hyperparameters"].items()}
    hp_x = {k: float(v) for k, v in result["hyperparameters_x"].items()}
    summary = {
        "settings": settings,
        "hyperparameters_observer": hp,
        "hyperparameters_state_diagnostic": hp_x,
        "kcca_eigenvalues": result["kcca"].gammas_.tolist(),
        "canonical_correlations_train": result["kcca"].correlations_.tolist(),
        "rmse": result["rmse"],
    }
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    np.savetxt(os.path.join(folder, "grid_search.csv"), result["grid_table"], delimiter=",",
               header="sigma,nu,gamma,alpha,val_rmse", comments="")
    return summary

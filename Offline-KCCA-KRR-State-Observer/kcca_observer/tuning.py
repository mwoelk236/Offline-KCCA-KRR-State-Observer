"""Hyperparameter selection by grid search on a held-out validation segment.

KCCA hyperparameters (sigma, nu) and KRR hyperparameters (gamma, alpha) are
selected jointly by minimizing the validation RMSE of the one-step-ahead output
prediction y_{k+1} = p(xi_k, u_k). The eigendecompositions of the Gram matrices
are computed once per sigma and reused for every nu.
"""

import itertools

import numpy as np
from scipy.spatial.distance import cdist

from .data import as_2d
from .kcca import _psd_eig, solve_kcca
from .kernels import rbf_kernel, center_gram, center_cross
from .krr import krr_validation_rmse


def grid_search_observer(train, val, n_components, sigmas, nus, gammas, alphas, verbose=True):
    """Joint grid search over (sigma, nu, gamma, alpha).

    train, val : dicts with keys Zp, Zf, U, Y1 (scaled data).

    Returns
    -------
    best : dict with the selected hyperparameters and validation RMSE
    table : (n, 5) array with columns sigma, nu, gamma, alpha, validation RMSE
    """
    rows = []
    for sigma in sigmas:
        Kp_raw = rbf_kernel(train["Zp"], train["Zp"], sigma)
        Kf_raw = rbf_kernel(train["Zf"], train["Zf"], sigma)
        Kp, Kf = center_gram(Kp_raw), center_gram(Kf_raw)
        lam_p, U_p = _psd_eig(Kp)
        lam_f, U_f = _psd_eig(Kf)
        Kva = center_cross(rbf_kernel(val["Zp"], train["Zp"], sigma),
                           Kp_raw.mean(axis=0), Kp_raw.mean())
        for nu in nus:
            try:
                W_p, _, _ = solve_kcca(lam_p, U_p, lam_f, U_f, nu, n_components)
            except np.linalg.LinAlgError:
                continue
            S_tr = np.hstack([Kp @ W_p, as_2d(train["U"])])
            S_va = np.hstack([Kva @ W_p, as_2d(val["U"])])
            if not (np.all(np.isfinite(S_tr)) and np.all(np.isfinite(S_va))):
                continue
            D_tr = cdist(S_tr, S_tr, "cityblock")
            D_va = cdist(S_va, S_tr, "cityblock")
            for gamma in gammas:
                errs = krr_validation_rmse(np.exp(-gamma * D_tr), np.exp(-gamma * D_va),
                                           train["Y1"], val["Y1"], alphas)
                rows.extend((sigma, nu, gamma, a, e) for a, e in zip(alphas, errs))
        if verbose:
            done = np.array(rows)
            print(f"  sigma = {sigma:9.4g}   best validation RMSE so far = {np.nanmin(done[:, 4]):.4g}")

    table = np.array(rows)
    i = int(np.nanargmin(table[:, 4]))
    best = dict(zip(["sigma", "nu", "gamma", "alpha", "val_rmse"], table[i]))
    return best, table


def grid_search_krr(S_tr, Y_tr, S_va, Y_va, gammas, alphas):
    """Grid search over (gamma, alpha) for a single KRR model."""
    D_tr = cdist(S_tr, S_tr, "cityblock")
    D_va = cdist(S_va, S_tr, "cityblock")
    rows = []
    for gamma in gammas:
        errs = krr_validation_rmse(np.exp(-gamma * D_tr), np.exp(-gamma * D_va), Y_tr, Y_va, alphas)
        rows.extend((gamma, a, e) for a, e in zip(alphas, errs))
    table = np.array(rows)
    i = int(np.nanargmin(table[:, 2]))
    return dict(zip(["gamma", "alpha", "val_rmse"], table[i])), table

"""Kernel ridge regression with a Laplacian kernel."""

import numpy as np
from scipy.linalg import solve

from .data import as_2d
from .kernels import laplacian_kernel


class KRR:
    """Kernel ridge regression, C = (K + alpha I)^{-1} Y.

    Parameters
    ----------
    gamma : float
        Laplacian kernel parameter (zeta in the L4DC paper).
    alpha : float
        Ridge regularization parameter.
    """

    def __init__(self, gamma, alpha):
        self.gamma = gamma
        self.alpha = alpha

    def fit(self, S, Y):
        self.S_ = np.asarray(S, dtype=float)
        K = laplacian_kernel(self.S_, self.S_, self.gamma)
        self.C_ = solve(K + self.alpha * np.eye(K.shape[0]), as_2d(Y), assume_a="pos")
        return self

    def predict(self, S):
        return laplacian_kernel(np.asarray(S, dtype=float), self.S_, self.gamma) @ self.C_


def krr_validation_rmse(K_tr, K_va, Y_tr, Y_va, alphas):
    """Validation RMSE of KRR for several alpha values from one eigendecomposition."""
    lam, V = np.linalg.eigh(K_tr)
    VtY = V.T @ as_2d(Y_tr)
    KvaV = K_va @ V
    Y_va = as_2d(Y_va)
    out = np.empty(len(alphas))
    for i, a in enumerate(alphas):
        pred = KvaV @ (VtY / (lam + a)[:, None])
        out[i] = np.sqrt(np.mean((pred - Y_va) ** 2))
    return out

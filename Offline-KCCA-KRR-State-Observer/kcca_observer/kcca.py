"""Kernel canonical correlation analysis (LS-SVM formulation) for state observation.

The coefficient vectors W_- (past) and W_+ (future) solve the generalized
eigenvalue problem

    K_+ W_+ = (nu K_- + I) W_- Gamma^{-1},
    K_- W_- = (nu K_+ + I) W_+ Gamma^{-1},

with centered Gram matrices K_-, K_+. Eliminating W_+ gives

    S_+ K_- w_- = mu (nu K_- + I) w_-,   S_+ = K_+ (nu K_+ + I)^{-1},   mu = gamma^2,

which is solved here through an equivalent symmetric eigenvalue problem. This
returns real, sorted canonical directions without the +/- gamma eigenvalue
pairs that appear in the 2N x 2N block form.

Each direction is scaled so that (1/N) w^T K^2 w = 1, i.e. the training
canonical variates have unit mean square.
"""

import numpy as np
from scipy.linalg import eigh

from .kernels import rbf_kernel, center_gram, center_cross


def _psd_eig(K):
    lam, U = eigh(K)
    return np.clip(lam, 0.0, None), U


def solve_kcca(lam_p, U_p, lam_f, U_f, nu, n_components):
    """Solve the regularized KCCA problem from eigendecompositions of K_-, K_+.

    Returns
    -------
    W_p, W_f : (N, M) coefficient matrices for the past and future views
    gammas : (M,) generalized eigenvalues, in descending order
    """
    N = lam_p.size
    M = n_components

    g_p = np.sqrt(lam_p / (nu * lam_p + 1.0))
    D = (U_p * g_p) @ U_p.T                                # K_-^{1/2} (nu K_- + I)^{-1/2}
    S_f = (U_f * (lam_f / (nu * lam_f + 1.0))) @ U_f.T     # K_+ (nu K_+ + I)^{-1}

    H = D @ S_f @ D
    H = 0.5 * (H + H.T)
    mu, V = eigh(H, subset_by_index=[N - M, N - 1])
    mu, V = mu[::-1], V[:, ::-1]
    mu = np.clip(mu, np.finfo(float).tiny, None)
    gammas = np.sqrt(mu)

    psi_p = D @ V                                          # equals K_- W_- up to scaling
    R_p_inv = (U_p * (1.0 / (nu * lam_p + 1.0))) @ U_p.T
    R_f_inv = (U_f * (1.0 / (nu * lam_f + 1.0))) @ U_f.T
    K_p = (U_p * lam_p) @ U_p.T
    K_f = (U_f * lam_f) @ U_f.T

    W_p = R_p_inv @ S_f @ psi_p / mu
    W_f = R_f_inv @ (K_p @ W_p) / gammas

    # Normalize (1/N) w^T K^2 w = 1 and fix the sign of each direction.
    scale_p = np.sqrt(np.mean((K_p @ W_p) ** 2, axis=0))
    scale_f = np.sqrt(np.mean((K_f @ W_f) ** 2, axis=0))
    W_p, W_f = W_p / scale_p, W_f / scale_f
    xi = K_p @ W_p
    sign = np.sign(xi[np.argmax(np.abs(xi), axis=0), np.arange(M)])
    return W_p * sign, W_f * sign, gammas


class KCCA:
    """Offline KCCA state observer.

    Parameters
    ----------
    sigma : float
        RBF kernel bandwidth, shared by the past and future views.
    nu : float
        LS-SVM regularization parameter.
    n_components : int
        Number of retained canonical directions M (dimension of the observed state).
    """

    def __init__(self, sigma, nu, n_components):
        self.sigma = sigma
        self.nu = nu
        self.n_components = n_components

    def fit(self, Zp, Zf):
        self.Zp_ = np.asarray(Zp, dtype=float)
        Kp_raw = rbf_kernel(self.Zp_, self.Zp_, self.sigma)
        Kf_raw = rbf_kernel(Zf, Zf, self.sigma)
        self.Kp_col_mean_ = Kp_raw.mean(axis=0)
        self.Kp_mean_ = Kp_raw.mean()
        Kp, Kf = center_gram(Kp_raw), center_gram(Kf_raw)

        lam_p, U_p = _psd_eig(Kp)
        lam_f, U_f = _psd_eig(Kf)
        self.W_p_, self.W_f_, self.gammas_ = solve_kcca(
            lam_p, U_p, lam_f, U_f, self.nu, self.n_components
        )
        self.xi_train_ = Kp @ self.W_p_
        psi_f = Kf @ self.W_f_
        self.correlations_ = np.array(
            [np.corrcoef(self.xi_train_[:, m], psi_f[:, m])[0, 1]
             for m in range(self.n_components)]
        )
        return self

    def transform(self, Zp):
        """Observed states xi_k for new past vectors z_-(k)."""
        K_new = rbf_kernel(np.asarray(Zp, dtype=float), self.Zp_, self.sigma)
        return center_cross(K_new, self.Kp_col_mean_, self.Kp_mean_) @ self.W_p_

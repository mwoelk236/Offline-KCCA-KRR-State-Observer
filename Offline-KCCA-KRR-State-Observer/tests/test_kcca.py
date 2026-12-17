"""Checks of the KCCA solver.

The reference solver is the 2N x 2N block generalized eigenvalue problem
solved with scipy.linalg.eig, as in the original development script.
Run with:  python -m pytest tests  (or python tests/test_kcca.py)
"""

import os
import sys

import numpy as np
import scipy.linalg as la

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kcca_observer import KCCA, delay_windows, simulate_zoh  # noqa: E402
from kcca_observer.kernels import rbf_kernel, center_gram  # noqa: E402
from kcca_observer.systems import verdult  # noqa: E402


def reference_block_solver(K_f, K_p, nu, M):
    """Block form A z = lambda B z, eigenvalues in +/- pairs, one taken per pair."""
    n = K_f.shape[0]
    I, Z0 = np.eye(n), np.zeros((n, n))
    A = np.block([[K_f, Z0], [Z0, K_p]])
    B = np.block([[Z0, nu * K_p + I], [nu * K_f + I, Z0]])
    lam, Z = la.eig(A, B)
    lam = np.real(lam)
    keep = np.isfinite(lam) & (lam > 0)
    order = np.argsort(lam[keep])[::-1][:M]
    Zk = np.real(Z[:, keep][:, order])
    return lam[keep][order], Zk[:n], Zk[n:]


def _data(T=300, d=2, seed=1):
    rng = np.random.default_rng(seed)
    u = rng.uniform(-0.5, 0.5, T)
    X = simulate_zoh(verdult, [0.0, 0.0], u, 0.05)
    u_s = (u - u.mean()) / u.std()
    y_s = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std()
    Zp, Zf, _ = delay_windows(u_s, y_s, d)
    return Zp, Zf


def test_matches_block_solver():
    Zp, Zf = _data()
    for sigma, nu in [(1.0, 0.1), (3.0, 10.0), (0.5, 1e3)]:
        M = 3
        model = KCCA(sigma, nu, M).fit(Zp, Zf)
        K_p = center_gram(rbf_kernel(Zp, Zp, sigma))
        K_f = center_gram(rbf_kernel(Zf, Zf, sigma))
        lam_ref, _, W_p_ref = reference_block_solver(K_f, K_p, nu, M)
        xi_ref = K_p @ W_p_ref
        assert np.allclose(model.gammas_, lam_ref, rtol=1e-6), (model.gammas_, lam_ref)
        for m in range(M):
            c = abs(np.corrcoef(model.xi_train_[:, m], xi_ref[:, m])[0, 1])
            assert c > 1 - 1e-6, (sigma, nu, m, c)


def test_transform_reproduces_training_variates():
    Zp, Zf = _data()
    model = KCCA(2.0, 1.0, 2).fit(Zp, Zf)
    assert np.allclose(model.transform(Zp), model.xi_train_, atol=1e-8)


def test_normalization():
    Zp, Zf = _data()
    model = KCCA(2.0, 1.0, 2).fit(Zp, Zf)
    assert np.allclose(np.mean(model.xi_train_**2, axis=0), 1.0)


if __name__ == "__main__":
    test_matches_block_solver()
    test_transform_reproduces_training_variates()
    test_normalization()
    print("All KCCA checks passed.")

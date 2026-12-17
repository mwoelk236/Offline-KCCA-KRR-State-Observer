"""Continuous-time extended Kalman filter, used as a model-based benchmark.

    dx_hat/dt = f(x_hat, u) + L (y - h(x_hat)),   L = P C^T R^{-1},
    dP/dt     = A P + P A^T + Q - P C^T R^{-1} C P,

with A = df/dx and C = dh/dx evaluated at x_hat. The sampled input and
measurement are held constant over each sampling interval.
"""

import numpy as np
from scipy.integrate import solve_ivp

from .data import as_2d


def continuous_ekf(f, h, A_fun, C_fun, u, y, dt, x0_hat, P0, Q, R, rtol=1e-8, atol=1e-10):
    """Run the EKF over a sampled record and return the estimates x_hat[k]."""
    u, y = as_2d(u), as_2d(y)
    T, nx = u.shape[0], len(x0_hat)
    R_inv = np.linalg.inv(np.atleast_2d(R))
    X_hat = np.empty((T, nx))
    X_hat[0] = x0_hat
    z = np.concatenate([np.asarray(x0_hat, float), np.asarray(P0, float).ravel()])

    for k in range(T - 1):
        uk = u[k] if u.shape[1] > 1 else u[k, 0]
        yk = y[k]

        def rhs(t, z):
            x, P = z[:nx], z[nx:].reshape(nx, nx)
            A, C = A_fun(x, uk), np.atleast_2d(C_fun(x))
            PCtRi = P @ C.T @ R_inv
            dx = f(x, uk) + PCtRi @ (yk - np.atleast_1d(h(x)))
            dP = A @ P + P @ A.T + Q - PCtRi @ C @ P
            return np.concatenate([dx, dP.ravel()])

        sol = solve_ivp(rhs, (0.0, dt), z, method="RK45", rtol=rtol, atol=atol)
        z = sol.y[:, -1]
        X_hat[k + 1] = z[:nx]
    return X_hat

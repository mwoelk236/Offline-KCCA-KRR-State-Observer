"""Simulation of continuous-time systems under a zero-order-hold input."""

import numpy as np
from scipy.integrate import solve_ivp

from .data import as_2d


def simulate_zoh(f, x0, u, dt, rtol=1e-9, atol=1e-11):
    """Integrate dx/dt = f(x, u) with u held constant over each sampling interval.

    Uses the explicit Runge-Kutta (4)5 method (Dormand-Prince), as MATLAB's ode45.

    Parameters
    ----------
    f : callable f(x, u) -> dx/dt
    x0 : initial state
    u : input sequence of shape (T,) or (T, nu); u[k] acts on [k dt, (k+1) dt)
    dt : sampling time

    Returns
    -------
    X : (T, nx) array with X[k] = x(k dt)
    """
    u = as_2d(u)
    T = u.shape[0]
    X = np.empty((T, len(x0)))
    X[0] = x0
    for k in range(T - 1):
        uk = u[k] if u.shape[1] > 1 else u[k, 0]
        sol = solve_ivp(lambda t, x: f(x, uk), (0.0, dt), X[k],
                        method="RK45", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"Integration failed at step {k}: {sol.message}")
        X[k + 1] = sol.y[:, -1]
    return X

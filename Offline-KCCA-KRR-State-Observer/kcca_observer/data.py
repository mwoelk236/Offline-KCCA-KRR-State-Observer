"""Data handling: delay (Hankel) windows, chronological splits, scaling."""

import numpy as np


def as_2d(a):
    """Return a float array of shape (T, n) for a signal of shape (T,) or (T, n)."""
    a = np.asarray(a, dtype=float)
    return a.reshape(-1, 1) if a.ndim == 1 else a


def delay_windows(u, y, d):
    """Build past and future input-output vectors with horizon d, Eq. (21) of the paper.

    For each time index k = d, ..., T-d-1

        z_-(k) = col(u_{k-d}, ..., u_{k-1}, y_{k-d+1}, ..., y_k)
        z_+(k) = col(u_k, ..., u_{k+d-1}, y_{k+1}, ..., y_{k+d})

    The canonical variates of z_-(k) are the observed state at time k.

    Returns
    -------
    Zp, Zf : arrays of shape (n, d*(nu+ny))
    k : array of shape (n,), time index of each row
    """
    u, y = as_2d(u), as_2d(y)
    T = u.shape[0]
    n = T - 2 * d
    if n <= 0:
        raise ValueError(f"Signal of length {T} is too short for horizon d={d}.")
    k = np.arange(d, d + n)
    lags = np.arange(d)[None, :]
    iu_p, iy_p = k[:, None] - d + lags, k[:, None] - d + 1 + lags
    iu_f, iy_f = k[:, None] + lags, k[:, None] + 1 + lags
    Zp = np.hstack([u[iu_p].reshape(n, -1), y[iy_p].reshape(n, -1)])
    Zf = np.hstack([u[iu_f].reshape(n, -1), y[iy_f].reshape(n, -1)])
    return Zp, Zf, k


def chronological_split(T, ratios=(0.7, 0.15, 0.15)):
    """Split range(T) into contiguous train, validation and test slices."""
    if not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must sum to one.")
    n_tr = int(ratios[0] * T)
    n_va = int(ratios[1] * T)
    return slice(0, n_tr), slice(n_tr, n_tr + n_va), slice(n_tr + n_va, T)


class Standardizer:
    """Zero-mean, unit-variance scaling fitted on the training segment only."""

    def fit(self, a):
        a = as_2d(a)
        self.mean_ = a.mean(axis=0)
        self.std_ = a.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, a):
        return (as_2d(a) - self.mean_) / self.std_

    def inverse_transform(self, a):
        return as_2d(a) * self.std_ + self.mean_


def rmse(a, b):
    """Root mean squared error per column."""
    a, b = as_2d(a), as_2d(b)
    return np.sqrt(np.mean((a - b) ** 2, axis=0))

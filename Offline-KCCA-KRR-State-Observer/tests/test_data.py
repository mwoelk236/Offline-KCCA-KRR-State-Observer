"""Checks of the delay windows against Eq. (21) of the paper."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from kcca_observer import delay_windows  # noqa: E402


def test_window_indices():
    T, d = 12, 3
    u = np.arange(T, dtype=float)          # u_k = k
    y = 100.0 + np.arange(T)               # y_k = 100 + k
    Zp, Zf, k = delay_windows(u, y, d)
    assert len(k) == T - 2 * d and k[0] == d and k[-1] == T - d - 1
    for row, kk in enumerate(k):
        assert np.array_equal(Zp[row, :d], np.arange(kk - d, kk))               # u_{k-d..k-1}
        assert np.array_equal(Zp[row, d:], 100 + np.arange(kk - d + 1, kk + 1))  # y_{k-d+1..k}
        assert np.array_equal(Zf[row, :d], np.arange(kk, kk + d))               # u_{k..k+d-1}
        assert np.array_equal(Zf[row, d:], 100 + np.arange(kk + 1, kk + d + 1))  # y_{k+1..k+d}


if __name__ == "__main__":
    test_window_indices()
    print("Delay-window checks passed.")

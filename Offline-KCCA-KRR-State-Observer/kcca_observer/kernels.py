"""Kernel functions and kernel-matrix centering."""

import numpy as np
from scipy.spatial.distance import cdist


def rbf_kernel(A, B, sigma):
    """Gaussian kernel exp(-||a - b||^2 / (2 sigma^2))."""
    return np.exp(-cdist(A, B, "sqeuclidean") / (2.0 * sigma**2))


def laplacian_kernel(A, B, gamma):
    """Laplacian kernel exp(-gamma ||a - b||_1)."""
    return np.exp(-gamma * cdist(A, B, "cityblock"))


def center_gram(K):
    """Center a training Gram matrix in feature space."""
    return K - K.mean(axis=0)[None, :] - K.mean(axis=1)[:, None] + K.mean()


def center_cross(K_new, train_col_mean, train_mean):
    """Center a cross-kernel K(Z_new, Z_train) with the training statistics.

    train_col_mean and train_mean are the column means and the overall mean of
    the uncentered training Gram matrix.
    """
    return K_new - train_col_mean[None, :] - K_new.mean(axis=1)[:, None] + train_mean

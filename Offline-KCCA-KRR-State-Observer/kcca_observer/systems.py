"""Case-study systems of Woelk and Tang (Can. J. Chem. Eng., 2025)."""

import numpy as np


def verdult(x, u):
    """Case study 1 (Verdult et al.), output y = x1."""
    x1, x2 = x
    dx1 = x2 - 0.1 * (5 * x1 - 4 * x1**3 + x1**5) * np.cos(x1) - 0.5 * u * np.cos(x1)
    dx2 = -65 * x1 + 50 * x1**3 - 15 * x1**5 - x2 - 100 * u
    return np.array([dx1, dx2])


def sastry(x, v):
    """Case study 2 (Sastry, Example 9.2) with additive disturbances.

    v = u for the nominal system, or v = (u, d1, d2) for the disturbed system
    of Eq. (45). The output is y = x1.
    """
    u, d1, d2 = (v, 0.0, 0.0) if np.ndim(v) == 0 else v
    x1, x2 = x
    return np.array([x2 + d1, -x2 - x1**3 - x1 + u + d2])


CSTR_U_EQ = 1.048


def cstr(x, u):
    """Case study 3: exothermic CSTR in dimensionless form, output y = x2.

    x1 is the dimensionless concentration, x2 the dimensionless temperature
    and u the dimensionless heat transfer rate. At u = 1.048 the system has
    three equilibria; the middle one is (0.5088, 1.0777).
    """
    x1, x2 = x
    r = np.exp(37.7 * (1.0 - 1.0 / x2))
    return np.array([1.0 - x1 - 0.0637 * x1 * r,
                     1.0 - x2 + 0.0106 * x1 * r + 0.1356 * (u - x2)])


def sastry_jacobian(x, u):
    """df/dx of the nominal case study 2 system, Eq. (49)."""
    return np.array([[0.0, 1.0], [-3.0 * x[0] ** 2 - 1.0, -1.0]])

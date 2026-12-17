"""End-to-end offline KCCA-KRR observer: split, scale, tune, fit, evaluate."""

import numpy as np

from .data import as_2d, delay_windows, chronological_split, Standardizer, rmse
from .kcca import KCCA
from .krr import KRR
from .tuning import grid_search_observer, grid_search_krr

SPLITS = ("train", "val", "test")


def prepare_data(u, y, x, d, ratios=(0.7, 0.15, 0.15)):
    """Split the record into contiguous segments and build delay windows in each.

    Windows never cross a segment boundary, so no validation or test sample
    enters the training Gram matrices. Scaling statistics come from the
    training segment only.
    """
    u, y, x = as_2d(u), as_2d(y), as_2d(x)
    segments = dict(zip(SPLITS, chronological_split(u.shape[0], ratios)))
    tr = segments["train"]
    scalers = {"u": Standardizer().fit(u[tr]), "y": Standardizer().fit(y[tr]),
               "x": Standardizer().fit(x[tr])}
    us, ys, xs = (scalers[n].transform(a) for n, a in (("u", u), ("y", y), ("x", x)))

    data = {}
    t_all = np.arange(u.shape[0])
    for name, sl in segments.items():
        Zp, Zf, k = delay_windows(us[sl], ys[sl], d)
        data[name] = {"Zp": Zp, "Zf": Zf, "U": us[sl][k], "Y1": ys[sl][k + 1],
                      "X": xs[sl][k], "k": t_all[sl][k]}
    return data, scalers


def run_offline_observer(u, y, x, d, n_components, grid, grid_x=None,
                         ratios=(0.7, 0.15, 0.15), verbose=True):
    """Tune, fit and evaluate the offline KCCA-KRR observer on one record.

    The true states x are used only for the a-posteriori diagnostic that
    regresses x_k on the observed state xi_k; they play no role in the observer.

    Parameters
    ----------
    u, y, x : input, output and state records, shape (T,) or (T, n)
    d : horizon of the past and future windows
    n_components : number of canonical directions M
    grid : dict with arrays sigma, nu, gamma, alpha for the observer
    grid_x : dict with arrays gamma, alpha for the state diagnostic (defaults to grid)

    Returns
    -------
    dict with the fitted models, hyperparameters, observed states, predictions
    (original units) and RMSE values. NRMSE is the RMSE divided by the standard
    deviation of the signal over the whole record.
    """
    grid_x = grid_x or {"gamma": grid["gamma"], "alpha": grid["alpha"]}
    data, sc = prepare_data(u, y, x, d, ratios)
    tr, va = data["train"], data["val"]

    if verbose:
        print(f"Grid search on {len(tr['k'])} training and {len(va['k'])} validation samples")
    best, table = grid_search_observer(tr, va, n_components, grid["sigma"], grid["nu"],
                                       grid["gamma"], grid["alpha"], verbose)

    kcca = KCCA(best["sigma"], best["nu"], n_components).fit(tr["Zp"], tr["Zf"])
    xi = {"train": kcca.xi_train_, "val": kcca.transform(va["Zp"]),
          "test": kcca.transform(data["test"]["Zp"])}

    krr_y = KRR(best["gamma"], best["alpha"]).fit(np.hstack([xi["train"], tr["U"]]), tr["Y1"])

    best_x, _ = grid_search_krr(xi["train"], tr["X"], xi["val"], va["X"],
                                grid_x["gamma"], grid_x["alpha"])
    krr_x = KRR(best_x["gamma"], best_x["alpha"]).fit(xi["train"], tr["X"])

    x_std = as_2d(x).std(axis=0)
    y_std = as_2d(y).std(axis=0)
    out = {"kcca": kcca, "krr_y": krr_y, "krr_x": krr_x, "hyperparameters": best,
           "hyperparameters_x": best_x, "grid_table": table, "xi": xi, "k": {},
           "y_true": {}, "y_pred": {}, "x_true": {}, "x_pred": {}, "rmse": {}}
    for name in SPLITS:
        D = data[name]
        y_pred = sc["y"].inverse_transform(krr_y.predict(np.hstack([xi[name], D["U"]])))
        x_pred = sc["x"].inverse_transform(krr_x.predict(xi[name]))
        y_true = sc["y"].inverse_transform(D["Y1"])
        x_true = sc["x"].inverse_transform(D["X"])
        out["k"][name] = D["k"]
        out["y_true"][name], out["y_pred"][name] = y_true, y_pred
        out["x_true"][name], out["x_pred"][name] = x_true, x_pred
        out["rmse"][name] = {
            "y_next": rmse(y_true, y_pred).tolist(),
            "y_next_nrmse": (rmse(y_true, y_pred) / y_std).tolist(),
            "x": rmse(x_true, x_pred).tolist(),
            "x_nrmse": (rmse(x_true, x_pred) / x_std).tolist(),
        }
    return out

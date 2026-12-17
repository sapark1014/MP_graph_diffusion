from concurrent.futures import ProcessPoolExecutor

import numpy as np

from functions.graph_diffusion import held_out_probabilities

NU0_GRID = np.round(np.arange(0.20, 10.20 + 1e-9, 0.05), 2)


def _round_2sig(x, up):
    e = 10.0 ** (np.floor(np.log10(x)) - 1)
    return round((np.ceil(x / e - 1e-9) if up else np.floor(x / e + 1e-9)) * e, 10)


def k_grid(D_ref, n=81, g_low=0.8, g_high=1e-7):
    """K grid from the attraction g at the median distance m between reference points.

    At the smallest K, g(m) = g_low (nearly all references attract each other);
    at the largest K, g(m) = g_high (only the closest ones do).
    The ends are rounded outward to two significant digits.
    """
    m = np.median(D_ref[~np.eye(len(D_ref), dtype=bool)])
    lo = np.log(1 + np.sqrt(1 / g_low - 1)) / m
    hi = np.log(1 + np.sqrt(1 / g_high - 1)) / m
    return np.round(np.linspace(_round_2sig(lo, up=False), _round_2sig(hi, up=True), n), 10)


def fidelity_stability(phi, y):
    """phi: held-out class probabilities (..., n, C). Returns fidelity F and stability T."""
    y = np.asarray(y, dtype=int)
    p = phi[..., np.arange(len(y)), y]
    F = np.mean([p[..., y == k].mean(-1) for k in np.unique(y)], axis=0)
    T = 1.0 / (1.0 + p.std(-1) / p.mean(-1))
    return F, T


def _minmax(v):
    v = np.asarray(v, dtype=float)
    r = v.max(-1, keepdims=True) - v.min(-1, keepdims=True)
    return np.where(r > 1e-12, (v - v.min(-1, keepdims=True)) / np.where(r > 1e-12, r, 1.0), 0.5)


def two_stage(Ks, nu0s, F, T):
    """Two-stage selection of (K, nu0) from F and T on the grid, shape (len(Ks), len(nu0s)).

    Stage 1: for each K, normalize F and T over nu0; nu0*(K) = argmax min(F~, T~).
    Stage 2: along (K, nu0*(K)), normalize F and T over K; K* = argmax min(F^, T^).
    """
    Ks, nu0s = np.asarray(Ks), np.asarray(nu0s)
    J1 = np.minimum(_minmax(F), _minmax(T))
    j = J1.argmax(1)
    rows = np.arange(len(Ks))
    F_hat, T_hat = _minmax(F[rows, j]), _minmax(T[rows, j])
    J2 = np.minimum(F_hat, T_hat)
    iK = int(J2.argmax())
    return {"K": float(Ks[iK]), "nu0": float(nu0s[j[iK]]), "J1": J1, "nu0_path": nu0s[j],
            "F_hat": F_hat, "T_hat": T_hat, "J2": J2}


def _grid_row(D_ref, y, K, nu0s):
    return fidelity_stability(held_out_probabilities(D_ref, y, K, nu0s), y)


def select_parameters(D_ref, y, Ks=None, nu0s=NU0_GRID, workers=1):
    """Leave-one-out F and T on the (K, nu0) grid, then the two-stage selection."""
    Ks = k_grid(D_ref) if Ks is None else np.asarray(Ks)
    n = len(Ks)
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            rows = list(ex.map(_grid_row, [D_ref] * n, [y] * n, Ks, [nu0s] * n))
    else:
        rows = [_grid_row(D_ref, y, K, nu0s) for K in Ks]
    F = np.array([r[0] for r in rows])
    T = np.array([r[1] for r in rows])
    sel = two_stage(Ks, nu0s, F, T)
    sel.update(Ks=Ks, nu0s=np.asarray(nu0s), F=F, T=T)
    return sel

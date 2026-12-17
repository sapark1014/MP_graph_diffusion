import numpy as np


def attraction(d, K):
    """g(d) = 1 / (1 + (exp(K d) - 1)^2)"""
    with np.errstate(over="ignore"):
        return 1.0 / (1.0 + (np.exp(K * d) - 1.0) ** 2)


def class_probabilities(D, y, K, nu0, n_classes=None):
    """Stationary solution of the graph diffusion classifier.

    D : (n + m, n + m) distances, the n reference points first, then the m points to classify.
    y : (n,) classes of the reference points, 0, ..., C - 1.
    Returns phi, (n + m, C): class probabilities of all points.
    """
    y = np.asarray(y, dtype=int)
    n = len(y)
    C = n_classes or y.max() + 1
    W = attraction(D[:, :n], K) / np.bincount(y, minlength=C)[y]
    W[np.arange(n), np.arange(n)] = 0.0
    s = W.sum(1)

    A = np.diag(s[:n] + 1.0 / nu0) - W[:n]
    phi_ref = np.linalg.solve(A, np.eye(C)[y] / nu0)
    phi_new = W[n:] @ phi_ref / s[n:, None]
    return np.vstack([phi_ref, phi_new])


def held_out_probabilities(D, y, K, nu0s, n_classes=None):
    """Class probabilities of each reference point i when it is held out (leave-one-out).

    Point i is removed from the reference set and classified with the other references,
    for every nu0 in nu0s. Returns (len(nu0s), n, C).

    Without i, the references solve (I + nu0 L) phi = E, where L = S - G N^-1,
    G = attraction matrix, N = diag(class size of each column), S = diag(row sums of G N^-1).
    Q = N^-1/2 (L N) N^-1/2 is symmetric, so one eigendecomposition Q = U diag(lam) U^T gives
    phi = N^1/2 U diag(1 / (1 + nu0 lam)) U^T N^-1/2 E for all nu0 at once.
    """
    y = np.asarray(y, dtype=int)
    n = len(y)
    C = n_classes or y.max() + 1
    nu0s = np.asarray(nu0s, dtype=float)
    G_all = attraction(D, K)
    np.fill_diagonal(G_all, 0.0)

    out = np.empty((len(nu0s), n, C))
    for i in range(n):
        keep = np.r_[0:i, i + 1:n]
        yk = y[keep]
        nc = np.bincount(yk, minlength=C).astype(float)[yk]
        G = G_all[np.ix_(keep, keep)]
        r = np.sqrt(nc)
        Q = -G / np.outer(r, r)
        Q[np.diag_indices_from(Q)] += (G / nc).sum(1)
        lam, U = np.linalg.eigh(Q)

        w = G_all[i, keep] / nc
        if w.sum() == 0:
            out[:, i] = 1.0 / C
            continue
        h = (w / w.sum() * r) @ U
        B = U.T @ (np.eye(C)[yk] / r[:, None])
        out[:, i] = (1.0 / (1.0 + np.outer(nu0s, lam))) @ (h[:, None] * B)
    return out

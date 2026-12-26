"""From the predicted label density to the list of heights with the highest
expected F1 score of the tree."""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy.special import ndtr


def hit_mass(dens, dz=0.01, tol=0.05, soft=0.006):
    """Expected number of labels within +-tol of every bin centre."""
    h = int(np.ceil((tol + 4 * soft) / dz))
    d = np.arange(-h, h + 1) * dz
    k = ndtr((tol - d) / soft) - ndtr((-tol - d) / soft)
    return np.convolve(dens, k, mode="same")


@njit(cache=True)
def _dp(W, C, cost, mu, nb, mind):
    """Best subset of bins. C is the cumulative density, nb the tolerance in bins."""
    n = len(W)
    V = np.full(n, -1e18)
    B = np.full(n, -1, np.int64)
    pm = np.full(n + 1, 0.0)  # best value over all choices up to i-1, 0 = nothing chosen
    pa = np.full(n + 1, -1, np.int64)
    for i in range(n):
        own = W[i] - mu * cost[i]
        far = i - 2 * nb
        v, b = 0.0, -1
        if far >= 0:
            v, b = pm[far + 1], pa[far + 1]
        for j in range(max(0, far + 1), i - mind + 1):
            ov = C[min(j + nb + 1, n)] - C[max(i - nb, 0)]
            u = V[j] - max(ov, 0.0)
            if u > v:
                v, b = u, j
        V[i], B[i] = own + v, b
        if V[i] > pm[i]:
            pm[i + 1], pa[i + 1] = V[i], i
        else:
            pm[i + 1], pa[i + 1] = pm[i], pa[i]
    out = []
    k = pa[n]
    while k >= 0:
        out.append(k)
        k = B[k]
    return np.array(out[::-1], np.int64)


def decode(z, dens, below=None, dz=0.01, gain=1.0, power=1.0, mu_scale=1.0, mind=0.05, tol=0.05, soft=0.006, return_f=False):
    """z: bin centres; dens: probability of a label per bin (given that the height is
    inside the labelled range); below: probability that the height is not above the
    highest label. Maximises 2 E[TP] / (E[N_pred] + E[N_ref]) (Dinkelbach)."""
    d = np.clip(gain * dens**power, 0, 1)
    q = np.ones_like(d) if below is None else np.clip(below, 0.02, 1)
    W = np.minimum(hit_mass(d, dz, tol, soft), 1.0) * q
    C = np.concatenate([[0.0], np.cumsum(d * q)])
    nref = max((d * q).sum(), 1.0)
    nb = int(round(tol / dz))
    F = 0.5
    for _ in range(12):
        s = _dp(W, C, q, 0.5 * F * mu_scale, nb, max(int(round(mind / dz)), 1))
        tp, last = 0.0, -(10**6)
        for i in s:
            ov = max(C[min(last + nb + 1, len(d))] - C[max(i - nb, 0)], 0.0) if i - last < 2 * nb else 0.0
            tp += max(W[i] - ov, 0.0)
            last = i
        F2 = 2 * tp / (q[s].sum() + nref) if len(s) else 0.0
        if abs(F2 - F) < 1e-5:
            break
        F = max(F2, 0.02)
    # position inside the bin window: centre of mass of the density near the choice
    zz = []
    for i in s:
        a, b = max(i - 4, 0), min(i + 5, len(d))
        w = d[a:b] + 1e-9
        c = (w * z[a:b]).sum() / w.sum()
        zz.append(z[i] + np.clip(c - z[i], -0.01, 0.01))
    zz = np.array(zz)
    return (zz, F) if return_f else zz

"""Constant height shifts between the labels of a tree and its cloud.

Relative to the whorls that are visible in the cloud all labels of a Norwegian
tree are shifted by one constant of several centimetres, more than the tolerance
of the score. The shift of every training tree is estimated by maximum likelihood
from the density that networks predict for its cloud without having seen its
labels; the prior over the shifts is estimated together with them (EM)."""
from __future__ import annotations

import numpy as np

GRID = np.arange(-0.30, 0.4001, 0.01)


def _smooth(p, s):
    k = np.exp(-0.5 * (np.arange(-int(4 * s), int(4 * s) + 1) / s) ** 2)
    return np.convolve(p, k / k.sum(), "same")


def loglik(z, p, labels, eps=0.45, sm=1.5):
    """Log likelihood of every shift on GRID."""
    q = _smooth(p, max(int(round(sm)), 1))
    k = (z > labels[0]) & (z < labels[-1])
    q = q / max(q[k].mean(), 1e-9)
    # local normalisation: the visibility of whorls changes with height
    loc = _smooth(q, 60) + 0.1
    q = np.minimum(q / loc, 6.0)
    L = np.zeros(len(GRID))
    for l in labels:
        L += np.log(eps + (1 - eps) * np.interp(l + GRID, z, q))
    return L


def fit_shifts(L, it=60, temper=0.7):
    """L: (trees, shifts) log likelihoods. Returns posterior mean, sd, prior mean, sd."""
    mu, sd = 0.05, 0.08
    for _ in range(it):
        lp = temper * L - 0.5 * ((GRID - mu) / sd) ** 2
        w = np.exp(lp - lp.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        m = (w * GRID).sum(1)
        v = (w * (GRID - m[:, None]) ** 2).sum(1)
        mu, sd = m.mean(), max(np.sqrt(np.mean(v + (m - m.mean()) ** 2)), 0.01)
    return m, np.sqrt(v), mu, sd, w


def gross_offsets(out, whorls, trees, smallest=0.10, gain=8.0):
    """Label files whose heights are wrong by a large constant (version 2.0 of the
    data corrected many such files, two seem to be left). out: tree -> averaged outputs
    of networks that did not see the tree. A tree is listed only if the shifted labels
    are far more likely (difference of the log likelihoods above gain)."""
    grid = np.round(np.arange(-1.2, 1.2001, 0.01), 2)
    found = {}
    for t in trees:
        r = out[t]
        q = _smooth(r[1], 1.5)
        l = np.sort(whorls[t])
        L = np.array([np.log(0.003 + np.interp(l + s, r[0], q)).sum() for s in grid])
        k = int(L.argmax())
        if abs(grid[k]) >= smallest and L[k] - L[np.abs(grid).argmin()] > gain:
            found[t] = float(grid[k])
    return found

"""Weights of the consensus path, found by random search on training trees."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .ransac import best_path
from .scoring import eval_heights

START = np.array([0.45, 0.45, 0.10, 0.05, 0.02, 0.045, 4.5, 0.07])  # see ransac._viterbi
START_SMOOTH = 6.0


def path_curves(c, key, frame, w, sg):
    """Diameter from one candidate set on its own height grid: raw, smoothed, and the path."""
    p = best_path(c["h"], c[key].astype(float), frame["z"], frame["R"], w)
    return 2 * p[:, 2], 2 * gaussian_filter1d(p[:, 2], sg, mode="nearest"), p


def tune(cands, frames, stems, trees, key, n_iter=1500, seed=0):
    """cands, frames: dicts tree -> arrays; stems: tree -> (z, d)."""
    D = []
    for t in trees:
        z, d = stems[t]
        e = eval_heights(z[0], z[-1])
        D.append((cands[t]["h"], cands[t][key].astype(float), frames[t]["z"], frames[t]["R"], e, np.interp(e, z, d)))

    def cost(w, sg):
        s, n = 0.0, 0
        for h, A, zk, R, e, r in D:
            q = 2 * gaussian_filter1d(best_path(h, A, zk, R, w)[:, 2], sg, mode="nearest")
            x = np.interp(e, h, q) - r
            s, n = s + np.sum(x**2), n + len(x)
        return np.sqrt(s / n)

    rng = np.random.default_rng(seed)
    w, sg = START.copy(), START_SMOOTH
    b = cost(w, sg)
    for _ in range(n_iter):
        c = w * np.exp(rng.normal(0, 0.45, 8) * (rng.random(8) < 0.35))
        c[7] = w[7] + (rng.random() < 0.3) * rng.normal(0, 0.15)
        g = sg * np.exp(rng.normal(0, 0.3) * (rng.random() < 0.3))
        v = cost(c, g)
        if v < b:
            w, sg, b = c, g, v
    return w, sg, b

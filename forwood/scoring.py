"""Re-implementation of the FOR-wood scorer from its public description.

Whorls: one-to-one matching inside +-5 cm that first maximises the number of
pairs and then minimises the total height error; predictions more than 5 cm
above the highest reference whorl are ignored; F1 is averaged over the trees of
a source; Skill = (F1 - F1_comb) / (1 - F1_comb); the final Skill is the mean of
the three sources.

Stem: diameters are compared at 0.6, 1.3, 2, 3, 4, ... m inside the height range
of the reference profile; outside the submitted range the prediction is 0.
"""
from __future__ import annotations

import numpy as np
from numba import njit

TOL = 0.05
EPS = 1e-9


def source_of(tree_id: str) -> str:
    t = str(tree_id)
    if t.isdigit():
        return "FI"
    if t.startswith("plot"):
        return "NO"
    return "SE"


@njit(cache=True)
def _match(p, r, tol):
    """Largest non-crossing matching of two sorted arrays, ties broken by the
    smallest total error. For points on a line an optimal matching without
    crossings always exists, so this is the exact optimum."""
    n, m = len(p), len(r)
    cnt = np.zeros((n + 1, m + 1), np.int32)
    err = np.zeros((n + 1, m + 1), np.float64)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            c, e = cnt[i - 1, j], err[i - 1, j]
            if cnt[i, j - 1] > c or (cnt[i, j - 1] == c and err[i, j - 1] < e):
                c, e = cnt[i, j - 1], err[i, j - 1]
            d = abs(p[i - 1] - r[j - 1])
            if d <= tol:
                c2, e2 = cnt[i - 1, j - 1] + 1, err[i - 1, j - 1] + d
                if c2 > c or (c2 == c and e2 < e):
                    c, e = c2, e2
            cnt[i, j], err[i, j] = c, e
    return cnt[n, m], err[n, m]


def whorl_tree(pred, ref, tol=TOL):
    """Return tp, number of counted predictions, number of references, error sum."""
    r = np.sort(np.asarray(ref, float))
    p = np.sort(np.asarray(pred, float))
    p = p[p <= r[-1] + tol + EPS]
    if len(p) == 0:
        return 0, 0, len(r), 0.0
    tp, e = _match(p, r, tol + EPS)
    return int(tp), len(p), len(r), float(e)


def f1_tree(pred, ref, tol=TOL):
    tp, n, m, _ = whorl_tree(pred, ref, tol)
    return 2.0 * tp / (n + m) if n + m else 0.0


def comb(start, spacing, top):
    return np.arange(start, top + 1e-6, spacing)


def tune_comb(refs, spacings=None, starts=None):
    """refs: list of reference height arrays of one source."""
    if spacings is None:
        spacings = np.round(np.arange(0.08, 0.80001, 0.005), 4)
    if starts is None:
        starts = np.round(np.arange(0.0, 12.0001, 0.05), 4)
    best = (-1.0, None, None)
    for sp in spacings:
        for st in starts:
            f = np.mean([f1_tree(comb(st, sp, r.max() + 0.2), r) for r in refs])
            if f > best[0] + 1e-12:
                best = (f, float(st), float(sp))
    return best


def whorl_scores(pred, ref, comb_f1):
    """pred, ref: dict tree -> heights. comb_f1: dict source -> F1 of the comb."""
    rows = {}
    for t, r in ref.items():
        tp, n, m, e = whorl_tree(pred.get(t, []), r)
        rows[t] = (2 * tp / (n + m), tp / n if n else 0.0, tp / m, e / tp if tp else np.nan)
    out = {}
    for s in ("FI", "NO", "SE"):
        ts = [t for t in ref if source_of(t) == s]
        if not ts:
            continue
        f = float(np.mean([rows[t][0] for t in ts]))
        out["F1_" + s] = f
        out["Skill_" + s] = (f - comb_f1[s]) / (1 - comb_f1[s])
    sk = [out[k] for k in out if k.startswith("Skill_")]
    out["Skill"] = float(np.mean(sk))
    a = np.array([rows[t] for t in ref])
    out["Precision"], out["Recall"] = float(a[:, 1].mean()), float(a[:, 2].mean())
    out["MAE"] = float(np.nanmean(a[:, 3]))
    return out, rows


def eval_heights(zmin, zmax):
    g = np.concatenate([[0.6, 1.3], np.arange(2, 80, 1.0)])
    return g[(g >= zmin - EPS) & (g <= zmax + EPS)]


def stem_tree(pz, pd, rz, rd):
    """Errors (prediction - reference) at the evaluation heights of one tree."""
    o = np.argsort(rz)
    rz, rd = np.asarray(rz, float)[o], np.asarray(rd, float)[o]
    h = eval_heights(rz[0], rz[-1])
    ref = np.interp(h, rz, rd)
    if len(pz) == 0:
        return h, -ref, ref
    o = np.argsort(pz)
    pz, pd = np.asarray(pz, float)[o], np.asarray(pd, float)[o]
    est = np.interp(h, pz, pd, left=0.0, right=0.0)
    return h, est - ref, ref


def stem_scores(pred, ref):
    """pred, ref: dict tree -> (z, d)."""
    err, src = [], []
    for t, (rz, rd) in ref.items():
        pz, pd = pred.get(t, ([], []))
        _, e, _ = stem_tree(pz, pd, rz, rd)
        err.append(e)
        src += [source_of(t)] * len(e)
    err, src = np.concatenate(err), np.array(src)
    out = {"RMSE": float(np.sqrt(np.mean(err**2))), "Bias": float(err.mean()), "n": len(err)}
    for s in ("FI", "NO", "SE"):
        k = src == s
        if k.any():
            out["RMSE_" + s] = float(np.sqrt(np.mean(err[k] ** 2)))
            out["Bias_" + s] = float(err[k].mean())
    return out

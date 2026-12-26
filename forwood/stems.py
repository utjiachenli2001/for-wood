"""Diameter profiles: a learned correction of the geometric estimates for the
terrestrial scans, and a size-and-shape model for the sparse airborne scans."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .pathtune import path_curves
from .scoring import eval_heights, source_of


def _on(h, x, v, sg=0.0):
    return np.interp(h, x, gaussian_filter1d(v, sg, mode="nearest") if sg else v)


def tls_features(tree, feat, cand, frame, weights):
    """weights: candidate set -> (w, smoothing). Returns heights, matrix, names, base."""
    names = [str(x) for x in feat["names"]]
    h, F = feat["h"], feat["F"]
    col = lambda n: F[:, names.index(n)]
    cols, nm = [F], list(names)
    add = lambda n, v: (cols.append(np.asarray(v, float)[:, None]), nm.append(n))
    est = {k: col(k) for k in ("D_axis", "D_merged", "D_track", "D_circ_5", "D_circ_12", "D_circ_30", "D_sec_12", "D_sec25_12")}
    x = cand["h"]
    for k, (w, sg) in weights.items():
        raw, smo, p = path_curves(cand, k, frame, w, sg)
        est[f"D_{k}"], est[f"D_{k}s"], est[f"D_{k}m"] = _on(h, x, raw), _on(h, x, smo), _on(h, x, raw, 2.0)
        for j, n in ((3, "sup"), (4, "cov"), (5, "gap"), (6, "ins")):
            add(f"{k}_{n}", _on(h, x, p[:, j], 2.0))
        add(f"{k}_off", np.hypot(_on(h, x, p[:, 0]), _on(h, x, p[:, 1])))
        add(f"{k}_rough", np.sqrt(np.maximum(_on(h, x, (raw - gaussian_filter1d(raw, 6.0, mode="nearest")) ** 2, 4.0), 0)))
        add(f"{k}_move", _on(h, x, np.hypot(np.gradient(p[:, 0]), np.gradient(p[:, 1])), 3.0))
    for k in ("p6", "p10", "p6l"):
        p = cand[k]  # cx, cy, R, support
        d = 2 * p[:, 2]
        est[f"D_{k}"], est[f"D_{k}m"], est[f"D_{k}s"] = _on(h, x, d), _on(h, x, d, 2.0), _on(h, x, d, 6.0)
        add(f"{k}_sup", _on(h, x, p[:, 3], 2.0))
        add(f"{k}_off", np.hypot(_on(h, x, p[:, 0]), _on(h, x, p[:, 1])))
        add(f"{k}_rough", np.sqrt(np.maximum(_on(h, x, (d - gaussian_filter1d(d, 6.0, mode="nearest")) ** 2, 4.0), 0)))
    keys = list(weights)
    base = np.mean([est[f"D_{k}s"] for k in keys], 0)
    med = np.median([est["D_merged"], est["D_axis"], base], 0)
    add("d_med", med - base)
    for k, v in est.items():
        add("d_" + k, v - base)
    for k in ("D_merged", "D_axis", "D_p6m", "D_p6lm"):
        v = est[k] - base
        for q in (-3.0, -1.5, 1.5, 3.0):
            add(f"d_{k}@{q}", np.interp(h + q, h, v) - v)
        add(f"mean_{k}", np.full(len(h), v[h > 0.3 * h[-1]].mean()))
    for q in (-2.0, -1.0, 1.0, 2.0):
        add(f"slope@{q}", np.interp(h + q, h, base) - base)
    add("base", base)
    add("base_rel", base / max(np.interp(1.3, h, base), 0.03))
    add("src", np.full(len(h), {"FI": 0, "NO": 1, "SE": 2}[source_of(tree)]))
    return h, np.concatenate(cols, 1), nm, base


def training_rows(h, F, base, z, d):
    """Rows at the heights that the evaluation uses."""
    ev = eval_heights(z[0], z[-1])
    k = np.isin(np.round(h, 3), np.round(ev, 3))
    return F[k], np.interp(h[k], z, d) - base[k], k


LGB = dict(n_estimators=500, learning_rate=0.025, num_leaves=8, min_child_samples=15, subsample=0.7, subsample_freq=1, colsample_bytree=0.3, reg_lambda=3.0, verbose=-1)


def fit_lgb(X, y, seeds=5, n_jobs=2, **kw):
    import lightgbm as lgb

    return [lgb.LGBMRegressor(random_state=s, n_jobs=n_jobs, **{**LGB, **kw}).fit(X, y) for s in range(seeds)]


# ---------------------------------------------------------------- airborne scans
GRID = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])  # relative height


def sparse_descriptors(P, frame):
    """Logarithms of: diameter at breast height from the fit of the whole stem, height,
    crown radius between 50 and 90 % of the height, number of points."""
    z = P[:, 2]
    H = float(frame["H"])  # highest point above the lowest stem points
    q = z / H
    r = np.hypot(P[:, 0] - np.interp(z, frame["z"], frame["c0"][:, 0]), P[:, 1] - np.interp(z, frame["z"], frame["c0"][:, 1]))
    cr = []
    for a in (0.5, 0.6, 0.7, 0.8):
        k = (q > a) & (q < a + 0.1)
        cr.append(np.quantile(r[k], 0.9) if k.sum() > 5 else 0.3)
    return np.array([np.log(2 * float(frame["r_bh"])), np.log(H), np.log(np.mean(cr)), np.log(len(P))]), H


class Ridge:
    def __init__(self, X, Y, lam):
        self.m, self.s = X.mean(0), X.std(0) + 1e-9
        A = (X - self.m) / self.s
        self.y = Y.mean(0)
        self.b = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (Y - self.y))

    def __call__(self, x):
        return (x - self.m) / self.s @ self.b + self.y


class SparseStem:
    """D(z) = size of the tree x shape at the relative height, both by ridge regression."""

    def __init__(self, desc, stems, lam=2.0, lam_shape=10.0):
        X, Y = [], []
        for t, (x, H) in desc.items():
            z, d = stems[t]
            h = GRID * H
            y = np.interp(h, z, d)
            k = h > z[-1]
            y[k] = d[-1] * (H - h[k]) / max(H - z[-1], 0.1)
            X.append(x)
            Y.append(y)
        X, Y = np.array(X), np.array(Y)
        S = Y[:, 3:9].mean(1)
        self.size = Ridge(X, np.log(S), lam)
        self.shape = Ridge(X[:, :2], Y / S[:, None], lam_shape)

    def __call__(self, x, H, z):
        return np.interp(z / H, GRID, self.shape(x[:2]) * np.exp(self.size(x)))


LOCAL = ("D_axis", "D_circ_5", "D_circ_12", "D_circ_30", "D_sec_12", "D_sec_30", "D_sec25_30")
LGB_SPARSE = dict(n_estimators=150, learning_rate=0.03, num_leaves=5, min_child_samples=40, colsample_bytree=0.5, reg_lambda=5.0)


def sparse_rows(feat, H, p):
    """Local measurements relative to the model value p at the feature heights."""
    names, F, h = [str(x) for x in feat["names"]], feat["F"], feat["h"]
    c = lambda n: F[:, names.index(n)]
    X = [np.clip(c(n) - p, -0.15, 0.15) for n in LOCAL] + [c(n) for n in ("cov_30", "n_30", "rms_30", "ins_30", "off_30")]
    return np.column_stack(X + [h / H, p, h])


class SparseModel:
    """Size and shape from whole-tree descriptors, then a small correction from the
    points near the stem, learned on predictions for trees left out one by one."""

    def __init__(self, desc, feats, stems, seeds=5, n_jobs=2):
        self.base = SparseStem(desc, stems)
        X, y = [], []
        for t, (x, H) in desc.items():
            m = SparseStem({q: v for q, v in desc.items() if q != t}, stems)
            h = feats[t]["h"]
            p = m(x, H, h)
            z, d = stems[t]
            ev = eval_heights(z[0], z[-1])
            k = np.isin(np.round(h, 3), np.round(ev, 3))
            X.append(sparse_rows(feats[t], H, p)[k])
            y.append(np.interp(h[k], z, d) - p[k])
        self.corr = fit_lgb(np.concatenate(X), np.concatenate(y), seeds, n_jobs=n_jobs, **LGB_SPARSE)

    def __call__(self, x, H, feat):
        h = feat["h"]
        p = self.base(x, H, h)
        X = sparse_rows(feat, H, p)
        return h, p + np.mean([m.predict(X) for m in self.corr], 0)


# -------------------------------------------------------------- training and prediction
def _load(work, t):
    g = lambda d: dict(np.load(f"{work}/{d}/{t}.npz"))
    fr = np.load(f"{work}/frame/{t}.npz")
    return g("feat"), g("cand"), {k: fr[k] for k in ("z", "R")}


def tune_weights(work, stems, trees, n_iter=1200, procs=1):
    """Path weights per source and candidate set."""
    from multiprocessing import Pool

    from .pathtune import tune

    jobs = [(src, key) for src in ("FI", "SE") for key in ("a", "c")]
    global _tune_job

    def _tune_job(j):
        T = [t for t in trees if source_of(t) == j[0]]
        D = {t: _load(work, t) for t in T}
        w, sg, _ = tune({t: D[t][1] for t in T}, {t: D[t][2] for t in T}, stems, T, j[1], n_iter=n_iter)
        return w, sg

    if procs > 1:
        with Pool(procs) as p:
            r = p.map(_tune_job, jobs, chunksize=1)
    else:
        r = [_tune_job(j) for j in jobs]
    out = {"FI": {}, "SE": {}}
    for (src, key), v in zip(jobs, r):
        out[src][key] = v
    return out


def fit_stems(work, stems, trees, weights, seeds=10, n_jobs=2):
    """Regression for the terrestrial trees and the model of the airborne trees."""
    X, y = [], []
    for t in trees:
        if source_of(t) == "NO":
            continue
        fe, ca, fr = _load(work, t)
        h, F, _, base = tls_features(t, fe, ca, fr, weights[source_of(t)])
        a, r, _ = training_rows(h, F, base, *stems[t])
        X.append(a)
        y.append(r)
    tls = fit_lgb(np.concatenate(X), np.concatenate(y), seeds, n_jobs=n_jobs)
    NO = [t for t in trees if source_of(t) == "NO"]
    desc = {t: sparse_descriptors(np.load(f"{work}/pts/{t}.npz")["P"], np.load(f"{work}/frame/{t}.npz")) for t in NO}
    sparse = SparseModel(desc, {t: dict(np.load(f"{work}/feat/{t}.npz")) for t in NO}, stems, n_jobs=n_jobs) if NO else None
    return dict(tls=tls, sparse=sparse, weights=weights)


def predict_stem(work, models, t):
    """Profile from the ground to the top of one tree: heights and diameters (m)."""
    P = np.load(f"{work}/pts/{t}.npz")["P"]
    if source_of(t) == "NO":
        x, H = sparse_descriptors(P, np.load(f"{work}/frame/{t}.npz"))
        h, d = models["sparse"](x, H, dict(np.load(f"{work}/feat/{t}.npz")))
    else:
        fe, ca, fr = _load(work, t)
        h, F, _, base = tls_features(t, fe, ca, fr, models["weights"][source_of(t)])
        d = base + np.mean([m.predict(F) for m in models["tls"]], 0)
    top = max(float(P[-1, 2]), h[-1]) + 0.1
    return np.r_[0.0, h, top], np.clip(np.r_[d[0], d, 0.0], 0.0, None)

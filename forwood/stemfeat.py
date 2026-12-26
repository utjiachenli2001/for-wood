"""Measurements of the stem diameter at the evaluation heights, with quality
indicators, and tree-level descriptors (no labels used)."""
from __future__ import annotations

import numpy as np
from numba import njit

from .store import stem_coordinates

WINDOWS = (0.05, 0.12, 0.30)
NSEC = 36


@njit(cache=True)
def _circle(x, y, a, b, R, up, lo, iters):
    """Robust circle fit (Tukey weights, separate widths outside and inside)."""
    n = len(x)
    sw, res = 0.0, 0.0
    for it in range(iters):
        A = np.zeros((3, 3))
        g = np.zeros(3)
        sw, res = 0.0, 0.0
        s_up = up * (2.0 if it < 3 else 1.0)
        s_lo = lo * (2.0 if it < 3 else 1.0)
        for i in range(n):
            dx, dy = x[i] - a, y[i] - b
            d = np.sqrt(dx * dx + dy * dy) + 1e-9
            e = d - R
            u = e / (s_up if e > 0 else s_lo)
            if abs(u) >= 1:
                continue
            w = (1 - u * u) ** 2
            J = np.array([-dx / d, -dy / d, -1.0])
            for p in range(3):
                g[p] -= w * J[p] * e
                for q in range(3):
                    A[p, q] += w * J[p] * J[q]
            sw += w
            res += w * e * e
        if sw < 5:
            return a, b, R, sw, -1.0
        lam = 0.02 * sw  # keeps the centre where the arc is short
        A[0, 0] += lam
        A[1, 1] += lam
        A[2, 2] += 1e-6 * sw
        dl = np.linalg.solve(A, g)
        dl = np.minimum(np.maximum(dl, -0.02), 0.02)
        a += dl[0]
        b += dl[1]
        R = max(R + dl[2], 0.005)
    return a, b, R, sw, np.sqrt(res / sw)


@njit(cache=True)
def _sector_radius(x, y, a, b, R, band):
    """Per azimuth sector the median distance of the points near the bark."""
    n = len(x)
    out = np.full(NSEC, np.nan)
    cnt = np.zeros(NSEC, np.int64)
    sec = np.empty(n, np.int64)
    d = np.empty(n)
    for i in range(n):
        dx, dy = x[i] - a, y[i] - b
        d[i] = np.sqrt(dx * dx + dy * dy)
        s = int((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * NSEC)
        s = min(max(s, 0), NSEC - 1)
        if abs(d[i] - R) > band:
            s = -1
        else:
            cnt[s] += 1
        sec[i] = s
    for s in range(NSEC):
        if cnt[s] >= 3:
            v = np.empty(cnt[s])
            k = 0
            for i in range(n):
                if sec[i] == s:
                    v[k] = d[i]
                    k += 1
            out[s] = np.median(v)
    return out, cnt


def tree_features(P, fr, sparse):
    """P sorted by height, fr: stem frame; returns heights, features and names."""
    ax = fr
    z, zlow, H = P[:, 2], float(ax["zlow"]), float(ax["H"])
    zk, wk = ax["z"], ax["cw"].sum(1)
    c = np.c_[ax["c0"][:, :2], ax["R"]]  # common centre line, radius of the joint fit
    px, py, _, sc = stem_coordinates(P, ax)
    sway = np.hypot(*(ax["off"] - ax["off"].mean(1, keepdims=True)).transpose(2, 0, 1)).max(1)
    top = zlow + H
    h = np.concatenate([[0.6, 1.3], np.arange(2, np.floor(top) + 1.0)])
    dbh = 2 * np.interp(1.3 + zlow, zk, c[:, 2])
    rows, names = [], None
    dens = np.histogram(z, np.arange(zlow, top + 0.5, 0.5))[0].astype(float)
    # crown extent by height
    dist = np.hypot(px, py)
    slab = ((z - zlow) / 1.0).astype(int)
    ext = np.array([np.quantile(dist[slab == k], 0.9) if (slab == k).sum() > 10 else 0.0 for k in range(int(H) + 2)])
    cw = float(np.sort(ext)[-3:].mean())
    base = float(np.argmax(ext > 0.5 * cw))
    for hh in h:
        f = {}
        Rk = float(np.interp(hh, zk, c[:, 2]))
        f["D_axis"] = 2 * Rk
        f["w_axis"] = np.log1p(np.interp(hh, zk, wk))
        f["D_merged"] = 2 * float(np.interp(hh, zk, ax["c0"][:, 2]))  # fit without separating the scans
        f["D_track"] = 2 * float(np.interp(hh, zk, ax["Rt"]))
        f["sway"], f["nscan"] = float(np.interp(hh, zk, sway)), float(ax["off"].shape[1])
        kk = int(np.argmin(np.abs(zk - hh)))
        f["scan_ok"] = float((ax["cw"][kk] > 10).sum())
        for q in (-2.0, -1.0, -0.5, 0.5, 1.0, 2.0):
            f[f"dD{q:+.1f}"] = 2 * float(np.interp(hh + q, zk, c[:, 2])) - 2 * Rk
        for w in WINDOWS:
            ww = w if not sparse else w * 3 + 0.15
            a, b = np.searchsorted(z, [hh - ww, hh + ww])
            x, y = px[a:b].astype(float), py[a:b].astype(float)
            k = np.hypot(x, y) < Rk + 0.10
            x, y = x[k], y[k]
            if len(x) > 20000:
                x, y = x[:: len(x) // 20000 + 1], y[:: len(y) // 20000 + 1]
            u, l = (0.02, 0.03) if not sparse else (0.05, 0.07)
            ca, cb, R, sw, rm = _circle(x, y, 0.0, 0.0, Rk, u, l, 15) if len(x) > 5 else (0, 0, Rk, 0, -1)
            if not np.isfinite(R) or abs(R - Rk) > 0.08:
                ca, cb, R, rm = 0.0, 0.0, Rk, -1.0
            sr, cn = _sector_radius(x, y, ca, cb, R, 0.02 if not sparse else 0.05) if len(x) > 5 else (np.full(NSEC, np.nan), np.zeros(NSEC))
            cov = np.isfinite(sr).mean()
            t = f"_{int(w*100)}"
            f["D_circ" + t] = 2 * R
            f["D_sec" + t] = 2 * (np.nanmean(sr) if cov > 0 else R)
            f["D_sec25" + t] = 2 * (np.nanquantile(sr, 0.25) if cov > 0 else R)
            f["cov" + t] = cov
            f["rms" + t] = rm
            f["n" + t] = np.log1p(len(x))
            f["ins" + t] = float((np.hypot(x - ca, y - cb) < R - 0.03).mean()) if len(x) else 0.0
            f["off" + t] = float(np.hypot(ca, cb))
        f["h"], f["hrel"], f["H"], f["top"] = hh, (hh - zlow) / H, H, top - hh
        f["dbh"] = dbh
        f["r_bh"] = 2 * float(ax["r_bh"])
        f["D_rel"] = f["D_axis"] / max(dbh, 0.03)
        f["taper"] = 2 * float(ax["r_bh"]) * np.clip((H - (hh - zlow)) / (H - 1.3), 0, 1.2) ** 0.75
        k = int(np.clip((hh - zlow) / 0.5, 0, len(dens) - 1))
        f["dens"] = np.log1p(dens[k])
        f["ext"] = ext[int(np.clip(hh - zlow, 0, len(ext) - 1))]
        f["cw"], f["cbase"], f["over"] = cw, base, hh - zlow - base
        f["npts"] = np.log(len(z))
        f["apex"], f["ev"] = float(ax["apex"]), float(np.max(ax["ev"]))
        names = list(f)
        rows.append([float(v) for v in f.values()])
    return h, np.array(rows), names

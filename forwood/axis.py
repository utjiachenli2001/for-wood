"""Stem axis and radius of a single-tree point cloud (no learning, no labels).

1. Vertical persistence maps: the cloud is cut into slabs; a horizontal cell gets
   the share of thin sub-slices of the slab in which it contains a point. The
   stem is persistent over height, branches and foliage are not.
2. Every slab is searched for rings of different radii (FFT correlation), and a
   Viterbi path through the best candidates of all slabs gives a coarse stem.
3. Centre line and radius are refined together as smooth piecewise linear
   functions of height with a robust (Tukey) fit to the points near the bark.
"""
from __future__ import annotations

import numpy as np
from numba import njit
from scipy import fft as sfft
from scipy.linalg import solveh_banded

RADII = np.array([0.02, 0.03, 0.04, 0.05, 0.065, 0.08, 0.10, 0.12, 0.14, 0.165, 0.19, 0.22, 0.25, 0.28])


@njit(cache=True)
def _persist(P, x0, y0, cell, nx, ny, z0, dz, sub, ns):
    out = np.zeros((ns, nx, ny), np.float32)
    last = np.full((ns, nx, ny), -1, np.int32)
    nsub = int(round(dz / sub))
    for i in range(len(P)):
        s = int((P[i, 2] - z0) / dz)
        if s < 0 or s >= ns:
            continue
        a = int((P[i, 0] - x0) / cell)
        b = int((P[i, 1] - y0) / cell)
        if a < 0 or b < 0 or a >= nx or b >= ny:
            continue
        q = int((P[i, 2] - z0 - s * dz) / sub)
        if last[s, a, b] != q:  # points are sorted by height
            last[s, a, b] = q
            out[s, a, b] += 1.0
    return out / nsub


def _ring_kernels(cell, n, sparse):
    g = np.fft.fftfreq(n) * n * cell
    d = np.hypot(g[:, None], g[None])
    ks = []
    w = 0.022 if sparse else 0.013
    for R in RADII:
        ring = np.exp(-0.5 * ((d - R) / w) ** 2)
        ring /= ring.sum()
        ins = (d < max(R - 2.2 * w, 0.0)).astype(float)
        if ins.sum() > 0:
            ins /= ins.sum()
        ks.append(ring - (0.5 if sparse else 0.7) * ins)
    return np.array(ks, np.float32)


def taper(z, H, r_bh):
    """Generic radius at height z of a tree with height H (form exponent 0.75)."""
    q = np.clip((H - z) / max(H - 1.3, 1.0), 0.0, 1.2)
    return np.maximum(r_bh * q**0.75, 0.01)


def _viterbi(cand, unary, dz):
    ns = len(cand)
    cost, back = [unary[0]], [None]
    for s in range(1, ns):
        A, B = cand[s - 1], cand[s]
        d = np.hypot(B[:, None, 0] - A[None, :, 0], B[:, None, 1] - A[None, :, 1])
        dr = B[:, None, 2] - A[None, :, 2]
        t = (np.maximum(d - 0.02, 0) / (0.10 * dz + 0.02)) ** 2
        t += (np.maximum(dr, 0) / 0.03) ** 2 + (np.maximum(-dr - 0.02, 0) / 0.05) ** 2
        t = np.minimum(t, 25.0) * 0.25 + cost[-1][None]
        back.append(t.argmin(1))
        cost.append(t.min(1) + unary[s])
    j = int(cost[-1].argmin())
    path = [j]
    for s in range(ns - 1, 0, -1):
        j = int(back[s][j])
        path.append(j)
    path = path[::-1]
    return np.array([cand[s][path[s]] for s in range(ns)])


def _candidates(S, x0, y0, cell, top, mask=None, rlim=None):
    if rlim is not None:
        k = (RADII >= rlim[0]) & (RADII <= rlim[1])
        if not k.any():
            k = np.zeros(len(RADII), bool)
            k[np.abs(RADII - 0.5 * (rlim[0] + rlim[1])).argmin()] = True
        S, rad = S[k], RADII[k]
    else:
        rad = RADII
    best = S.max(0)
    if mask is not None:
        best = np.where(mask, best, -1e3)
    n = max(min(top, int((best > -1e2).sum())), 1)
    k = np.argpartition(best.ravel(), -n)[-n:]
    a, b = np.unravel_index(k, best.shape)
    r = S[:, a, b].argmax(0)
    return np.c_[x0 + (a + 0.5) * cell, y0 + (b + 0.5) * cell, rad[r], best[a, b]]


@njit(cache=True)
def _lower_score(Q, zm, H, p, band):
    """Robust count of points on the surface of a straight, tapering stem minus the
    count expected from the surrounding clutter and minus points inside it."""
    on, ins, bg = 0.0, 0.0, 0.0
    aon, abg = 0.0, 0.0
    for i in range(len(Q)):
        z = Q[i, 2]
        q = (H - z) / (H - 1.3)
        q = min(max(q, 0.0), 1.2)
        R = max(p[4] * q**0.75, 0.01)
        dx = Q[i, 0] - p[0] - p[2] * (z - zm)
        dy = Q[i, 1] - p[1] - p[3] * (z - zm)
        e = np.sqrt(dx * dx + dy * dy) - R
        if abs(e) < band:
            on += 1 - (e / band) ** 2
        elif e < 0:
            ins += 1.0
        elif 0.10 < e < 0.25:
            bg += 1.0
        aon += R * 2 * band * 2 / 3
        abg += (0.25 - 0.10) * (R + 0.175)
    return on - bg * aon / max(abg, 1e-9) - 0.7 * ins


@njit(cache=True)
def _lower_grid(Q, zm, H, base, off, rad, band):
    out = np.zeros((len(off), len(off), len(rad)))
    p = base.copy()
    for a in range(len(off)):
        for b in range(len(off)):
            for c in range(len(rad)):
                p[0], p[1], p[4] = base[0] + off[a], base[1] + off[b], rad[c]
                out[a, b, c] = _lower_score(Q, zm, H, p, band)
    return out


def lower_stem_sparse(P, zlow, H, line):
    """Joint fit of a straight tapering stem to the lower part of a sparse cloud."""
    from scipy.optimize import minimize

    z = P[:, 2] - zlow
    lo, hi = 0.7, 0.40 * H
    d = [np.array([line[2], line[0]]), np.array([line[3], line[1]])]  # slope, position at the ground
    k = (z > lo) & (z < hi)
    Q = np.c_[P[k, 0], P[k, 1], z[k]].astype(float)
    k = np.hypot(Q[:, 0] - np.polyval(d[0], Q[:, 2]), Q[:, 1] - np.polyval(d[1], Q[:, 2])) < 0.75
    Q = np.ascontiguousarray(Q[k])
    zm = 0.5 * (lo + hi)
    base = np.array([np.polyval(d[0], zm), np.polyval(d[1], zm), d[0][0], d[1][0], 0.12])
    off = np.arange(-0.24, 0.2401, 0.03)
    rad = np.arange(0.05, 0.281, 0.015)
    best = (-1e9, None)
    for sx in (-0.02, 0.0, 0.02):
        for sy in (-0.02, 0.0, 0.02):
            b = base.copy()
            b[2] += sx
            b[3] += sy
            G = _lower_grid(Q, zm, H, b, off, rad, 0.06)
            for i in np.argsort(G.ravel())[-3:]:
                a1, b1, c1 = np.unravel_index(i, G.shape)
                q = b.copy()
                q[0] += off[a1]
                q[1] += off[b1]
                q[4] = rad[c1]
                best_ = G.ravel()[i]
                if best_ > best[0]:
                    best = (best_, q)
    p = best[1]
    for band in (0.06, 0.045):
        simplex = np.vstack([p] + [p + np.eye(5)[i] * [0.02, 0.02, 0.006, 0.006, 0.015][i] for i in range(5)])
        r = minimize(lambda q: -_lower_score(Q, zm, H, q, band) if 0.03 < q[4] < 0.35 else 1e9, p, method="Nelder-Mead", options=dict(initial_simplex=simplex, maxiter=600, xatol=1e-4, fatol=1e-3))
        p = r.x
    return p, zm, hi


@njit(cache=True)
def _line_search(Q, z0, dz, ns, pairs, rad, sat, apex, H, base):
    """Best nearly vertical line through pairs of points; the points close to the
    line are counted per height slab with saturation, so that dense foliage in a
    few slabs cannot outweigh a stem seen in all of them."""
    best, bi = -1.0, 0
    cnt = np.zeros(ns)
    ring = np.zeros(ns)
    for m in range(len(pairs)):
        a, b = Q[pairs[m, 0]], Q[pairs[m, 1]]
        h = b[2] - a[2]
        if abs(h) < 2.0:
            continue
        sx, sy = (b[0] - a[0]) / h, (b[1] - a[1]) / h
        if sx * sx + sy * sy > 0.0225:
            continue
        cnt[:] = 0
        ring[:] = 0
        for i in range(len(Q)):
            z = Q[i, 2] - a[2]
            dx, dy = Q[i, 0] - a[0] - sx * z, Q[i, 1] - a[1] - sy * z
            d2 = dx * dx + dy * dy
            if d2 < 4 * rad * rad:
                k = int((Q[i, 2] - z0) / dz)
                if 0 <= k < ns:
                    if d2 < rad * rad:
                        cnt[k] += 1
                    else:
                        ring[k] += 1
        t = 0.0
        for k in range(ns):  # excess over the density of the surrounding ring
            t += min(max(cnt[k] - ring[k] / 3.0, 0.0), sat)
        # the line has to point to the apex of the crown
        ex, ey = a[0] + sx * (H - a[2]) - apex[0], a[1] + sy * (H - a[2]) - apex[1]
        t *= np.exp(-0.5 * (ex * ex + ey * ey) / 0.8**2)
        if base[2] > 0:  # and to start at the foot of the tree
            ex, ey = a[0] - sx * a[2] - base[0], a[1] - sy * a[2] - base[1]
            t *= np.exp(-0.5 * (ex * ex + ey * ey) / 0.4**2)
        if t > best:
            best, bi = t, m
    return best, bi


def sparse_line(P, zlow, H, apex, seed=0):
    """Start line of the stem in a sparse cloud (heights relative to zlow)."""
    z = P[:, 2] - zlow
    lo, hi = 0.5, 0.40 * H
    k = (z > lo) & (z < hi)
    Q = np.ascontiguousarray(np.c_[P[k, 0], P[k, 1], z[k]].astype(np.float64))
    rng = np.random.default_rng(seed)
    if len(Q) > 12000:
        Q = Q[rng.choice(len(Q), 12000, replace=False)]
    # pairs are drawn evenly over height
    order = np.argsort(Q[:, 2])
    Q = np.ascontiguousarray(Q[order])
    u = rng.uniform(lo, hi, (4000, 2))
    pairs = np.clip(np.searchsorted(Q[:, 2], u), 0, len(Q) - 1).astype(np.int64)
    dz = 0.5
    ns = int(np.ceil((hi - lo) / dz))
    sat = max(np.median(np.histogram(Q[:, 2], ns)[0]) * 0.5, 6.0)
    # the foot of the stem, if the lowest points form one compact group
    foot, base = P[z < 0.4, :2], np.zeros(3)
    if len(foot) >= 15:
        c = np.median(foot, 0)
        base[:] = c[0], c[1], float(np.median(np.hypot(*(foot - c).T)) < 0.35)
    _, m = _line_search(Q, lo, dz, ns, pairs, 0.25, sat, apex.astype(np.float64), H, base)
    a, b = Q[pairs[m, 0]], Q[pairs[m, 1]]
    sx, sy = (b[0] - a[0]) / (b[2] - a[2]), (b[1] - a[1]) / (b[2] - a[2])
    p = np.array([a[0] - sx * a[2], a[1] - sy * a[2], sx, sy])
    for r in (0.3, 0.25, 0.25):  # centre of the points around the line
        dx, dy = Q[:, 0] - p[0] - p[2] * Q[:, 2], Q[:, 1] - p[1] - p[3] * Q[:, 2]
        j = np.hypot(dx, dy) < r
        if j.sum() > 20:
            fx, fy = np.polyfit(Q[j, 2], dx[j], 1), np.polyfit(Q[j, 2], dy[j], 1)
            p += np.array([fx[1], fy[1], fx[0], fy[0]])
    return p


def coarse_axis(P, sparse, cell=0.02):
    """P sorted by height. Returns slab centres z and (cx, cy, R, score)."""
    ztop = float(P[-1, 2])
    zlow = float(np.quantile(P[:, 2], 0.0005))
    dz = 1.0 if sparse else 0.5
    sub = 0.05 if sparse else 0.02
    ns = max(int(np.ceil((ztop - zlow) / dz)), 2)
    qx = np.quantile(P[::7, 0], [0.002, 0.998])
    qy = np.quantile(P[::7, 1], [0.002, 0.998])
    x0, y0 = qx[0] - 0.4, qy[0] - 0.4
    nx = int((qx[1] - qx[0] + 0.8) / cell) + 1
    ny = int((qy[1] - qy[0] + 0.8) / cell) + 1
    M = _persist(P, x0, y0, cell, nx, ny, zlow, dz, sub, ns)
    if sparse:
        M = np.sqrt(M)
    n = sfft.next_fast_len(max(nx, ny) + 32)
    K = np.conj(sfft.rfft2(_ring_kernels(cell, n, sparse), workers=1))
    S = []
    for s in range(ns):
        F = sfft.rfft2(M[s], s=(n, n), workers=1)
        S.append(sfft.irfft2(F[None] * K, s=(n, n), workers=1)[:, :nx, :ny])
    zc = zlow + (np.arange(ns) + 0.5) * dz
    H = ztop - zlow
    # pass 1: lower part of the stem, free search, straight-line consensus
    nl = max(int(np.ceil((0.35 if sparse else 0.45) * ns)), 3)
    w = (RADII[:, None, None] / 0.1) ** 0.25
    rl = (0.035, 0.30)
    cand = [_candidates(S[s] * w, x0, y0, cell, 60, rlim=rl) for s in range(nl)]
    norm = max(np.median([c[:, 3].max() for c in cand]), 1e-6)
    # some files contain several stems; the clouds are cut around the wanted tree
    mx, my = 0.5 * (qx[0] + qx[1]), 0.5 * (qy[0] + qy[1])
    low = _viterbi(cand, [-c[:, 3] / norm + 0.15 * ((c[:, 0] - mx) ** 2 + (c[:, 1] - my) ** 2) for c in cand], dz)
    zl = zc[:nl]
    best = (-1, None)
    for i in range(nl):
        for j in range(i + 2, nl):
            d = (low[j, :2] - low[i, :2]) / (zl[j] - zl[i])
            if np.hypot(*d) > 0.25:
                continue
            e = np.hypot(*(low[:, :2] - low[i, :2] - d * (zl - zl[i])[:, None]).T)
            sc = np.sum(np.maximum(1 - (e / 0.12) ** 2, 0) * low[:, 3])
            if sc > best[0]:
                best = (sc, e < 0.12)
    ok = best[1] if best[1] is not None else np.ones(nl, bool)
    rb = low[ok & (zl - zlow > 0.8), 2]
    zb = zl[ok & (zl - zlow > 0.8)] - zlow
    r_bh = float(np.median(rb / (np.clip((H - zb) / (H - 1.3), 0.05, 1.2) ** 0.75))) if len(rb) else 0.12
    tip = P[P[:, 2] > ztop - (0.5 if not sparse else 0.4)]
    apex = np.median(tip[:, :2], 0)
    if sparse:
        p5, zm, hi = lower_stem_sparse(P, zlow, H, sparse_line(P, zlow, H, apex))
        r_bh = float(p5[4])
        ok = zl - zlow < hi
        low[ok, 0] = p5[0] + p5[2] * (zl[ok] - zlow - zm)
        low[ok, 1] = p5[1] + p5[3] * (zl[ok] - zlow - zm)
        # straight lower stem, bent smoothly towards the apex above it
        u = np.clip((zc - zlow - hi) / (H - hi), 0, 1) ** 2
        e = [apex[j] - (p5[j] + p5[2 + j] * (H - zm)) for j in (0, 1)]
        C = np.c_[[p5[j] + p5[2 + j] * (zc - zlow - zm) + u * e[j] for j in (0, 1)]].T
        C = np.c_[C, taper(zc - zlow, H, r_bh), np.zeros(ns)]
        return zc, C, dict(r_bh=r_bh, H=H, zlow=zlow, ztop=ztop, apex=True, ev=(0.0, 0.0))
    # apex and a smooth prior centre line through the lower stem and the apex
    tn = lambda z: (z - zlow) / H
    zmaxok = zl[ok].max()
    gx = x0 + (np.arange(nx) + 0.5) * cell
    gy = y0 + (np.arange(ny) + 0.5) * cell

    def search(use_apex):
        if use_apex:
            zz = np.r_[zl[ok], ztop]
            ww = np.r_[np.full(ok.sum(), 1.0), 0.6 * np.sqrt(ok.sum())]
            deg = 2 if ok.sum() >= 4 else 1
            pr = [np.polyfit(tn(zz), np.r_[low[ok, j], apex[j]], deg, w=ww) for j in (0, 1)]
        else:
            pr = [np.polyfit(tn(zl[ok]), low[ok, j], 1) for j in (0, 1)]
        cand, un = [], []
        for s in range(ns):
            px = np.clip(np.polyval(pr[0], tn(zc[s])), gx[5], gx[-6])
            py = np.clip(np.polyval(pr[1], tn(zc[s])), gy[5], gy[-6])
            w0 = 0.08 if sparse else 0.20
            if zc[s] <= zmaxok:
                win = w0
            elif use_apex:
                u = (zc[s] - zmaxok) / max(ztop - zmaxok, 1e-6)
                win = w0 + (0.6 if sparse else 0.9) * u * (1 - u)
            else:
                win = min(w0 + 0.05 * (zc[s] - zmaxok), 0.7)
            D2 = (gx[:, None] - px) ** 2 + (gy[None] - py) ** 2
            rp = taper(zc[s] - zlow, H, r_bh)
            c = _candidates(S[s], x0, y0, cell, 60, mask=D2 < win**2, rlim=(0.6 * rp - 0.006, 1.35 * rp + 0.006))
            nm = max(c[:, 3].max(), 0.35 * norm)
            d = np.hypot(c[:, 0] - px, c[:, 1] - py)
            u = -1.5 * c[:, 3] / nm + 0.5 * (d / win) ** 2 + 0.5 * ((c[:, 2] - rp) / (0.25 * rp + 0.004)) ** 2
            cand.append(c)
            un.append(u)
        C = _viterbi(cand, un, dz)
        up = (zc > zmaxok) & (zc - zlow < 0.85 * H)
        return C, float(np.clip(C[up, 3], 0, None).sum())

    # the highest points can belong to a neighbour: keep the path with more evidence
    C, e1 = search(True)
    C2, e2 = search(False)
    use_apex = e1 >= e2
    if not use_apex:
        C = C2
    return zc, C, dict(r_bh=r_bh, H=H, zlow=zlow, ztop=ztop, apex=use_apex, ev=(e1, e2))


@njit(cache=True)
def _assemble(P, zk0, h, K, c, tuk, lo, H, g, wsum):
    """Gauss-Newton normal equations for piecewise linear cx, cy, R."""
    n = 0
    for i in range(len(P)):
        t = (P[i, 2] - zk0) / h
        k = int(t)
        if k < 0 or k >= K - 1:
            continue
        f = t - k
        cx = c[k, 0] * (1 - f) + c[k + 1, 0] * f
        cy = c[k, 1] * (1 - f) + c[k + 1, 1] * f
        R = c[k, 2] * (1 - f) + c[k + 1, 2] * f
        dx, dy = P[i, 0] - cx, P[i, 1] - cy
        d = np.sqrt(dx * dx + dy * dy) + 1e-9
        e = d - R
        s = tuk if e > 0 else lo
        u = e / s
        if abs(u) >= 1:
            continue
        w = (1 - u * u) ** 2
        ja, jb = -dx / d, -dy / d
        J0, J1, J2 = ja * (1 - f), jb * (1 - f), -(1 - f)
        J3, J4, J5 = ja * f, jb * f, -f
        J = (J0, J1, J2, J3, J4, J5)
        for p in range(6):
            a = 3 * k + p
            g[a] -= w * J[p] * e
            for q in range(p, 6):
                H[q - p, a] += w * J[p] * J[q]
        wsum[k] += w * (1 - f)
        wsum[k + 1] += w * f
        n += 1
    return n


def refine_axis(P, zc, C, sparse, info, step=0.25, iters=24):
    zlow, ztop = float(np.quantile(P[:, 2], 0.0005)), float(P[-1, 2])
    K = int(np.ceil((ztop - zlow) / step)) + 1
    zk = zlow + step * np.arange(K)
    c = np.c_[np.interp(zk, zc, C[:, 0]), np.interp(zk, zc, C[:, 1]), np.interp(zk, zc, C[:, 2])]
    rprior = taper(zk - zlow, info["H"], info["r_bh"])
    # points close to the coarse stem
    cx, cy, R = (np.interp(P[:, 2], zk, c[:, j]) for j in range(3))
    d = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
    Q = P[d < R + 0.12].astype(np.float64)
    if len(Q) > 600000:
        Q = Q[:: int(np.ceil(len(Q) / 600000))]
    Q = np.ascontiguousarray(Q)
    dens = len(Q) / K
    lam_c, lam_r = 0.02 * dens, 0.05 * dens  # second difference penalties
    wsum = np.zeros(K)
    for it in range(iters):
        a = min(it / (iters * 0.6), 1.0)
        tuk = (0.08 * (1 - a) + 0.03 * a) if not sparse else (0.10 * (1 - a) + 0.07 * a)
        lo = (0.10 * (1 - a) + 0.05 * a) if not sparse else (0.12 * (1 - a) + 0.09 * a)
        H = np.zeros((7, 3 * K))
        g = np.zeros(3 * K)
        wsum[:] = 0
        _assemble(Q, zlow, step, K, c, tuk, lo, H, g, wsum)
        H[0] += 1e-3 * dens + 1e-6
        wr = 0.02 * dens  # weak pull of the radius to the generic taper
        H[0, 2::3] += wr
        g[2::3] += wr * (rprior - c[:, 2])
        for j, lam in ((0, lam_c), (1, lam_c), (2, lam_r)):
            x = c[:, j]
            dd = x[:-2] - 2 * x[1:-1] + x[2:]
            i = 3 * np.arange(K - 2) + j
            lam2 = lam * 30
            for p, wp in ((0, 1.0), (1, -2.0), (2, 1.0)):
                np.add.at(g, i + 3 * p, -lam2 * wp * dd)
                for q, wq in ((0, 1.0), (1, -2.0), (2, 1.0)):
                    if q >= p:
                        np.add.at(H[3 * (q - p)] if 3 * (q - p) < 7 else H[0], i + 3 * p, lam2 * wp * wq)
        dlt = solveh_banded(H, g, lower=True)
        dlt = np.clip(dlt.reshape(K, 3), -0.04, 0.04)
        c = c + dlt
        c[:, 2] = np.clip(c[:, 2], 0.008, 0.40)
        if it > iters * 0.6 and np.abs(dlt).max() < 2e-4:
            break
    return zk, c, wsum


def stem_axis(P, sparse):
    zc, C, info = coarse_axis(P, sparse)
    if sparse:  # too few points for a local fit
        zk = info["zlow"] + 0.25 * np.arange(int(np.ceil((info["ztop"] - info["zlow"]) / 0.25)) + 1)
        c = np.c_[[np.interp(zk, zc, C[:, j]) for j in range(3)]].T
        for j in (0, 1):  # linear continuation below the first slab
            k = zk < zc[0]
            c[k, j] = C[0, j] + (C[1, j] - C[0, j]) / (zc[1] - zc[0]) * (zk[k] - zc[0])
        c[:, 2] = taper(zk - info["zlow"], info["H"], info["r_bh"])
        w = np.zeros(len(zk))
    else:
        zk, c, w = refine_axis(P, zc, C, sparse, info)
    return dict(z=zk, c=c, w=w, zc=zc, C=C, r_bh=info["r_bh"], H=info["H"], zlow=info["zlow"], apex=info["apex"], ev=np.array(info["ev"]))

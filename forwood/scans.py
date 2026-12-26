"""Scans of a merged cloud and their relative sway.

In the Finnish clouds every scan was written as one block that runs from the top
of the tree to the ground. Between the scans the stem has moved (probably in the
wind), so that the arcs of different scans do not lie on one circle in the upper stem. The
points close to the stem fall monotonically inside a block, which gives the scan
number of every point; afterwards one centre line per scan and one common radius
profile are fitted."""
from __future__ import annotations

import numpy as np
from numba import njit


def split_scans(z_file, near, block=12, jump=2.5, max_scans=30):
    """z_file: heights in file order; near: points close to the stem (file order)."""
    n_all = len(z_file)
    zero = np.zeros(n_all, np.uint8)
    idx = np.flatnonzero(near)
    n = len(idx) // block
    if n < 30:
        return zero
    m = np.median(z_file[idx[: n * block]].reshape(n, block), 1)
    p = np.pad(m, 2, mode="edge")
    a = np.median(np.stack([p[0:n - 1], p[1:n], p[2 : n + 1]]), 0)  # blocks i-2..i
    b = np.median(np.stack([p[3 : n + 2], p[4 : n + 3], p[np.minimum(np.arange(5, n + 4), n + 3)]]), 0)  # i+1..i+3
    d = b - a
    cut, i = [], 0
    while i < len(d):
        if d[i] > jump:
            j = i
            while j + 1 < len(d) and d[j + 1] > jump:
                j += 1
            step = m[i + 1 : j + 2] - m[i : j + 1]
            cut.append(i + int(np.argmax(step)))
            i = j + 1
        else:
            i += 1
    if len(cut) == 0 or len(cut) > max_scans:
        return zero
    # inside a scan the height has to fall
    lab, start, s = zero, 0, 0
    for c in cut + [None]:
        if c is None:
            end = n_all
        else:
            lo, hi = int(idx[c * block]), int(idx[min((c + 2) * block, len(idx)) - 1])
            q = z_file[lo : hi + 1]
            if len(q) > 60:  # border with the largest step of a running median
                w = 15
                cs = np.lib.stride_tricks.sliding_window_view(q, w)
                md = np.median(cs, 1)
                e = lo + w + int(np.argmax(md[w:] - md[:-w]))
            else:
                e = lo + 1 + int(np.argmax(np.diff(q)))
            end = min(max(e, start + 1), n_all)
        lab[start:end] = s
        s, start = s + 1, end
    return lab


@njit(cache=True)
def _slab_fit(x, y, sc, S, c, R, sig, prior_c, sc_c, prior_R, sc_R, n_it, band0, band1, neff):
    """Joint robust fit of one radius and one centre per scan in one slab."""
    n = len(x)
    M = 2 * S + 1
    cnt = np.zeros(S)
    for i in range(n):
        cnt[sc[i]] += 1
    sw = np.zeros(S)
    for it in range(n_it):
        f = min(it / max(n_it - 3.0, 1.0), 1.0)
        band = band0 * (1 - f) + band1 * f
        A = np.zeros((M, M))
        g = np.zeros(M)
        sw[:] = 0
        for i in range(n):
            k = sc[i]
            dx, dy = x[i] - c[k, 0], y[i] - c[k, 1]
            d = np.sqrt(dx * dx + dy * dy) + 1e-9
            e = d - R
            u = e / (band if e > 0 else 1.4 * band)
            if abs(u) >= 1:
                continue
            w = (1 - u * u) ** 2
            sw[k] += w
            w *= min(1.0, neff / cnt[k]) / (sig * sig)
            ja, jb = -dx / d, -dy / d
            a = 1 + 2 * k
            g[0] += w * e
            g[a] -= w * ja * e
            g[a + 1] -= w * jb * e
            A[0, 0] += w
            A[0, a] -= w * ja
            A[0, a + 1] -= w * jb
            A[a, a] += w * ja * ja
            A[a, a + 1] += w * ja * jb
            A[a + 1, a + 1] += w * jb * jb
        A[0, 0] += 1 / sc_R**2
        g[0] += (prior_R - R) / sc_R**2
        for k in range(S):
            for q in range(2):
                A[1 + 2 * k + q, 1 + 2 * k + q] += 1 / sc_c**2
                g[1 + 2 * k + q] += (prior_c[k, q] - c[k, q]) / sc_c**2
        for p in range(M):
            for q in range(p + 1, M):
                A[q, p] = A[p, q]
        dl = np.linalg.solve(A, g)
        R = min(max(R + min(max(dl[0], -0.01), 0.01), 0.006), 0.4)
        for k in range(S):
            c[k, 0] += min(max(dl[1 + 2 * k], -0.015), 0.015)
            c[k, 1] += min(max(dl[2 + 2 * k], -0.015), 0.015)
    return R, sw, cnt


def track(P, sc, S, zk, c0, taper_ratio, step):
    """Bottom-up tracking of the scan centres (relative to the common axis c0) and
    of the common radius. taper_ratio: expected R[i+1] / R[i]."""
    K = len(zk)
    z = P[:, 2]
    C = np.zeros((K, S, 2))
    R = np.zeros(K)
    W = np.zeros((K, S))
    N = np.zeros((K, S))
    v = np.zeros((S, 2))
    c = np.zeros((S, 2))
    k0 = min(max(int(1.0 / step), 1), K - 1)
    r = float(np.median(c0[k0 : k0 + int(2 / step) + 1, 2]))
    order = list(range(k0, K)) + list(range(k0 - 1, -1, -1))
    for i in order:
        if i == k0 - 1:
            r, c, v = R[k0], C[k0].copy(), np.zeros((S, 2))
        up = i >= k0
        lo, hi = np.searchsorted(z, [zk[i] - 0.6 * step, zk[i] + 0.6 * step])
        prev = r
        if i != k0:
            r = r * (taper_ratio[i - 1] if up else 1 / max(taper_ratio[i], 0.5))
        pc = c + v * step
        ax = np.interp(z[lo:hi], zk, c0[:, 0])
        ay = np.interp(z[lo:hi], zk, c0[:, 1])
        x, y, s = (P[lo:hi, 0] - ax).astype(np.float64), (P[lo:hi, 1] - ay).astype(np.float64), sc[lo:hi].astype(np.int64)
        q = np.abs(np.hypot(x - pc[s, 0], y - pc[s, 1]) - r) < 0.045
        x, y, s = x[q], y[q], s[q]
        if len(x) > 6000:
            j = np.linspace(0, len(x) - 1, 6000).astype(int)
            x, y, s = x[j], y[j], s[j]
        cc = pc.copy()
        if len(x) > 10:
            r2, w, n = _slab_fit(x, y, s, S, cc, r, 0.004, pc, 0.010, r, 0.004, 10, 0.035, 0.015, 40.0)
            r = r2
            seen = w > 8
            vn = (cc - c) / step
            g = np.where(seen, 0.35, 0.0)[:, None]
            v = np.clip((1 - g) * v * np.where(seen, 1.0, 0.9)[:, None] + g * vn, -0.06, 0.06)
            W[i], N[i] = w, n
        else:
            v = v * 0.9
        c = cc
        C[i], R[i] = c, r
    return C, R, W, N


@njit(cache=True)
def _joint(P, sc, off, zk0, h, K, S, R, band, sig, cap, A, g, cw):
    """Normal equations of the joint fit; unknowns R (K), then centres (K*S*2)."""
    for i in range(len(P)):
        t = (P[i, 2] - zk0) / h
        k = int(t)
        if k < 0 or k >= K - 1:
            continue
        f = t - k
        s = sc[i]
        a0, a1 = off[k, s, 0], off[k + 1, s, 0]
        b0, b1 = off[k, s, 1], off[k + 1, s, 1]
        dx, dy = P[i, 0] - (a0 * (1 - f) + a1 * f), P[i, 1] - (b0 * (1 - f) + b1 * f)
        d = np.sqrt(dx * dx + dy * dy) + 1e-9
        e = d - (R[k] * (1 - f) + R[k + 1] * f)
        u = e / (band if e > 0 else 1.4 * band)
        if abs(u) >= 1:
            continue
        w = (1 - u * u) ** 2 * cap[k, s] / (sig * sig)
        ja, jb = -dx / d, -dy / d
        ix = (k, k + 1, K + 2 * (k * S + s), K + 2 * ((k + 1) * S + s), K + 2 * (k * S + s) + 1, K + 2 * ((k + 1) * S + s) + 1)
        J = (-(1 - f), -f, ja * (1 - f), ja * f, jb * (1 - f), jb * f)
        for p in range(6):
            g[ix[p]] -= w * J[p] * e
            for q in range(6):
                A[ix[p], ix[q]] += w * J[p] * J[q]
        cw[k, s] += (1 - u * u) ** 2 * (1 - f)
        cw[k + 1, s] += (1 - u * u) ** 2 * f


def joint_refine(P, sc, S, zk, c0, C, R, taper_R, iters=12, sig=0.004, neff=40.0):
    """Smooth centre lines of all scans and the common radius, fitted together."""
    from scipy.linalg import cho_factor, cho_solve

    K, h = len(zk), zk[1] - zk[0]
    ax = np.interp(P[:, 2], zk, c0[:, 0])
    ay = np.interp(P[:, 2], zk, c0[:, 1])
    Q = np.c_[P[:, 0] - ax, P[:, 1] - ay, P[:, 2]].astype(np.float64)
    off, R = C.copy(), R.copy()
    n = K + 2 * K * S
    # smoothness: second differences of the centre lines (3 mm) and of the radius (1.5 mm)
    D = np.zeros((K - 2, K))
    for i in range(K - 2):
        D[i, i : i + 3] = (1, -2, 1)
    DD = D.T @ D
    base = np.zeros((n, n))
    base[:K, :K] += DD / 0.0015**2
    for s in range(S):
        for q in (0, 1):
            j = K + 2 * (np.arange(K) * S + s) + q
            base[np.ix_(j, j)] += DD / 0.003**2 + np.eye(K) / 0.3**2
    base[np.arange(K), np.arange(K)] += 1 / 0.02**2
    kz = np.clip(((P[:, 2] - zk[0]) / h).astype(int), 0, K - 1)
    cw = np.zeros((K, S))
    for it in range(iters):
        band = 0.03 if it < 3 else 0.015
        r = np.interp(P[:, 2], zk, R)
        cx = off[kz, sc, 0]
        cy = off[kz, sc, 1]
        near = np.abs(np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) - r) < 0.05
        cnt = np.zeros((K, S))
        np.add.at(cnt, (kz[near], sc[near]), 1)
        cap = np.minimum(1.0, neff / np.maximum(cnt, 1))
        A, g = base.copy(), np.zeros(n)
        g[:K] += (taper_R - R) / 0.02**2 - DD @ R / 0.0015**2
        for s in range(S):
            for q in (0, 1):
                j = K + 2 * (np.arange(K) * S + s) + q
                g[j] -= DD @ off[:, s, q] / 0.003**2 + off[:, s, q] / 0.3**2
        cw[:] = 0
        _joint(Q[near], sc[near].astype(np.int64), off, zk[0], h, K, S, R, band, sig, cap, A, g, cw)
        dl = cho_solve(cho_factor(A, lower=True, check_finite=False), g, check_finite=False)
        dl = np.clip(dl, -0.02, 0.02)
        R = np.clip(R + dl[:K], 0.006, 0.4)
        off = off + dl[K:].reshape(K, S, 2)
        if it > 5 and np.abs(dl).max() < 2e-4:
            break
    return off, R, cw

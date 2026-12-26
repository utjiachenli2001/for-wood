"""Circle consensus on slices of the merged cloud (scans not separated).

The Finnish reference diameters behave like robust circle fits to the merged
cloud: where the scans are displaced against each other, the reference circle
follows the arcs that agree best. These estimates imitate that behaviour and are
offered to the regression next to the physically better scan-wise fit."""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _score(x, y, a, b, R, tol):
    s = 0.0
    for i in range(len(x)):
        e = abs(np.sqrt((x[i] - a) ** 2 + (y[i] - b) ** 2) - R) / tol
        if e < 1:
            s += 1 - e * e
    return s


@njit(cache=True)
def _inside(x, y, a, b, R):
    s = 0.0
    for i in range(len(x)):
        if (x[i] - a) ** 2 + (y[i] - b) ** 2 < R * R:
            s += 1
    return s


@njit(cache=True)
def thin2d(x, y, c):
    ix, iy = np.floor(x / c).astype(np.int64), np.floor(y / c).astype(np.int64)
    key = (ix + 5000) * 10000 + iy + 5000
    o = np.argsort(key)
    keep = np.ones(len(x), np.bool_)
    for i in range(1, len(o)):
        if key[o[i]] == key[o[i - 1]]:
            keep[o[i]] = False
    return x[keep], y[keep]


@njit(cache=True)
def _candidates(x, y, rlo, rhi, cmax, tol, n_hyp, seed, pen, M):
    """The M best distinct circles of a slice."""
    np.random.seed(seed)
    n = len(x)
    C = np.zeros((M, 4))
    C[:, 3] = -1e9
    for h in range(n_hyp):
        i, j, k = np.random.randint(n), np.random.randint(n), np.random.randint(n)
        ax, ay = x[j] - x[i], y[j] - y[i]
        bx, by = x[k] - x[i], y[k] - y[i]
        d = 2 * (ax * by - ay * bx)
        if abs(d) < 1e-6:
            continue
        u, v = ax * ax + ay * ay, bx * bx + by * by
        cx, cy = (by * u - ay * v) / d, (ax * v - bx * u) / d
        R = np.sqrt(cx * cx + cy * cy)
        cx, cy = cx + x[i], cy + y[i]
        if R < rlo or R > rhi or cx * cx + cy * cy > cmax * cmax:
            continue
        s = _score(x, y, cx, cy, R, tol)
        if pen > 0:
            s -= pen * _inside(x, y, cx, cy, R - 2 * tol)
        if s <= C[M - 1, 3]:
            continue
        # replace a similar weaker circle or the worst one
        q, dup = M - 1, False
        for m in range(M):
            if C[m, 3] > -1e8 and abs(C[m, 0] - cx) + abs(C[m, 1] - cy) + abs(C[m, 2] - R) < 0.012:
                dup, q = True, m
                break
        if dup and C[q, 3] >= s:
            continue
        C[q, 0], C[q, 1], C[q, 2], C[q, 3] = cx, cy, R, s
        while q > 0 and C[q, 3] > C[q - 1, 3]:
            for r in range(4):
                C[q, r], C[q - 1, r] = C[q - 1, r], C[q, r]
            q -= 1
    return C


def consensus_path(P, z, zk, c0, Rk, step=0.25, hw=0.05, tol=0.006, cell=0.004, n_hyp=500, pen=0.4, M=20, cmax=0.22, span=(0.55, 1.45), wR=1.0, wc=0.5):
    """Smoothest strong sequence of consensus circles from the ground to the top.
    Returns heights, radius, centre and relative support."""
    h = np.arange(z[0] + 0.3, z[-1] - 0.3, step)
    cand = []
    for i, zz in enumerate(h):
        R0 = float(np.interp(zz, zk, Rk))
        a, b = np.searchsorted(z, [zz - hw, zz + hw])
        x = (P[a:b, 0] - np.interp(zz, zk, c0[:, 0])).astype(np.float64)
        y = (P[a:b, 1] - np.interp(zz, zk, c0[:, 1])).astype(np.float64)
        k = np.hypot(x, y) < R0 * 1.3 + cmax
        x, y = x[k], y[k]
        if len(x) >= 12:
            x, y = thin2d(x, y, cell)
            if len(x) > 1500:
                q = np.linspace(0, len(x) - 1, 1500).astype(int)
                x, y = x[q], y[q]
            C = _candidates(x, y, span[0] * R0, span[1] * R0, cmax, tol, n_hyp, i + 1, pen, M)
            C = C[C[:, 3] > 0]
            if len(C):
                C[:, 3] /= max(2 * np.pi * R0 / cell, 1.0)  # share of the full circle
        else:
            C = np.zeros((0, 4))
        # a weak candidate keeps the path alive where nothing is seen
        cand.append(np.vstack([C, [[0.0, 0.0, R0, 0.0]]]))
    un = [-np.minimum(c[:, 3], 1.0) * 1.5 for c in cand]
    cost, back = [un[0]], [None]
    for i in range(1, len(h)):
        A, B = cand[i - 1], cand[i]
        r0, r1 = np.interp(h[i - 1], zk, Rk), np.interp(h[i], zk, Rk)
        dr = (B[:, None, 2] - A[None, :, 2] - (r1 - r0)) / 0.01
        dc = np.hypot(B[:, None, 0] - A[None, :, 0], B[:, None, 1] - A[None, :, 1]) / 0.02
        t = wR * np.minimum(np.abs(dr), 4) * 0.3 + wc * np.minimum(dc, 4) * 0.3 + cost[-1][None]
        back.append(t.argmin(1))
        cost.append(t.min(1) + un[i])
    j = int(cost[-1].argmin())
    path = [j]
    for i in range(len(h) - 1, 0, -1):
        j = int(back[i][j])
        path.append(j)
    path = path[::-1]
    C = np.array([cand[i][path[i]] for i in range(len(h))])
    return h, C[:, 2], C[:, :2], C[:, 3]


@njit(cache=True)
def _describe(x, y, C, tol, nb):
    """Per candidate: share of angular bins with inliers, longest gap, points inside."""
    out = np.zeros((len(C), 3))
    for m in range(len(C)):
        a, b, R = C[m, 0], C[m, 1], C[m, 2]
        hit = np.zeros(nb, np.int64)
        ins, inl = 0, 0
        for i in range(len(x)):
            dx, dy = x[i] - a, y[i] - b
            d = np.sqrt(dx * dx + dy * dy)
            if abs(d - R) < tol:
                q = int((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * nb)
                hit[min(max(q, 0), nb - 1)] += 1
                inl += 1
            elif d < R - 2 * tol:
                ins += 1
        out[m, 0] = np.sum(hit > 0) / nb
        g, best = 0, 0
        for i in range(2 * nb):
            g = g + 1 if hit[i % nb] == 0 else 0
            best = max(best, g)
        out[m, 1] = min(best, nb) / nb
        out[m, 2] = ins / max(inl + ins, 1)
    return out


def candidate_sets(P, z, zk, c0, Rk, step=0.25, hw=0.1, tol=0.006, cell=0.004, n_hyp=800, pen=0.4, M=24, cmax=0.22, span=(0.5, 1.5)):
    """h (n,), A (n, M, 7): cx, cy, R, support, coverage, gap, inside; NaN where empty."""
    h = np.arange(z[0] + 0.3, z[-1] - 0.3, step)
    A = np.full((len(h), M, 7), np.nan)
    for i, zz in enumerate(h):
        R0 = float(np.interp(zz, zk, Rk))
        a, b = np.searchsorted(z, [zz - hw, zz + hw])
        x = (P[a:b, 0] - np.interp(zz, zk, c0[:, 0])).astype(np.float64)
        y = (P[a:b, 1] - np.interp(zz, zk, c0[:, 1])).astype(np.float64)
        k = np.hypot(x, y) < R0 * 1.3 + cmax
        x, y = x[k], y[k]
        if len(x) < 12:
            continue
        x, y = thin2d(x, y, cell)
        if len(x) > 1500:
            q = np.linspace(0, len(x) - 1, 1500).astype(int)
            x, y = x[q], y[q]
        C = _candidates(x, y, span[0] * R0, span[1] * R0, cmax, tol, n_hyp, i + 1, pen, M)
        C = C[C[:, 3] > 0]
        if len(C):
            C[:, 3] /= max(2 * np.pi * R0 / cell, 1.0)
            A[i, : len(C), :4] = C
            A[i, : len(C), 4:] = _describe(x, y, C, tol, 36)
    return h, A


@njit(cache=True)
def _viterbi(A, r0, w):
    """w: support, coverage, inside, prior radius, change radius, change centre, cap, empty."""
    n, M = A.shape[0], A.shape[1]
    K = M + 1
    U = np.full((n, K), 1e9)
    S = np.zeros((n, K, 3))
    for i in range(n):
        for m in range(M):
            if not np.isnan(A[i, m, 2]):
                S[i, m] = A[i, m, :3]
                U[i, m] = -w[0] * min(A[i, m, 3], 1.0) - w[1] * A[i, m, 4] + w[2] * A[i, m, 6] + w[3] * min(abs(A[i, m, 2] - r0[i]) / 0.01, w[6])
        S[i, M, 2] = r0[i]
        U[i, M] = w[7]
    B = np.zeros((n, K), np.int64)
    cost = U[0].copy()
    for i in range(1, n):
        new = np.zeros(K)
        for m in range(K):
            if U[i, m] > 1e8:
                new[m] = 1e9
                continue
            best, arg = 1e18, 0
            for q in range(K):
                if cost[q] > 1e8:
                    continue
                dr = abs((S[i, m, 2] - S[i - 1, q, 2]) - (r0[i] - r0[i - 1])) / 0.01
                dc = np.sqrt((S[i, m, 0] - S[i - 1, q, 0]) ** 2 + (S[i, m, 1] - S[i - 1, q, 1]) ** 2) / 0.02
                c = cost[q] + w[4] * min(dr, w[6]) + w[5] * min(dc, w[6])
                if c < best:
                    best, arg = c, q
            new[m] = best + U[i, m]
            B[i, m] = arg
        cost = new
    path = np.zeros(n, np.int64)
    path[-1] = np.argmin(cost)
    for i in range(n - 1, 0, -1):
        path[i - 1] = B[i, path[i]]
    return path


def best_path(h, A, zk, Rk, w):
    r0 = np.interp(h, zk, Rk)
    p = _viterbi(A, r0, np.asarray(w, float))
    M = A.shape[1]
    e = p == M
    q = np.minimum(p, M - 1)
    out = A[np.arange(len(h)), q].copy()
    out[e] = 0.0
    out[e, 2] = r0[e]
    return out  # cx, cy, R, support, coverage, gap, inside

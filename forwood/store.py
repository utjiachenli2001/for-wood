"""All point clouds in stem coordinates on the GPU, and random or regular crops
of them as unrolled volumes (height x azimuth x distance from the bark)."""
from __future__ import annotations

import math

import numpy as np
import torch

from .scoring import source_of

SRC = {"FI": 0, "NO": 1, "SE": 2}
# distance from the fitted bark in metres: shells for the unrolled view
SHELLS = [-0.05, -0.02, -0.008, 0.004, 0.015, 0.03, 0.05, 0.08, 0.12, 0.18, 0.26, 0.36, 0.5, 0.7, 1.0]
RMAX = 1.7


GRID0, GRIDN = -1.0, 4000  # lookup tables: heights from -1 m in steps of 1 cm


def stem_coordinates(P, fr):
    """Offsets of all points from the centre line of their own scan, and the common
    radius at their height."""
    z, zk = P[:, 2], fr["z"]
    h = zk[1] - zk[0]
    q = np.clip((z - zk[0]) / h, 0, len(zk) - 1.001)
    k = q.astype(np.int64)
    f = (q - k).astype(np.float32)
    s = fr["sc"].astype(np.int64) if len(fr["sc"]) == len(P) else np.zeros(len(P), np.int64)
    c0, off, R = fr["c0"].astype(np.float32), fr["off"].astype(np.float32), fr["R"].astype(np.float32)
    lin = lambda T0, T1: T0 * (1 - f) + T1 * f
    dx = P[:, 0] - lin(c0[k, 0], c0[k + 1, 0]) - lin(off[k, s, 0], off[k + 1, s, 0])
    dy = P[:, 1] - lin(c0[k, 1], c0[k + 1, 1]) - lin(off[k, s, 1], off[k + 1, s, 1])
    return dx, dy, lin(R[k], R[k + 1]), s


def build_store(trees, pts_dir, frame_dir, out, rmax=RMAX):
    """Stem coordinates of all points near the stem, written to one file."""
    z, th, rh, it, off, top, low, Rg, tab = [], [], [], [], [0], [], [], [], []
    grid = GRID0 + 0.01 * np.arange(GRIDN)
    for t in trees:
        d = np.load(f"{pts_dir}/{t}.npz")
        a = np.load(f"{frame_dir}/{t}.npz")
        P, I = d["P"], d["I"].astype(np.float32)
        zz = P[:, 2]
        dx, dy, R, _ = stem_coordinates(P, a)
        r = np.hypot(dx, dy)
        k = r < rmax + 0.1
        lo, hi = np.percentile(I[k][::5], [2, 98])
        z.append(zz[k])
        th.append(np.arctan2(dy[k], dx[k]).astype(np.float32))
        rh.append((r[k] - R[k]).astype(np.float32))
        it.append(np.clip((I[k] - lo) / max(hi - lo, 1.0), 0, 1.2).astype(np.float16))
        tab.append(off[-1] + np.searchsorted(zz[k], grid))
        off.append(off[-1] + int(k.sum()))
        top.append(float(zz[-1]))
        low.append(float(a["zlow"]))
        Rg.append(np.interp(grid, a["z"], a["R"]))
    torch.save(dict(trees=list(trees), z=torch.from_numpy(np.concatenate(z)), th=torch.from_numpy(np.concatenate(th)),
                    rh=torch.from_numpy(np.concatenate(rh)), it=torch.from_numpy(np.concatenate(it)), off=off, top=top, low=low,
                    Rg=torch.tensor(np.array(Rg), dtype=torch.float32), tab=torch.tensor(np.array(tab), dtype=torch.int64)), out)


class TreeStore:
    def __init__(self, path, device="cuda"):
        d = torch.load(path, weights_only=True, mmap=True)
        self.trees, self.dev = d["trees"], device
        self.src = torch.tensor([SRC[source_of(t)] for t in self.trees], device=device)
        self.z, self.th, self.rh = (d[k].to(device) for k in ("z", "th", "rh"))
        self.it = d["it"].to(device).float()
        self.Rg, self.tab = d["Rg"].to(device), d["tab"].to(device)
        self.top, self.low = d["top"], d["low"]
        self.topt = torch.tensor(self.top, device=device, dtype=torch.float32)
        self.lowt = torch.tensor(self.low, device=device, dtype=torch.float32)
        self.index = {t: i for i, t in enumerate(self.trees)}

    def look(self, table, i, z):
        """Linear interpolation in a (tree, height) table; i (B,), z (B, n)."""
        q = ((z - GRID0) * 100).clamp(0, GRIDN - 1.001)
        k = q.long()
        f = q - k
        T = table[i]
        return T.gather(1, k) * (1 - f) + T.gather(1, k + 1) * f

    def slices(self, i, z0, z1):
        a = ((z0 - GRID0) * 100).floor().long().clamp(0, GRIDN - 1)
        b = ((z1 - GRID0) * 100).ceil().long().clamp(0, GRIDN - 1)
        a, b = self.tab[i, a], self.tab[i, b]
        n = b - a
        c = torch.repeat_interleave(torch.arange(len(i), device=self.dev), n)
        base = torch.cumsum(n, 0) - n
        return torch.arange(len(c), device=self.dev) + (a - base)[c], c


def smooth_noise(B, n, knots, dev):
    """Smooth random curves (B, n) with unit variance at the knots."""
    k = torch.randn(B, 1, knots, device=dev)
    return torch.nn.functional.interpolate(k, size=n, mode="linear", align_corners=True)[:, 0]


class Cropper:
    """Turns points of the store into network inputs on the GPU."""

    def __init__(self, store, nz=512, dz=0.01, nt=48, br_dz=0.02, br_nt=16, br_nr=32, br_dr=0.045):
        self.s = store
        self.nz, self.dz, self.nt = nz, dz, nt
        self.br = (br_dz, br_nt, br_nr, br_dr)
        self.edges = torch.tensor(SHELLS, device=store.dev)

    def make(self, ids, z0, nz=None, aug=None, views=("bark", "branch")):
        """ids: tree indices; z0: lower end of each crop. Returns a dict of tensors.
        aug: dict of per-crop parameters or None."""
        s, dev = self.s, self.s.dev
        nz = nz or self.nz
        L = nz * self.dz
        B = len(ids)
        z0 = torch.as_tensor(z0, dtype=torch.float32, device=dev)
        ids = torch.as_tensor(ids, device=dev)
        sc = aug["scale"] if aug else torch.ones(B, device=dev)
        lo, hi = z0, z0 + L / sc
        idx, c = s.slices(ids, lo, hi)
        if aug is not None:
            keep = torch.rand(len(idx), device=dev) < aug["keep"][c]
            idx, c = idx[keep], c[keep]
        z, th, rh, it = s.z[idx], s.th[idx], s.rh[idx], s.it[idx]
        zz = (z - lo[c]) * sc[c]
        if aug is not None:
            u = (zz / self.dz).long().clamp(0, nz - 1)
            # axis error: a smooth shift of the centre, and a radius error
            cu = c * nz + u
            sx, sy, sr = aug["cx"].reshape(-1)[cu], aug["cy"].reshape(-1)[cu], aug["cr"].reshape(-1)[cu]
            rh = rh + sx * torch.cos(th) + sy * torch.sin(th) + sr
            th = aug["flip"][c] * th + aug["rot"][c]
            # local stem radius is unknown here; the angular effect of the shift is ignored
            nse = aug["noise"][c]
            rh = rh + nse * torch.randn_like(rh)
            zz = zz + nse * torch.randn_like(zz)
            it = (it * aug["igain"][c] + aug["ioff"][c]).clamp(0, 1.5) * aug["iuse"][c]
            # occlusion: an angular sector is thinned over a range of heights
            d = torch.remainder(th - aug["occ_t"][c] + math.pi, 2 * math.pi) - math.pi
            occ = (d.abs() < aug["occ_w"][c]) & (zz > aug["occ_a"][c]) & (zz < aug["occ_b"][c])
            ok = ~(occ & (torch.rand(len(d), device=dev) < 0.95)) & (zz >= 0) & (zz < L)
        else:
            ok = (zz >= 0) & (zz < L)
        zz, th, rh, it, c = zz[ok], th[ok], rh[ok], it[ok], c[ok]
        th = torch.remainder(th, 2 * math.pi)
        out = {}
        if "bark" in views:
            nt, nr = self.nt, len(self.edges) - 1
            iz = (zz / self.dz).long().clamp(0, nz - 1)
            ia = (th / (2 * math.pi) * nt).long().clamp(0, nt - 1)
            ir = torch.bucketize(rh, self.edges) - 1
            ok = (ir >= 0) & (ir < nr)
            f = ((c * nr + ir) * nz + iz) * nt + ia
            f, w = f[ok], it[ok]
            n = B * nr * nz * nt
            cnt = torch.zeros(n, device=dev).index_add_(0, f, torch.ones_like(w))
            inten = torch.zeros(n, device=dev).index_add_(0, f, w) / cnt.clamp(min=1)
            cnt = cnt.view(B, nr, nz, nt)
            inten = inten.view(B, nr, nz, nt)
            # relief of the bark
            ok = rh.abs() < 0.04
            g = ((c * nz + iz) * nt + ia)[ok]
            m = B * nz * nt
            rc = torch.zeros(m, device=dev).index_add_(0, g, torch.ones_like(rh[ok]))
            r1 = torch.zeros(m, device=dev).index_add_(0, g, rh[ok]) / rc.clamp(min=1)
            r2 = torch.zeros(m, device=dev).index_add_(0, g, rh[ok] ** 2) / rc.clamp(min=1)
            sd = (r2 - r1**2).clamp(min=0).sqrt()
            rel = torch.stack([r1 * 50, sd * 50, (rc > 0).float()]).view(3, B, nz, nt).transpose(0, 1)
            out["bark"] = torch.cat([torch.log1p(cnt) * 0.7, inten, rel], 1)
        if "branch" in views:
            bdz, bt, bn, bdr = self.br
            bz = int(round(L / bdz))
            iz = (zz / bdz).long().clamp(0, bz - 1)
            ia = (th / (2 * math.pi) * bt).long().clamp(0, bt - 1)
            ir = ((rh + 0.06) / bdr).floor().long()
            ok = (ir >= 0) & (ir < bn)
            f = (((c * bt + ia) * bz + iz) * bn + ir)[ok]
            w = it[ok]
            n = B * bt * bz * bn
            cnt = torch.zeros(n, device=dev).index_add_(0, f, torch.ones_like(w))
            inten = torch.zeros(n, device=dev).index_add_(0, f, w) / cnt.clamp(min=1)
            frac = torch.zeros(n, device=dev).index_add_(0, f, ((zz / bdz) - iz)[ok] - 0.5) / cnt.clamp(min=1)
            br = torch.stack([torch.log1p(cnt) * 0.7, (cnt > 0).float(), inten, frac])
            out["branch"] = br.view(4, B, bt, bz, bn).transpose(0, 1)
        # one-dimensional context for every height bin
        zc = z0[:, None] + (torch.arange(nz, device=dev)[None] + 0.5) * self.dz / sc[:, None]
        top, low = s.topt[ids][:, None], s.lowt[ids][:, None]
        H = top - low
        R = s.look(s.Rg, ids, zc)
        n1 = torch.zeros(B * nz, device=dev).index_add_(0, c * nz + (zz / self.dz).long().clamp(0, nz - 1), torch.ones_like(zz)).view(B, nz)
        inside = ((zc >= low - 0.05) & (zc <= top + 0.05)).float()
        out["ctx"] = torch.stack([(zc - low) / H, (zc - low) / 20, (top - zc) / 20, R * 5, H.expand_as(zc) / 30, torch.log1p(n1) / 6, inside], 1)
        out["src"] = s.src[ids]
        out["zc"], out["R"] = zc, R
        return out


def random_aug(B, src, nz, dz, dev, air_p=0.33, full_p=0.45):
    """Per-crop augmentation parameters. TLS crops are thinned over two orders of
    magnitude, so that the network also learns to read sparse clouds."""
    g = lambda lo, hi: torch.rand(B, device=dev) * (hi - lo) + lo
    L = nz * dz
    no = src == 1
    keep = torch.exp(g(math.log(0.015), math.log(1.0)))
    keep = torch.where(torch.rand(B, device=dev) < full_p, torch.ones(B, device=dev), keep)
    keep = torch.where(no, g(0.35, 1.3).clamp(max=1), keep)
    noise = torch.where(torch.rand(B, device=dev) < 0.3, g(0, 0.012), torch.zeros(B, device=dev))
    # a third of the TLS crops imitates airborne scans: few and noisy points
    air = ~no & (torch.rand(B, device=dev) < air_p)
    keep = torch.where(air, torch.exp(g(math.log(0.012), math.log(0.12))), keep)
    noise = torch.where(air, g(0.008, 0.03), noise)
    a = dict(
        scale=torch.exp(g(math.log(0.85), math.log(1.18))),
        keep=keep,
        flip=torch.where(torch.rand(B, device=dev) < 0.5, 1.0, -1.0),
        rot=g(0, 2 * math.pi),
        noise=noise,
        igain=g(0.7, 1.3),
        ioff=g(-0.15, 0.15),
        iuse=(torch.rand(B, device=dev) < 0.8).float(),
        occ_t=g(0, 2 * math.pi),
        occ_w=torch.where(torch.rand(B, device=dev) < 0.4, g(0.3, 1.6), torch.zeros(B, device=dev)),
    )
    c = g(0, L)
    w = g(0.2, 1.5)
    a["occ_a"], a["occ_b"] = c - w, c + w
    amp = torch.where(no | air, g(0, 0.04), g(0, 0.012))[:, None]
    a["cx"] = smooth_noise(B, nz, 6, dev) * amp
    a["cy"] = smooth_noise(B, nz, 6, dev) * amp
    a["cr"] = smooth_noise(B, nz, 6, dev) * amp * 0.7 + torch.randn(B, 1, device=dev) * amp * 0.5
    return a

"""Training and prediction of the networks."""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .model import NETS, VIEWS
from .store import GRID0, GRIDN, Cropper, random_aug

OUT = 5


class Labels:
    def __init__(self, store, whorls, stems, shift=None):
        """shift: optional height correction of the whorl labels of a tree (m)."""
        dev = store.dev
        n = len(store.trees)
        m = max([len(whorls.get(t, [])) for t in store.trees] + [1])
        self.w = torch.full((n, m), 1e6, device=dev)
        self.top = torch.full((n,), -1e6, device=dev)
        self.first = torch.full((n,), 1e6, device=dev)
        grid = GRID0 + 0.01 * np.arange(GRIDN)
        Dg, Dm = np.zeros((n, GRIDN), np.float32), np.zeros((n, GRIDN), np.float32)
        for i, t in enumerate(store.trees):
            if t in whorls:
                r = np.sort(whorls[t]) + (shift or {}).get(t, 0.0)
                self.w[i, : len(r)] = torch.tensor(r, dtype=torch.float32, device=dev)
                self.top[i], self.first[i] = float(r[-1]), float(r[0])
            if t in stems:
                z, d = stems[t]
                Dg[i], Dm[i] = np.interp(grid, z, d), (grid >= z[0]) & (grid <= z[-1])
        self.Dg, self.Dm = torch.tensor(Dg, device=dev), torch.tensor(Dm, device=dev)


SIGMA = (0.010, 0.010, 0.010)  # width of a label in the target density (m): FI, NO, SE


def losses(out, x, ids, lab, store, aug, dz, sig=None, wts=(1.0, 0.25, 0.10, 0.10)):
    dev = out.device
    zc = x["zc"]
    sc = aug["scale"][:, None] if aug is not None else torch.ones(len(ids), 1, device=dev)
    I = torch.as_tensor(ids, device=dev)
    w = lab.w[I]
    # distances in the stretched space, the tolerance stays 5 cm there
    d = (zc[:, :, None] - w[:, None, :]) * sc[:, :, None]
    sg = torch.tensor(sig or SIGMA, device=dev)[x["src"]][:, None, None]
    t = (torch.exp(-0.5 * (d / sg) ** 2) * dz / (sg * math.sqrt(2 * math.pi))).sum(-1).clamp(max=1)
    hit = (d.abs().amin(-1) <= 0.05).float()
    top, first = lab.top[I][:, None], lab.first[I][:, None]
    inside = x["ctx"][:, 6]
    m = ((zc - top) * sc <= 0.05).float() * inside
    nm = m.sum().clamp(min=1)
    l1 = (F.binary_cross_entropy_with_logits(out[:, 0], t, reduction="none") * m).sum() / nm * 10
    l2 = (F.binary_cross_entropy_with_logits(out[:, 4], hit, reduction="none") * m).sum() / nm
    ni = inside.sum().clamp(min=1)
    l3 = (F.binary_cross_entropy_with_logits(out[:, 1], (zc <= top).float(), reduction="none") * inside).sum() / ni
    l3 = l3 + (F.binary_cross_entropy_with_logits(out[:, 2], (zc >= first).float(), reduction="none") * inside).sum() / ni
    rt = (store.look(lab.Dg, I, zc) / 2 - x["R"]) * 100
    rm = (store.look(lab.Dm, I, zc) > 0.99).float()
    if aug is not None:
        rt = rt + aug["cr"] * 100
    l4 = (F.smooth_l1_loss(out[:, 3], rt.clamp(-6, 6), reduction="none", beta=0.5) * rm).sum() / rm.sum().clamp(min=1)
    return wts[0] * l1 + wts[1] * l2 + wts[2] * l3 + wts[3] * l4, (l1.detach(), l2.detach(), l3.detach(), l4.detach())


def train_model(store, lab, ids, net="bark", steps=2500, batch=24, nz=512, lr=2e-3, seed=0, srcp=(0.45, 0.30, 0.25), log=None, ema=0.998, wd=0.02, sig=None):
    dev = store.dev
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    crop = Cropper(store, nz=nz)
    model = NETS[net]().to(dev)
    shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}
    dec = [p for p in model.parameters() if p.ndim > 1]
    nod = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=dec, weight_decay=wd), dict(params=nod, weight_decay=0.0)], lr=lr, betas=(0.9, 0.98), fused=True)
    src = store.src.cpu().numpy()
    pools = [np.array([i for i in ids if src[i] == s]) for s in range(3)]
    p = np.array(srcp) * np.array([len(q) > 0 for q in pools])
    p = p / p.sum()
    L = nz * crop.dz
    t0, acc = time.time(), []
    for it in range(steps):
        warm = min((it + 1) / 150, 1.0)
        f = warm * (0.5 * (1 + math.cos(math.pi * it / steps)) * 0.98 + 0.02)
        for g in opt.param_groups:
            g["lr"] = lr * f
        s = rng.choice(3, size=batch, p=p)
        tid = [int(rng.choice(pools[k])) for k in s]
        z0 = []
        for i in tid:
            hi = min(store.top[i], float(lab.top[i]) + 1.5) - 0.8 * L
            lo = store.low[i] - 0.2 * L
            z0.append(rng.uniform(lo, max(hi, lo + 0.1)))
        aug = random_aug(batch, store.src[torch.as_tensor(tid, device=dev)], nz, crop.dz, dev)
        x = crop.make(tid, z0, aug=aug, views=VIEWS[net])
        # context features must not identify the tree exactly
        x["ctx"][:, 3] += aug["cr"] * -5
        x["ctx"][:, 4] *= 1 + 0.08 * torch.randn(batch, 1, device=dev)
        x["ctx"][:, :3] *= 1 + 0.04 * torch.randn(batch, 1, 1, device=dev)
        with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16):
            out = model(x)
        loss, parts = losses(out.float(), x, tid, lab, store, aug, crop.dz, sig)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            e = min(ema, (it + 1) / (it + 20))
            v = [v for v in model.state_dict().values()]
            torch._foreach_lerp_(list(shadow.values()), v, 1 - e)
        acc.append(torch.stack(parts))
        if log and (it + 1) % 250 == 0:
            a = torch.stack(acc).mean(0).tolist()
            acc = []
            log(f"{net} seed {seed} it {it+1} loss " + " ".join(f"{v:.4f}" for v in a) + f" {time.time()-t0:.0f}s")
    model.load_state_dict(shadow)
    return model.eval()


@torch.no_grad()
def predict_windows(store, model, i, net, tta=4, as_src=None, nz=512, stride=192, batch=16):
    """Outputs for one whole tree as an array with the rows
      z, label density per bin of 1 cm, P(not above the highest label),
      P(not below the lowest label), radius (m), P(a label within 5 cm).
    The tree is read in overlapping windows of the training length, so that the
    normalisation layers see the same extent as in training, and in tta rotated and
    mirrored views. as_src: read the tree with the labelling habits of a source."""
    dev = store.dev
    crop = Cropper(store, nz=nz)
    dz = crop.dz
    lo = store.low[i] - 0.3
    n = int(math.ceil((store.top[i] + 0.3 - lo) / dz / 8)) * 8
    starts = list(range(0, max(n - nz, 0) + 1, stride))
    if starts[-1] + nz < n:
        starts.append(n - nz)
    pos = torch.arange(nz, device=dev, dtype=torch.float32)
    w0 = torch.minimum(pos + 1, nz - pos).clamp(max=96) / 96
    acc, wsum = torch.zeros(OUT, n + nz, device=dev), torch.zeros(n + nz, device=dev)
    jobs = [(s, k) for k in range(tta) for s in starts]
    for a in range(0, len(jobs), batch):
        J = jobs[a : a + batch]
        B = len(J)
        s = torch.tensor([j[0] for j in J], device=dev)
        k = torch.tensor([j[1] for j in J], device=dev, dtype=torch.float32)
        one, zero = torch.ones(B, device=dev), torch.zeros(B, device=dev)
        aug = dict(scale=one, keep=one, flip=torch.where(k % 2 == 0, 1.0, -1.0), rot=2 * math.pi * (k + 0.37 * (k % 3)) / tta, noise=zero, igain=one, ioff=zero, iuse=one,
                   occ_t=zero, occ_w=zero, occ_a=zero, occ_b=zero, cx=torch.zeros(B, nz, device=dev), cy=torch.zeros(B, nz, device=dev), cr=torch.zeros(B, nz, device=dev))
        x = crop.make([i] * B, lo + s.float() * dz, aug=aug, views=VIEWS[net])
        if as_src is not None:
            x["src"] = torch.full_like(x["src"], as_src)
        with torch.autocast(torch.device(dev).type, dtype=torch.bfloat16):
            o = model(x).float()
        o = torch.cat([o[:, :3].sigmoid(), o[:, 3:4], o[:, 4:5].sigmoid()], 1)
        for b in range(B):
            q = int(s[b])
            w = w0.clone()
            if q == 0:  # the ends of the tree have no neighbouring window
                w[: nz // 2] = 1
            if q == starts[-1]:
                w[nz // 2 :] = 1
            acc[:, q : q + nz] += o[b] * w
            wsum[q : q + nz] += w
    o = (acc / wsum.clamp(min=1e-6))[:, :n]
    z = lo + (torch.arange(n, device=dev) + 0.5) * dz
    r = store.look(store.Rg, torch.tensor([i], device=dev), z[None])[0] + o[3] / 100
    return torch.stack([z, o[0], o[1], o[2], r, o[4]]).cpu().numpy()


def save_net(path, net, model):
    torch.save(dict(net=net, state={k: v.half().cpu() for k, v in model.state_dict().items()}), path)


def load_net(path, device="cuda"):
    d = torch.load(path, weights_only=True)
    m = NETS[d["net"]]().to(device)
    m.load_state_dict({k: v.float() for k, v in d["state"].items()})
    return d["net"], m.eval()

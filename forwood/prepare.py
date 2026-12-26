"""From one LAZ file to everything the later steps need: the sorted cloud, the stem
frame (centre line per scan and radius), stem measurements and candidate circles."""
from __future__ import annotations

import os

import laspy
import numpy as np

from .axis import stem_axis, taper
from .ransac import candidate_sets, consensus_path
from .scans import joint_refine, split_scans, track
from .scoring import source_of
from .stemfeat import tree_features

CANDIDATES = dict(a=dict(hw=0.10, tol=0.006), c=dict(hw=0.20, tol=0.006))
# consensus paths with fixed weights (more variety for the regression)
PATHS = dict(p6=dict(tol=0.006), p10=dict(tol=0.010, wR=3.0, wc=1.5), p6l=dict(tol=0.006, wR=0.3, wc=0.15, hw=0.1))


def read_cloud(path):
    """Points sorted by height, relative to a local origin; order = index in the file."""
    las = laspy.read(path)
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    o = np.array([np.floor(x.mean()), np.floor(y.mean())])
    P = np.c_[x - o[0], y - o[1], z].astype(np.float32)
    k = np.argsort(P[:, 2], kind="stable")
    return P[k], np.asarray(las.intensity).astype(np.uint16)[k], o, k


def scan_frame(P, order, a):
    """The Finnish files hold the scans one after the other. The wind moved the stems
    between the scans, so every scan gets its own centre line, with one common radius."""
    z = P[:, 2]
    cx, cy, R = (np.interp(z, a["z"], a["c"][:, j]) for j in range(3))
    dist = np.hypot(P[:, 0] - cx, P[:, 1] - cy)
    near = np.zeros(len(P), bool)
    near[order] = dist < np.maximum(R, 0.06) + 0.15
    zf = np.empty(len(P), np.float32)
    zf[order] = z
    sc = split_scans(zf, near)[order]
    S = int(sc.max()) + 1
    q = dist < R + 0.45
    Pn, sn = P[q], sc[q].astype(np.int64)
    zk = a["z"]
    tp = taper(zk - float(a["zlow"]), float(a["H"]), 1.0)
    C, Rt, W, N = track(Pn, sn, S, zk, a["c"], tp[1:] / tp[:-1], zk[1] - zk[0])
    rb = np.median(Rt[4:14] / tp[4:14])
    off, R, cw = joint_refine(Pn, sn, S, zk, a["c"], C, Rt, tp * rb)
    return dict(z=zk, c0=a["c"], off=off, R=R, cw=cw, sc=sc, Rt=Rt)


def plain_frame(a):
    K = len(a["z"])
    return dict(z=a["z"], c0=a["c"], off=np.zeros((K, 1, 2)), R=a["c"][:, 2], cw=a["w"][:, None], sc=np.zeros(1, np.uint8), Rt=a["c"][:, 2])


def prepare_tree(path, out):
    tree = os.path.basename(path)[:-4]
    if all(os.path.exists(f"{out}/{d}/{tree}.npz") for d in ("pts", "frame", "feat")):
        return tree
    src = source_of(tree)
    P, I, o, order = read_cloud(path)
    a = stem_axis(P, src == "NO")
    fr = scan_frame(P, order, a) if src == "FI" else plain_frame(a)
    fr.update({k: a[k] for k in ("zlow", "H", "r_bh", "apex", "ev", "w")})
    h, F, names = tree_features(P, fr, src == "NO")
    np.savez(f"{out}/pts/{tree}.npz", P=P, I=I, o=o)
    np.savez(f"{out}/frame/{tree}.npz", **fr)
    if src != "NO":
        cand = {}
        for k, c in CANDIDATES.items():
            cand["h"], cand[k] = candidate_sets(P, P[:, 2], fr["z"], fr["c0"], fr["R"], **c)
            cand[k] = cand[k].astype(np.float32)
        for k, c in PATHS.items():
            _, R, C, q = consensus_path(P, P[:, 2], fr["z"], fr["c0"], fr["R"], **c)
            cand[k] = np.c_[C, R, q]
        np.savez(f"{out}/cand/{tree}.npz", **cand)
    np.savez(f"{out}/feat/{tree}.npz", h=h, F=F, names=names)
    return tree

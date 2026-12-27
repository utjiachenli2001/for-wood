"""The stages of training and prediction, shared by all scripts."""
from __future__ import annotations

import json
import os
import time

import numpy as np

from .data import load_labels, make_folds, stand_of, tree_ids
from .recipe import FOLDS, STEPS
from .scoring import source_of
from .shift import GRID, fit_shifts, loglik

PLOT_WEIGHT, PRIOR_WIDTH = 6.0, 0.04
WIDTH = 0.010  # standard deviation of a label in the target density (m), FI and SE


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def window_path(work, path, part, views):
    """Keep test previews separate from full predictions for the same weights."""
    prefix = f"test_v{views}" if part == "test" else part
    return f"{work}/out/{prefix}_{os.path.basename(path)[:-3]}.npz"


class Setup:
    def __init__(self, data, work, device="cuda"):
        """device: cuda, cpu (prediction only) or None (no networks needed)."""
        self.data, self.work, self.device = data, work, device
        self.whorls, self.stems = load_labels(data)
        self.train, self.test = tree_ids(data, "train"), tree_ids(data, "test")
        self.fold = make_folds(self.train, FOLDS)
        self.norway = [t for t in self.train if source_of(t) == "NO"]
        self.store = None
        if device:
            from .store import TreeStore

            self.store = TreeStore(f"{work}/store.pt", device)
        for d in ("nets", "out"):
            os.makedirs(f"{work}/{d}", exist_ok=True)

    def top(self, tree):
        """Highest point of a cloud."""
        f = np.load(f"{self.work}/frame/{tree}.npz")
        return float(f["zlow"]) + float(f["H"])

    def net(self, stage, m, fold=None, shift=None, trees=None, steps=STEPS):
        """Trains one network (or loads it if it exists). fold: left out; None: all trees."""
        from .train import Labels, load_net, save_net, train_model

        path = f"{self.work}/nets/{stage}_{m.name}_f{'all' if fold is None else fold}.pt"
        if not os.path.exists(path):
            trees = trees or [t for t in self.train if fold is None or self.fold[t] != fold]
            lab = Labels(self.store, self.whorls, self.stems, shift=shift)
            seed = 100 * m.seed + (0 if fold is None else fold + 1)
            log("training", os.path.basename(path), "on", len(trees), "trees")
            model = train_model(self.store, lab, [self.store.index[t] for t in trees], net=m.kind, steps=steps, seed=seed, sig=(WIDTH, m.width, WIDTH), log=log)
            save_net(path + ".tmp", m.kind, model)
            os.replace(path + ".tmp", path)
        return path, load_net(path, self.device)[1]

    def read(self, path, model, kind, trees, as_src=None, part="cv", views=4):
        """Outputs of one network for a list of trees, kept in out/."""
        f = window_path(self.work, path, part, views)
        if not os.path.exists(f):
            from .train import predict_windows

            r = {t: predict_windows(self.store, model, self.store.index[t], kind, tta=views, as_src=as_src).astype(np.float32) for t in trees}
            np.savez(f + ".tmp.npz", **r)
            os.replace(f + ".tmp.npz", f)
        return dict(np.load(f))


def average(outputs):
    """outputs: list of (kind, dict tree -> array). First the mean over the networks
    of one kind, then the mean over the kinds."""
    acc = {}
    for kind, d in outputs:
        for t, v in d.items():
            acc.setdefault(t, {}).setdefault(kind, []).append(v)
    return {t: np.mean([np.mean(v, 0) for v in k.values()], 0) for t, k in acc.items()}


def estimate_shifts(out, whorls, trees):
    """Shift of every Norwegian training tree from the outputs of networks that did not
    see its labels. Returns posterior means, posteriors, mean and spread of the prior."""
    L = np.array([loglik(out[t][0], out[t][1], np.sort(whorls[t])) for t in trees])
    m, sd, mu, s0, W = fit_shifts(L)
    return dict(zip(trees, map(float, m))), dict(zip(trees, W)), (float(mu), float(s0))


def shift_prior(tree, post, exclude=()):
    """Distribution of the shift of a new tree: the posteriors of the training trees,
    trees of the same plot counted PLOT_WEIGHT times, widened a little."""
    T = [t for t in post if t not in exclude and t != tree]
    q = np.array([PLOT_WEIGHT if stand_of(t) == stand_of(tree) else 1.0 for t in T])
    p = (q[:, None] * np.array([post[t] for t in T])).sum(0) / q.sum()
    k = np.exp(-0.5 * (np.arange(-20, 21) * (GRID[1] - GRID[0]) / PRIOR_WIDTH) ** 2)
    p = np.convolve(p, k / k.sum(), "same") + 1e-5
    return p / p.sum()


def save_shifts(path, mean, post):
    json.dump(dict(mean=mean, post={t: [round(float(v), 6) for v in p] for t, p in post.items()}), open(path, "w"))


def load_shifts(path):
    d = json.load(open(path))
    return d["mean"], {t: np.array(p) for t, p in d["post"].items()}

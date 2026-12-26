"""Labels, tree lists and the fixed validation folds."""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from .scoring import source_of


def tree_ids(root, split):
    return sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{root}/{split}/laz/*.laz"))


def load_labels(root):
    b = pd.read_csv(f"{root}/train/branch_references.csv", dtype={"TreeID": str})
    s = pd.read_csv(f"{root}/train/stem_references.csv", dtype={"TreeID": str}).dropna(subset=["Z", "D"])
    w = {t: np.sort(g.Z.values) for t, g in b.groupby("TreeID")}
    st = {}
    for t, g in s.groupby("TreeID"):
        g = g.sort_values("Z")
        st[t] = (g.Z.values.astype(float), g.D.values.astype(float))
    return w, st


def stand_of(t):
    s = source_of(t)
    if s == "FI":
        return "FI" + t[0]
    return t.split("_")[0]


def make_folds(trees, k=5, seed=2026):
    """Every tree gets one fold; trees of a stand are spread evenly over the folds,
    as in the split into training and test trees of the competition."""
    rng = np.random.default_rng(seed)
    fold, c = {}, 0
    for s in ("FI", "NO", "SE"):
        stands = sorted({stand_of(t) for t in trees if source_of(t) == s})
        for st in stands:
            m = [t for t in trees if stand_of(t) == st]
            rng.shuffle(m)
            for t in m:
                fold[t] = c % k
                c += 1
    return fold

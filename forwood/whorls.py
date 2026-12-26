"""From the outputs of the networks to the list of whorl heights."""
from __future__ import annotations

import numpy as np

from .decode import decode
from .scoring import source_of
from .shift import GRID


def to_labels(p, prior):
    """Density of the visible whorls -> density of the field labels, when the label is
    the visible height minus an unknown shift with the distribution prior on GRID."""
    out = np.zeros_like(p)
    for g, a in zip(GRID, prior):
        if a < 1e-4:
            continue
        k = int(round(g / 0.01))
        q = np.roll(p, -k)
        if k > 0:
            q[-k:] = 0
        elif k < 0:
            q[:-k] = 0
        out += a * q
    return out


def whorl_heights(tree, out, prior=None, top=np.inf):
    """out: array with the rows z, density, below, start, radius, hit (see train.py);
    top: highest point of the cloud, no whorl is reported above it."""
    r, d = out, out[1]
    if source_of(tree) == "NO" and prior is not None:
        d = to_labels(d, prior)
    z = decode(r[0], d, r[2])
    return z[z <= top]

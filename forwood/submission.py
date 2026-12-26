"""Writing and checking the two result files."""
from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd


def write_submission(path, whorls, stems):
    """whorls: tree -> heights; stems: tree -> (heights, diameters)."""
    b = pd.DataFrame([(t, round(float(z), 3), i + 1) for t in sorted(whorls) for i, z in enumerate(np.sort(whorls[t]))], columns=["TreeID", "Z", "whorl_number"])
    s = pd.DataFrame([(t, round(float(z), 3), round(float(d), 5)) for t in sorted(stems) for z, d in zip(*stems[t])], columns=["TreeID", "Z", "D"])
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as f:
        f.writestr("branch_references.csv", b.to_csv(index=False))
        f.writestr("stem_references.csv", s.to_csv(index=False))


def check_submission(path, trees, tops):
    """Format check. trees: expected identifiers; tops: tree -> height of the cloud."""
    with zipfile.ZipFile(path) as f:
        assert sorted(f.namelist()) == ["branch_references.csv", "stem_references.csv"]
        b, s = (pd.read_csv(io.BytesIO(f.read(n)), dtype={"TreeID": str}) for n in ("branch_references.csv", "stem_references.csv"))
    assert list(b.columns) == ["TreeID", "Z", "whorl_number"] and list(s.columns) == ["TreeID", "Z", "D"]
    assert set(b.TreeID) == set(trees) == set(s.TreeID)
    assert not b.isna().any().any() and not s.isna().any().any()
    for t in trees:
        z = b.Z[b.TreeID == t].values
        assert (np.diff(z) > 0).all() and z[0] > -0.5 and z[-1] <= tops[t] + 0.5
        assert (b.whorl_number[b.TreeID == t].values == np.arange(1, len(z) + 1)).all()
        q = s[s.TreeID == t]
        assert (np.diff(q.Z) > 0).all() and q.Z.iloc[0] <= 0.6 and q.Z.iloc[-1] >= np.floor(tops[t]) and (q.D >= 0).all() and q.D.max() < 0.8
    return dict(trees=len(trees), whorls=len(b), whorls_per_tree=round(len(b) / len(trees), 1), stem_rows=len(s))

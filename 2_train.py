"""Step 2. python 2_train.py --data DIR --work DIR

Trains everything that validation and prediction need (one GPU). Finished networks
are kept in WORK/nets and skipped when the script is started again.

  a  networks without any Norwegian label  -> first estimate of the constant height
     shift between the labels and the visible whorls of every Norwegian tree
  b  networks in five folds                -> final estimate of these shifts
  c  a second branch network in five folds, with the final shifts
  s  stem models (CPU)"""
import argparse
import os
import pickle

from forwood.pipeline import Setup, average, estimate_shifts, load_shifts, log, save_shifts
from forwood.recipe import FOLDS, STAGE_A, STAGE_B, STAGE_C, STEPS
from forwood.scoring import source_of
from forwood.shift import gross_offsets
from forwood.stems import fit_stems, tune_weights


def folds(S, stage, members, shift, steps, views):
    out = []
    for m in members:
        for k in range(FOLDS):
            path, net = S.net(stage, m, k, shift, steps=steps)
            out.append((m.kind, S.read(path, net, m.kind, [t for t in S.train if S.fold[t] == k], views=views)))
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--work", default="work")
    a.add_argument("--steps", type=int, default=STEPS)
    a.add_argument("--procs", type=int, default=2, help="processes for the stem part")
    a.add_argument("--stages", default="abcs")
    a.add_argument("--views", type=int, default=4, help="rotated and mirrored readings per network")
    a.add_argument("--device", default="cuda")
    a = a.parse_args()
    S = Setup(a.data, a.work, a.device if any(s in a.stages for s in "abc") else None)

    if "a" in a.stages:
        tls = [t for t in S.train if source_of(t) != "NO"]
        out = []
        for m in STAGE_A:
            path, net = S.net("a", m, trees=tls, steps=a.steps)
            out.append((m.kind, S.read(path, net, m.kind, S.norway, as_src=0, views=a.views)))
        shift, post, prior = estimate_shifts(average(out), S.whorls, S.norway)
        save_shifts(f"{a.work}/shift_a.json", shift, post)
        log("first shifts: mean %.3f m, spread %.3f m" % prior)

    if "b" in a.stages:
        # every tree is read by networks that were trained without it
        shift, _ = load_shifts(f"{a.work}/shift_a.json")
        out = average(folds(S, "b", STAGE_B, shift, a.steps, a.views))
        shift, post, prior = estimate_shifts(out, S.whorls, S.norway)
        gross = gross_offsets(out, S.whorls, [t for t in S.train if source_of(t) != "NO"])
        save_shifts(f"{a.work}/shift_b.json", {**shift, **gross}, post)
        log("final shifts: mean %.3f m, spread %.3f m" % prior, "| gross offsets", gross)

    if "c" in a.stages:
        folds(S, "c", STAGE_C, load_shifts(f"{a.work}/shift_b.json")[0], a.steps, a.views)
        log("networks ready")

    if "s" in a.stages:
        w = tune_weights(a.work, S.stems, S.train, procs=a.procs)
        models = fit_stems(a.work, S.stems, S.train, w, n_jobs=a.procs)
        pickle.dump(models, open(f"{a.work}/stems.pkl.tmp", "wb"))
        os.replace(f"{a.work}/stems.pkl.tmp", f"{a.work}/stems.pkl")
        log("stem models ready")

"""Out-of-fold scores of both tasks, with an own implementation of the scorer.

python validate.py --data DIR --work DIR [--part whorls|stems|all]

Whorls: uses the network outputs that 2_train.py wrote for the left-out folds
(stages b and c), no GPU needed. Stems: tunes and fits the stem models without the
left-out fold, five times (CPU, about 7 minutes)."""
import argparse
import glob
import json
import os

import numpy as np

from forwood.pipeline import Setup, average, load_shifts, shift_prior
from forwood.scoring import source_of, stem_scores, stem_tree, tune_comb, whorl_scores
from forwood.stems import fit_stems, predict_stem, tune_weights
from forwood.whorls import whorl_heights

SRC = ("FI", "NO", "SE")
TEST = dict(FI=45, NO=7, SE=12)  # trees in the test set


def comb_baseline(S):
    f = f"{S.work}/comb.json"
    if not os.path.exists(f):
        json.dump({s: tune_comb([S.whorls[t] for t in S.train if source_of(t) == s]) for s in SRC}, open(f, "w"))
    return {k: v[0] for k, v in json.load(open(f)).items()}


def row(name, o):
    print(f"{name:34s}" + "".join(f"  {s} {o['F1_' + s]:.3f}/{o['Skill_' + s]:.3f}" for s in SRC) + f"  Skill {o['Skill']:.4f}  P {o['Precision']:.3f} R {o['Recall']:.3f}  |dz| {o['MAE']:.4f} m", flush=True)


def whorls(S):
    comb = comb_baseline(S)
    print("comb baseline, F1:", {k: round(v, 4) for k, v in comb.items()})
    _, post = load_shifts(f"{S.work}/shift_b.json")
    no = S.norway
    prior = {t: shift_prior(t, post, exclude=[q for q in no if S.fold[q] == S.fold[t]]) for t in no}
    runs = {}
    for f in sorted(glob.glob(f"{S.work}/out/cv_[bc]_*_f[0-9].npz")):
        _, stage, kind, seed, _ = os.path.basename(f)[:-4].split("_")
        runs.setdefault((stage, kind, seed), {}).update(dict(np.load(f)))
    runs = {k: v for k, v in runs.items() if len(v) >= len(S.train)}

    tops = {t: S.top(t) for t in S.train}

    def score(out):
        return whorl_scores({t: whorl_heights(t, out[t], prior.get(t), tops[t]) for t in S.train}, S.whorls, comb)

    print("source: F1/Skill")
    single = {}
    for (stage, kind, seed), d in runs.items():
        o, _ = score(d)
        single.setdefault(kind, []).append(o["Skill"])
        row(f"{stage} {kind} {seed}", o)
    for k, v in single.items():
        print(f"  one {k} network: Skill {np.mean(v):.4f} +- {np.std(v, ddof=1) if len(v) > 1 else float('nan'):.4f} over {len(v)} seeds")
    o, rows = score(average([(kind, d) for (_, kind, _), d in runs.items()]))
    row(f"all {len(runs)} networks per fold", o)
    print("the same per fold (trees, Skill)")
    for k in sorted(set(S.fold.values())):
        f = {s: [rows[t][0] for t in S.train if S.fold[t] == k and source_of(t) == s] for s in SRC}
        q = {s: (np.mean(f[s]) - comb[s]) / (1 - comb[s]) for s in SRC if f[s]}
        print(f"  fold {k}: " + "  ".join(f"{s} {len(f[s]):2d} {q[s]:.3f}" for s in q) + f"  mean {np.mean(list(q.values())):.3f}")
    print("mean per tree: " + "  ".join(f"{s} P {np.mean([rows[t][1] for t in S.train if source_of(t) == s]):.3f} R {np.mean([rows[t][2] for t in S.train if source_of(t) == s]):.3f}" for s in SRC))
    # how much would the score of a test set of the same size vary by chance?
    rng, f1 = np.random.default_rng(0), {s: np.array([rows[t][0] for t in S.train if source_of(t) == s]) for s in SRC}
    b = [np.mean([(rng.choice(f1[s], TEST[s]).mean() - comb[s]) / (1 - comb[s]) for s in SRC]) for _ in range(5000)]
    print("random test sets of 45 FI, 7 NO, 12 SE trees: Skill %.3f (5 %%) %.3f (median) %.3f (95 %%)" % tuple(np.quantile(b, [0.05, 0.5, 0.95])))
    return o


def stems(S, procs):
    P = {}
    for k in sorted(set(S.fold.values())):
        tr = [t for t in S.train if S.fold[t] != k]
        w = tune_weights(S.work, S.stems, tr, procs=procs)
        m = fit_stems(S.work, S.stems, tr, w, n_jobs=procs)
        P.update({t: predict_stem(S.work, m, t) for t in S.train if S.fold[t] == k})
        q = stem_scores({t: P[t] for t in P if S.fold[t] == k}, {t: S.stems[t] for t in P if S.fold[t] == k})
        print(f"  fold {k}: " + "  ".join(f"{s} {q['RMSE_' + s]:.5f}" for s in SRC if "RMSE_" + s in q) + f"  all {q['RMSE']:.5f} m", flush=True)
    o = stem_scores(P, S.stems)
    print("stem RMSE %.5f m (FI %.5f, NO %.5f, SE %.5f), bias %+.5f m, %d heights" % (o["RMSE"], o["RMSE_FI"], o["RMSE_NO"], o["RMSE_SE"], o["Bias"], o["n"]))
    e = {s: [stem_tree(*P[t], *S.stems[t])[1] for t in S.train if source_of(t) == s] for s in SRC}
    rng = np.random.default_rng(0)
    b = [np.sqrt(np.mean(np.concatenate([e[s][i] for s in SRC for i in rng.integers(0, len(e[s]), TEST[s])]) ** 2)) for _ in range(5000)]
    print("random test sets of 45 FI, 7 NO, 12 SE trees: RMSE %.4f (5 %%) %.4f (median) %.4f (95 %%)" % tuple(np.quantile(b, [0.05, 0.5, 0.95])))
    return o


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--work", default="work")
    a.add_argument("--part", default="all")
    a.add_argument("--procs", type=int, default=2)
    a = a.parse_args()
    S = Setup(a.data, a.work, None)
    if a.part in ("whorls", "all"):
        whorls(S)
    if a.part in ("stems", "all"):
        stems(S, a.procs)

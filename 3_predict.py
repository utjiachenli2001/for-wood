"""Step 3. python 3_predict.py --data DIR --work DIR --out submission.zip

Reads the test trees with all networks (those of stage a only the Finnish and Swedish
trees) and with the stem models, writes the two CSV files into one zip and checks the
format. With --device cpu it runs without a GPU (several hours; --views 1 is four
times faster, but less exact)."""
import argparse
import glob
import os
import pickle

from forwood.pipeline import Setup, average, load_shifts, log, shift_prior, window_path
from forwood.scoring import source_of
from forwood.stems import predict_stem
from forwood.submission import check_submission, write_submission
from forwood.whorls import whorl_heights

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--work", default="work")
    a.add_argument("--out", default="submission.zip")
    a.add_argument("--stages", default="abc", help="networks to use")
    a.add_argument("--device", default="cuda", help="cuda or cpu")
    a.add_argument("--views", type=int, default=4, help="rotated and mirrored readings per network")
    a = a.parse_args()
    files = sorted(f for s in a.stages for f in glob.glob(f"{a.work}/nets/{s}_*.pt"))
    if not files:
        raise SystemExit(f"No matching networks in {a.work}/nets. Train or unpack the released weights first.")
    done = all(os.path.exists(window_path(a.work, f, "test", a.views)) for f in files)
    S = Setup(a.data, a.work, None if done else a.device)
    out, tls = [], [t for t in S.test if source_of(t) != "NO"]
    for f in files:
        kind, net = os.path.basename(f).split("_")[1], None
        if not done:
            from forwood.train import load_net

            kind, net = load_net(f, a.device)
        out.append((kind, S.read(f, net, kind, tls if os.path.basename(f)[0] == "a" else S.test, part="test", views=a.views)))
        log("read by", os.path.basename(f))
    log(len(files), "networks:", {k: sum(o[0] == k for o in out) for k in sorted({o[0] for o in out})})
    out = average(out)
    _, post = load_shifts(f"{a.work}/shift_b.json")
    tops = {t: S.top(t) for t in S.test}
    W = {t: whorl_heights(t, out[t], shift_prior(t, post) if source_of(t) == "NO" else None, tops[t]) for t in S.test}
    models = pickle.load(open(f"{a.work}/stems.pkl", "rb"))
    D = {t: predict_stem(a.work, models, t) for t in S.test}
    write_submission(a.out, W, D)
    print(a.out, check_submission(a.out, S.test, tops))

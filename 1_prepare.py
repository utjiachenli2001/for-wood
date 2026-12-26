"""Step 1. python 1_prepare.py --data DIR --work DIR [--procs 4]

DIR (data) is the unpacked folder ST_WhorlDetection_StemEstimation of the dataset."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ[v] = "1"
import argparse
import glob
import time
import warnings
from multiprocessing import Pool

warnings.filterwarnings("ignore")
from forwood.data import tree_ids
from forwood.prepare import prepare_tree
from forwood.store import build_store

if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--work", default="work")
    a.add_argument("--procs", type=int, default=4)
    a = a.parse_args()
    for d in ("pts", "frame", "cand", "feat"):
        os.makedirs(f"{a.work}/{d}", exist_ok=True)
    files = sorted(glob.glob(f"{a.data}/train/laz/*.laz") + glob.glob(f"{a.data}/test/laz/*.laz"), key=os.path.getsize)
    t0 = time.time()
    with Pool(a.procs) as pool:
        for i, t in enumerate(pool.starmap(prepare_tree, [(f, a.work) for f in files], chunksize=1)):
            pass
    print(f"{len(files)} trees prepared in {(time.time() - t0) / 60:.1f} min", flush=True)
    trees = tree_ids(a.data, "train") + tree_ids(a.data, "test")
    build_store(trees, f"{a.work}/pts", f"{a.work}/frame", f"{a.work}/store.pt")
    print(f"network store written, {(time.time() - t0) / 60:.1f} min in all")

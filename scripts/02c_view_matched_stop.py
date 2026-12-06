#!/usr/bin/env python3
"""Matched leakage ablation ("view-matched"): same code and settings as the
grouped-default protocol, but early stopping uses a random 20% of the training
*views* instead of 20% of the training *scenes*. Uses the outer folds stored by
02_nested_cv_benchmark.py and appends results to results/cv_predictions.npz.
Resumable: skips sensors already present.
"""
from __future__ import annotations
import os, pathlib, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, validation as V  # noqa: E402

RES = ROOT / "results"
t0 = time.time()
for s in ("srgb", "broad", "rgb_plus"):
    z = dict(np.load(RES / "cv_predictions.npz"))
    if f"view-matched__{s}__MLP-global" in z:
        continue
    R = int(z["repeats_done"]); y = z["y"].astype(float); n = len(y)
    F = V.feature_sets(D.load(str(RES / f"dataset_{s}.npz"))["images"])
    out = {k: np.full((z["fold_grouped"].shape[0], n), np.nan, np.float32) for k in ("MLP-global", "MLP-regional")}
    for r in range(R):
        fo = z["fold_grouped"][r]
        for k in range(int(fo.max()) + 1):
            te = fo == k
            seed = 10_000 * (r + 1) + k              # same seeds as the grouped-default protocol
            res = V.run_fold_view_matched(F, y, np.where(~te)[0], np.where(te)[0], seed)
            for name, p in res.pred.items():
                out[name][r, te] = p
    for name, arr in out.items():
        z[f"view-matched__{s}__{name}"] = arr
    np.savez_compressed(RES / "cv_predictions.npz", **z)
    print(f"[{time.time() - t0:5.0f}s] {s} done", flush=True)

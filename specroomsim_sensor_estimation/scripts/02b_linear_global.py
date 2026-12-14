#!/usr/bin/env python3
"""Add the physically motivated Linear-global estimator to the benchmark.

Uses exactly the outer folds stored by 02_nested_cv_benchmark.py (scene-grouped
folds for the clean protocol, random view folds for the view-level protocol), so
that all estimators are compared on identical splits. The estimator has no
hyper-parameters and no stopping rule.
"""
from __future__ import annotations
import pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, models as M, validation as V  # noqa: E402

RES = ROOT / "results"
z = dict(np.load(RES / "cv_predictions.npz"))
R = int(z["repeats_done"])
y = z["y"].astype(float)
for s in ("srgb", "broad", "rgb_plus"):
    G = M.channel_integrals(D.load(str(RES / f"dataset_{s}.npz"))["images"])
    for proto, fold_key in (("clean", "fold_grouped"), ("view-all", "fold_view")):
        out = np.full((z[fold_key].shape[0], len(y)), np.nan, np.float32)
        for r in range(R):
            fo = z[fold_key][r]
            for k in range(int(fo.max()) + 1):
                te = fo == k
                out[r, te] = V.LinearGlobal().fit(G[~te], y[~te]).predict(G[te])
        z[f"{proto}__{s}__Linear-global"] = out
np.savez_compressed(RES / "cv_predictions.npz", **z)
print("Linear-global added for", R, "repeats")

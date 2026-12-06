#!/usr/bin/env python3
"""Agreement with the reference at 200, 250 and 300 lx under the clean protocol
(out-of-fold predictions, averaged over repeats). 250 lx is a simplified decision
metric, not a health guideline; this shows how much the picture depends on it.

Writes results/threshold_sensitivity.json
"""
import json, pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
z = np.load(ROOT / "results" / "cv_predictions.npz")
y = z["y"].astype(float)
R = int(z["repeats_done"])
out = {"thresholds_lx": [200, 250, 300], "n_views": int(len(y)), "results": {}}
for est in ("Constant-DER", "Linear-global", "Poly-global", "Ridge-regional", "MLP-global", "MLP-regional"):
    for s in ("srgb", "broad", "rgb_plus"):
        k = f"clean__{s}__{est}"
        if k not in z.files:
            continue
        P = z[k][:R].astype(float)
        out["results"][f"{est}|{s}"] = {str(t): {"agreement": float(np.mean([np.mean((P[r] >= t) == (y >= t)) for r in range(R)])),
                                                 "n_positive": int(np.sum(y >= t))} for t in out["thresholds_lx"]}
        if est == "Constant-DER":
            break
json.dump(out, open(ROOT / "results" / "threshold_sensitivity.json", "w"), indent=1)
for k, v in out["results"].items():
    print(f"{k:28s}", {t: round(100 * x["agreement"], 1) for t, x in v.items()})

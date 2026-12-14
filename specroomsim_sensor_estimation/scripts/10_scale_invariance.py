#!/usr/bin/env python3
"""Does the regional-feature failure come from the log transform and uniform L2, or from the regional inputs themselves?

Two scale-respecting estimators on the benchmark's outer folds (3 repeats x 5 folds):
  Linear-regional  mEDI as a linear combination of the *linear* regional integrals (12 C inputs, no intercept),
                   ridge penalty chosen on the scene-grouped inner validation set, minimising squared relative error.
  Ratio-MLP-global MLP on the log channel fractions (spectral shape only) predicting log(mEDI / sum of channel integrals),
                   so the prediction is exactly proportional to overall signal level (scale-homogeneous);
                   fixed (256, 128), L2 1e-3, scene-grouped early stopping.
Writes results/scale_invariance.json
"""
from __future__ import annotations
import json, os, pathlib, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from sklearn.linear_model import Ridge

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, models as M, validation as V  # noqa: E402

RES = ROOT / "results"
SENSORS = ("srgb", "broad", "rgb_plus")
ALPHAS = (1e-6, 1e-4, 1e-2, 1.0, 1e2)
z = np.load(RES / "cv_predictions.npz")
FOLD = z["fold_grouped"]; Y = z["y"].astype(float); SID = z["scene_id"]; R = 3


def fit_linear_relative(X, y, alpha):
    c = X.mean(0) + 1e-12
    Xs = X / c
    m = Ridge(alpha=alpha, fit_intercept=False).fit(Xs / y[:, None], np.ones(len(y)))
    return lambda Xn: np.maximum((Xn / c) @ m.coef_, 0.0)


def linear_regional(Xlin, tr, te, seed):
    fit_i, val_i = V.inner_split(SID, tr, 0.2, seed)
    best = (np.inf, None)
    for a in ALPHAS:
        pred = fit_linear_relative(Xlin[fit_i], np.maximum(Y[fit_i], 1.0), a)(Xlin[val_i])
        v = float(np.mean(((pred - Y[val_i]) / np.maximum(Y[val_i], 1.0)) ** 2))
        if v < best[0]:
            best = (v, a)
    return fit_linear_relative(Xlin[tr], np.maximum(Y[tr], 1.0), best[1])(Xlin[te]), best[1]


def ratio_mlp(G, tr, te, seed):
    tot = G.sum(1, keepdims=True)
    X = np.log(np.maximum(G, 1e-12) / np.maximum(tot, 1e-12))
    t = np.log(np.maximum(Y, 1.0) / tot[:, 0])
    fit_i, val_i = V.inner_split(SID, tr, 0.2, seed)
    m = V.GroupedStopMLP(*V.MLP_DEFAULT, seed).fit(X[fit_i], t[fit_i], X[val_i], t[val_i])
    pred_t = np.clip(m.predict_log(X[te]), t[tr].min() - V.CLIP_MARGIN, t[tr].max() + V.CLIP_MARGIN)
    return np.exp(pred_t) * tot[te, 0]


def summarise(P):
    a = V.are(Y[None, :], P)
    sm = np.array([[np.median(a[r][SID == s]) for s in np.unique(SID)] for r in range(P.shape[0])]).mean(0)
    return {"scene_median": float(np.median(sm)), "p90": float(np.mean(np.percentile(a, 90, axis=1))),
            "rmse_lx": float(np.mean(np.sqrt(np.mean((P - Y[None, :]) ** 2, axis=1)))),
            "gross_rate_gt50": float(np.mean(a > 0.5)), "max_ae_lx": float(np.mean(np.max(np.abs(P - Y[None, :]), axis=1)))}


def main():
    outp = RES / "scale_invariance.json"
    out, t0 = (json.load(open(outp)) if outp.exists() else {}), time.time()
    for s in SENSORS:
        if s in out:                      # resume after an interruption
            continue
        img = D.load(str(RES / f"dataset_{s}.npz"))["images"]
        G, Xr = M.channel_integrals(img), M.region_integrals(img)
        lr = np.zeros((R, len(Y))); rm = np.zeros((R, len(Y))); alphas = []
        for r in range(R):
            for k in range(5):
                te = FOLD[r] == k; tr = np.where(~te)[0]; seed = 10_000 * (r + 1) + k
                lr[r, te], a = linear_regional(Xr, tr, np.where(te)[0], seed); alphas.append(a)
                rm[r, te] = ratio_mlp(G, tr, np.where(te)[0], seed)
        out[s] = {"Linear-regional": summarise(lr), "Ratio-MLP-global": summarise(rm), "Linear-regional_selected_alpha": alphas}
        np.savez_compressed(RES / f"scale_invariance_pred_{s}.npz", linear_regional=lr.astype(np.float32), ratio_mlp=rm.astype(np.float32))
        json.dump(out, open(RES / "scale_invariance.json", "w"), indent=1)
        print(f"[{time.time() - t0:4.0f}s] {s}", {k: round(v["scene_median"], 4) for k, v in out[s].items() if isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()

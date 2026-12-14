#!/usr/bin/env python3
"""(A) How many spectral dimensions do the simulated eye-plane spectra span?
   (B) How do 32 x 32 features perform against targets from finer (64 and 128 px) quadrature?

(A) uses the first 40 scenes (400 views) with the spectral irradiance returned by the renderer.
(B) re-renders all 1,600 views at 64 and 128 px (camera-independent target) and predicts them from the
    32 x 32 channel integrals of the study datasets, on the benchmark's outer folds.
Writes results/spectral_rank_cross_resolution.json
"""
from __future__ import annotations
import json, os, pathlib, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, models as M, photometry as ph, render as RN, validation as V  # noqa: E402
from specroomsim.photometry import SpectralGrid  # noqa: E402

RES = ROOT / "results"
OUT = RES / "spectral_rank_cross_resolution.json"
SENSORS = ("srgb", "broad", "rgb_plus")
out = json.load(open(OUT)) if OUT.exists() else {}
t0 = time.time()

# ------------------------------------------------------------------ (A) spectral rank
if "spectral_rank" not in out:
    d = D.generate(n_scenes=40, views_per_scene=10, resolution=32, camera="srgb", seed=7, return_spectra=True)
    E, wl = d["e_lambda"], d["wavelengths"]
    smel = np.interp(wl, ph.WAVELENGTHS, ph.S_MEL)
    shape = E / E.sum(1, keepdims=True)
    ev = np.clip(np.linalg.eigvalsh(np.cov((shape - shape.mean(0)).T)), 1e-30, None)[::-1]
    frac = np.cumsum(ev) / ev.sum()
    u, sv, vt = np.linalg.svd(E, full_matrices=False)
    full = E @ smel
    recov = {}
    for k in range(1, 8):
        Ek = (E @ vt[:k].T) @ vt[:k]
        rel = np.abs(Ek @ smel - full) / full
        recov[str(k)] = {"median": float(np.median(rel)), "max": float(np.max(rel))}
    sens = {}
    for cam in SENSORS:
        S = RN.camera_sensitivities(SpectralGrid(10.0), cam)
        G = E @ S.T
        from sklearn.linear_model import LinearRegression
        y = d["medi"].astype(float)
        fit = LinearRegression(fit_intercept=False).fit(G, y, sample_weight=1.0 / np.maximum(y, 1.0) ** 2)
        sens[cam] = float(np.median(np.abs(fit.predict(G) - y) / np.maximum(y, 1.0)))
    out["spectral_rank"] = {
        "n_views": int(len(E)), "n_wavelengths": int(len(wl)),
        "shape_participation_ratio": float(ev.sum() ** 2 / np.sum(ev ** 2)),
        "shape_components_for_99pct": int(np.searchsorted(frac, 0.99) + 1),
        "shape_components_for_999pct": int(np.searchsorted(frac, 0.999) + 1),
        "shape_components_for_9999pct": int(np.searchsorted(frac, 0.9999) + 1),
        "melanopic_recovery_from_k_principal_spectra": recov,
        "in_sample_linear_global_median_are": sens}
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"[{time.time() - t0:4.0f}s] spectral rank", json.dumps(out["spectral_rank"])[:300], flush=True)

# ------------------------------------------------------------------ (B) cross-resolution targets
z = np.load(RES / "cv_predictions.npz")
FOLD, Y32, SID = z["fold_grouped"], z["y"].astype(float), z["scene_id"]
for res in (64, 128):
    key = f"target_{res}px"
    if key in out:
        continue
    d = D.generate(n_scenes=160, views_per_scene=10, resolution=res, camera="srgb", seed=7)
    np.save(RES / f".medi_{res}.npy", d["medi"])
    Yr = d["medi"].astype(float)
    res_out = {"target_vs_32px_relative_change": {"median": float(np.median(np.abs(Yr - Y32) / Yr)),
                                                  "p95": float(np.percentile(np.abs(Yr - Y32) / Yr, 95)),
                                                  "max": float(np.max(np.abs(Yr - Y32) / Yr))}}
    for s in SENSORS:
        G = M.channel_integrals(D.load(str(RES / f"dataset_{s}.npz"))["images"])
        P = np.zeros((3, len(Yr)))
        for r in range(3):
            for k in range(5):
                te = FOLD[r] == k
                P[r, te] = V.LinearGlobal().fit(G[~te], Yr[~te]).predict(G[te])
        a = V.are(Yr[None, :], P)
        sm = np.array([[np.median(a[r][SID == c]) for c in np.unique(SID)] for r in range(3)]).mean(0)
        res_out[s] = {"Linear-global": {"scene_median": float(np.median(sm)), "rmse_lx": float(np.mean(np.sqrt(np.mean((P - Yr[None, :]) ** 2, axis=1))))}}
    out[key] = res_out
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"[{time.time() - t0:4.0f}s] cross-resolution target {res}px", {s: round(res_out[s]['Linear-global']['scene_median'], 4) for s in SENSORS}, flush=True)

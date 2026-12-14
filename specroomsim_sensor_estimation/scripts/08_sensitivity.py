#!/usr/bin/env python3
"""Sensitivity analyses (noise-free): (a) finer angular sampling (64 x 64 px) for the
three study sensors; (b) centre wavelength and bandwidth of the added narrow channel.

Same simulated population (seed 7), same outer folds as the benchmark (repeats of
fold_grouped stored in results/cv_predictions.npz). Estimators: Linear-global (3
repeats) and MLP-global with fixed configuration (256, 128; L2 1e-3; scene-grouped
early stopping; first repeat only). This is a sensitivity analysis, not an
optimisation of the channel: throughput changes with the bandwidth and is not
modelled here (noise-free).

Writes results/sensitivity.json (checkpointed per variant)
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
OUT = RES / "sensitivity.json"
z = np.load(RES / "cv_predictions.npz")
FOLDS = z["fold_grouped"]
SID = z["scene_id"]

VARIANTS = (
    [("resolution 64 px", cam, 64) for cam in ("srgb", "broad", "rgb_plus")]
    + [(f"480 nm channel centre {c} nm, sigma 12 nm", f"rgb_plus:{c}:12", 32) for c in (460, 470, 490, 500)]
    + [(f"480 nm channel centre 480 nm, sigma {w} nm", f"rgb_plus:480:{w}", 32) for w in (6, 24)]
)


def span_and_throughput(cam):
    g = SpectralGrid(10.0)
    S = RN.camera_sensitivities(g, cam)
    smel = np.interp(g.wl, ph.WAVELENGTHS, ph.S_MEL)
    coef = np.linalg.lstsq(S.T, smel, rcond=None)[0]
    thr = np.trapezoid(S, g.wl, axis=1)
    return float(np.linalg.norm(S.T @ coef - smel) / np.linalg.norm(smel)), [float(x) for x in thr / thr.max()]


def evaluate(images, Y):
    """Y: reference mEDI of the dataset the images belong to (it changes with the angular resolution)."""
    G = M.channel_integrals(images)
    F = V.feature_sets(images)
    ylog = np.log1p(Y)
    res = {}
    # Linear-global, 3 repeats
    lin = np.zeros((3, len(Y)))
    for r in range(3):
        for k in range(5):
            te = FOLDS[r] == k
            lin[r, te] = V.LinearGlobal().fit(G[~te], Y[~te]).predict(G[te])
    # MLP-global, repeat 0
    mlp = np.zeros(len(Y))
    for k in range(5):
        te = FOLDS[0] == k
        tr = np.where(~te)[0]
        fit_i, val_i = V.inner_split(SID, tr, 0.2, 31 * k + 5)
        m = V.GroupedStopMLP(*V.MLP_DEFAULT, 31 * k + 7).fit(F["global"][fit_i], ylog[fit_i], F["global"][val_i], ylog[val_i])
        mlp[te] = np.expm1(V._clip(m.predict_log(F["global"][te]), ylog[tr]))
    for name, P in (("Linear-global", lin), ("MLP-global", mlp[None, :])):
        a = V.are(Y[None, :], P)
        sm = np.array([[np.median(a[r][SID == s]) for s in np.unique(SID)] for r in range(P.shape[0])]).mean(0)
        res[name] = {"scene_median": float(np.median(sm)), "p90": float(np.mean(np.percentile(a, 90, axis=1))),
                     "rmse_lx": float(np.mean(np.sqrt(np.mean((P - Y[None, :]) ** 2, axis=1)))),
                     "agreement": float(np.mean((P >= 250) == (Y[None, :] >= 250)))}
    return res


def main() -> int:
    out = json.load(open(OUT)) if OUT.exists() else {}
    t0 = time.time()
    for label, cam, res in VARIANTS:
        if label + "|" + cam in out:
            continue
        d = D.generate(n_scenes=160, views_per_scene=10, resolution=res, camera=cam, seed=7)
        assert np.array_equal(d["scene_id"], SID)
        smel_res, thr = span_and_throughput(cam)
        out[label + "|" + cam] = {"label": label, "camera": cam, "resolution": res, "smel_span_residual": smel_res,
                                  "relative_integrated_response": thr, "metrics": evaluate(d["images"], d["medi"].astype(float)),
                                  "mEDI_max_lx": float(d["medi"].max())}
        json.dump(out, open(OUT, "w"), indent=1)
        print(f"[{time.time() - t0:4.0f}s] {label}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

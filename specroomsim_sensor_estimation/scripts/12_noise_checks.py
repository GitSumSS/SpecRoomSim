#!/usr/bin/env python3
"""Two checks on the noise test: (i) is the 1 e- dark offset biasing the intercept-free linear estimator, and
(ii) what if models are trained on noise-free responses and tested on noisy ones?

Uses the camera model of 05_noise_stress.py with the same seeds, the folds of repeat 0 of the benchmark,
Linear-global (no hyper-parameters) and MLP-global (fixed (256, 128), L2 1e-3, grouped early stopping).
Writes results/noise_checks.json
"""
from __future__ import annotations
import importlib.util, json, os, pathlib, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, models as M, validation as V  # noqa: E402

spec = importlib.util.spec_from_file_location("noise05", ROOT / "scripts" / "05_noise_stress.py")
N5 = importlib.util.module_from_spec(spec); spec.loader.exec_module(N5)

RES = ROOT / "results"
SENSORS = ("srgb", "broad", "rgb_plus")
z = np.load(RES / "cv_predictions.npz")
FOLD0, Y, SID = z["fold_grouped"][0], z["y"].astype(float), z["scene_id"]


def add_noise_dark(img, full_well, rng, subtract_dark):
    """As N5.add_noise, optionally removing the known dark offset after quantisation."""
    peak = np.maximum(np.percentile(img.reshape(len(img), -1), N5.SAT, axis=1), 1e-12)
    prnu = 1.0 + N5.PRNU * rng.standard_normal(img.shape[1:])
    step = full_well / (2 ** N5.BITS - 1)
    out = np.empty_like(img)
    for i in range(len(img)):
        e = np.clip(img[i] / peak[i], 0.0, None) * full_well * prnu + N5.DARK_E
        e = rng.poisson(np.clip(e, 0.0, None)).astype(np.float64)
        e += N5.READ_E * rng.standard_normal(e.shape)
        e = np.round(np.clip(e, 0.0, None) / step) * step
        if subtract_dark:
            e = np.clip(e - N5.DARK_E, 0.0, None)
        out[i] = (e / full_well * peak[i]).astype(img.dtype)
    return out


def metrics(P):
    a = V.are(Y, P)
    return {"scene_median": float(np.median([np.median(a[SID == c]) for c in np.unique(SID)])), "rmse_lx": float(np.sqrt(np.mean((P - Y) ** 2)))}


def main():
    outp = RES / "noise_checks.json"
    out, t0 = (json.load(open(outp)) if outp.exists() else {"dark_offset": {}, "train_clean_test_noisy": {}}), time.time()
    for si, s in enumerate(SENSORS):
        if any(k.startswith(s + "|") for k in out["dark_offset"]):      # resume after an interruption
            continue
        d = D.load(str(RES / f"dataset_{s}.npz")); img = d["images"]
        gain, _ = N5.throughput_gain(s)
        G_clean = M.channel_integrals(img); F_clean = V.feature_sets(img)
        # train once on clean features per fold (for check ii)
        models = []
        for k in range(5):
            te = FOLD0 == k; tr = np.where(~te)[0]
            lin = V.LinearGlobal().fit(G_clean[tr], Y[tr])
            fit_i, val_i = V.inner_split(SID, tr, 0.2, 31 * k + 5)
            ylog = np.log1p(Y)
            mlp = V.GroupedStopMLP(*V.MLP_DEFAULT, 31 * k + 7).fit(F_clean["global"][fit_i], ylog[fit_i], F_clean["global"][val_i], ylog[val_i])
            models.append((te, tr, lin, mlp, ylog))
        for pol in ("shared", "equalised"):
            for snr, fw in N5.FULL_WELL.items():
                res_dark = {"offset_kept": [], "offset_subtracted": []}; res_tc = {"Linear-global": [], "MLP-global": []}
                for r in range(3):
                    seed = 910_000 + 1000 * si + 100 * r + int(fw) % 97
                    for sub in (False, True):
                        rng = np.random.default_rng(seed)
                        x = img * gain[None, :, None, None] if pol == "equalised" else img
                        noisy = add_noise_dark(x, fw, rng, sub)
                        if pol == "equalised":
                            noisy = noisy / gain[None, :, None, None]
                        G = M.channel_integrals(noisy)
                        P = np.zeros(len(Y))
                        for k in range(5):
                            te = FOLD0 == k; tr = np.where(~te)[0]
                            P[te] = V.LinearGlobal().fit(G[tr], Y[tr]).predict(G[te])
                        res_dark["offset_subtracted" if sub else "offset_kept"].append(metrics(P))
                        if sub:                          # check (ii): dark-corrected noisy images, models trained on clean features
                            Fn = V.feature_sets(noisy)
                            Pl, Pm = np.zeros(len(Y)), np.zeros(len(Y))
                            for te, tr, lin, mlp, ylog in models:
                                Pl[te] = lin.predict(G[te])
                                Pm[te] = np.expm1(V._clip(mlp.predict_log(Fn["global"][te]), ylog[tr]))
                            res_tc["Linear-global"].append(metrics(Pl)); res_tc["MLP-global"].append(metrics(Pm))
                agg = lambda lst: {k: float(np.mean([m[k] for m in lst])) for k in ("scene_median", "rmse_lx")}
                key = f"{s}|{pol}|{snr}"
                out["dark_offset"][key] = {k: agg(v) for k, v in res_dark.items()}
                out["train_clean_test_noisy"][key] = {k: agg(v) for k, v in res_tc.items()}
        json.dump(out, open(RES / "noise_checks.json", "w"), indent=1)
        print(f"[{time.time() - t0:4.0f}s] {s}", flush=True)


if __name__ == "__main__":
    main()

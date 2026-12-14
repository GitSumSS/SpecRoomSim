#!/usr/bin/env python3
"""Sensor-noise stress test on the crossed configurations, repeated realisations.

Camera model (applied to the cached linear-HDR 32 x 32 responses; training and
test images are corrupted identically): per-frame auto-exposure that scales the
99.5th percentile of the *joint* channel stack to full well, 0.5 % fixed-pattern
PRNU, 1 e- dark offset, Poisson shot noise, 2 e- RMS read noise and 12-bit
quantisation; pixels above the reference exposure are not clipped (HDR merge), and the known dark offset
is removed after quantisation (dark-frame correction; set NOISE_KEEP_DARK=1 to keep it, which biases the
intercept-free linear estimator at low SNR and gives noise_stress_dark_kept.json). Peak SNR 100 and 25 correspond to full wells of 10,000 and 625 e-.

Exposure policies
  shared      one exposure for all channels of a frame (a real camera): a channel
              with low integrated throughput, such as the 480 nm channel,
              collects fewer electrons and has lower SNR;
  equalised   each channel is first scaled so that its response to an
              equal-energy spectrum is equal (equal photon throughput), then
              exposed and noised, then scaled back. This is the optimistic bound
              for a narrow channel with matched optical power or gain.

Evaluation: scene-grouped 5-fold CV (the folds of repeat 0 of the benchmark), fixed
hyper-parameters (modal selections of the clean benchmark) with scene-grouped early
stopping inside each training set; N_REAL independent noise realisations.

Writes results/noise_stress.json
"""
from __future__ import annotations
import json, os, pathlib, sys, time
from collections import Counter
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, models as M, render as RN, validation as V  # noqa: E402
from specroomsim.photometry import SpectralGrid  # noqa: E402

RES = ROOT / "results"
SENSORS = ("srgb", "broad", "rgb_plus")
FULL_WELL = {"100": 10000.0, "25": 625.0}
POLICIES = ("shared", "equalised")
N_REAL = int(sys.argv[1]) if len(sys.argv) > 1 else 3
READ_E, DARK_E, PRNU, BITS, SAT = 2.0, 1.0, 0.005, 12, 99.5
KEEP_DARK = os.environ.get("NOISE_KEEP_DARK", "0") == "1"      # sensitivity variant: leave the dark offset in the response


def add_noise(img, full_well, rng):
    """HDR-merge camera model. The frame exposure maps the 99.5th percentile of the
    joint channel stack to full well; pixels above that level (the solar disc, glare
    sources) are taken from shorter exposures, i.e. they are NOT clipped but keep
    shot noise, read noise and the same 12-bit quantisation step. A model that clips
    at the reference exposure is dominated by saturation of the solar disc (RMSE
    ~940 lx irrespective of estimator or SNR in this population) and measures
    dynamic range rather than noise."""
    peak = np.maximum(np.percentile(img.reshape(len(img), -1), SAT, axis=1), 1e-12)
    prnu = 1.0 + PRNU * rng.standard_normal(img.shape[1:])
    step = full_well / (2 ** BITS - 1)
    out = np.empty_like(img)
    for i in range(len(img)):
        e = np.clip(img[i] / peak[i], 0.0, None) * full_well * prnu + DARK_E
        e = rng.poisson(np.clip(e, 0.0, None)).astype(np.float64)
        e += READ_E * rng.standard_normal(e.shape)
        e = np.clip(e, 0.0, None)
        e = np.round(e / step) * step
        if not KEEP_DARK:                                  # dark-frame correction: the calibrated 1 e- offset is removed
            e = np.clip(e - DARK_E, 0.0, None)
        out[i] = (e / full_well * peak[i]).astype(img.dtype)
    return out


def throughput_gain(sensor):
    g = SpectralGrid(10.0)
    S = RN.camera_sensitivities(g, sensor)
    thr = np.trapezoid(S, g.wl, axis=1) if hasattr(np, "trapezoid") else np.trapz(S, g.wl, axis=1)
    return (thr.mean() / thr).astype(np.float32), thr / thr.max()


def modal_config(kind):
    meta = json.loads((RES / "cv_meta.json").read_text())
    c = Counter()
    for rec in meta["chosen"]:
        if kind in rec:
            c[(tuple(rec[kind]["hidden"]), rec[kind]["alpha"])] += 1
    return c.most_common(1)[0][0]


def evaluate(images, y, ev, sid, cfg):
    F = V.feature_sets(images)
    ylog = np.log1p(y)
    preds = {k: np.zeros(len(y)) for k in ("Linear-global", "Poly-global", "Ridge-regional", "MLP-global", "MLP-regional")}
    Glin = M.channel_integrals(images)
    for kf, (tr, te) in enumerate(V.grouped_kfold(sid, 5, 1001)):
        preds["Linear-global"][te] = V.LinearGlobal().fit(Glin[tr], y[tr]).predict(Glin[te])
        res = V.run_fold_clean(F, ev, y, sid, tr, te, 31 * kf + 5, which=("poly", "ridge"))
        for k in ("Poly-global", "Ridge-regional"):
            preds[k][te] = res.pred[k]
        fit_i, val_i = V.inner_split(sid, tr, 0.2, 31 * kf + 5)
        for key, name in (("global", "MLP-global"), ("regional", "MLP-regional")):
            hid, alpha = cfg[name]
            m = V.GroupedStopMLP(hid, alpha, 31 * kf + 7).fit(F[key][fit_i], ylog[fit_i], F[key][val_i], ylog[val_i])
            preds[name][te] = np.expm1(V._clip(m.predict_log(F[key][te]), ylog[tr]))
    out = {}
    for k, p in preds.items():
        a = V.are(y, p)
        pm = V.pooled_metrics(y, p)
        out[k] = {"scene_median_of_medians": float(np.median([np.median(a[sid == c]) for c in np.unique(sid)])),
                  "p90_are": pm["p90_are"], "rmse_lx": pm["rmse_lx"], "agreement": pm["agreement"],
                  "gross_error_rate": pm["gross_error_rate"]}
    return out


def main() -> int:
    t0 = time.time()
    cfg = {"MLP-global": modal_config("MLP-global"), "MLP-regional": modal_config("MLP-regional")}
    print("fixed MLP configurations:", cfg, flush=True)
    results = {"config": {k: [list(v[0]), v[1]] for k, v in cfg.items()}, "n_real": N_REAL,
               "full_well": FULL_WELL, "throughput_rel": {}, "conditions": []}
    out_path = RES / ("noise_stress_dark_kept.json" if KEEP_DARK else "noise_stress.json")
    if out_path.exists():                                    # resume after an interruption
        prev = json.load(open(out_path))
        if prev.get("config") == results["config"] and prev.get("n_real") == N_REAL:
            results = prev
    have = {(c["sensor"], c["policy"], c["snr"], c["real"]) for c in results["conditions"]}
    for s in SENSORS:
        d = D.load(str(RES / f"dataset_{s}.npz"))
        img, y, ev, sid = d["images"], d["medi"].astype(float), d["ev"].astype(float), d["scene_id"]
        gain, rel = throughput_gain(s)
        results["throughput_rel"][s] = [float(x) for x in rel]
        if (s, "none", "inf", 0) not in have:
            results["conditions"].append({"sensor": s, "policy": "none", "snr": "inf", "real": 0,
                                          "metrics": evaluate(img, y, ev, sid, cfg)})
            json.dump(results, open(out_path, "w"), indent=1)
            print(f"[{time.time() - t0:5.0f}s] {s} noise-free", flush=True)
        for pol in POLICIES:
            for snr, fw in FULL_WELL.items():
                for r in range(N_REAL):
                    if (s, pol, snr, r) in have:
                        continue
                    rng = np.random.default_rng(910_000 + 1000 * SENSORS.index(s) + 100 * r + int(fw) % 97)
                    if pol == "equalised":
                        noisy = add_noise(img * gain[None, :, None, None], fw, rng) / gain[None, :, None, None]
                    else:
                        noisy = add_noise(img, fw, rng)
                    results["conditions"].append({"sensor": s, "policy": pol, "snr": snr, "real": r,
                                                  "metrics": evaluate(noisy, y, ev, sid, cfg)})
                    json.dump(results, open(out_path, "w"), indent=1)
                    print(f"[{time.time() - t0:5.0f}s] {s} {pol} SNR{snr} realisation {r}", flush=True)
    json.dump(results, open(RES / "noise_stress.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Internal numerical-convergence and consistency checks of SpecRoomSim.

Re-renders the first 40 scenes (400 views) of the study population (same seed, so
the same rooms, skies, controls and eye poses) with different spectral steps and
image resolutions and reports the relative change of mEDI and of the sRGB channel
integrals against the finest setting. Also reports the form-factor closure error
over 160 random rooms. These checks verify the numerical implementation; they do
not compare it with measurements or an independent lighting engine.

Writes results/convergence_checks.json
"""
from __future__ import annotations
import json, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, models as M, photometry as ph, scene as SC  # noqa: E402

N_SCENES = 40


def gen(step, res):
    return D.generate(n_scenes=N_SCENES, views_per_scene=10, resolution=res, camera="srgb", spectral_step=step, seed=7)


def rel(a, b):
    return np.abs(a - b) / np.maximum(np.abs(b), 1e-9)


def summarise(x):
    return {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "max": float(np.max(x))}


def main() -> int:
    t0 = time.time()
    out = {"n_views": N_SCENES * 10}
    ref = gen(5.0, 32)
    print(f"[{time.time() - t0:4.0f}s] reference (5 nm, 32 px)", flush=True)
    G_ref = M.channel_integrals(ref["images"]).sum(1)
    spec = {}
    for step in (10.0, 20.0):
        d = gen(step, 32)
        spec[f"{step:.0f} nm vs 5 nm"] = {"mEDI": summarise(rel(d["medi"], ref["medi"])),
                                         "E_v": summarise(rel(d["ev"], ref["ev"])),
                                         "channel_sum": summarise(rel(M.channel_integrals(d["images"]).sum(1), G_ref))}
        print(f"[{time.time() - t0:4.0f}s] spectral step {step}", flush=True)
    out["spectral_step"] = spec
    base = gen(10.0, 128)                                  # finest angular sampling at the nominal spectral step
    G_b = M.channel_integrals(base["images"]).sum(1)
    ang = {}
    insample = {}
    from sklearn.linear_model import LinearRegression
    for res in (16, 32, 64):
        d = gen(10.0, res)
        if res in (32, 64):                  # the channel-integral/mEDI relation should not depend on resolution
            Gd, yd = M.channel_integrals(d["images"]), d["medi"].astype(float)
            fit = LinearRegression(fit_intercept=False).fit(Gd, yd, sample_weight=1.0 / np.maximum(yd, 1.0) ** 2)
            insample[f"{res} px"] = float(np.median(np.abs(fit.predict(Gd) - yd) / np.maximum(yd, 1.0)))
        ang[f"{res} px vs 128 px"] = {"mEDI": summarise(rel(d["medi"], base["medi"])),
                                      "E_v": summarise(rel(d["ev"], base["ev"])),
                                      "channel_sum": summarise(rel(M.channel_integrals(d["images"]).sum(1), G_b))}
        print(f"[{time.time() - t0:4.0f}s] resolution {res}", flush=True)
    out["angular_resolution"] = ang
    out["in_sample_linear_median_are"] = insample
    # form-factor closure over random rooms (rows of the form-factor matrix sum to 1)
    rng = np.random.default_rng(11)
    grid = ph.SpectralGrid(10.0)
    dev = []
    for _ in range(160):
        room = SC.sample_room(rng)
        p = SC.build_patches(room, grid)
        dev.append(float(np.max(np.abs(p.form_factors.sum(1) - 1.0))))
    out["form_factor_closure_max_abs_row_sum_error"] = {"max": max(dev), "median": float(np.median(dev))}
    json.dump(out, open(ROOT / "results" / "convergence_checks.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

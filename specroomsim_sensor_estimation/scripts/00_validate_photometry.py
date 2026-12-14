#!/usr/bin/env python3
"""Implementation checks for the spectral definitions and the sensor design curves.

Checks properties the implementation is meant to hold; it is not an instrument
validation. Writes results/spectral_checks.json.
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from specroomsim import photometry as ph, spd as S, render as RN  # noqa: E402
from specroomsim.photometry import SpectralGrid  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main() -> int:
    peak_v = float(ph.WAVELENGTHS[np.argmax(ph.V_LAMBDA)])
    peak_m = float(ph.WAVELENGTHS[np.argmax(ph.S_MEL)])
    k = 1000.0 * float(ph.K_MEL_D65)
    ybar_equals_v = bool(np.allclose(S.xyz_cmfs()[1], ph.V_LAMBDA, atol=1e-9))
    grid = SpectralGrid(10.0)
    sensors = {}
    smel = np.interp(grid.wl, ph.WAVELENGTHS, ph.S_MEL)
    for kind in ("srgb", "broad", "rgb_plus"):
        sens = RN.camera_sensitivities(grid, kind)
        thr = np.trapezoid(sens, grid.wl, axis=1) if hasattr(np, "trapezoid") else np.trapz(sens, grid.wl, axis=1)
        coef = np.linalg.lstsq(sens.T, smel, rcond=None)[0]
        resid = float(np.linalg.norm(sens.T @ coef - smel) / np.linalg.norm(smel))
        sensors[kind] = {"peak_response": [float(x) for x in sens.max(1)],
                         "peak_wavelength_nm": [float(x) for x in grid.wl[sens.argmax(1)]],
                         "integrated_response_nm": [float(x) for x in thr],
                         "integrated_relative_to_largest_channel": [float(x) for x in thr / thr.max()],
                         "smel_channel_span_relative_residual": resid}
    checks = {
        "photopic_peak_nm": {"value": peak_v, "target": 555.0, "pass": abs(peak_v - 555.0) <= 0.5},
        "ybar_equals_V_on_grid": {"value": ybar_equals_v, "pass": ybar_equals_v},
        "melanopic_peak_nm": {"value": peak_m, "target_approx": 490.0, "pass": abs(peak_m - 490.0) <= 3.0},
        "K_mel_D65_mW_per_lm": {"value": k, "target": 1.3262, "pass": abs(k - 1.3262) < 1e-9},
    }
    ok = all(v["pass"] for v in checks.values())
    for name, v in checks.items():
        print(f"{name:26s} {v['value']}  {'ok' if v['pass'] else 'FAIL'}")
    for kind, d in sensors.items():
        print(kind, "relative integrated response", np.round(d["integrated_relative_to_largest_channel"], 3),
              "s_mel span residual", round(d["smel_channel_span_relative_residual"], 3))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "spectral_checks.json").write_text(json.dumps({"checks": checks, "sensors": sensors}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

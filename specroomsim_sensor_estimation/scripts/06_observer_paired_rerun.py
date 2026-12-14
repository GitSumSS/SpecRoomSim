#!/usr/bin/env python3
"""Paired rerun: tabulated CIE observer functions versus the legacy analytic
approximation (Wyman et al. 2013), on identical simulated populations.

Generates the three datasets with SPECROOMSIM_OBSERVER=analytic into a temporary
directory (about one minute), compares them with results/dataset_*.npz and writes
results/observer_paired_rerun.json. Does not modify the primary datasets.
"""
from __future__ import annotations
import json, os, pathlib, subprocess, sys, tempfile
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, models as M  # noqa: E402


def main() -> int:
    tmp = tempfile.mkdtemp()
    env = dict(os.environ, SPECROOMSIM_OBSERVER="analytic", PYTHONPATH=str(ROOT / "src"))
    subprocess.run([sys.executable, str(ROOT / "scripts" / "01_generate_datasets.py"), "--out", tmp],
                   env=env, check=True, capture_output=True)
    out = {}
    for s in ("srgb", "broad", "rgb_plus"):
        a, b = D.load(f"{tmp}/dataset_{s}.npz"), D.load(str(ROOT / "results" / f"dataset_{s}.npz"))
        dm = 100 * (b["medi"] / a["medi"] - 1)
        dv = 100 * (b["ev"] / a["ev"] - 1)
        ga, gb = M.channel_integrals(a["images"]), M.channel_integrals(b["images"])
        dg = 100 * (gb / np.maximum(ga, 1e-12) - 1)
        out[s] = {"medi_change_pct": [float(dm.min()), float(np.median(dm)), float(dm.max())],
                  "ev_change_pct": [float(dv.min()), float(np.median(dv)), float(dv.max())],
                  "channel_integral_median_change_pct": [float(x) for x in np.median(dg, 0)],
                  "channel_integral_max_abs_change_pct": [float(x) for x in np.abs(dg).max(0)],
                  "threshold_label_changes_at_250lx": int(np.sum((a["medi"] >= 250) != (b["medi"] >= 250)))}
        print(s, out[s])
    (ROOT / "results" / "observer_paired_rerun.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

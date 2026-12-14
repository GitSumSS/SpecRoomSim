#!/usr/bin/env python3
"""Parity of the melanopic table used by the simulator (CIE TN 003:2015, 5 nm log10 values)
with the normative CIE S 026:2018 1 nm melanopic table (Supplementary Note S3).

Both tables are compared at the 380-780 nm nodes of the simulator's 10 nm grid, after peak
normalisation. Because eye-plane spectral irradiance is non-negative, mEDI computed with the
S 026 values at the same nodes differs from the simulator's mEDI by at most the largest relative
difference of the table (E_mel is a non-negative weighted sum of the table values).
The S 026 column is the 1 nm melanopic function of the CIE S 026 toolbox (v1.049).
Writes results/observer_parity_s026.json.
"""
from __future__ import annotations
import json, pathlib, sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import photometry as ph  # noqa: E402

DATA = ROOT / "src" / "specroomsim" / "data"
wl = np.arange(380.0, 781.0, 10.0)
s026 = np.loadtxt(DATA / "cie_s026_melanopic_1nm.csv", delimiter=",", skiprows=1)
ref = np.interp(wl, s026[:, 0], s026[:, 1])
sim = ph.s_melanopic(wl)                       # TN 003 table, peak-normalised, on the 10 nm grid
rel = (sim - ref) / ref
tab = np.loadtxt(DATA / "cie_melanopic_tn003_5nm.csv", delimiter=",", skiprows=1)
dlog = (tab[:, 1] - tab[:, 1].max()) - np.log10(np.interp(tab[:, 0], s026[:, 0], s026[:, 1]))

medi = np.load(ROOT / "results" / "dataset_srgb.npz")["medi"].astype(float)
bound = float(np.abs(rel).max())
out = {
    "grid_nm": [380, 780, 10],
    "peak_nm_s026": float(s026[np.argmax(s026[:, 1]), 0]),
    "peak_nm_tn003_grid": float(wl[np.argmax(sim)]),
    "max_abs_relative_difference": bound,
    "median_abs_relative_difference": float(np.median(np.abs(rel))),
    "max_abs_log10_difference_at_5nm_nodes": float(np.abs(dlog).max()),
    "log10_rounding_bound": 0.001,
    "max_mEDI_relative_change_bound": bound,
    "views_within_bound_of_250lx": int((np.abs(medi / 250.0 - 1.0) < bound).sum()),
}
(ROOT / "results" / "observer_parity_s026.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

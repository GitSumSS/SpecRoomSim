# SpecRoomSim: sensor-estimator validation archive

Anonymised code, data and results for *What decides a sensor ranking? A nested
scene-grouped benchmark of machine-learning estimators of melanopic daylight
exposure in a parametric full-spectrum simulation*.

SpecRoomSim is a reduced-order spectral simulation of a side-lit office
(radiosity on a 10 nm grid, hemispherical fisheye render). It has **not** been
validated against measured spectra or against a reference lighting engine; all
results describe the simulated testbed (see the manuscript's Limitations).

## Layout

```
src/specroomsim/        simulator (photometry, spd, scene, render, dataset), estimators (models), validation
src/specroomsim/data/   tabulated CIE data: V(lambda) 1924 (1 nm), CIE 1931 2-degree CMFs (1 nm), melanopic table (CIE TN 003, 5 nm), melanopic function of the CIE S 026 toolbox (1 nm; used only by step 13)
scripts/                numbered pipeline (below) + make_figures.py
tests/                  verification tests of the simulator and unit tests of the validation code
results/                datasets (3 sensors x 1,600 views x 32x32), out-of-fold predictions, summaries, figures
reproduce.py            runs the whole pipeline in order
```

## Pipeline

| Step | Script | Produces |
|---|---|---|
| 0 | `00_validate_photometry.py` | spectral-definition checks, sensor throughput and s_mel span residuals (Table 1) |
| 1 | `01_generate_datasets.py` | `results/dataset_{srgb,broad,rgb_plus}.npz` (seed 7; 160 scenes x 10 views) |
| 2 | `02_nested_cv_benchmark.py [R]` | clean nested scene-grouped CV (5 folds x R repeats) and three ablation protocols; checkpointed |
| 2b | `02b_linear_global.py` | physically motivated Linear-global estimator on the same folds |
| 2c | `02c_view_matched_stop.py` | matched leakage ablation (random-view stopping set, everything else as grouped) |
| 3 | `03_analyse_benchmark.py` | accuracy, paired scene contrasts (Holm and Nadeau-Bengio), protocol ablation, single-split behaviour, 250 lx decisions |
| 4 | `04_diagnose_regional_mlp.py` | redundancy, novelty/extrapolation, learning curve, linear ceiling |
| 5 | `05_noise_stress.py [N]` | camera-noise stress test (dark-frame corrected; `NOISE_KEEP_DARK=1` keeps the offset), N realisations, shared vs throughput-equalised exposure; checkpointed |
| 6 | `06_observer_paired_rerun.py` | paired rerun with the legacy analytic observer (Supplementary Note S3) |
| 7 | `07_convergence_checks.py` | spectral-step and angular-resolution convergence on 400 views, form-factor closure (Supplementary Note S4) |
| 8 | `08_sensitivity.py` | 64 x 64 re-rendering and centre-wavelength / bandwidth sweep of the added channel, noise-free (Supplementary Note S5); checkpointed |
| 9 | `09_threshold_sensitivity.py` | agreement at 200, 250 and 300 lx (Supplementary Note S5) |
| 10 | `10_scale_invariance.py` | Linear-regional and Ratio-MLP-global diagnostics (scale-respecting formulations) |
| 11 | `11_spectral_rank_and_cross_resolution.py` | spectral rank of the simulated irradiance; 32 x 32 features against 64 and 128 px targets |
| 12 | `12_noise_checks.py` | dark-offset sensitivity and train-clean/test-noisy checks (run after step 5) |
| 13 | `13_observer_parity_check.py` | parity of the TN 003 melanopic table with the 1 nm CIE S 026:2018 table on the 10 nm grid (Supplementary Note S3) |
| - | `make_figures.py` | Figures 1-5 and the supplementary figure |

`python reproduce.py` runs everything (roughly 3 h on one CPU core). Long steps resume
from their checkpoints if interrupted. The simulator is bit-for-bit reproducible for a given
seed; all splits and network initialisations use fixed seeds.

## Validation protocols

*Clean (primary)*: repeated 5-fold CV over scenes (rooms); inside each outer training
set a scene-grouped 80/20 split drives early stopping and L2/ridge selection. Ablations
change one ingredient each: tuning, the grouping of the stopping set (matched rule),
scikit-learn's default early stopping, and the unit of the outer split.

## Observer functions

All standard-observer functions are tabulated CIE data. The CIE 1931 2-degree CMF table was
extracted from the colour-science package (v0.4.7), which redistributes the CIE values; it is
used only to derive the sRGB design curves. Setting `SPECROOMSIM_OBSERVER=analytic` restores the
Wyman et al. analytic fit so the effect of the observer functions can be reproduced
(`06_observer_paired_rerun.py`).

## Tests

```
pip install -e .[test]
pytest tests
```

The simulator tests (form-factor closure, spectral and angular convergence, energy and
illuminance consistency) verify internal consistency; they are not a validation against measurement.

## Modules not used by the paper

`agents.py`, `env.py`, `occupant.py`, `circadian.py` and `cnn_torch.py` belong to other uses
of the simulator and are not used by any script above.

## Requirements

Python >= 3.10; `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `pytest`. The versions
used for the manuscript are in `results/environment.json` (scikit-learn MLPs are not guaranteed
to be bit-identical across library versions).

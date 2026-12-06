#!/usr/bin/env python3
"""Run the full pipeline in order. Every long step is checkpointed/resumable, so the
script can be restarted after an interruption.

    python reproduce.py            # about 3 h on one CPU core
    python reproduce.py --quick    # R=1 repeat for the benchmark, 1 noise realisation (about 40 min)
"""
import os, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent
env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
quick = "--quick" in sys.argv
steps = [
    ["scripts/00_validate_photometry.py"],
    ["scripts/01_generate_datasets.py"],
    ["scripts/02_nested_cv_benchmark.py", "1" if quick else "3"],
    ["scripts/02b_linear_global.py"],
    ["scripts/02c_view_matched_stop.py"],
    ["scripts/03_analyse_benchmark.py"],
    ["scripts/04_diagnose_regional_mlp.py"],
    ["scripts/05_noise_stress.py", "1" if quick else "3"],
    ["scripts/10_scale_invariance.py"],
    ["scripts/11_spectral_rank_and_cross_resolution.py"],
    ["scripts/12_noise_checks.py"],
    ["scripts/06_observer_paired_rerun.py"],
    ["scripts/13_observer_parity_check.py"],
    ["scripts/07_convergence_checks.py"],
    ["scripts/08_sensitivity.py"],
    ["scripts/09_threshold_sensitivity.py"],
    ["scripts/make_figures.py"],
]
for step in steps:
    print(">>", " ".join(step), flush=True)
    subprocess.run([sys.executable, *step], cwd=ROOT, env=env, check=True)

#!/usr/bin/env python3
"""Generate the three sensor datasets (160 rooms x 10 views, 32 x 32 fisheye).

Every view draws its own sky state, shading/lighting control state and eye
position/orientation inside the room; only the room (geometry, glazing,
reflectances) is shared by the ten views of a "scene". The simulation seed is
the one used throughout (7), so the sampled population is identical for the
three sensors and across observer settings.

    python scripts/01_generate_datasets.py                 # tabulated CIE observer
    SPECROOMSIM_OBSERVER=analytic python scripts/01_generate_datasets.py --out results/observer_analytic
"""
from __future__ import annotations
import argparse, os, pathlib, sys, time
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D  # noqa: E402

SENSORS = ("srgb", "broad", "rgb_plus")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--scenes", type=int, default=160)
    ap.add_argument("--views", type=int, default=10)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("observer:", os.environ.get("SPECROOMSIM_OBSERVER", "tabulated"))
    for cam in SENSORS:
        t0 = time.time()
        d = D.generate(n_scenes=a.scenes, views_per_scene=a.views, resolution=32,
                       camera=cam, seed=7)
        D.save(str(out / f"dataset_{cam}.npz"), d)
        print(f"{cam:9s} {len(d['medi'])} views, mEDI {d['medi'].min():.1f}-"
              f"{d['medi'].max():.0f} lx, {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

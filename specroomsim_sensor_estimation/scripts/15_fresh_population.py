#!/usr/bin/env python3
"""Generate M3 independent population using the original independent-view protocol."""
from __future__ import annotations
import argparse, json, pathlib, sys, time
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from specroomsim import dataset as D
SENSORS=("srgb","broad","rgb_plus")
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(ROOT/'results_m3_fresh')); ap.add_argument('--seed',type=int,default=20261207)
    ap.add_argument('--scenes',type=int,default=160); ap.add_argument('--views',type=int,default=10)
    a=ap.parse_args(); out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    for s in SENSORS:
        t=time.time(); d=D.generate(n_scenes=a.scenes,views_per_scene=a.views,resolution=32,camera=s,seed=a.seed,progress=True)
        D.save(str(out/f'dataset_{s}.npz'),d)
        print(f'{s}: {len(d["medi"])} views; mEDI {d["medi"].min():.2f}-{d["medi"].max():.2f} lx; {time.time()-t:.1f}s',flush=True)
    (out/'population_manifest.json').write_text(json.dumps({"type":"fresh_independent_views","seed":a.seed,"n_scenes":a.scenes,"views_per_scene":a.views,"shared_per_scene":["room"],"varied_per_view":["sky","control","eye position","yaw","pitch"],"spectral_step_nm":10,"angular_resolution":32},indent=2))
if __name__=='__main__': main()

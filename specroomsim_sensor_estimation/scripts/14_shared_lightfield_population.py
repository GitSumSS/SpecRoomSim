#!/usr/bin/env python3
"""Generate the M2 population: each room's ten views share one sky and control state.

Each scene has one sampled RoomSpec, SkyState, and ControlState; only eye position,
yaw and pitch vary across views. Seed 8127. All three sensors use identical scene
and view samples, following the same data schema as the primary benchmark.
"""
from __future__ import annotations
import argparse, json, pathlib, sys, time
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, scene as SC, render as R
from specroomsim.photometry import SpectralGrid

SENSORS=("srgb", "broad", "rgb_plus")

def generate_shared(n_scenes=160, views_per_scene=10, resolution=32, camera="srgb", seed=8127, progress=True):
    rng=np.random.default_rng(seed); grid=SpectralGrid(10.0)
    images=[]; feats=[]; medi=[]; ev=[]; der=[]; sid=[]; sun=[]; tint=[]
    meta=[]
    for s in range(n_scenes):
        room=SC.sample_room(rng); patches=SC.build_patches(room,grid)
        sky=SC.sample_sky(rng); ctrl=SC.sample_control(rng)
        rad=SC.solve_radiosity(patches,room,sky,ctrl,grid)
        meta.append({"scene_id":s,"room":room.__dict__,"sky":sky.__dict__,"control":ctrl.__dict__})
        for v in range(views_per_scene):
            eye=np.array([rng.uniform(0.7,room.width-0.7),rng.uniform(0.7,room.depth-0.7),rng.uniform(1.05,1.65)])
            yaw=float(rng.uniform(-180,180)); pitch=float(rng.uniform(-45,30))
            out=R.render_view(patches,rad,room,sky,ctrl,grid,eye,yaw,pitch,resolution=resolution,camera=camera)
            images.append(out["image"]); feats.append(D.scalar_features(room,sky,ctrl,eye,yaw,pitch))
            medi.append(out["mel_edi"]); ev.append(out["e_v"]); der.append(out["mel_der"])
            sid.append(s); sun.append(out["sun_visible"]); tint.append(room.glazing_tint)
        if progress and (s+1)%10==0: print(f"{camera}: scene {s+1}/{n_scenes}",flush=True)
    out={"images":np.stack(images).astype(np.float32),"features":np.stack(feats).astype(np.float32),
         "medi":np.asarray(medi,np.float32),"ev":np.asarray(ev,np.float32),"der":np.asarray(der,np.float32),
         "scene_id":np.asarray(sid,np.int32),"sun":np.asarray(sun,bool),"tint":np.asarray(tint)}
    return out,meta

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(ROOT/'results_m2_shared')); ap.add_argument('--seed',type=int,default=8127)
    ap.add_argument('--scenes',type=int,default=160); ap.add_argument('--views',type=int,default=10)
    a=ap.parse_args(); out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
    metadata=None
    for s in SENSORS:
        t=time.time(); data,meta=generate_shared(a.scenes,a.views,32,s,a.seed)
        D.save(str(out/f'dataset_{s}.npz'),data)
        if metadata is None: metadata=meta
        print(f'{s}: {len(data["medi"])} views; mEDI {data["medi"].min():.2f}-{data["medi"].max():.2f} lx; {time.time()-t:.1f}s',flush=True)
    (out/'scene_conditions.json').write_text(json.dumps(metadata,indent=2))
    (out/'population_manifest.json').write_text(json.dumps({"type":"shared_light_field","seed":a.seed,"n_scenes":a.scenes,"views_per_scene":a.views,"shared_per_scene":["sky","control","room"],"varied_per_view":["eye position","yaw","pitch"],"spectral_step_nm":10,"angular_resolution":32},indent=2))
if __name__=='__main__': main()

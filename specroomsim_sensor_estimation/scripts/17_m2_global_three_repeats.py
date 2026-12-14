#!/usr/bin/env python3
"""Three-repeat M2 shared-light-field protocol rerun for MLP-global.

Reuses the already-completed first M2 repeat from review_experiment_predictions.npz
and fits repeats 2-3. MLP-regional results remain in the separate full one-repeat
ablation output because it is materially slower on the shared-light-field cohort.
"""
from __future__ import annotations
import os, pathlib, sys, json, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from specroomsim import dataset as D, validation as V
from threadpoolctl import threadpool_limits

folder=ROOT/'results_m2_shared'
data=D.load(str(folder/'dataset_rgb_plus.npz'))
sid=data['scene_id']; y=data['medi'].astype(float); ev=data['ev'].astype(float); n=len(y)
F=V.feature_sets(data['images'])['global']
seed0=4127; K=5; R=3
protocols=('clean','grouped-default','view-matched','view-stop','view-all')
keys=[f'{p}|rgb_plus|MLP-global' for p in protocols]
pred={k:np.full((R,n),np.nan,np.float32) for k in keys}
fold_g=np.zeros((R,n),np.int16); fold_v=np.zeros((R,n),np.int16)

# First repeat was fully completed in the original M2 run. Reuse identical stored predictions.
old=np.load(folder/'review_experiment_predictions.npz')
for k in keys:
    old_key=k.replace('|','__')
    pred[k][0]=old[old_key]
fold_g[0]=old['fold_grouped'][0]
fold_v[0]=old['fold_view'][0]

logp=np.log1p(y)

def fit_grouped(X, train, seed):
    fi,vi=V.inner_split(sid,train,0.2,seed)
    m=V.GroupedStopMLP(*V.MLP_DEFAULT,seed).fit(X[fi],logp[fi],X[vi],logp[vi])
    return np.expm1(V._clip(m.predict_log(X),logp[train]))

def fit_view_matched(X, train, seed):
    fi,vi=V.inner_split_views(train,0.2,seed)
    m=V.GroupedStopMLP(*V.MLP_DEFAULT,seed).fit(X[fi],logp[fi],X[vi],logp[vi])
    return np.expm1(V._clip(m.predict_log(X),logp[train]))

def fit_view_stop(X, train, test, seed):
    m=V.ViewStopMLP(seed=seed).fit(X[train],logp[train])
    return np.expm1(V._clip(m.predict_log(X[test]),logp[train]))

units=[]; t0=time.time()
with threadpool_limits(limits=1):
  for r in (1,2):
    gseed=seed0+r; vseed=seed0+100+r
    for k,(tr,te) in enumerate(V.grouped_kfold(sid,K,gseed)):
      fold_g[r,te]=k
      seed=10000*(r+1)+k
      # Clean nested selection for MLP-global.
      res=V.run_fold_clean({'global':F},ev,y,sid,tr,te,seed,which=('mlp_g',))
      pred['clean|rgb_plus|MLP-global'][r,te]=res.pred['MLP-global']
      pred['grouped-default|rgb_plus|MLP-global'][r,te]=fit_grouped(F,tr,seed)[te]
      pred['view-matched|rgb_plus|MLP-global'][r,te]=fit_view_matched(F,tr,seed)[te]
      pred['view-stop|rgb_plus|MLP-global'][r,te]=fit_view_stop(F,tr,te,seed)
      print(f'M2 global repeat {r+1}/{R} grouped fold {k+1}/{K} [{time.time()-t0:.0f}s]',flush=True)
    for k,(tr,te) in enumerate(V.view_kfold(n,K,vseed)):
      fold_v[r,te]=k; seed=20000*(r+1)+k
      pred['view-all|rgb_plus|MLP-global'][r,te]=fit_view_stop(F,tr,te,seed)
      print(f'M2 global repeat {r+1}/{R} view-level outer fold {k+1}/{K} [{time.time()-t0:.0f}s]',flush=True)

# Use the exact scene-median aggregation used in the primary manuscript.
def metric(p):
  are=V.are(y[None,:],p); scenes=np.unique(sid)
  ps=np.stack([[np.median(are[r,sid==sc]) for sc in scenes] for r in range(R)])
  sm=ps.mean(0); ae=np.abs(p-y[None,:])
  return {'scene_median_are':float(np.median(sm)),'rmse_lx_mean':float(np.mean(np.sqrt(np.mean((p-y[None,:])**2,axis=1)))),
          'p90_are_mean':float(np.mean(np.percentile(are,90,axis=1))),
          'gross_are_gt_0_5_pct':float(100*np.mean(are>0.5)),'extreme_are_gt_1_pct':float(100*np.mean(are>1.0)),
          'max_ae_lx_mean':float(np.mean(np.max(ae,axis=1))), 'repeat_scene_median_are':[float(np.median(ps[r])) for r in range(R)],
          'per_scene_median_are':sm.tolist()}

def bootstrap(a,b,seed=55017,nboot=20000):
  d=np.asarray(a)-np.asarray(b); rng=np.random.default_rng(seed); ix=rng.integers(0,len(d),(nboot,len(d)))
  m=d[ix].mean(1)
  return {'mean_scene_difference_a_minus_b':float(d.mean()),'ci95_percentile':[float(x) for x in np.percentile(m,[2.5,97.5])],
          'fraction_scenes_a_better':float(np.mean(d<0)),'n_scenes':len(d)}

metrics={k:metric(p) for k,p in pred.items()}
contrast={}
for target in ('view-matched','view-stop','view-all'):
  a=metrics[f'{target}|rgb_plus|MLP-global']['per_scene_median_are']
  b=metrics['grouped-default|rgb_plus|MLP-global']['per_scene_median_are']
  contrast[target]=bootstrap(a,b,seed=56000+len(contrast))
  contrast[target]['median_change_pct'] = 100*(metrics[f'{target}|rgb_plus|MLP-global']['scene_median_are']-metrics['grouped-default|rgb_plus|MLP-global']['scene_median_are'])/metrics['grouped-default|rgb_plus|MLP-global']['scene_median_are']

out={'population':'m2_shared_light_field','seed':8127,'n_scenes':160,'views_per_scene':10,'repeats':3,'outer_folds':5,
     'sensor':'sRGB + 480 nm','estimators':['MLP-global'],'grouped_fold_seeds':[seed0+r for r in range(R)],
     'view_fold_seeds':[seed0+100+r for r in range(R)],'icc1_medi_within_scene':0.20036031648988165,
     'metrics':{k:{kk:vv for kk,vv in v.items() if kk!='per_scene_median_are'} for k,v in metrics.items()},
     'contrasts_vs_grouped_default':contrast}
(folder/'review_experiment_global3r_predictions.npz').write_bytes(b'')
np.savez_compressed(folder/'review_experiment_global3r_predictions.npz',scene_id=sid,y=y,ev=ev,fold_grouped=fold_g,fold_view=fold_v,**{k.replace('|','__'):v for k,v in pred.items()})
(folder/'review_experiment_global3r_summary.json').write_text(json.dumps(out,indent=2))
(folder/'review_experiment_global3r_scene_level.json').write_text(json.dumps({k:v['per_scene_median_are'] for k,v in metrics.items()},indent=1))
print('\nSUMMARY M2 GLOBAL THREE REPEATS')
for k,v in out['metrics'].items(): print(k,round(v['scene_median_are'],5),'RMSE',round(v['rmse_lx_mean'],1),'p90',round(v['p90_are_mean'],4))
print('CONTRASTS',json.dumps(contrast,indent=2))
print('Wrote outputs in',folder,'elapsed',round(time.time()-t0),'s',flush=True)

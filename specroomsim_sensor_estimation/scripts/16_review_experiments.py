#!/usr/bin/env python3
"""Run reviewer-requested M2 shared-light-field and M3 fresh-population experiments.

Uses the validated project CV machinery. Three repeats x five outer folds per
population. M2 additionally evaluates the four protocol ablations. M3 compares
post-hoc Linear-global with pre-specified MLP-global and checks Ratio-MLP-global.
"""
from __future__ import annotations
import argparse, json, os, pathlib, pickle, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from specroomsim import dataset as D, models as M, validation as V

SENSORS=("srgb","broad","rgb_plus")
ACTIVE_SENSORS=("rgb_plus",)  # reviewer-requested reruns focus on the added 480-nm sensor
REPEATS=3
K=5
SEED_BASE={"m2":4127,"m3":72001}

def load_population(pop):
    folder=ROOT/('results_m2_shared' if pop=='m2' else 'results_m3_fresh')
    data={s:D.load(str(folder/f'dataset_{s}.npz')) for s in SENSORS}
    sid=data['srgb']['scene_id']; y=data['srgb']['medi'].astype(float); ev=data['srgb']['ev'].astype(float)
    for s in SENSORS:
        assert np.array_equal(data[s]['scene_id'],sid), f'scene_id mismatch {s}'
        assert np.allclose(data[s]['medi'],y,rtol=0,atol=1e-5), f'target mismatch {s}'
    return folder,data,sid,y,ev

def ratio_mlp(G,y,sid,tr,te,seed):
    tot=G.sum(1,keepdims=True)
    X=np.log(np.maximum(G,1e-12)/np.maximum(tot,1e-12))
    t=np.log(np.maximum(y,1.0)/tot[:,0])
    fi,vi=V.inner_split(sid,tr,0.2,seed)
    m=V.GroupedStopMLP(*V.MLP_DEFAULT,seed).fit(X[fi],t[fi],X[vi],t[vi])
    pt=np.clip(m.predict_log(X[te]),t[tr].min()-V.CLIP_MARGIN,t[tr].max()+V.CLIP_MARGIN)
    return np.exp(pt)*tot[te,0]

def scene_summary(pred,y,sid):
    # pred shape (repeat, view); one median per scene/repeat, then mean over repeats.
    a=V.are(y[None,:],pred)
    scenes=np.unique(sid)
    per_scene=np.stack([[np.median(a[r,sid==sc]) for sc in scenes] for r in range(len(pred))])
    sm=per_scene.mean(0)
    rmse=np.sqrt(np.mean((pred-y[None,:])**2,axis=1))
    p90=np.percentile(a,90,axis=1)
    return {"scene_median_are":float(np.median(sm)),"scene_median_are_mean":float(np.mean(sm)),
            "p90_are_mean":float(np.mean(p90)),"rmse_lx_mean":float(np.mean(rmse)),
            "gross_are_gt_0_5_pct":float(100*np.mean(a>0.5)),"extreme_are_gt_1_pct":float(100*np.mean(a>1.0)),
            "max_ae_lx_mean":float(np.mean(np.max(np.abs(pred-y[None,:]),axis=1))),
            "repeat_scene_median_are": [float(np.median(per_scene[r])) for r in range(len(pred))],
            "per_scene_median_are":sm.tolist()}

def boot_diff(a,b,seed=44001,nboot=20000):
    # Difference in scene-level median ARE (a - b); paired scene bootstrap.
    d=np.asarray(a)-np.asarray(b); rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(d),(nboot,len(d)))
    means=d[ix].mean(1)
    return {"mean_scene_difference_a_minus_b":float(d.mean()),
            "ci95_percentile":[float(x) for x in np.percentile(means,[2.5,97.5])],
            "fraction_scenes_a_better":float(np.mean(d<0)),
            "n_scenes":int(len(d))}

def intraclass_corr(y,sid):
    scenes=np.unique(sid); groups=[np.asarray(y)[sid==s] for s in scenes]
    k=float(np.mean([len(g) for g in groups])); means=np.array([g.mean() for g in groups])
    grand=np.mean(y); msb=k*np.sum((means-grand)**2)/(len(scenes)-1)
    msw=sum(np.sum((g-g.mean())**2) for g in groups)/(len(y)-len(scenes))
    return float((msb-msw)/(msb+(k-1)*msw))

def run(pop,repeats=REPEATS):
    folder,data,sid,y,ev=load_population(pop)
    n=len(y); seed0=SEED_BASE[pop]
    F={s:V.feature_sets(data[s]['images']) for s in ACTIVE_SENSORS}
    G={s:M.channel_integrals(data[s]['images']) for s in ACTIVE_SENSORS}
    keys=[]
    if pop=='m2':
        keys=[f'{p}|{s}|{e}' for p in ('clean','grouped-default','view-matched','view-stop','view-all') for s in ACTIVE_SENSORS for e in ('MLP-global','MLP-regional')]
    else:
        keys=[f'clean|{s}|{e}' for s in ACTIVE_SENSORS for e in ('MLP-global','Linear-global','Ratio-MLP-global')]
    pred={k:np.full((repeats,n),np.nan,np.float32) for k in keys}
    fold_g=np.zeros((repeats,n),np.int16); fold_v=np.zeros((repeats,n),np.int16)
    ckpt=folder/'review_experiment_checkpoint.pkl'
    done=set()
    if ckpt.exists():
        try:
            z=pickle.load(open(ckpt,'rb'))
            if z.get('pop')==pop and int(z.get('repeats', 0)) <= repeats:
                old_repeats=int(z['repeats'])
                old_pred,old_g,old_v=z['pred'],z['fold_g'],z['fold_v']
                pred={k:np.full((repeats,n),np.nan,np.float32) for k in keys}
                for k in keys:
                    if k in old_pred:
                        pred[k][:old_repeats]=old_pred[k]
                fold_g=np.zeros((repeats,n),np.int16); fold_v=np.zeros((repeats,n),np.int16)
                fold_g[:old_repeats]=old_g; fold_v[:old_repeats]=old_v
                done=z['done']
                print('resuming',pop,'completed units',len(done),'prior repeats',old_repeats,'target repeats',repeats,flush=True)
        except Exception as e: print('checkpoint ignored:',e,flush=True)
    def checkpoint():
        tmp=ckpt.with_suffix('.tmp')
        pickle.dump({'pop':pop,'repeats':repeats,'pred':pred,'fold_g':fold_g,'fold_v':fold_v,'done':done},open(tmp,'wb'),protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp,ckpt)
    t0=time.time()
    for r in range(repeats):
        grouped_seed=seed0+r; view_seed=seed0+100+r
        for k,(tr,te) in enumerate(V.grouped_kfold(sid,K,grouped_seed)):
            unit=('g',r,k)
            fold_g[r,te]=k
            if unit in done: continue
            for s in ACTIVE_SENSORS:
                res=V.run_fold_clean(F[s],ev,y,sid,tr,te,10000*(r+1)+k, which=(('mlp_g','mlp_r') if pop=='m2' else ('mlp_g',)))
                for name,p in res.pred.items():
                    key=f'clean|{s}|{name}'
                    if key in pred: pred[key][r,te]=p
                if pop=='m2':
                    methods=(('grouped-default',V.run_fold_default_grouped(F[s],y,sid,tr,te,10000*(r+1)+k)),
                             ('view-matched',V.run_fold_view_matched(F[s],y,tr,te,10000*(r+1)+k)),
                             ('view-stop',V.run_fold_view_stop(F[s],y,tr,te,10000*(r+1)+k)))
                    for proto,rr in methods:
                        for name,p in rr.pred.items(): pred[f'{proto}|{s}|{name}'][r,te]=p
                else:
                    # post-hoc physically motivated linear estimator, refit on all outer-train scenes
                    m=V.LinearGlobal().fit(G[s][tr],y[tr])
                    pred[f'clean|{s}|Linear-global'][r,te]=m.predict(G[s][te])
                    pred[f'clean|{s}|Ratio-MLP-global'][r,te]=ratio_mlp(G[s],y,sid,tr,te,10000*(r+1)+k)
            done.add(unit); checkpoint()
            print(f'{pop} repeat {r+1}/{repeats} grouped fold {k+1}/{K} [{time.time()-t0:.0f}s]',flush=True)
        if pop=='m2':
            for k,(tr,te) in enumerate(V.view_kfold(n,K,view_seed)):
                unit=('v',r,k); fold_v[r,te]=k
                if unit in done: continue
                for s in ACTIVE_SENSORS:
                    rr=V.run_fold_view_stop(F[s],y,tr,te,20000*(r+1)+k)
                    for name,p in rr.pred.items(): pred[f'view-all|{s}|{name}'][r,te]=p
                done.add(unit); checkpoint()
                print(f'{pop} repeat {r+1}/{repeats} random-view fold {k+1}/{K} [{time.time()-t0:.0f}s]',flush=True)
    # Persist prediction arrays with full provenance.
    np.savez_compressed(folder/'review_experiment_predictions.npz',scene_id=sid,y=y,ev=ev,fold_grouped=fold_g,fold_view=fold_v,
                        **{k.replace('|','__'):v for k,v in pred.items()})
    metrics={}
    for k,p in pred.items():
        if np.isfinite(p).all(): metrics[k]=scene_summary(p,y,sid)
    out={'population':pop,'seed':int(8127 if pop=='m2' else 20261207),'n_scenes':int(len(np.unique(sid)),),'views_per_scene':int(n/len(np.unique(sid))),
         'repeats':repeats,'outer_folds':K,'grouped_fold_seeds':[seed0+r for r in range(repeats)],
         'view_fold_seeds':[seed0+100+r for r in range(repeats)],'reference_medi_range_lx':[float(y.min()),float(y.max())],
         'icc1_medi_within_scene':intraclass_corr(y,sid),'metrics':metrics}
    if pop=='m2':
        # Paired change from grouped default to matched view stopping condition.
        contrasts={}
        for s in ACTIVE_SENSORS:
            for est in ('MLP-global','MLP-regional'):
                a=np.asarray(metrics[f'view-matched|{s}|{est}']['per_scene_median_are'])
                b=np.asarray(metrics[f'grouped-default|{s}|{est}']['per_scene_median_are'])
                contrasts[f'{s}|{est}']={'median_change_pct':float(100*(np.median(a)-np.median(b))/np.median(b)),
                                         'paired_scene_bootstrap':boot_diff(a,b,seed=55000+len(contrasts))}
        out['matched_view_stopping_vs_grouped_stopping']=contrasts
    else:
        contrasts={}
        for s in ACTIVE_SENSORS:
            lin=np.array(metrics[f'clean|{s}|Linear-global']['per_scene_median_are'])
            mlp=np.array(metrics[f'clean|{s}|MLP-global']['per_scene_median_are'])
            contrasts[s]={'linear_vs_mlp_scene_median_are':boot_diff(lin,mlp,seed=66000+len(contrasts)),
                          'linear_median':metrics[f'clean|{s}|Linear-global']['scene_median_are'],
                          'mlp_median':metrics[f'clean|{s}|MLP-global']['scene_median_are'],
                          'ratio_mlp_median':metrics[f'clean|{s}|Ratio-MLP-global']['scene_median_are']}
        out['posthoc_baseline_contrasts']=contrasts
    # remove per-scene long vectors from JSON summary; keep separate paired evidence file
    compact=json.loads(json.dumps(out))
    for m in compact['metrics'].values(): m.pop('per_scene_median_are',None)
    (folder/'review_experiment_summary.json').write_text(json.dumps(compact,indent=2))
    (folder/'review_experiment_scene_level.json').write_text(json.dumps({k:v.get('per_scene_median_are') for k,v in metrics.items()},indent=1))
    print('\nSUMMARY',pop)
    for k,m in metrics.items(): print(k,'median',round(m['scene_median_are'],5),'RMSE',round(m['rmse_lx_mean'],1),'p90',round(m['p90_are_mean'],4))
    print('Wrote',folder/'review_experiment_summary.json','elapsed',round(time.time()-t0),'s',flush=True)
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('population',choices=['m2','m3']); ap.add_argument('--repeats',type=int,default=3)
    args=ap.parse_args(); run(args.population,args.repeats)

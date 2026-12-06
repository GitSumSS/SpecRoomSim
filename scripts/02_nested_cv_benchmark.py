#!/usr/bin/env python3
"""Nested scene-grouped cross-validation benchmark (primary protocol) and
protocol ablations.

For each of R repeats the 160 scenes are assigned to K=5 outer folds. Within each
outer training set a scene-grouped 80/20 inner split drives early stopping and
hyper-parameter selection. Out-of-fold (OOF) predictions are stored for every
one of the 1,600 views, so each repeat yields one prediction per view.

Protocols
  clean            grouped outer folds; grouped inner stopping + tuning (primary)
  grouped-default  grouped outer folds; grouped stopping; original default MLP, no tuning
  view-stop        grouped outer folds; scikit-learn default view-level early stopping
  view-all         random view-level outer folds; view-level early stopping

Usage:  python scripts/02_nested_cv_benchmark.py [R=3]
Writes: results/cv_predictions.npz, results/cv_meta.json (rewritten after every repeat)
"""
from __future__ import annotations
import json, os, pathlib, pickle, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, validation as V  # noqa: E402

SENSORS = ("srgb", "broad", "rgb_plus")
K = 5
R = int(sys.argv[1]) if len(sys.argv) > 1 else 3
OUT = ROOT / "results"


def main() -> int:
    data = {s: D.load(str(OUT / f"dataset_{s}.npz")) for s in SENSORS}
    sid = data["srgb"]["scene_id"]
    for s in SENSORS[1:]:
        assert np.array_equal(sid, data[s]["scene_id"])
    y = data["srgb"]["medi"].astype(float)
    ev = data["srgb"]["ev"].astype(float)
    n = len(y)
    F = {s: V.feature_sets(data[s]["images"]) for s in SENSORS}
    S = V.scalar_inputs(data["srgb"]["features"])

    store: dict[str, np.ndarray] = {}      # "protocol|sensor|estimator" -> (R, n)
    fold_of = {"grouped": np.zeros((R, n), int), "view": np.zeros((R, n), int)}
    chosen: list[dict] = []

    def put(key, r, idx, pred):
        if key not in store:
            store[key] = np.full((R, n), np.nan, np.float32)
        store[key][r, idx] = pred

    ckpt = OUT / ".cv_checkpoint.pkl"
    done: set = set()
    if ckpt.exists():                                    # resume after an interruption
        saved = pickle.load(open(ckpt, "rb"))
        if saved["R"] == R:
            store, fold_of, chosen, done = saved["store"], saved["fold_of"], saved["chosen"], saved["done"]
            print(f"resuming: {len(done)} units already done", flush=True)

    def checkpoint():
        tmp = ckpt.with_suffix(".tmp")
        pickle.dump({"R": R, "store": store, "fold_of": fold_of, "chosen": chosen, "done": done}, open(tmp, "wb"))
        os.replace(tmp, ckpt)

    t0 = time.time()
    for r in range(R):
        # ---------------- grouped outer folds --------------------------------
        for k, (tr, te) in enumerate(V.grouped_kfold(sid, K, 1001 + r)):
            if ("g", r, k) in done:
                continue
            fold_of["grouped"][r, te] = k
            seed = 10_000 * (r + 1) + k
            fs_scalar = V.run_fold_scalar(S, y, sid, tr, te, seed)
            put("clean|none|Scalar-MLP (no image)", r, te, fs_scalar)
            for s in SENSORS:
                res = V.run_fold_clean(F[s], ev, y, sid, tr, te, seed)
                for name, p in res.pred.items():
                    put(f"clean|{s}|{name}", r, te, p)
                chosen.append({"repeat": r, "fold": k, "sensor": s, "protocol": "clean", **res.chosen})
                for name, p in V.run_fold_default_grouped(F[s], y, sid, tr, te, seed).pred.items():
                    put(f"grouped-default|{s}|{name}", r, te, p)
                for name, p in V.run_fold_view_stop(F[s], y, tr, te, seed).pred.items():
                    put(f"view-stop|{s}|{name}", r, te, p)
            done.add(("g", r, k)); checkpoint()
            print(f"[{time.time() - t0:6.0f}s] repeat {r} grouped fold {k} done", flush=True)
        # ---------------- random view-level outer folds ----------------------
        for k, (tr, te) in enumerate(V.view_kfold(n, K, 2001 + r)):
            if ("v", r, k) in done:
                continue
            fold_of["view"][r, te] = k
            seed = 20_000 * (r + 1) + k
            for s in SENSORS:
                for name, p in V.run_fold_view_stop(F[s], y, tr, te, seed).pred.items():
                    put(f"view-all|{s}|{name}", r, te, p)
                ylog = np.log1p(y)
                from specroomsim.validation import _Linear, _clip
                m = _Linear("poly", 1e-3).fit(F[s]["global"][tr], ylog[tr])
                put(f"view-all|{s}|Poly-global", r, te, np.expm1(_clip(m.predict_log(F[s]["global"][te]), ylog[tr])))
            done.add(("v", r, k)); checkpoint()
            print(f"[{time.time() - t0:6.0f}s] repeat {r} view fold {k} done", flush=True)
        np.savez_compressed(OUT / "cv_predictions.npz", scene_id=sid, y=y.astype(np.float32),
                            ev=ev.astype(np.float32), fold_grouped=fold_of["grouped"],
                            fold_view=fold_of["view"], repeats_done=r + 1, **{k.replace("|", "__"): v for k, v in store.items()})
        (OUT / "cv_meta.json").write_text(json.dumps({
            "K": K, "R_completed": r + 1, "outer_seeds": [1001 + i for i in range(r + 1)],
            "mlp_alphas": list(V.MLP_ALPHAS), "mlp_hidden": [list(h) for h in V.MLP_HIDDEN], "scalar_config": [list(V.SCALAR_CONFIG[0]), V.SCALAR_CONFIG[1]], "ridge_alphas": V.RIDGE_ALPHAS,
            "poly_alphas": V.POLY_ALPHAS, "max_epochs": V.MAX_EPOCHS, "patience": V.PATIENCE,
            "mlp_default": [list(V.MLP_DEFAULT[0]), V.MLP_DEFAULT[1]], "inner_validation_fraction": 0.2,
            "chosen": chosen}, indent=1))
    print("done", round(time.time() - t0), "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

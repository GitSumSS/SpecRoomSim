#!/usr/bin/env python3
"""Why does the regional-feature MLP fail in the tail? Four diagnostics.

 A. Redundancy: the 12 regional integrals partition the hemisphere, so in linear
    space they sum exactly to the global integral; report the identity and the
    effective dimensionality of the standardised feature sets.
 B. Novelty / extrapolation: Ledoit-Wolf Mahalanobis distance of each view from
    its outer-training views, in global and in regional feature space, against
    out-of-fold error (clean and view-stop protocols).
 C. Learning curve: error against number of training scenes for MLP-global,
    MLP-regional (default) and MLP-regional (strong L2).
 D. Physical ceiling: weighted linear regression of mEDI on the *linear* global
    channel integrals (no network), scene-grouped CV.

Reads results/dataset_*.npz, results/cv_predictions.npz
Writes results/diagnostics.json
"""
from __future__ import annotations
import json, os, pathlib, sys, time
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import numpy as np
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import dataset as D, models as M, validation as V  # noqa: E402

RES = ROOT / "results"
SENSORS = ("srgb", "broad", "rgb_plus")
LEARN_SIZES = (32, 64, 128)


def eff_dim(X):
    Xs = StandardScaler().fit_transform(X)
    ev = np.clip(np.linalg.eigvalsh(np.cov(Xs.T)), 1e-12, None)[::-1]
    return {"n_inputs": int(X.shape[1]), "participation_ratio": float(ev.sum() ** 2 / np.sum(ev ** 2)),
            "pcs_for_99pct": int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.99) + 1),
            "condition_number": float(ev[0] / ev[-1])}


def main() -> int:
    t0 = time.time()
    data = {s: D.load(str(RES / f"dataset_{s}.npz")) for s in SENSORS}
    sid = data["srgb"]["scene_id"]
    y = data["srgb"]["medi"].astype(float)
    F = {s: V.feature_sets(data[s]["images"]) for s in SENSORS}
    z = np.load(RES / "cv_predictions.npz")
    R = int(z["repeats_done"])
    out: dict = {}
    prior = json.load(open(RES / "diagnostics.json")) if (RES / "diagnostics.json").exists() else {}

    # ---- A: redundancy ------------------------------------------------------
    A = {}
    for s in SENSORS:
        img = data[s]["images"]
        g = M.channel_integrals(img)
        # region_integrals is ordered (ring, sector) blocks of C channels each
        C = img.shape[1]
        r = M.region_integrals(img).reshape(len(img), 12, C)
        ident = float(np.max(np.abs(r.sum(1) - g) / np.maximum(np.abs(g), 1e-9)))
        A[s] = {"max_rel_dev_sum_regions_vs_global": ident,
                "global": eff_dim(F[s]["global"]), "regional": eff_dim(F[s]["regional"])}
    out["A_redundancy"] = A

    # ---- B: novelty vs error ---------------------------------------------------
    B = {}
    fold = z["fold_grouped"][:R]
    for s in SENSORS:
        nov = {k: np.zeros((R, len(y))) for k in ("global", "regional")}
        for r in range(R):
            for kf in range(int(fold[r].max()) + 1):
                te = fold[r] == kf
                for k in nov:
                    Xtr = StandardScaler().fit(F[s][k][~te])
                    lw = LedoitWolf().fit(Xtr.transform(F[s][k][~te]))
                    nov[k][r, te] = lw.mahalanobis(Xtr.transform(F[s][k][te]))
        B[s] = {}
        for proto in ("clean", "view-stop"):
            for est, k in (("MLP-global", "global"), ("MLP-regional", "regional")):
                P = z[f"{proto}__{s}__{est}"][:R].astype(float)
                a = V.are(y[None, :], P)
                rho = [spearmanr(nov[k][r], a[r]).correlation for r in range(R)]
                top = nov[k] >= np.percentile(nov[k], 90, axis=1, keepdims=True)
                gross = a > 1.0
                se = (P - y[None, :]) ** 2
                share10 = float(np.mean([np.sort(se[r])[::-1][:10].sum() / se[r].sum() for r in range(R)]))
                B[s][f"{proto}|{est}"] = {
                    "spearman_novelty_vs_are": float(np.mean(rho)),
                    "gross_errors_gt_100pct": float(gross.sum(1).mean()),
                    "gross_in_top_decile_novelty": float(np.mean([gross[r][top[r]].sum() / max(gross[r].sum(), 1) for r in range(R)])),
                    "share_of_sq_error_from_10_worst_views": share10,
                }
        # the single view that dominated the original fixed-split analysis (scene 149, seed-7 split)
        tr, va, te = D.group_split(sid, seed=7)
        trv = np.concatenate([tr, va])
        sample = np.where((sid == 149) & (np.abs(y - 2567.0) < 2.0))[0]
        if len(sample):
            i = sample[0]
            res_ = {}
            for k in ("global", "regional"):
                sc = StandardScaler().fit(F[s][k][trv])
                lw = LedoitWolf().fit(sc.transform(F[s][k][trv]))
                dist_tr = lw.mahalanobis(sc.transform(F[s][k][trv]))
                d_i = float(lw.mahalanobis(sc.transform(F[s][k][i:i + 1]))[0])
                res_[k] = {"mahalanobis_sq": d_i, "percentile_vs_training": float(np.mean(dist_tr <= d_i) * 100),
                           "max_abs_z": float(np.max(np.abs(sc.transform(F[s][k][i:i + 1]))))}
            B[s]["view_1494_original_split"] = res_
    out["B_novelty"] = B

    # ---- D: linear physical ceiling -------------------------------------------------
    Dd = {}
    for s in SENSORS:
        G = M.channel_integrals(data[s]["images"])
        pred = np.zeros((R, len(y)))
        for r in range(R):
            for tr, te in V.grouped_kfold(sid, 5, 1001 + r):
                w = 1.0 / np.maximum(y[tr], 1.0) ** 2
                m = LinearRegression(fit_intercept=False).fit(G[tr], y[tr], sample_weight=w)
                pred[r, te] = m.predict(G[te])
        a = V.are(y[None, :], pred)
        sm = np.array([[np.median(a[r][sid == c]) for c in np.unique(sid)] for r in range(R)]).mean(0)
        Dd[s] = {"scene_median_of_medians": float(np.median(sm)),
                 "pooled_p90": float(np.mean(np.percentile(a, 90, axis=1))),
                 "rmse_lx": float(np.mean(np.sqrt(np.mean((pred - y) ** 2, axis=1))))}
    out["D_linear_global_ceiling"] = Dd
    json.dump(out, open(RES / "diagnostics.json", "w"), indent=1)
    print("A/B/D done", round(time.time() - t0), "s", flush=True)

    # ---- C: learning curve (one repeat, fixed hyper-parameters, grouped stopping) -------
    C = dict(prior.get("C_learning_curve", {}).get("results", {}))
    arms = {"MLP-global": ("global", (256, 128), 1e-3), "MLP-regional": ("regional", (256, 128), 1e-3),
            "MLP-regional (L2 alpha=3)": ("regional", (256, 128), 3.0)}
    ylog = np.log1p(y)
    for s in SENSORS:
        if s in C:                                   # resume after an interruption
            continue
        C[s] = {}
        for n_tr in LEARN_SIZES:
            for arm, (key, hid, alpha) in arms.items():
                preds = np.zeros(len(y))
                for kf, (tr, te) in enumerate(V.grouped_kfold(sid, 5, 1001)):
                    rng = np.random.default_rng(500 + kf)
                    scn = np.unique(sid[tr])
                    use = rng.choice(scn, size=min(n_tr, len(scn)), replace=False)
                    tr_s = tr[np.isin(sid[tr], use)]
                    fit_i, val_i = V.inner_split(sid, tr_s, 0.2, 600 + kf)
                    m = V.GroupedStopMLP(hid, alpha, 700 + kf).fit(F[s][key][fit_i], ylog[fit_i], F[s][key][val_i], ylog[val_i])
                    preds[te] = np.expm1(V._clip(m.predict_log(F[s][key][te]), ylog[tr_s]))
                a = V.are(y, preds)
                C[s].setdefault(arm, {})[str(n_tr)] = {
                    "scene_median_of_medians": float(np.median([np.median(a[sid == c]) for c in np.unique(sid)])),
                    "p90": float(np.percentile(a, 90)), "rmse_lx": float(np.sqrt(np.mean((preds - y) ** 2)))}
        print("learning curve", s, round(time.time() - t0), "s", flush=True)
        out["C_learning_curve"] = {"n_train_scenes": list(LEARN_SIZES), "results": C}
        json.dump(out, open(RES / "diagnostics.json", "w"), indent=1)
    out["C_learning_curve"] = {"n_train_scenes": list(LEARN_SIZES), "results": C}
    json.dump(out, open(RES / "diagnostics.json", "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

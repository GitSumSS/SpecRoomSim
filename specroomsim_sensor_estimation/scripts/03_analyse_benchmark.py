#!/usr/bin/env python3
"""Summarise the nested-CV benchmark: accuracy tables, paired scene-level
sensor contrasts, protocol ablations, tail metrics and 250 lx decisions.

Inference unit: the scene (room). For every estimator/sensor the ten out-of-fold
views of a scene give one median absolute relative error per repeat; these are
averaged over repeats to one value per scene (160 values).
Contrasts are paired over scenes: bootstrap CI over scenes, sign-flip
permutation test, Holm correction over the 15 estimator x sensor-pair contrasts (5 estimators x 3 sensor pairs).
Because the out-of-fold models share training scenes, p-values are approximate
(optimistic); the share of outer folds with the same sign is reported alongside.

Reads  results/cv_predictions.npz, results/cv_meta.json
Writes results/benchmark_summary.json and results/tables_csv/*.csv
"""
from __future__ import annotations
import json, pathlib, sys
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import validation as V  # noqa: E402

RES = ROOT / "results"
SENSORS = ("srgb", "broad", "rgb_plus")
SENSOR_LABEL = {"srgb": "sRGB", "broad": "Broadband", "rgb_plus": "sRGB + 480 nm", "none": "(image-free)"}
PAIRS = (("srgb", "broad"), ("srgb", "rgb_plus"), ("broad", "rgb_plus"))
ESTIMATORS = ("Linear-global", "Poly-global", "Ridge-regional", "MLP-global", "MLP-regional")
PROTOCOLS = ("clean", "grouped-default", "view-matched", "view-stop", "view-all")
PROTOCOL_LABEL = {
    "clean": "Clean (grouped, tuned)",
    "grouped-default": "Grouped stop, default MLP",
    "view-stop": "View-level stop (grouped outer)",
    "view-all": "View-level stop and split",
}


def main() -> int:
    z = np.load(RES / "cv_predictions.npz")
    meta = json.loads((RES / "cv_meta.json").read_text())
    R = int(z["repeats_done"])
    sid, y, ev = z["scene_id"], z["y"].astype(float), z["ev"].astype(float)
    scenes = np.unique(sid)
    fold = z["fold_grouped"][:R]

    def get(proto, sensor, est):
        k = f"{proto}__{sensor}__{est}"
        return z[k][:R].astype(float) if k in z.files else None

    # ---- per-repeat scene medians and pooled metrics ------------------------
    scene_rep, pooled = {}, {}
    for key in z.files:
        if "__" not in key or key.startswith(("fold_", "scene_")):
            continue
        proto, sensor, est = key.split("__")
        P = z[key][:R].astype(float)
        if np.isnan(P).any():
            continue
        a = V.are(y[None, :], P)                                    # (R, n)
        scene_rep[(proto, sensor, est)] = np.stack(
            [[np.median(a[r][sid == s]) for s in scenes] for r in range(R)])   # (R, 160)
        pooled[(proto, sensor, est)] = pd.DataFrame([V.pooled_metrics(y, P[r]) for r in range(R)])

    def scene_mean(k):  # (160,) averaged over repeats
        return scene_rep[k].mean(0)

    out = {"R": R, "K": meta["K"], "n_scenes": int(len(scenes)), "n_views": int(len(y)), "tables": {}}

    # ---- Table: accuracy (clean protocol) -----------------------------------
    rows = []
    entries = [("Constant-DER", s) for s in SENSORS[:1]] + [(e, s) for e in ESTIMATORS for s in SENSORS] + [("Scalar-MLP (no image)", "none")]
    for est, s in entries:
        k = ("clean", s, est)
        if k not in pooled:
            continue
        pm = pooled[k]
        sm = scene_mean(k)
        rows.append({
            "estimator": est, "sensor": s,
            "scene_median_of_medians": float(np.median(sm)),
            "scene_q25": float(np.percentile(sm, 25)), "scene_q75": float(np.percentile(sm, 75)),
            "pooled_median_are": float(pm.median_are.mean()), "pooled_median_are_sd": float(pm.median_are.std(ddof=1)) if R > 1 else 0.0,
            "p90_are": float(pm.p90_are.mean()), "gross_error_rate": float(pm.gross_error_rate.mean()),
            "mae_lx": float(pm.mae_lx.mean()), "rmse_lx": float(pm.rmse_lx.mean()),
            "rmse_lx_sd": float(pm.rmse_lx.std(ddof=1)) if R > 1 else 0.0,
            "max_ae_lx": float(pm.max_ae_lx.mean()), "agreement": float(pm.agreement.mean()),
            "fp": float(pm.fp.mean()), "fn": float(pm.fn.mean()),
            "sensitivity": float(pm.sensitivity.mean()), "specificity": float(pm.specificity.mean()),
        })
    out["tables"]["accuracy_clean"] = rows
    pd.DataFrame(rows).to_csv(RES / "table_accuracy_clean.csv", index=False, float_format="%.5g")

    # ---- Contrasts (clean) ---------------------------------------------------
    contr = []
    for ei, est in enumerate(ESTIMATORS):
        for pi, (a, b) in enumerate(PAIRS):
            ka, kb = ("clean", a, est), ("clean", b, est)
            d = scene_mean(ka) - scene_mean(kb)          # positive: second sensor lower error
            t = V.paired_scene_test(d, 7000 + 10 * ei + pi)
            # fold-level consistency across the R x K outer folds
            signs, fold_means, n_test = [], [], []
            for r in range(R):
                dr = scene_rep[ka][r] - scene_rep[kb][r]
                for kf in range(meta["K"]):
                    sel = np.isin(scenes, np.unique(sid[fold[r] == kf]))
                    signs.append(np.mean(dr[sel]) > 0)
                    fold_means.append(float(np.mean(dr[sel]))); n_test.append(int(sel.sum()))
            # Nadeau-Bengio corrected resampled t-test over the J = R x K fold-level mean differences
            fm = np.asarray(fold_means); J = len(fm); ratio = np.mean(n_test) / (len(scenes) - np.mean(n_test))
            nb_t = float(fm.mean() / np.sqrt((1.0 / J + ratio) * fm.var(ddof=1))) if fm.var(ddof=1) > 0 else float("inf")
            nb_p = float(2 * stats.t.sf(abs(nb_t), df=J - 1))
            t.update({"estimator": est, "first": a, "second": b,
                      "folds_favouring_second": int(np.sum(signs)), "n_folds": len(signs), "nb_t": nb_t, "nb_p": nb_p})
            contr.append(t)
    adj = V.holm([c["p"] for c in contr])
    for c, p in zip(contr, adj):
        c["holm_p"] = float(p)
    for c, p in zip(contr, V.holm([c["nb_p"] for c in contr])):
        c["nb_holm_p"] = float(p)
    out["tables"]["contrasts_clean"] = contr
    pd.DataFrame(contr).to_csv(RES / "table_contrasts_clean.csv", index=False, float_format="%.5g")

    # ---- Protocol ablation -----------------------------------------------------
    abl = []
    for proto in PROTOCOLS:
        for est in ESTIMATORS:
            if not all(("%s" % proto, s, est) in pooled for s in SENSORS):
                continue
            row = {"protocol": proto, "estimator": est}
            for s in SENSORS:
                k = (proto, s, est)
                sm = scene_mean(k)
                row[f"{s}_scene_median"] = float(np.median(sm))
                row[f"{s}_p90"] = float(pooled[k].p90_are.mean())
                row[f"{s}_rmse"] = float(pooled[k].rmse_lx.mean())
                row[f"{s}_agreement"] = float(pooled[k].agreement.mean())
                row[f"{s}_gross"] = float(pooled[k].gross_error_rate.mean())
            for (a, b) in PAIRS:
                d = scene_mean((proto, a, est)) - scene_mean((proto, b, est))
                t = V.paired_scene_test(d, 9000 + len(abl))
                row[f"{a}-{b}_mean"] = t["mean"]; row[f"{a}-{b}_lo"] = t["ci_lo"]; row[f"{a}-{b}_hi"] = t["ci_hi"]
            abl.append(row)
    out["tables"]["protocol_ablation"] = abl
    pd.DataFrame(abl).to_csv(RES / "table_protocol_ablation.csv", index=False, float_format="%.5g")

    # ---- Single-split behaviour: each outer fold analysed as if it were the only split ----
    single = []
    rng = np.random.default_rng(424242)
    for proto in ("clean", "grouped-default", "view-matched", "view-stop"):
        for est in ESTIMATORS:
            if (proto, "srgb", est) not in scene_rep:
                continue
            for (a, b) in PAIRS:
                counts = {"second_better": 0, "first_better": 0, "n_s": 0}
                diffs = []
                for r in range(R):
                    dr = scene_rep[(proto, a, est)][r] - scene_rep[(proto, b, est)][r]
                    for kf in range(meta["K"]):
                        sel = np.isin(scenes, np.unique(sid[fold[r] == kf]))
                        d = dr[sel]
                        boots = d[rng.integers(0, len(d), size=(2000, len(d)))].mean(1)
                        lo, hi = np.percentile(boots, [2.5, 97.5])
                        diffs.append(float(d.mean()))
                        if lo > 0:
                            counts["second_better"] += 1
                        elif hi < 0:
                            counts["first_better"] += 1
                        else:
                            counts["n_s"] += 1
                single.append({"protocol": proto, "estimator": est, "first": a, "second": b,
                               "n_splits": R * meta["K"], **counts,
                               "fold_mean_diff_min": float(min(diffs)), "fold_mean_diff_max": float(max(diffs))})
    out["tables"]["single_split_behaviour"] = single

    # ---- Scene-level distribution: how often does the 480 nm channel win? ------
    win = []
    for proto in PROTOCOLS:
        for est in ESTIMATORS:
            if (proto, "srgb", est) not in scene_rep:
                continue
            m = {s: scene_mean((proto, s, est)) for s in SENSORS}
            best = np.argmin(np.stack([m[s] for s in SENSORS]), axis=0)
            win.append({"protocol": proto, "estimator": est,
                        **{f"best_is_{s}": int(np.sum(best == i)) for i, s in enumerate(SENSORS)}})
    out["tables"]["scene_wins"] = win

    # ---- Metric sensitivity of the ranking (clean) ---------------------------------
    rank = []
    for est in ESTIMATORS:
        for metric, getter in (("scene median ARE", lambda k: float(np.median(scene_mean(k)))),
                               ("pooled p90 ARE", lambda k: float(pooled[k].p90_are.mean())),
                               ("RMSE (lx)", lambda k: float(pooled[k].rmse_lx.mean())),
                               ("250 lx agreement (higher better)", lambda k: -float(pooled[k].agreement.mean()))):
            vals = {s: getter(("clean", s, est)) for s in SENSORS}
            order = sorted(SENSORS, key=lambda s: vals[s])
            rank.append({"estimator": est, "metric": metric, "best": order[0], "worst": order[-1],
                         "values": {s: (-vals[s] if "agreement" in metric else vals[s]) for s in SENSORS}})
    out["tables"]["metric_ranking_clean"] = rank

    # ---- Threshold decisions in the near band (clean) ----------------------------------
    band = []
    for lo, hi in ((200, 300), (225, 275)):
        inb = (y >= lo) & (y <= hi)
        for est, s in entries:
            k = ("clean", s, est)
            if k not in pooled:
                continue
            P = z[f"clean__{s}__{est}"][:R].astype(float)
            flips = [np.mean((P[r][inb] >= 250) != (y[inb] >= 250)) for r in range(R)]
            band.append({"band": f"{lo}-{hi}", "n_views": int(inb.sum()), "n_scenes": int(len(np.unique(sid[inb]))),
                         "estimator": est, "sensor": s, "flip_rate": float(np.mean(flips)),
                         "flip_rate_sd": float(np.std(flips, ddof=1)) if R > 1 else 0.0})
    out["tables"]["near_threshold"] = band
    out["population"] = {
        "n_pos": int(np.sum(y >= 250)), "n_neg": int(np.sum(y < 250)),
        "y_min": float(y.min()), "y_max": float(y.max()),
        "within_25": int(np.sum(np.abs(y - 250) <= 25)), "within_50": int(np.sum(np.abs(y - 250) <= 50)),
    }

    # ---- Hyper-parameter selection frequencies ---------------------------------------------
    sel = defaultdict(Counter)
    for rec in meta["chosen"]:
        for name in ("Poly-global", "Ridge-regional", "MLP-global", "MLP-regional"):
            if name in rec:
                c = rec[name]
                key = (f"alpha={c['alpha']:g}" + (f", hidden={tuple(c['hidden'])}" if "hidden" in c else ""))
                sel[(rec["sensor"], name)][key] += 1
    out["selected_hyperparameters"] = {f"{s}|{n}": dict(c) for (s, n), c in sel.items()}
    ep = defaultdict(list)
    for rec in meta["chosen"]:
        for name in ("MLP-global", "MLP-regional"):
            if name in rec:
                ep[name].append(rec[name]["epoch"])
    out["best_epoch_median"] = {k: float(np.median(v)) for k, v in ep.items()}
    out["epochs_at_cap_share"] = {k: float(np.mean(np.array(v) >= V.MAX_EPOCHS)) for k, v in ep.items()}

    (RES / "benchmark_summary.json").write_text(json.dumps(out, indent=1, default=float))
    print(pd.DataFrame(rows)[["estimator", "sensor", "scene_median_of_medians", "p90_are", "rmse_lx", "agreement"]].round(4).to_string())
    print(pd.DataFrame(contr)[["estimator", "first", "second", "mean", "ci_lo", "ci_hi", "holm_p", "folds_favouring_second"]].round(4).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Leakage-controlled validation machinery for the sensor-estimator chain.

Primary protocol ("clean")
    * outer split: repeated K-fold over *scenes* (rooms); all ten views of a
      scene stay together;
    * inner split: a scene-grouped hold-out inside each outer training set is
      used for early stopping and for hyper-parameter selection;
    * the outer test scenes are never used for fitting, stopping or selection.

Ablation protocols reproduce shortcuts that are common in the literature:
    * "view-stop": grouped outer split, but scikit-learn's default internal
      early stopping, which holds out a random 10% of *views* (so views of one
      scene sit on both sides of the stopping split);
    * "view-all": random view-level outer split plus view-level stopping.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from . import models as M

THRESHOLD = 250.0
CLIP_MARGIN = 0.25

# Hyper-parameter grids (selected on the scene-grouped inner validation set)
RIDGE_ALPHAS = (1e-2, 1.0, 1e2, 1e3)
POLY_ALPHAS = (1e-4, 1e-2, 1.0)
MLP_ALPHAS = (0.0, 1e-3, 1e-1, 1.0, 3.0, 10.0)       # L2 strength (alpha = 0 switches L2 off)
MLP_HIDDEN = ((256, 128),)                           # capacity fixed at the original size; only L2 strength is tuned
MLP_DEFAULT = ((256, 128), 1e-3)          # the configuration of the original primary run
SCALAR_CONFIG = ((256, 256, 128), 1e-3)   # image-free control: fixed, not tuned
MAX_EPOCHS = 1000
PATIENCE = 25


# --------------------------------------------------------------------------
# Features
# --------------------------------------------------------------------------
def feature_sets(images: np.ndarray) -> dict[str, np.ndarray]:
    """Global-only (C inputs) and global + 12 regional + fractions (14C inputs)."""
    g = np.log1p(np.maximum(M.channel_integrals(images), 0.0))
    return {"global": g, "regional": M.image_features(images)}


def scalar_inputs(features: np.ndarray) -> np.ndarray:
    return M.ScalarSurrogate._x(features)


# --------------------------------------------------------------------------
# Splits
# --------------------------------------------------------------------------
def grouped_kfold(scene_id: np.ndarray, k: int, seed: int):
    """Yield (train_idx, test_idx) with whole scenes in either side."""
    scenes = np.unique(scene_id)
    rng = np.random.default_rng(seed)
    rng.shuffle(scenes)
    for part in np.array_split(scenes, k):
        te = np.isin(scene_id, part)
        yield np.where(~te)[0], np.where(te)[0]


def view_kfold(n: int, k: int, seed: int):
    idx = np.random.default_rng(seed).permutation(n)
    for part in np.array_split(idx, k):
        te = np.zeros(n, bool)
        te[part] = True
        yield np.where(~te)[0], np.where(te)[0]


def inner_split(scene_id: np.ndarray, train_idx: np.ndarray, frac: float, seed: int):
    """Scene-grouped (fit, validation) split of an outer training set."""
    scenes = np.unique(scene_id[train_idx])
    rng = np.random.default_rng(seed)
    rng.shuffle(scenes)
    n_val = max(2, int(round(frac * len(scenes))))
    val_scenes = scenes[:n_val]
    is_val = np.isin(scene_id[train_idx], val_scenes)
    return train_idx[~is_val], train_idx[is_val]


def inner_split_views(train_idx: np.ndarray, frac: float, seed: int):
    """View-level (fit, validation) split: random views of the training scenes, so
    views of one scene fall on both sides. Matched to inner_split in everything
    except the grouping."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_idx))
    n_val = int(round(frac * len(train_idx)))
    return train_idx[perm[n_val:]], train_idx[perm[:n_val]]


# --------------------------------------------------------------------------
# Estimators (all regress log1p(mEDI) and are clipped to the training range)
# --------------------------------------------------------------------------
def _clip(pred_log, y_log_train):
    return np.clip(pred_log, y_log_train.min() - CLIP_MARGIN, y_log_train.max() + CLIP_MARGIN)


class _Linear:
    def __init__(self, kind: str, alpha: float):
        steps = [StandardScaler()]
        if kind == "poly":
            steps.append(PolynomialFeatures(degree=2, include_bias=False))
        steps.append(Ridge(alpha=alpha))
        self.pipe = make_pipeline(*steps)

    def fit(self, X, ylog):
        self.pipe.fit(X, ylog)
        return self

    def predict_log(self, X):
        return self.pipe.predict(X)


class LinearGlobal:
    """Physically motivated estimator: mEDI as a fixed linear combination of the
    *linear* global channel integrals (no intercept), fitted by weighted least
    squares with weights 1 / max(mEDI, 1)^2 so that it minimises squared relative
    error. No hyper-parameters; no early stopping."""

    def fit(self, G, y):
        from sklearn.linear_model import LinearRegression
        w = 1.0 / np.maximum(y, 1.0) ** 2
        self.m = LinearRegression(fit_intercept=False).fit(G, y, sample_weight=w)
        return self

    def predict(self, G):
        return np.maximum(self.m.predict(G), 0.0)


class GroupedStopMLP:
    """MLP trained epoch by epoch; best epoch chosen on a scene-grouped
    validation set (weights restored, patience rule)."""

    def __init__(self, hidden, alpha, seed):
        self.hidden, self.alpha, self.seed = hidden, alpha, seed

    def fit(self, X, ylog, Xval, yval):
        self.scaler = StandardScaler().fit(X)
        Xs, Xv = self.scaler.transform(X), self.scaler.transform(Xval)
        net = MLPRegressor(hidden_layer_sizes=self.hidden, alpha=self.alpha, max_iter=1,
                           early_stopping=False, random_state=self.seed,
                           warm_start=True, shuffle=True)
        best, best_w, stale, self.best_epoch = np.inf, None, 0, 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for ep in range(1, MAX_EPOCHS + 1):
                net.partial_fit(Xs, ylog)
                v = float(np.mean((net.predict(Xv) - yval) ** 2))
                if v < best - 1e-8:
                    best, stale, self.best_epoch = v, 0, ep
                    best_w = ([a.copy() for a in net.coefs_], [a.copy() for a in net.intercepts_])
                else:
                    stale += 1
                    if stale >= PATIENCE:
                        break
        net.coefs_, net.intercepts_ = best_w
        self.net, self.val_mse = net, best
        return self

    def predict_log(self, X):
        return self.net.predict(self.scaler.transform(X))


class ViewStopMLP:
    """Default scikit-learn early stopping (random 10% of views held out)."""

    def __init__(self, hidden=MLP_DEFAULT[0], alpha=MLP_DEFAULT[1], seed=0):
        self.pipe = make_pipeline(StandardScaler(), MLPRegressor(
            hidden_layer_sizes=hidden, alpha=alpha, max_iter=600, early_stopping=True,
            n_iter_no_change=25, random_state=seed))

    def fit(self, X, ylog):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipe.fit(X, ylog)
        return self

    def predict_log(self, X):
        return self.pipe.predict(X)


# --------------------------------------------------------------------------
# One outer fold: all estimators for one sensor
# --------------------------------------------------------------------------
@dataclass
class FoldResult:
    pred: dict          # name -> predictions (lx) on the test views
    chosen: dict        # name -> chosen hyper-parameters / best epoch


def run_fold_clean(F, ev, y, scene_id, tr, te, seed, which=("poly", "ridge", "mlp_g", "mlp_r")):
    """Clean protocol on one outer fold for one sensor."""
    ylog = np.log1p(y)
    fit_i, val_i = inner_split(scene_id, tr, 0.2, seed)
    ylog_tr = ylog[tr]
    out, chosen = {}, {}

    base = M.ConstantDERBaseline().fit(ev[tr], y[tr])
    out["Constant-DER"] = base.predict(ev[te]); chosen["Constant-DER"] = {"k": base.k}

    def pick_linear(kind, X, alphas, name):
        best = (np.inf, None)
        for a in alphas:
            m = _Linear(kind, a).fit(X[fit_i], ylog[fit_i])
            v = float(np.mean((m.predict_log(X[val_i]) - ylog[val_i]) ** 2))
            if v < best[0]:
                best = (v, a)
        m = _Linear(kind, best[1]).fit(X[tr], ylog_tr)          # refit on the full outer-train set
        out[name] = np.expm1(_clip(m.predict_log(X[te]), ylog_tr))
        chosen[name] = {"alpha": best[1]}

    def pick_mlp(X, name):
        """Two-stage search on the scene-grouped inner validation set: L2 strength at
        the largest capacity first, then capacity at the selected strength."""
        best = (np.inf, None, None)
        for a in MLP_ALPHAS:
            m = GroupedStopMLP(MLP_HIDDEN[0], a, seed).fit(X[fit_i], ylog[fit_i], X[val_i], ylog[val_i])
            if m.val_mse < best[0]:
                best = (m.val_mse, (MLP_HIDDEN[0], a), m)
        a_star = best[1][1]
        for hid in MLP_HIDDEN[1:]:
            m = GroupedStopMLP(hid, a_star, seed).fit(X[fit_i], ylog[fit_i], X[val_i], ylog[val_i])
            if m.val_mse < best[0]:
                best = (m.val_mse, (hid, a_star), m)
        m = best[2]
        out[name] = np.expm1(_clip(m.predict_log(X[te]), ylog_tr))
        chosen[name] = {"hidden": list(best[1][0]), "alpha": best[1][1], "epoch": m.best_epoch}

    if "poly" in which:
        pick_linear("poly", F["global"], POLY_ALPHAS, "Poly-global")
    if "ridge" in which:
        pick_linear("ridge", F["regional"], RIDGE_ALPHAS, "Ridge-regional")
    if "mlp_g" in which:
        pick_mlp(F["global"], "MLP-global")
    if "mlp_r" in which:
        pick_mlp(F["regional"], "MLP-regional")
    return FoldResult(out, chosen)


def run_fold_default_grouped(F, y, scene_id, tr, te, seed):
    """Grouped stopping, original default hyper-parameters, no tuning."""
    ylog = np.log1p(y)
    fit_i, val_i = inner_split(scene_id, tr, 0.2, seed)
    out = {}
    for key, name in (("global", "MLP-global"), ("regional", "MLP-regional")):
        m = GroupedStopMLP(*MLP_DEFAULT, seed).fit(F[key][fit_i], ylog[fit_i], F[key][val_i], ylog[val_i])
        out[name] = np.expm1(_clip(m.predict_log(F[key][te]), ylog[tr]))
    return FoldResult(out, {})


def run_fold_view_matched(F, y, tr, te, seed):
    """Matched leakage ablation: identical stopping rule, tolerance, validation
    fraction (20%), default hyper-parameters and seeds as run_fold_default_grouped;
    only the validation views are drawn at random instead of by scene."""
    ylog = np.log1p(y)
    fit_i, val_i = inner_split_views(tr, 0.2, seed)
    out = {}
    for key, name in (("global", "MLP-global"), ("regional", "MLP-regional")):
        m = GroupedStopMLP(*MLP_DEFAULT, seed).fit(F[key][fit_i], ylog[fit_i], F[key][val_i], ylog[val_i])
        out[name] = np.expm1(_clip(m.predict_log(F[key][te]), ylog[tr]))
    return FoldResult(out, {})


def run_fold_view_stop(F, y, tr, te, seed):
    """Default scikit-learn view-level early stopping on the full outer-train set."""
    ylog = np.log1p(y)
    out = {}
    for key, name in (("global", "MLP-global"), ("regional", "MLP-regional")):
        m = ViewStopMLP(seed=seed).fit(F[key][tr], ylog[tr])
        out[name] = np.expm1(_clip(m.predict_log(F[key][te]), ylog[tr]))
    return FoldResult(out, {})


def run_fold_scalar(S, y, scene_id, tr, te, seed):
    """Image-free design-parameter MLP (negative control): fixed configuration,
    scene-grouped early stopping."""
    ylog = np.log1p(y)
    fit_i, val_i = inner_split(scene_id, tr, 0.2, seed)
    m = GroupedStopMLP(*SCALAR_CONFIG, seed).fit(S[fit_i], ylog[fit_i], S[val_i], ylog[val_i])
    return np.expm1(_clip(m.predict_log(S[te]), ylog[tr]))


# --------------------------------------------------------------------------
# Metrics and inference
# --------------------------------------------------------------------------
def are(y, p):
    return np.abs(np.maximum(p, 0.0) - y) / np.maximum(y, 1.0)


def scene_median(values: np.ndarray, scene_id: np.ndarray):
    ids = np.unique(scene_id)
    return ids, np.array([np.median(values[scene_id == s]) for s in ids])


def pooled_metrics(y, p, thr=THRESHOLD):
    p = np.maximum(p, 0.0)
    a = are(y, p)
    err = p - y
    truth, pos = y >= thr, p >= thr
    tp, fp = int(np.sum(truth & pos)), int(np.sum(~truth & pos))
    tn, fn = int(np.sum(~truth & ~pos)), int(np.sum(truth & ~pos))
    return {
        "median_are": float(np.median(a)), "p90_are": float(np.percentile(a, 90)),
        "gross_error_rate": float(np.mean(a > 0.5)),
        "mae_lx": float(np.mean(np.abs(err))), "rmse_lx": float(np.sqrt(np.mean(err ** 2))),
        "max_ae_lx": float(np.max(np.abs(err))),
        "agreement": float(np.mean(truth == pos)), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
    }


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def paired_scene_test(d, seed, n_boot=20000, n_perm=50000):
    """Mean paired scene difference, percentile bootstrap CI, sign-flip p."""
    d = np.asarray(d, float)
    n = len(d)
    rng = np.random.default_rng(seed)
    boots = np.concatenate([d[rng.integers(0, n, size=(5000, n))].mean(1) for _ in range(n_boot // 5000)])
    ci = np.percentile(boots, [2.5, 97.5])
    obs = abs(d.mean())
    extreme = 0
    total = 0
    for _ in range(n_perm // 10000):
        signs = rng.choice((-1.0, 1.0), size=(10000, n))
        extreme += int(np.sum(np.abs((signs * d).mean(1)) >= obs - 1e-15))
        total += 10000
    return {"mean": float(d.mean()), "ci_lo": float(ci[0]), "ci_hi": float(ci[1]),
            "p": float((extreme + 1) / (total + 1)), "n_favouring_second": int(np.sum(d > 0)),
            "n": int(n)}

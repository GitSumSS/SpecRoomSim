"""Tests of the validation machinery (splits, metrics, estimators, observer data)."""
import os, pathlib, sys
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from specroomsim import photometry as ph, spd, validation as V  # noqa: E402


def _scene_ids(n_scenes=40, views=10):
    return np.repeat(np.arange(n_scenes), views)


def test_grouped_kfold_keeps_scenes_whole_and_covers_all():
    sid = _scene_ids()
    seen = np.zeros(len(sid), int)
    for tr, te in V.grouped_kfold(sid, 5, seed=3):
        assert not set(sid[tr]) & set(sid[te])
        seen[te] += 1
    assert np.all(seen == 1)


def test_inner_split_is_scene_grouped_and_view_split_is_not():
    sid = _scene_ids()
    tr = np.where(sid < 30)[0]
    fit, val = V.inner_split(sid, tr, 0.2, seed=1)
    assert not set(sid[fit]) & set(sid[val]) and len(fit) + len(val) == len(tr)
    fit2, val2 = V.inner_split_views(tr, 0.2, seed=1)
    assert set(sid[fit2]) & set(sid[val2])                      # views of a scene on both sides
    assert len(fit2) + len(val2) == len(tr)


def test_view_kfold_covers_every_view_once():
    seen = np.zeros(200, int)
    for tr, te in V.view_kfold(200, 5, seed=2):
        assert not set(tr) & set(te)
        seen[te] += 1
    assert np.all(seen == 1)


def test_splits_are_deterministic():
    sid = _scene_ids()
    a = [te.tolist() for _, te in V.grouped_kfold(sid, 5, seed=11)]
    b = [te.tolist() for _, te in V.grouped_kfold(sid, 5, seed=11)]
    assert a == b


def test_pooled_metrics_toy_case():
    y = np.array([100.0, 200.0, 300.0, 400.0])
    p = np.array([110.0, 180.0, 330.0, 200.0])
    m = V.pooled_metrics(y, p, thr=250.0)
    assert m["fn"] == 1 and m["tp"] == 1 and m["fp"] == 0 and m["tn"] == 2
    assert m["max_ae_lx"] == pytest.approx(200.0)
    assert m["agreement"] == pytest.approx(0.75)


def test_holm_is_monotone_and_bounded():
    adj = V.holm([0.001, 0.04, 0.03, 0.5])
    assert np.all(adj <= 1.0) and adj[0] == pytest.approx(0.004)
    assert np.all(adj >= np.array([0.001, 0.04, 0.03, 0.5]) - 1e-12)


def test_paired_scene_test_detects_a_shift_and_not_noise():
    rng = np.random.default_rng(0)
    shifted = V.paired_scene_test(rng.normal(0.02, 0.01, 160), 1, n_boot=5000, n_perm=10000)
    null = V.paired_scene_test(rng.normal(0.0, 0.01, 160), 2, n_boot=5000, n_perm=10000)
    assert shifted["p"] < 0.01 and shifted["ci_lo"] > 0
    assert null["p"] > 0.01


def test_linear_global_recovers_a_linear_functional_exactly():
    rng = np.random.default_rng(1)
    G = rng.uniform(1, 100, size=(300, 4))
    w = np.array([0.5, 1.5, 0.2, 2.0])
    y = G @ w
    est = V.LinearGlobal().fit(G[:200], y[:200])
    assert np.allclose(est.predict(G[200:]), y[200:], rtol=1e-6)


def test_grouped_stop_mlp_restores_best_epoch_and_predicts():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(300, 4)); y = np.sin(X[:, 0]) + 0.1 * X[:, 1]
    m = V.GroupedStopMLP((16,), 1e-3, seed=0).fit(X[:200], y[:200], X[200:], y[200:])
    assert 1 <= m.best_epoch <= V.MAX_EPOCHS
    assert np.mean((m.predict_log(X[200:]) - y[200:]) ** 2) == pytest.approx(m.val_mse, rel=1e-6)


def test_observer_tables_are_consistent():
    assert ph.WAVELENGTHS[np.argmax(ph.V_LAMBDA)] == pytest.approx(555.0)
    assert np.allclose(spd.xyz_cmfs()[1], ph.V_LAMBDA, atol=1e-9)
    assert ph.K_MEL_D65 * 1000 == pytest.approx(1.3262)


def test_analytic_switch_differs_slightly_from_tabulated(monkeypatch):
    tab = ph.v_lambda()
    monkeypatch.setenv("SPECROOMSIM_OBSERVER", "analytic")
    ana = ph.v_lambda()
    assert 0.0 < np.max(np.abs(tab - ana)) < 0.06


def test_parametrised_added_channel_matches_study_channel_and_moves():
    from specroomsim import render as RN
    g = ph.SpectralGrid(10.0)
    study = RN.camera_sensitivities(g, "rgb_plus")[3]
    same = RN.camera_sensitivities(g, "rgb_plus:480:12")[3]
    moved = RN.camera_sensitivities(g, "rgb_plus:500:12")[3]
    assert np.allclose(study, same)
    assert g.wl[np.argmax(moved)] == pytest.approx(500.0)
    assert RN.camera_sensitivities(g, "rgb_plus:480:24")[3].sum() > study.sum()


def test_spectra_are_exposed_without_changing_the_default_outputs():
    from specroomsim import dataset as D
    a = D.generate(n_scenes=1, views_per_scene=2, resolution=16, camera="srgb", seed=7)
    b = D.generate(n_scenes=1, views_per_scene=2, resolution=16, camera="srgb", seed=7, return_spectra=True)
    assert np.array_equal(a["medi"], b["medi"]) and b["e_lambda"].shape[0] == 2 and "e_lambda" not in a


def test_nadeau_bengio_variance_factor_is_larger_than_naive():
    j, ratio = 15, 32 / 128
    assert (1 / j + ratio) > 1 / j

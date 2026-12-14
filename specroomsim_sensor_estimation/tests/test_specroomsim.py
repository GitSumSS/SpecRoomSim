"""Test suite. Run with `python -m pytest tests -q` from the repository root.

These are not decorative. Each test guards a specific way this pipeline could
silently produce plausible-looking but wrong numbers, which is the dominant
failure mode for simulation-based lighting research.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from specroomsim import circadian as CIRC  # noqa: E402
from specroomsim import dataset as D  # noqa: E402
from specroomsim import photometry as ph  # noqa: E402
from specroomsim import render as R  # noqa: E402
from specroomsim import scene as SC  # noqa: E402
from specroomsim import spd as S  # noqa: E402


# ---------------------------------------------------------------- photometry
def test_action_spectra_peaks():
    assert 550 <= ph.WAVELENGTHS[np.argmax(ph.V_LAMBDA)] <= 560
    assert 484 <= ph.WAVELENGTHS[np.argmax(ph.S_MEL)] <= 496


def test_d65_der_is_near_unity_for_internal_d65_approximation():
    # reference_d65() is an analytic daylight approximation rather than the
    # official tabulated CIE D65 SPD.  With the fixed CIE S 026 efficacy
    # constant (and no hidden re-calibration at import), sub-percent mismatch
    # is expected; keep this as a sanity check, not an identity constraint.
    assert abs(float(ph.melanopic_der(S.reference_d65())) - 1.0) < 1e-2


@pytest.mark.parametrize("source,expected,tol", [
    (S.incandescent(2856.0), 0.46, 0.06),
    (S.LED_WARM, 0.45, 0.08),
    (S.LED_COOL, 0.95, 0.12),
])
def test_melanopic_der_against_published(source, expected, tol):
    assert abs(float(ph.melanopic_der(source)) - expected) <= tol


def test_melanopic_scale_constant_close_to_cie():
    assert abs(1000 * ph.K_MEL_D65 - 1.3262) < 0.06


def test_cool_light_has_higher_der_than_warm():
    assert ph.melanopic_der(S.tunable_white(1.0)) > ph.melanopic_der(S.tunable_white(0.0))


# ---------------------------------------------------------------- transport
def test_form_factor_closure():
    grid = ph.SpectralGrid(20.0)
    p = SC.build_patches(SC.RoomSpec(), grid)
    assert np.allclose(p.form_factors.sum(1), 1.0, atol=1e-9)


def test_radiosity_monotone_in_transmittance():
    grid = ph.SpectralGrid(20.0)
    sky = SC.SkyState(solar_altitude=40, cloudiness=1.0,
                      diffuse_horizontal=20000, direct_normal=0.0)
    ctrl = SC.ControlState(shade_type="none", dimming=0.0)
    prev = -np.inf
    for tvis in (0.2, 0.4, 0.6, 0.8):
        room = SC.RoomSpec(visible_transmittance=tvis)
        p = SC.build_patches(room, grid)
        rad = SC.solve_radiosity(p, room, sky, ctrl, grid)
        val = float(grid.luminance(rad[p.face == SC.FACE_BACK]).mean())
        assert val > prev
        prev = val


def test_darkness_gives_zero():
    grid = ph.SpectralGrid(20.0)
    room = SC.RoomSpec()
    p = SC.build_patches(room, grid)
    sky = SC.SkyState(solar_altitude=0.0, diffuse_horizontal=0.0, direct_normal=0.0)
    ctrl = SC.ControlState(shade_type="none", dimming=0.0)
    rad = SC.solve_radiosity(p, room, sky, ctrl, grid)
    assert float(np.abs(rad).max()) < 1e-12


def test_spectral_resolution_convergence():
    """Metrics must be stable against the transport wavelength step."""
    room, sky = SC.RoomSpec(), SC.SkyState(solar_altitude=35, cloudiness=0.4,
                                           diffuse_horizontal=25000,
                                           direct_normal=30000)
    ctrl = SC.ControlState(shade_type="none", dimming=0.5)
    vals = []
    for step in (20.0, 10.0, 5.0):
        grid = ph.SpectralGrid(step)
        p = SC.build_patches(room, grid)
        rad = SC.solve_radiosity(p, room, sky, ctrl, grid)
        vals.append(R.render_view(p, rad, room, sky, ctrl, grid,
                                  np.array([3.0, 4.0, 1.2]), 180.0, 0.0,
                                  resolution=32)["mel_edi"])
    assert abs(vals[1] - vals[2]) / vals[2] < 0.03


def test_angular_resolution_convergence():
    grid = ph.SpectralGrid(10.0)
    room, sky = SC.RoomSpec(), SC.SkyState(solar_altitude=35, cloudiness=0.6,
                                           diffuse_horizontal=22000,
                                           direct_normal=10000)
    ctrl = SC.ControlState(shade_type="none", dimming=0.4)
    p = SC.build_patches(room, grid)
    rad = SC.solve_radiosity(p, room, sky, ctrl, grid)
    eye = np.array([3.0, 4.0, 1.2])
    coarse = R.render_view(p, rad, room, sky, ctrl, grid, eye, 180.0, 0.0,
                           resolution=32)["mel_edi"]
    fine = R.cosine_reference_edi(p, rad, room, grid, eye, 180.0, 0.0,
                                  resolution=128)
    assert abs(coarse - fine) / fine < 0.05


# ---------------------------------------------------------------- geometry
def test_gaze_toward_window_raises_medi():
    grid = ph.SpectralGrid(10.0)
    room = SC.RoomSpec()
    p = SC.build_patches(room, grid)
    sky = SC.SkyState(solar_altitude=45, cloudiness=0.5,
                      diffuse_horizontal=30000, direct_normal=20000)
    ctrl = SC.ControlState(shade_type="none", dimming=0.0)
    rad = SC.solve_radiosity(p, room, sky, ctrl, grid)
    eye = np.array([3.0, 4.0, 1.2])
    toward = R.render_view(p, rad, room, sky, ctrl, grid, eye, 180.0, 0.0)["mel_edi"]
    away = R.render_view(p, rad, room, sky, ctrl, grid, eye, 0.0, 0.0)["mel_edi"]
    assert toward > 2.0 * away


def test_shade_reduces_eye_illuminance():
    grid = ph.SpectralGrid(10.0)
    room = SC.RoomSpec()
    p = SC.build_patches(room, grid)
    sky = SC.SkyState(solar_altitude=40, cloudiness=0.3,
                      diffuse_horizontal=28000, direct_normal=50000)
    eye = np.array([3.0, 3.0, 1.2])
    vals = []
    for pos in (0.0, 0.5, 1.0):
        ctrl = SC.ControlState(shade_position=pos, slat_angle=0.0,
                               shade_type="roller", dimming=0.0)
        rad = SC.solve_radiosity(p, room, sky, ctrl, grid)
        vals.append(R.render_view(p, rad, room, sky, ctrl, grid,
                                  eye, 180.0, 0.0)["mel_edi"])
    assert vals[0] > vals[1] > vals[2]


def test_dgp_increases_with_vertical_illuminance():
    assert R.dgp_simplified(500) < R.dgp_simplified(3000) < R.dgp_simplified(9000)


# ---------------------------------------------------------------- circadian
def test_pacemaker_entrains_to_24h():
    dt = 1.0 / 12.0
    spd_ = int(24 / dt)
    osc = CIRC.JFKOscillator()
    light = np.tile(np.concatenate([np.full(spd_ // 2, 1000.0),
                                    np.full(spd_ - spd_ // 2, 0.5)]), 20)
    x = osc.run(light, dt)[:, 0]
    tail = x[-5 * spd_:]
    crossings = np.where(np.diff(np.sign(tail)) > 0)[0]
    period = float(np.mean(np.diff(crossings)) * dt)
    assert 23.5 < period < 24.5


def test_phase_response_direction_and_monotonicity():
    """Evening light must delay; the delay must grow with intensity."""
    dt = 1.0 / 12.0
    spd_ = int(24 / dt)

    def sched(evening):
        return np.concatenate([np.full(spd_ // 3, 1.0),
                               np.full(spd_ // 3, 300.0),
                               np.full(spd_ // 4, evening),
                               np.full(spd_ - spd_ // 3 - spd_ // 3 - spd_ // 4, 1.0)])

    shifts = [CIRC.phase_shift(np.tile(sched(e), 5), np.tile(sched(1.0), 5), dt)
              for e in (30.0, 300.0, 1000.0)]
    assert all(s > 0 for s in shifts)          # delays
    assert shifts[0] < shifts[2]               # monotone in intensity


def test_dose_response_saturates():
    r = CIRC.nonvisual_response(np.array([1.0, 100.0, 250.0, 10000.0]))
    assert r[0] < r[1] < r[2] < r[3] <= 1.0
    assert r[3] - r[2] < r[1] - r[0]


# ---------------------------------------------------------------- data
def test_group_split_has_no_scene_leakage():
    data = D.generate(n_scenes=12, views_per_scene=3, resolution=16, seed=2)
    tr, va, te = D.group_split(data["scene_id"], seed=2)
    s = [set(data["scene_id"][i]) for i in (tr, va, te)]
    assert not (s[0] & s[1]) and not (s[0] & s[2]) and not (s[1] & s[2])
    assert len(tr) + len(va) + len(te) == len(data["scene_id"])


def test_labels_are_physically_ordered():
    data = D.generate(n_scenes=8, views_per_scene=4, resolution=16, seed=5)
    assert np.all(data["medi"] >= 0) and np.all(data["ev"] > 0)
    # melanopic DER of any real architectural light field stays well inside
    # the range spanned by warm electric light and clear blue sky
    assert data["der"].min() > 0.05 and data["der"].max() < 2.0


# ------------------------------------------------- observable/label consistency
def _sun_scene(step=10.0):
    """A scene with the solar disc inside the field of view."""
    room = SC.RoomSpec(window_wall_fraction=0.85, sill_height=0.4,
                       head_height=2.9)
    sky = SC.SkyState(solar_altitude=12.0, solar_azimuth=0.0, cloudiness=0.0,
                      diffuse_horizontal=12000.0, direct_normal=70000.0)
    ctrl = SC.ControlState(shade_type="none", shade_position=0.0, dimming=0.0)
    grid = ph.SpectralGrid(step)
    p = SC.build_patches(room, grid)
    rad = SC.solve_radiosity(p, room, sky, ctrl, grid)
    eye = np.array([room.width / 2, 3.0, 1.2])
    return p, rad, room, sky, ctrl, grid, eye


def test_solar_disc_is_inside_the_field_of_view_in_the_fixture():
    """Guard the guard: the regressions below are vacuous without a sun."""
    p, rad, room, sky, ctrl, grid, eye = _sun_scene()
    out = R.render_view(p, rad, room, sky, ctrl, grid, eye, 180.0, 0.0,
                        resolution=32)
    assert out["sun_visible"], "fixture no longer places the sun in the FOV"


def test_luminance_map_integrates_to_vertical_illuminance():
    """E_v must equal the cosine-weighted integral of the luminance map.

    This is the invariant the renderer docstring claims and the one that was
    violated: the direct beam was added to the label but not to the field the
    image and luminance map are read from, so on sun-visible views the two
    sides of this identity differed by up to a factor of 29. It holds by
    linearity for any scene, so it is checked with and without the disc.
    """
    p, rad, room, sky, ctrl, grid, eye = _sun_scene()
    dirs, omega, valid = R.fisheye_directions(32, 180.0)
    w = np.clip(dirs[:, 2], 0.0, None) * valid * omega
    for yaw, expect_sun in ((180.0, True), (0.0, False)):
        out = R.render_view(p, rad, room, sky, ctrl, grid, eye, yaw, 0.0,
                            resolution=32)
        assert out["sun_visible"] is expect_sun
        integrated = float((w * out["luminance"].ravel()).sum())
        assert integrated == pytest.approx(out["e_v"], rel=1e-5), (
            f"yaw={yaw}: luminance map integrates to {integrated:.1f} lx but "
            f"the label says {out['e_v']:.1f} lx")


def test_camera_image_responds_to_the_solar_disc():
    """Removing the sun must reduce the image, not only the label."""
    p, rad, room, sky, ctrl, grid, eye = _sun_scene()
    with_sun = R.render_view(p, rad, room, sky, ctrl, grid, eye, 180.0, 0.0,
                             resolution=32)
    dark = SC.SkyState(solar_altitude=sky.solar_altitude,
                       solar_azimuth=sky.solar_azimuth,
                       cloudiness=sky.cloudiness,
                       diffuse_horizontal=sky.diffuse_horizontal,
                       direct_normal=0.0)
    rad0 = SC.solve_radiosity(p, room, dark, ctrl, grid)
    without = R.render_view(p, rad0, room, dark, ctrl, grid, eye, 180.0, 0.0,
                            resolution=32)
    assert not without["sun_visible"]
    assert with_sun["mel_edi"] > without["mel_edi"]
    assert with_sun["image"].sum() > without["image"].sum(), (
        "the label saw the beam but the image did not -- the exact defect "
        "this test exists to catch")


def test_solar_disc_lands_at_the_correct_image_direction():
    """The disc must be the brightest pixel, and lie along the sun direction."""
    p, rad, room, sky, ctrl, grid, eye = _sun_scene()
    out = R.render_view(p, rad, room, sky, ctrl, grid, eye, 180.0, 0.0,
                        resolution=32)
    k = out["sun_pixel"]
    assert k >= 0
    lum = out["luminance"].ravel()
    assert int(np.argmax(lum)) == k, "the disc is not the brightest pixel"
    dirs, _, _ = R.fisheye_directions(32, 180.0)
    s_local = R.view_basis(180.0, 0.0) @ SC.sun_direction(sky)
    ang = np.degrees(np.arccos(np.clip(dirs[k] @ s_local, -1.0, 1.0)))
    assert ang < 6.0, f"disc placed {ang:.1f} deg from the sun direction"


def test_beam_deposit_is_directionally_weighted_with_its_pixel():
    """The Khademagha weighting must reach the disc, not the diffuse field only."""
    p, rad, room, sky, ctrl, grid, eye = _sun_scene()
    dirs, _, _ = R.fisheye_directions(32, 180.0)
    plain = R.render_view(p, rad, room, sky, ctrl, grid, eye, 180.0, 20.0,
                          resolution=32)
    w = R.khademagha_weight(dirs)
    weighted = R.render_view(p, rad, room, sky, ctrl, grid, eye, 180.0, 20.0,
                             resolution=32, directional_weight=w)
    gain = w[plain["sun_pixel"]]
    assert not np.isclose(weighted["mel_edi"], plain["mel_edi"])
    # The disc contribution must scale by its own pixel's gain.
    assert 0.6 * min(gain, 1.0) < weighted["mel_edi"] / plain["mel_edi"] < 1.6 * max(gain, 1.0)


def test_spectral_grid_follows_official_action_spectra_override():
    """A grid built before the override must not keep the analytic curves."""
    grid = ph.SpectralGrid(10.0)
    before = grid.s_mel.copy()
    wl = ph.WAVELENGTHS
    shifted = ph.s_melanopic(wl + 20.0)
    try:
        ph.load_official_action_spectra(wl, ph.V_LAMBDA.copy(), shifted)
        assert not np.allclose(grid.s_mel, before), (
            "SpectralGrid snapshotted the action spectra at construction; the "
            "CIE S 026 override would be silently ignored")
    finally:
        ph.load_official_action_spectra(wl, ph.v_lambda(wl), ph.s_melanopic(wl))
        ph._OFFICIAL.clear()


def test_log_target_estimators_do_not_extrapolate_out_of_range():
    """expm1 must not turn a log-space extrapolation into a 1e5 lx prediction.

    Every estimator regresses log1p(mEDI). Before the renderer correction the
    bright tail had no signature in the image, so predictions stayed bounded
    by accident. With the solar disc present, the minority of views containing
    it fall outside most partitions' training envelope and the inverse
    transform explodes. Predictions must stay within the trained dynamic
    range, modulo a small margin.
    """
    from specroomsim import models as MO
    rng = np.random.default_rng(0)
    n, res = 120, 16
    img = rng.uniform(0.0, 1.0, size=(n, 3, res, res)).astype(np.float32)
    y = np.exp(rng.uniform(2.0, 7.0, size=n)).astype(np.float32)
    for model in (MO.ChannelIntegralModel(), MO.ImageFeatureMLP(seed=0)):
        model.fit(img, y)
        wild = img.copy()
        wild[:, :, res // 2, res // 2] *= 5000.0      # a solar disc
        pred = model.predict(wild)
        assert np.all(np.isfinite(pred))
        assert pred.max() <= float(y.max()) * 1.5, (
            f"{type(model).__name__} predicted {pred.max():.0f} lx from a "
            f"training set topping out at {y.max():.0f} lx")


def test_no_direct_numpy_trapezoid_calls():
    """Spectral integrals must go through the compat shim, not np.trapezoid.

    np.trapezoid exists only on NumPy >= 2.0 and np.trapz only on 1.x, so a
    direct call to either pins the package to one NumPy generation while
    pyproject.toml advertises numpy>=1.24. This has bitten the public repo
    once; the guard is here so it cannot happen silently again.
    """
    import pathlib
    import re

    pkg = pathlib.Path(__file__).resolve().parent.parent / "src" / "specroomsim"
    offenders = []
    for path in sorted(pkg.glob("*.py")):
        if path.name == "_compat.py":
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(r"\bnp\.(trapezoid|trapz)\b", line):
                offenders.append(f"{path.name}:{n}: {line.strip()}")
    assert not offenders, (
        "use `from ._compat import trapezoid` instead:\n  "
        + "\n  ".join(offenders)
    )

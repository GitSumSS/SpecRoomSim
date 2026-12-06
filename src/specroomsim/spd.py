"""
Parametric spectral power distributions and surface reflectances.

Everything here is a *physically motivated analytic model*, not measured data,
so the repository runs with no external downloads. Each generator has a
`from_csv` counterpart so that measured spectroradiometer data (e.g. from a
lighting laboratory) can be substituted without touching downstream code --
which is exactly what Work Package 1 of the proposal requires before any
result is reported as validated.

Models
------
Sun / sky   Planckian solar source at 5778 K attenuated by Rayleigh optical
            depth (Bucholtz, 1995) plus an Angstrom aerosol term. Single-
            scattering skylight is the complement of the direct beam, which
            reproduces the characteristic high-CCT blue sky and the reddening
            of the direct beam at high air mass.
LED         Blue InGaN pump (Gaussian, ~450 nm) plus one or two broad phosphor
            emission bands (Gaussians). A tunable-white luminaire is modelled
            as a two-channel mix of a warm and a cool primary.
Incandescent Planckian radiator.
Reflectance Smooth low-order spectral shapes (neutral, warm, cool, green,
            saturated) scaled to a target mean reflectance.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


from ._compat import trapezoid
from .photometry import WAVELENGTHS, K_M, V_LAMBDA, _piecewise_gaussian

# Physical constants
_H = 6.62607015e-34
_C = 2.99792458e8
_KB = 1.380649e-23


# --------------------------------------------------------------------------
# Colour matching functions and CCT (needed to label sources)
# --------------------------------------------------------------------------
def _analytic_xyz_cmfs(wl: np.ndarray):
    """Wyman et al. (2013) analytic fit (legacy; SPECROOMSIM_OBSERVER=analytic)."""
    x = (1.056 * _piecewise_gaussian(wl, 599.8, 37.9, 31.0)
         + 0.362 * _piecewise_gaussian(wl, 442.0, 16.0, 26.7)
         - 0.065 * _piecewise_gaussian(wl, 501.1, 20.4, 26.2))
    y = (0.821 * _piecewise_gaussian(wl, 568.8, 46.9, 40.5)
         + 0.286 * _piecewise_gaussian(wl, 530.9, 16.3, 31.1))
    z = (1.217 * _piecewise_gaussian(wl, 437.0, 11.8, 36.0)
         + 0.681 * _piecewise_gaussian(wl, 459.0, 26.0, 13.8))
    return x, y, z


def xyz_cmfs(wl: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CIE 1931 2-degree colour-matching functions (tabulated, 1 nm, 380-780 nm).

    Linearly interpolated to ``wl``; zero outside the table.
    """
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    if os.environ.get("SPECROOMSIM_OBSERVER", "tabulated") == "analytic":
        return _analytic_xyz_cmfs(wl)
    tab = np.loadtxt(Path(__file__).with_name("data") / "cie_1931_2deg_cmf_1nm.csv",
                     delimiter=",", skiprows=1)
    return tuple(np.interp(wl, tab[:, 0], tab[:, k], left=0.0, right=0.0)
                 for k in (1, 2, 3))


_XB, _YB, _ZB = xyz_cmfs()


def chromaticity(spd: np.ndarray,
                 wl: np.ndarray | None = None) -> tuple[float, float]:
    """CIE 1931 (x, y) chromaticity of a spectral power distribution.

    `wl` defaults to the package grid. Supplying it lets colorimetry be
    computed on a coarser working grid; without it, any caller working at a
    non-default resolution hits a broadcast error rather than a clear one.
    """
    spd = np.asarray(spd, dtype=float)
    if wl is None:
        wl = WAVELENGTHS if spd.shape[-1] == WAVELENGTHS.size else None
        if wl is None:
            raise ValueError(
                f"spd has {spd.shape[-1]} samples but the default grid has "
                f"{WAVELENGTHS.size}; pass wl= explicitly")
    wl = np.asarray(wl, dtype=float)
    xb, yb, zb = ((_XB, _YB, _ZB) if wl.shape == WAVELENGTHS.shape
                  and np.allclose(wl, WAVELENGTHS) else xyz_cmfs(wl))
    X = trapezoid(spd * xb, wl)
    Y = trapezoid(spd * yb, wl)
    Z = trapezoid(spd * zb, wl)
    tot = X + Y + Z
    if tot <= 0:
        return 0.0, 0.0
    return float(X / tot), float(Y / tot)


def cct_mccamy(spd: np.ndarray, wl: np.ndarray | None = None) -> float:
    """Correlated colour temperature via McCamy's (1992) cubic approximation."""
    x, y = chromaticity(spd, wl)
    denom = y - 0.1858
    if abs(denom) < 1e-9:
        return float("nan")
    n = (x - 0.3320) / denom
    return float(-449.0 * n ** 3 + 3525.0 * n ** 2 - 6823.3 * n + 5520.33)


# --------------------------------------------------------------------------
# Source models
# --------------------------------------------------------------------------
def planck(temperature: float, wl: np.ndarray | None = None) -> np.ndarray:
    """Planckian spectral radiance, peak-normalised (shape only)."""
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    lam = wl * 1e-9
    a = 2.0 * _H * _C ** 2 / lam ** 5
    b = np.expm1(_H * _C / (lam * _KB * temperature))
    s = a / b
    return s / s.max()


def _rayleigh_optical_depth(wl: np.ndarray) -> np.ndarray:
    """Rayleigh optical depth at sea level (Bucholtz, 1995), lambda in um."""
    lam = wl / 1000.0
    return 0.008569 * lam ** -4 * (1.0 + 0.0113 * lam ** -2 + 0.00013 * lam ** -4)


def direct_sun(air_mass: float = 1.5, turbidity: float = 0.1,
               wl: np.ndarray | None = None) -> np.ndarray:
    """Direct-beam solar spectral irradiance shape at ground level."""
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    toa = planck(5778.0, wl)
    tau_r = _rayleigh_optical_depth(wl)
    tau_a = turbidity * (wl / 550.0) ** -1.3  # Angstrom aerosol term
    s = toa * np.exp(-(tau_r + tau_a) * air_mass)
    return s / s.max()


def sky_diffuse(air_mass: float = 1.5, turbidity: float = 0.1,
                cloudiness: float = 0.0, wl: np.ndarray | None = None) -> np.ndarray:
    """Diffuse skylight spectral radiance shape.

    `cloudiness` in [0, 1] mixes the single-scattering blue sky toward the
    (spectrally much flatter) multiple-scattered overcast sky.
    """
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    toa = planck(5778.0, wl)
    tau_r = _rayleigh_optical_depth(wl)
    tau_a = turbidity * (wl / 550.0) ** -1.3
    clear = toa * (1.0 - np.exp(-tau_r * air_mass)) * np.exp(-tau_a * air_mass)
    clear = clear / clear.max()
    overcast = toa * np.exp(-0.35 * tau_r * air_mass)
    overcast = overcast / overcast.max()
    s = (1.0 - cloudiness) * clear + cloudiness * overcast
    return s / s.max()


def _v_on(wl: np.ndarray) -> np.ndarray:
    """V(lambda) resampled onto an arbitrary wavelength grid.

    `spectral_reflectance` and `glazing_transmittance` normalise their shapes
    to a V(lambda)-weighted mean. Using the module-level V_LAMBDA directly
    raises a broadcast error for any grid other than the 1 nm default, which
    silently made the documented `wl` argument unusable.
    """
    wl = np.asarray(wl, dtype=float)
    if wl.shape == WAVELENGTHS.shape and np.allclose(wl, WAVELENGTHS):
        return V_LAMBDA
    return np.interp(wl, WAVELENGTHS, V_LAMBDA)


def _gauss(wl: np.ndarray, mu: float, sigma: float) -> np.ndarray:
    return np.exp(-0.5 * ((wl - mu) / sigma) ** 2)


def led_phosphor(pump_weight: float, phosphor_peak: float, phosphor_sigma: float,
                 red_weight: float = 0.0, wl: np.ndarray | None = None) -> np.ndarray:
    """Phosphor-converted white LED: blue pump + broad phosphor (+ red boost)."""
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    s = (pump_weight * _gauss(wl, 450.0, 9.0)
         + _gauss(wl, phosphor_peak, phosphor_sigma)
         + red_weight * _gauss(wl, 630.0, 22.0))
    return s / s.max()


#: Cool primary of a tunable-white luminaire.
#: Parameters fitted so that CCT ~ 6500 K and melanopic DER ~ 0.89, matching
#: published values for commercial phosphor-converted cool-white LEDs.
LED_COOL = led_phosphor(pump_weight=0.90, phosphor_peak=535.0, phosphor_sigma=65.0,
                        red_weight=0.25)
#: Warm primary of a tunable-white luminaire.
#: Fitted to CCT ~ 2700 K, melanopic DER ~ 0.45.
LED_WARM = led_phosphor(pump_weight=1.08, phosphor_peak=600.0, phosphor_sigma=60.0,
                        red_weight=0.35)


def tunable_white(mix: float, wl: np.ndarray | None = None) -> np.ndarray:
    """Two-channel tunable-white mix. mix=0 -> warm primary, mix=1 -> cool.

    Channels are combined at equal *luminous* weight so that `mix` changes
    spectrum at (approximately) constant luminous output, isolating the
    spectral degree of freedom the controller actually has.
    """
    mix = float(np.clip(mix, 0.0, 1.0))
    if wl is None:
        wl, w_led, c_led, v = WAVELENGTHS, LED_WARM, LED_COOL, V_LAMBDA
    else:
        # The wl argument was previously accepted and then ignored, so the
        # returned array silently stayed on the default grid.
        wl = np.asarray(wl, dtype=float)
        w_led = led_phosphor(1.08, 600.0, 60.0, 0.35, wl)
        c_led = led_phosphor(0.90, 535.0, 65.0, 0.25, wl)
        v = _v_on(wl)
    warm = w_led / (K_M * trapezoid(w_led * v, wl))
    cool = c_led / (K_M * trapezoid(c_led * v, wl))
    s = (1.0 - mix) * warm + mix * cool
    return s / s.max()


def incandescent(temperature: float = 2856.0, wl: np.ndarray | None = None) -> np.ndarray:
    """CIE illuminant A-like Planckian source."""
    return planck(temperature, wl)


_D65_CACHE: dict[int, np.ndarray] = {}


def reference_d65(wl: np.ndarray | None = None) -> np.ndarray:
    """Approximate D65 reference used to anchor the melanopic EDI scale.

    Built from the physical sky model and tuned to CCT ~6500 K. Replace with
    the tabulated CIE D65 illuminant via `from_csv` for published results.
    """
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    key = hash(wl.tobytes())
    if key in _D65_CACHE:
        return _D65_CACHE[key]
    best, best_err = None, np.inf
    for cloud in np.linspace(0.0, 1.0, 101):
        for am in (1.0, 1.2, 1.5, 2.0):
            s = sky_diffuse(am, 0.1, cloud, wl)
            err = abs(cct_mccamy(s, wl) - 6504.0)
            if err < best_err:
                best, best_err = s, err
    _D65_CACHE[key] = best
    return best


def spectral_reflectance(mean_reflectance: float, family: str = "neutral",
                         wl: np.ndarray | None = None) -> np.ndarray:
    """Smooth spectral reflectance of an architectural surface.

    `family` selects a spectral shape: neutral (matte white/grey), warm (wood,
    beige), cool (blue-grey), green (planting, carpet), saturated (accent).
    Shapes are scaled to the requested V(lambda)-weighted mean reflectance.
    """
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    shapes = {
        "neutral": np.ones_like(wl),
        "warm": 0.35 + 0.65 / (1.0 + np.exp(-(wl - 540.0) / 30.0)),
        "cool": 1.15 - 0.55 / (1.0 + np.exp(-(wl - 520.0) / 35.0)),
        "green": 0.35 + 0.9 * _gauss(wl, 545.0, 45.0) + 0.25 * _gauss(wl, 700.0, 40.0),
        "saturated": 0.2 + 1.1 * _gauss(wl, 610.0, 45.0),
    }
    if family not in shapes:
        raise ValueError(f"unknown reflectance family {family!r}")
    shape = np.clip(shapes[family], 0.02, None)
    v = _v_on(wl)
    weighted_mean = trapezoid(shape * v, wl) / trapezoid(v, wl)
    rho = shape * (mean_reflectance / weighted_mean)
    return np.clip(rho, 0.0, 0.98)


def glazing_transmittance(visible_transmittance: float, tint: str = "clear",
                          wl: np.ndarray | None = None) -> np.ndarray:
    """Spectral transmittance of glazing.

    `tint` selects clear, low-e (mild blue-green shift), bronze (short-
    wavelength suppression) or electrochromic-tinted (strong blue suppression).
    The melanopic consequence of glazing selection is one of the strongest
    design levers in the whole problem, so it is modelled explicitly.
    """
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    shapes = {
        "clear": np.ones_like(wl),
        "lowe": 1.0 - 0.18 / (1.0 + np.exp((wl - 560.0) / 45.0)),
        "bronze": 0.45 + 0.55 / (1.0 + np.exp(-(wl - 545.0) / 55.0)),
        "electrochromic": 0.25 + 0.75 / (1.0 + np.exp(-(wl - 610.0) / 60.0)),
        "bluish": 0.75 + 0.45 / (1.0 + np.exp((wl - 520.0) / 40.0)),
    }
    if tint not in shapes:
        raise ValueError(f"unknown glazing tint {tint!r}")
    shape = np.clip(shapes[tint], 0.02, None)
    v = _v_on(wl)
    weighted_mean = trapezoid(shape * v, wl) / trapezoid(v, wl)
    return np.clip(shape * (visible_transmittance / weighted_mean), 0.0, 1.0)


def from_csv(path: str, wl: np.ndarray | None = None) -> np.ndarray:
    """Load a measured SPD or reflectance from a two-column CSV (nm, value)."""
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    data = np.loadtxt(path, delimiter=",", skiprows=1)
    return np.interp(wl, data[:, 0], data[:, 1], left=0.0, right=0.0)

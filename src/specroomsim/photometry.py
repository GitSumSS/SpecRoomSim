"""
Spectral photometry for ipRGC-influenced (non-image-forming) light metrics.

Implements the quantities of CIE S 026:2018 that the framework needs:
    - photopic luminous efficiency V(lambda)
    - melanopic action spectrum s_mel(lambda)
    - melanopic irradiance E_mel, melanopic EDI, melanopic DER

Observer functions
------------------
All standard-observer functions are tabulated CIE data:

  * V(lambda): CIE 1924 photopic luminous efficiency (CIE 2019 data set, 1 nm).
  * CIE 1931 2-degree colour-matching functions (1 nm), used to derive the
    sRGB camera design curves (see spd.xyz_cmfs).
  * s_mel(lambda): CIE TN 003:2015 Annex A standard-observer melanopic table,
    cubic-spline interpolated from 5 nm and peak-normalised; mEDI uses the
    fixed CIE S 026 D65 efficacy constant.

The legacy analytic fit of Wyman et al. (2013) is retained only behind the
environment switch SPECROOMSIM_OBSERVER=analytic, so that results obtained with
the two observers can be compared on identical code (scripts/06_observer_paired_rerun.py).

References
----------
CIE (2018). CIE S 026/E:2018 System for Metrology of Optical Radiation for
    ipRGC-Influenced Responses to Light. Vienna: CIE.
Wyman, C., Sloan, P.-P., & Shirley, P. (2013). Simple analytic approximations
    to the CIE XYZ color matching functions. JCGT, 2(2), 1-11.
"""

from __future__ import annotations

import numpy as np
import os
from pathlib import Path
from scipy.interpolate import CubicSpline

from ._compat import trapezoid
# --------------------------------------------------------------------------
# Wavelength grid
# --------------------------------------------------------------------------
LAMBDA_MIN = 380.0
LAMBDA_MAX = 780.0
LAMBDA_STEP = 1.0
WAVELENGTHS = np.arange(LAMBDA_MIN, LAMBDA_MAX + LAMBDA_STEP, LAMBDA_STEP)

#: Maximum spectral luminous efficacy for photopic vision (lm/W)
K_M = 683.002

#: Melanopic efficacy of luminous radiation for D65, from CIE S 026 (W/lm).
#: melanopic EDI [lx] = E_mel [W/m2] / K_MEL_D65
K_MEL_D65 = 1.3262 / 1000.0


# --------------------------------------------------------------------------
# Photopic luminous efficiency function
# --------------------------------------------------------------------------
def _piecewise_gaussian(x: np.ndarray, mu: float, s1: float, s2: float) -> np.ndarray:
    """Asymmetric Gaussian used by the Wyman et al. (2013) CMF fit."""
    sigma = np.where(x < mu, s1, s2)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2)


def _analytic_v_lambda(wl: np.ndarray) -> np.ndarray:
    """Wyman et al. (2013) multi-lobe fit to ybar (legacy; used only for the
    paired comparison against the tabulated function)."""
    y = (0.821 * _piecewise_gaussian(wl, 568.8, 46.9, 40.5)
         + 0.286 * _piecewise_gaussian(wl, 530.9, 16.3, 31.1))
    return y / y.max()


def v_lambda(wl: np.ndarray | None = None) -> np.ndarray:
    """CIE 1924 photopic luminous efficiency V(lambda), peak-normalised.

    Default: the tabulated CIE data set (1 nm, 380-780 nm; CIE 2019), linearly
    interpolated to ``wl``; the simulation grid points are table nodes, so no
    interpolation error enters at the default 10 nm step. Setting the
    environment variable ``SPECROOMSIM_OBSERVER=analytic`` restores the legacy
    analytic approximation so that the two can be compared on identical code.
    """
    wl = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    if os.environ.get("SPECROOMSIM_OBSERVER", "tabulated") == "analytic":
        return _analytic_v_lambda(wl)
    tab = np.loadtxt(Path(__file__).with_name("data") / "cie_photopic_1924_1nm.csv",
                     delimiter=",", skiprows=1)
    v = np.interp(wl, tab[:, 0], tab[:, 1], left=0.0, right=0.0)
    return v / tab[:, 1].max()


# --------------------------------------------------------------------------
# Melanopsin action spectrum
# --------------------------------------------------------------------------
def govardovskii_template(wl: np.ndarray, lambda_max: float = 480.0) -> np.ndarray:
    """A1 visual-pigment absorbance template (Govardovskii et al., 2000)."""
    wl = np.asarray(wl, dtype=float)
    x = lambda_max / wl

    # alpha band
    A = 69.7
    a = 0.8795 + 0.0459 * np.exp(-((lambda_max - 300.0) ** 2) / 11940.0)
    B, b = 28.0, 0.922
    C, c = -14.9, 1.104
    D = 0.674
    alpha = 1.0 / (np.exp(A * (a - x)) + np.exp(B * (b - x))
                   + np.exp(C * (c - x)) + D)

    # beta band
    A_beta = 0.26
    lam_beta = 189.0 + 0.315 * lambda_max
    b_beta = -40.5 + 0.195 * lambda_max
    beta = A_beta * np.exp(-(((wl - lam_beta) / b_beta) ** 2))

    return alpha + beta


def lens_transmittance(wl: np.ndarray) -> np.ndarray:
    """Analytic approximation of standard-observer pre-receptoral filtering.

    Exponential decay of ocular optical density with wavelength, anchored to
    published lens densities (~1.6 at 400 nm, ~0.5 at 450 nm, ~0.15 at 500 nm).
    This is what shifts the effective melanopic peak from the 480 nm pigment
    peak to the ~490 nm of the CIE S 026 corneal action spectrum.
    """
    wl = np.asarray(wl, dtype=float)
    density = 1.6 * np.exp(-(wl - 400.0) / 43.0)
    density = np.where(wl < 400.0, 1.6, density)
    return np.exp(-density)


def s_melanopic(wl: np.ndarray | None = None) -> np.ndarray:
    """CIE melanopic action spectrum for the standard observer.

    The repository vendors the 5-nm melanopic log10(N) values published by
    CIE TN 003:2015 Annex A, the model underlying the CIE S 026 standard
    observer. CIE S 026 tabulates the same model at 1-nm spacing; following
    the documented toolbox construction, the 5-nm values are cubic-spline
    interpolated and peak-normalised. This removes the previous analytic
    Govardovskii/lens approximation from the mEDI ground truth.
    """
    target = WAVELENGTHS if wl is None else np.asarray(wl, dtype=float)
    data_path = Path(__file__).with_name("data") / "cie_melanopic_tn003_5nm.csv"
    tab = np.loadtxt(data_path, delimiter=",", skiprows=1)
    base_wl, logn = tab[:, 0], tab[:, 1]
    # Interpolate log sensitivity, then convert to linear and normalise.
    interp_logn = CubicSpline(base_wl, logn, bc_type="natural")(target)
    s = np.power(10.0, interp_logn - np.max(logn))
    s[(target < base_wl.min()) | (target > base_wl.max())] = 0.0
    return s / np.max(s)


# Cached defaults on the module grid
V_LAMBDA = v_lambda(WAVELENGTHS)
S_MEL = s_melanopic(WAVELENGTHS)

# Optional override with official CIE tables. _EPOCH is bumped whenever the
# curves change, so SpectralGrid instances built earlier can notice.
_OFFICIAL: dict[str, np.ndarray] = {}
_EPOCH = [0]


def load_official_action_spectra(wl: np.ndarray, v: np.ndarray, s_mel: np.ndarray) -> None:
    """Replace the built-in spectral functions with user-supplied official tables.

    Parameters are resampled onto the module wavelength grid. After calling
    this, all module-level computations use the official curves.
    """
    global V_LAMBDA, S_MEL
    V_LAMBDA = np.interp(WAVELENGTHS, wl, v, left=0.0, right=0.0)
    S_MEL = np.interp(WAVELENGTHS, wl, s_mel, left=0.0, right=0.0)
    V_LAMBDA = V_LAMBDA / V_LAMBDA.max()
    S_MEL = S_MEL / S_MEL.max()
    _OFFICIAL["loaded"] = np.array([1.0])
    _EPOCH[0] += 1


def using_official_tables() -> bool:
    return "loaded" in _OFFICIAL


# --------------------------------------------------------------------------
# Integral quantities
# --------------------------------------------------------------------------
def _integrate(spd: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Trapezoidal spectral integral, broadcasting over leading axes of `spd`."""
    spd = np.asarray(spd, dtype=float)
    return trapezoid(spd * weight, WAVELENGTHS, axis=-1)


def illuminance(spd: np.ndarray) -> np.ndarray:
    """Photopic illuminance [lx] from spectral irradiance [W/(m2 nm)]."""
    return K_M * _integrate(spd, V_LAMBDA)


def luminance(spd_radiance: np.ndarray) -> np.ndarray:
    """Photopic luminance [cd/m2] from spectral radiance [W/(m2 sr nm)]."""
    return K_M * _integrate(spd_radiance, V_LAMBDA)


def melanopic_irradiance(spd: np.ndarray) -> np.ndarray:
    """Melanopic irradiance E_mel [W/m2] from spectral irradiance."""
    return _integrate(spd, S_MEL)


def melanopic_edi(spd: np.ndarray) -> np.ndarray:
    """Melanopic equivalent daylight (D65) illuminance [lx]."""
    return melanopic_irradiance(spd) / K_MEL_D65


def melanopic_der(spd: np.ndarray) -> np.ndarray:
    """Melanopic daylight (D65) efficacy ratio: melanopic EDI / photopic lux."""
    ev = illuminance(spd)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ev > 0, melanopic_edi(spd) / np.maximum(ev, 1e-12), 0.0)


class SpectralGrid:
    """A resampled wavelength grid with its own action spectra.

    Light transport (radiosity) is expensive in the spectral dimension, so it
    is run on a coarse grid (typically 10 nm) while the reported metrics are
    integrated on the same grid. Convergence with respect to spectral
    resolution is checked in `tests/test_spectral_convergence.py`.
    """

    def __init__(self, step: float = 10.0):
        self.step = float(step)
        self.wl = np.arange(LAMBDA_MIN, LAMBDA_MAX + step, step)
        self._epoch = -1
        self._v = self._s_mel = None

    def _refresh(self) -> None:
        """Resample the action spectra if the module curves have been replaced.

        These used to be snapshotted in __init__. `load_official_action_spectra`
        rebinds the module globals, so any grid built before that call silently
        kept the analytic approximations -- while `K_MEL_D65` is looked up at
        call time and *did* switch. Half the constants changed and half did not,
        with no error raised. Binding both late removes the trap.
        """
        if self._epoch != _EPOCH[0]:
            self._v = np.interp(self.wl, WAVELENGTHS, V_LAMBDA)
            self._s_mel = np.interp(self.wl, WAVELENGTHS, S_MEL)
            self._epoch = _EPOCH[0]

    @property
    def v(self) -> np.ndarray:
        self._refresh()
        return self._v

    @property
    def s_mel(self) -> np.ndarray:
        self._refresh()
        return self._s_mel

    def resample(self, spd: np.ndarray) -> np.ndarray:
        """Resample a spectrum defined on the 1 nm grid onto this grid."""
        spd = np.asarray(spd, dtype=float)
        flat = spd.reshape(-1, spd.shape[-1])
        out = np.stack([np.interp(self.wl, WAVELENGTHS, row) for row in flat])
        return out.reshape(*spd.shape[:-1], self.wl.size)

    def illuminance(self, spd: np.ndarray) -> np.ndarray:
        return K_M * trapezoid(np.asarray(spd) * self.v, self.wl, axis=-1)

    def luminance(self, rad: np.ndarray) -> np.ndarray:
        return K_M * trapezoid(np.asarray(rad) * self.v, self.wl, axis=-1)

    def melanopic_irradiance(self, spd: np.ndarray) -> np.ndarray:
        return trapezoid(np.asarray(spd) * self.s_mel, self.wl, axis=-1)

    def melanopic_edi(self, spd: np.ndarray) -> np.ndarray:
        return self.melanopic_irradiance(spd) / K_MEL_D65

    def melanopic_radiance(self, rad: np.ndarray) -> np.ndarray:
        """Melanopic radiance [W/(m2 sr)] -- the quantity that integrates to
        melanopic irradiance under cosine-weighted solid-angle integration."""
        return trapezoid(np.asarray(rad) * self.s_mel, self.wl, axis=-1)


def calibrate_k_mel_to_d65(d65_spd: np.ndarray) -> float:
    """Legacy helper for exploratory work only.

    The reproducible paper pipeline does *not* call this function: CIE S 026
    mEDI uses the fixed standard D65 efficacy constant ``K_MEL_D65``. The helper
    remains only for backwards compatibility with older notebooks.
    """
    global K_MEL_D65
    K_MEL_D65 = float(melanopic_irradiance(d65_spd) / illuminance(d65_spd))
    return K_MEL_D65

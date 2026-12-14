"""
Circadian response models driven by an eye-level light time series.

Three levels of description are provided, in increasing order of commitment:

  1. `compliance_metrics`  -- consensus threshold accounting (Brown et al.,
     2022). Purely descriptive; no physiological model is assumed.
  2. `nonvisual_response`  -- a saturating instantaneous dose-response with
     explicit, editable parameters. Used as a smooth reward signal.
  3. `JFKOscillator`       -- the revised limit-cycle oscillator of Jewett,
     Forger & Kronauer (1999) with the Kronauer et al. (1999) Process L light
     transduction front end, integrating light history into circadian phase.

A LOAD-BEARING CAVEAT
---------------------
The Process L parameters of the JFK model were fitted to *photopic* broadband
light exposure. Driving it with melanopic EDI is a substitution that the
melanopsin literature makes plausible (Brown, 2020) but that has not been
refitted against the original entrainment datasets. `JFKOscillator` therefore
takes a `drive` argument of "photopic" or "melanopic" and the evaluation
scripts report both. Any claim that rests on only one of the two is flagged
in the results as model-dependent, and the proposal treats resolving this
substitution as a research question rather than an implementation detail.

References
----------
Jewett, M. E., Forger, D. B., & Kronauer, R. E. (1999). Revised limit cycle
    oscillator model of human circadian pacemaker. J Biol Rhythms, 14(6),
    493-499.
Kronauer, R. E., Forger, D. B., & Jewett, M. E. (1999). Quantifying human
    circadian pacemaker response to brief, extended, and repeated light
    stimuli over the phototopic range. J Biol Rhythms, 14(6), 500-515.
Brown, T. M., et al. (2022). Recommendations for daytime, evening, and
    nighttime indoor light exposure... PLOS Biology, 20(3), e3001571.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Consensus thresholds, melanopic EDI in lux at the eye, vertical plane
DAYTIME_MIN_MEDI = 250.0
EVENING_MAX_MEDI = 10.0
NIGHT_MAX_MEDI = 1.0


# --------------------------------------------------------------------------
# Level 1: threshold accounting
# --------------------------------------------------------------------------
def compliance_metrics(medi: np.ndarray, hours: np.ndarray,
                       day_window: tuple[float, float] = (8.0, 18.0),
                       evening_window: tuple[float, float] = (19.0, 23.0)
                       ) -> dict[str, float]:
    """Fraction of time inside the consensus recommendation bands.

    `medi` and `hours` are equal-length arrays; `hours` is clock time in hours.
    """
    medi = np.asarray(medi, float)
    hours = np.asarray(hours, float)
    day = (hours >= day_window[0]) & (hours < day_window[1])
    eve = (hours >= evening_window[0]) & (hours < evening_window[1])
    dt = float(np.median(np.diff(hours))) if hours.size > 1 else 1.0
    return {
        "daytime_compliance": float((medi[day] >= DAYTIME_MIN_MEDI).mean()) if day.any() else np.nan,
        "daytime_hours_above_250": float((medi[day] >= DAYTIME_MIN_MEDI).sum() * dt),
        "evening_compliance": float((medi[eve] <= EVENING_MAX_MEDI).mean()) if eve.any() else np.nan,
        "median_daytime_medi": float(np.median(medi[day])) if day.any() else np.nan,
        "cumulative_melanopic_dose_lxh": float(np.sum(medi) * dt),
    }


# --------------------------------------------------------------------------
# Level 2: instantaneous dose-response
# --------------------------------------------------------------------------
def nonvisual_response(medi: np.ndarray, half_saturation: float = 100.0,
                       slope: float = 1.0, ceiling: float = 1.0,
                       floor_lux: float = 1.0) -> np.ndarray:
    """Saturating non-visual response to melanopic EDI, in [0, ceiling].

    A log-logistic (four-parameter sigmoid) with a half-saturation constant of
    ~100 lx melanopic EDI, consistent with the pooled melatonin-suppression,
    phase-shifting and alerting dose-response curves reproduced by Brown et
    al. (2022). Parameters are exposed because the pooled curve has wide
    confidence limits and different endpoints saturate at different doses.
    """
    medi = np.maximum(np.asarray(medi, float), 0.0)
    x = np.maximum(medi, floor_lux) / half_saturation
    return ceiling * x ** slope / (1.0 + x ** slope)


# --------------------------------------------------------------------------
# Level 3: limit-cycle pacemaker
# --------------------------------------------------------------------------
@dataclass
class JFKParams:
    alpha0: float = 0.05
    I0: float = 9500.0
    p: float = 0.5
    beta: float = 0.0075
    G: float = 33.75
    mu: float = 0.13
    q: float = 1.0 / 3.0
    k: float = 0.55
    tau_x: float = 24.2


class JFKOscillator:
    """Revised limit-cycle oscillator (Jewett, Forger & Kronauer, 1999).

    State: x (pacemaker), xc (complementary), n (fraction of activated
    photoreceptor elements in Process L).
    """

    def __init__(self, params: JFKParams | None = None,
                 drive: str = "melanopic",
                 x: float = -0.17, xc: float = -1.22, n: float = 0.5):
        if drive not in ("melanopic", "photopic"):
            raise ValueError("drive must be 'melanopic' or 'photopic'")
        self.par = params or JFKParams()
        self.drive = drive
        self.x, self.xc, self.n = float(x), float(xc), float(n)
        self.history: list[tuple[float, float, float, float]] = []

    def _derivatives(self, x: float, xc: float, n: float, light: float):
        pr = self.par
        alpha = pr.alpha0 * (max(light, 0.0) / pr.I0) ** pr.p
        dn = 60.0 * (alpha * (1.0 - n) - pr.beta * n)
        B = pr.G * alpha * (1.0 - n)
        Bhat = B * (1.0 - 0.4 * x) * (1.0 - 0.4 * xc)
        dx = (np.pi / 12.0) * (xc + pr.mu * (x / 3.0 + 4.0 * x ** 3 / 3.0
                                             - 256.0 * x ** 7 / 105.0) + Bhat)
        dxc = (np.pi / 12.0) * (pr.q * Bhat * xc
                                - x * ((24.0 / (0.99669 * pr.tau_x)) ** 2
                                       + pr.k * Bhat))
        return dx, dxc, dn

    def step(self, light: float, dt_hours: float) -> None:
        """Advance the pacemaker by dt using classical fourth-order Runge-Kutta."""
        s = np.array([self.x, self.xc, self.n], float)

        def f(v):
            return np.array(self._derivatives(v[0], v[1], v[2], light))

        k1 = f(s)
        k2 = f(s + 0.5 * dt_hours * k1)
        k3 = f(s + 0.5 * dt_hours * k2)
        k4 = f(s + dt_hours * k3)
        s = s + (dt_hours / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.x, self.xc = float(s[0]), float(s[1])
        self.n = float(np.clip(s[2], 0.0, 1.0))

    def run(self, light: np.ndarray, dt_hours: float) -> np.ndarray:
        """Integrate a light time series; returns the (T, 3) state trajectory."""
        out = np.empty((len(light), 3))
        for i, L in enumerate(np.asarray(light, float)):
            self.step(float(L), dt_hours)
            out[i] = (self.x, self.xc, self.n)
        return out

    @property
    def phase_angle(self) -> float:
        """Pacemaker phase in hours from the (x, xc) polar angle.

        Kept for inspection only. Reported results use `cbt_min_time`, whose
        sign convention is unambiguous.
        """
        return float(np.arctan2(-self.xc, self.x) * 12.0 / np.pi) % 24.0


def cbt_min_time(x: np.ndarray, dt_hours: float, clock_offset: float = 0.0,
                 window_hours: float = 24.0) -> float:
    """Clock time of the pacemaker minimum within the final `window_hours`.

    The minimum of x is the model's core-body-temperature-minimum marker, the
    conventional circadian phase reference. A parabolic fit through the three
    samples around the discrete minimum gives sub-step resolution, so the
    measured phase is not quantised by the integration step.
    """
    x = np.asarray(x, float)
    if x.size < 3:
        return float("nan")
    cand = np.where((x[1:-1] < x[:-2]) & (x[1:-1] < x[2:]))[0] + 1
    if cand.size == 0:
        return float("nan")
    # Reject shallow secondary minima: a genuine CBTmin sits in the lower part
    # of the oscillation, not on a light-driven wiggle near the peak.
    tail = x[-min(len(x), int(round(2 * window_hours / dt_hours))):]
    threshold = tail.mean() - 0.25 * (tail.max() - tail.min())
    deep = cand[x[cand] < threshold]
    i = int(deep[-1] if deep.size else cand[int(np.argmin(x[cand]))])
    a, b, c = x[i - 1], x[i], x[i + 1]
    denom = a - 2.0 * b + c
    frac = 0.0 if abs(denom) < 1e-12 else float(np.clip(0.5 * (a - c) / denom, -1, 1))
    return float(((i + frac) * dt_hours + clock_offset) % 24.0)


def phase_shift(light_a: np.ndarray, light_b: np.ndarray, dt_hours: float,
                drive: str = "melanopic", warmup_days: int = 5) -> float:
    """Phase shift (hours) produced by light history A relative to history B.

    Both pacemakers are entrained on an identical baseline light/dark cycle
    before the test histories are applied, which removes dependence on the
    initial condition. **Positive values are phase delays** (the CBT minimum
    occurs later); negative values are advances. `tests/test_circadian.py`
    asserts that the model reproduces the expected direction of the human
    phase-response curve under this convention.
    """
    steps_per_day = int(round(24.0 / dt_hours))
    baseline = np.tile(np.concatenate([
        np.full(steps_per_day // 2, 500.0),
        np.full(steps_per_day - steps_per_day // 2, 1.0)]), warmup_days)

    def _run(series):
        osc = JFKOscillator(drive=drive)
        osc.run(baseline, dt_hours)
        traj = osc.run(np.asarray(series, float), dt_hours)
        return cbt_min_time(traj[:, 0], dt_hours)

    d = _run(light_a) - _run(light_b)
    return float((d + 12.0) % 24.0 - 12.0)

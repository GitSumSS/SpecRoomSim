"""
A one-day control environment for shading and tunable-white lighting.

The environment closes the loop that the proposal argues is missing from
current practice: the controller acts on the room, the room changes the light
at the *occupant's moving eye*, and (under occupant model M2) the occupant
changes where they look in response. Reward is defined on circadian and visual
outcomes, not on illuminance at a fixed grid point.

Deliberate design choices
-------------------------
* The controller does **not** observe true melanopic EDI unless
  `observe_truth=True`. In the realistic setting it observes what a building
  can actually measure -- a ceiling camera image summary, exterior sensors,
  clock -- and must rely on a learned estimator. Comparing the oracle and the
  estimator-driven controller quantifies how much of any control benefit
  survives the perception problem, which is the question a deployed system
  turns on.
* Blind and slat movements are penalised. Controllers that achieve good
  circadian numbers by moving shades every timestep are not deployable, and an
  unpenalised RL agent will find exactly that degenerate solution.
* The episode reward is reported decomposed by term, because an aggregate
  reward improvement can hide a controller that trades all of the glare
  budget for a small melanopic gain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import circadian as CIRC
from . import occupant as OCC
from . import render as R
from . import scene as SC
from .photometry import SpectralGrid


@dataclass
class RewardWeights:
    circadian: float = 1.0     # saturating non-visual dose-response
    threshold: float = 0.0     # explicit +/-1 reward for clearing the 250 lx floor
    log_dose: float = 0.0      # log-ratio reward, log10(mEDI / 250)
    constraint: float = 0.0    # Lagrangian penalty for violating the floor
    glare: float = 0.6
    energy: float = 0.25
    actuation: float = 0.15
    view: float = 0.2          # penalty for occluding the window


@dataclass
class EnvConfig:
    step_minutes: float = 15.0
    start_hour: float = 7.0
    end_hour: float = 22.0
    occupant_model: str = "markov"
    observe_truth: bool = False
    resolution: int = 24
    spectral_step: float = 10.0
    latitude: float = 23.8      # default latitude (illustrative)
    day_of_year: int = 80
    weather_variability: float = 0.35
    seed: int = 0


class _ViewContext:
    """Adapter that lets a light-aware occupant probe peak field luminance."""

    def __init__(self, env):
        self.env = env

    def probe(self, eye, yaw, pitch) -> float:
        out = R.render_view(self.env.patches, self.env.radiance, self.env.room,
                            self.env.sky, self.env.ctrl, self.env.grid,
                            eye, yaw, pitch, resolution=16)
        return float(np.log10(1.0 + np.percentile(out["luminance"], 99)))


class CircadianLightingEnv:
    """Gymnasium-style environment (reset / step) with no hard dependency."""

    ACTION_DIM = 4      # shade_position, slat_angle, dimming, tunable_mix
    OBS_NAMES = ["sin_hour", "cos_hour", "log_dhi", "log_dni", "solar_alt",
                 "cloudiness", "log_medi_est", "log_ev_est", "glare_proxy",
                 "dose_deficit", "shade_prev", "slat_prev", "dim_prev",
                 "mix_prev", "occupied"]

    def __init__(self, room: SC.RoomSpec | None = None,
                 config: EnvConfig | None = None,
                 weights: RewardWeights | None = None,
                 estimator=None):
        self.cfg = config or EnvConfig()
        self.w = weights or RewardWeights()
        self.grid = SpectralGrid(self.cfg.spectral_step)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.room = room or SC.RoomSpec()
        self.patches = SC.build_patches(self.room, self.grid)
        self.estimator = estimator
        self.n_steps = int(round((self.cfg.end_hour - self.cfg.start_hour)
                                 * 60.0 / self.cfg.step_minutes))

    # -- exterior conditions ----------------------------------------------
    def _sky_at(self, hour: float) -> SC.SkyState:
        """Clear-sky geometry with a persistent stochastic cloud process."""
        decl = 23.45 * np.sin(np.radians(360.0 * (284 + self.cfg.day_of_year) / 365.0))
        ha = 15.0 * (hour - 12.0)
        lat, d, h = map(np.radians, (self.cfg.latitude, decl, ha))
        alt = np.degrees(np.arcsin(np.sin(lat) * np.sin(d)
                                   + np.cos(lat) * np.cos(d) * np.cos(h)))
        az = np.degrees(np.arctan2(np.sin(h),
                                   np.cos(h) * np.sin(lat) - np.tan(d) * np.cos(lat)))
        alt = max(alt, 0.0)
        cloud = float(np.clip(self._cloud, 0.0, 1.0))
        dni = max(0.0, 95000.0 * np.sin(np.radians(alt)) ** 0.4 * (1.0 - cloud) ** 2.2)
        dhi = 2000.0 + 42000.0 * np.sin(np.radians(alt)) ** 0.6 * (0.25 + 0.75 * cloud)
        return SC.SkyState(solar_altitude=alt, solar_azimuth=float(az),
                           cloudiness=cloud, turbidity=0.15,
                           diffuse_horizontal=dhi, direct_normal=dni,
                           ground_reflectance=0.2)

    # -- API ---------------------------------------------------------------
    def reset(self, seed: int | None = None) -> np.ndarray:
        self._sun_in_view = False
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self._cloud = float(self.rng.beta(1.5, 1.5))
        self.ctrl = SC.ControlState(shade_position=0.0, slat_angle=0.0,
                                    shade_type="venetian", dimming=0.3,
                                    tunable_mix=0.5)
        self.occ = OCC.make_occupant(self.cfg.occupant_model, self.room)
        self.view_ctx = _ViewContext(self)
        self.sky = self._sky_at(self.cfg.start_hour)
        self.radiance = SC.solve_radiosity(self.patches, self.room, self.sky,
                                           self.ctrl, self.grid)
        self.log: list[dict] = []
        self._prev_action = np.array([0.0, 0.0, 0.3, 0.5])
        return self._observe(medi=0.0, ev=0.0, glare=0.0, occupied=True)

    @property
    def hour(self) -> float:
        return self.cfg.start_hour + self.t * self.cfg.step_minutes / 60.0

    def _target_medi(self, hour: float) -> tuple[float, float]:
        """(target, tolerance) melanopic EDI following the consensus bands."""
        if hour < 18.0:
            return CIRC.DAYTIME_MIN_MEDI, 0.0      # a floor, not a setpoint
        if hour < 19.0:
            return 60.0, 40.0
        return CIRC.EVENING_MAX_MEDI, 5.0

    def _observe(self, medi, ev, glare, occupied) -> np.ndarray:
        h = self.hour
        deficit = max(0.0, self._target_medi(h)[0] - medi) if h < 18 else 0.0
        est_medi, est_ev = medi, ev
        if not self.cfg.observe_truth and self.estimator is not None:
            est_medi = float(self.estimator(self))
        elif not self.cfg.observe_truth:
            est_medi = ev * 0.6      # the constant-DER assumption, as a default
        return np.array([
            np.sin(2 * np.pi * h / 24.0), np.cos(2 * np.pi * h / 24.0),
            np.log1p(self.sky.diffuse_horizontal) / 12.0,
            np.log1p(self.sky.direct_normal) / 12.0,
            self.sky.solar_altitude / 90.0, self.sky.cloudiness,
            np.log1p(max(est_medi, 0.0)) / 10.0, np.log1p(max(est_ev, 0.0)) / 10.0,
            glare, np.log1p(deficit) / 8.0,
            self.ctrl.shade_position, self.ctrl.slat_angle / 90.0,
            self.ctrl.dimming, self.ctrl.tunable_mix, float(occupied),
        ], dtype=np.float64)

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, float), 0.0, 1.0)
        self.ctrl = SC.ControlState(
            shade_position=float(a[0]),
            slat_angle=float(a[1] * 180.0 - 90.0),
            shade_type="venetian",
            dimming=float(a[2]),
            tunable_mix=float(a[3]))

        self._cloud = float(np.clip(
            self._cloud + self.rng.normal(0, self.cfg.weather_variability * 0.15),
            0.0, 1.0))
        self.sky = self._sky_at(self.hour)
        self.radiance = SC.solve_radiosity(self.patches, self.room, self.sky,
                                           self.ctrl, self.grid)

        pose = self.occ.step(self.rng, self.cfg.step_minutes, self.view_ctx)
        occupied = pose.activity != "away"
        if occupied:
            out = R.render_view(self.patches, self.radiance, self.room, self.sky,
                                self.ctrl, self.grid, pose.eye, pose.yaw,
                                pose.pitch, resolution=self.cfg.resolution)
            medi, ev = out["mel_edi"], out["e_v"]
            glare = (out["dgp_contrast"] if out["sun_visible"] else out["dgp"])
            self._sun_in_view = bool(out["sun_visible"])
        else:
            medi = ev = glare = 0.0
            self._sun_in_view = False

        r, parts = self._reward(medi, glare, a, occupied)
        self.log.append(dict(hour=self.hour, medi=medi, ev=ev, glare=glare,
                             activity=pose.activity, yaw=pose.yaw,
                             shade=a[0], slat=a[1], dim=a[2], mix=a[3],
                             reward=r, **parts))
        self._prev_action = a
        self.t += 1
        done = self.t >= self.n_steps
        return self._observe(medi, ev, glare, occupied), r, done, parts

    def _reward(self, medi, glare, action, occupied):
        h = self.hour
        target, tol = self._target_medi(h)
        if not occupied:
            circ = 0.0
        elif h < 18.0:
            # Reward approach to the 250 lx floor with saturation, so the agent
            # gains nothing from over-lighting far beyond the recommendation.
            circ = float(CIRC.nonvisual_response(np.array([medi]))[0]
                         / CIRC.nonvisual_response(np.array([target]))[0])
            circ = min(circ, 1.05)
        else:
            # Bounded overshoot penalty: unbounded ratios let a single evening
            # step dominate a whole episode and destabilise policy search.
            excess = max(0.0, medi - (target + tol)) / max(target, 1.0)
            circ = -1.5 * (1.0 - np.exp(-excess))

        glare_pen = 0.0
        if occupied:
            glare_pen = -min(1.5, max(0.0, glare - 0.35) / 0.15)
            if getattr(self, "_sun_in_view", False):
                glare_pen -= 1.0
        energy = -action[2]
        actuation = -float(np.abs(action[:2] - self._prev_action[:2]).sum())
        view = -float(action[0])
        thresh = logdose = constraint = 0.0
        if occupied and h < 18.0:
            # The consensus recommendation is a floor, not a utility. Encoding
            # it only as a saturating dose lets a controller trade the last
            # 100 lx for energy; encoding it as a threshold does not. Both
            # formulations are evaluated, because which one is used changes
            # the learned policy qualitatively.
            thresh = 1.0 if medi >= target else -1.0
            # Log-ratio encoding: smooth, unbounded below, saturating above.
            logdose = float(np.clip(np.log10(max(medi, 1.0) / max(target, 1.0)),
                                    -2.0, 0.3))
            # Lagrangian relaxation of the hard constraint mEDI >= floor. The
            # multiplier is fixed rather than dual-ascended, which is the
            # standard first-order treatment and keeps the comparison to the
            # other encodings like-for-like.
            constraint = 0.0 if medi >= target else -1.0

        parts = dict(r_circadian=self.w.circadian * circ,
                     r_threshold=self.w.threshold * thresh,
                     r_logdose=self.w.log_dose * logdose,
                     r_constraint=self.w.constraint * constraint,
                     r_glare=self.w.glare * glare_pen,
                     r_energy=self.w.energy * energy,
                     r_actuation=self.w.actuation * actuation,
                     r_view=self.w.view * view)
        return float(sum(parts.values())), parts

    # -- summary -----------------------------------------------------------
    def episode_summary(self) -> dict[str, float]:
        if not self.log:
            return {}
        medi = np.array([d["medi"] for d in self.log])
        hours = np.array([d["hour"] for d in self.log])
        occ = np.array([d["activity"] != "away" for d in self.log])
        out = CIRC.compliance_metrics(medi[occ], hours[occ])
        out.update(
            mean_reward=float(np.mean([d["reward"] for d in self.log])),
            total_reward=float(np.sum([d["reward"] for d in self.log])),
            mean_glare=float(np.mean([d["glare"] for d in self.log])),
            glare_exceedance=float(np.mean([d["glare"] > 0.35 for d in self.log])),
            lighting_energy=float(np.mean([d["dim"] for d in self.log])),
            shade_travel=float(np.abs(np.diff([d["shade"] for d in self.log])).sum()),
            mean_shade=float(np.mean([d["shade"] for d in self.log])),
            occupied_fraction=float(occ.mean()),
        )
        for k in ("r_circadian", "r_threshold", "r_logdose", "r_constraint",
                  "r_glare", "r_energy", "r_actuation", "r_view"):
            out[k] = float(np.sum([d[k] for d in self.log]))
        return out

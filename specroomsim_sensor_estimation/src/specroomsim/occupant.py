"""
Occupant position, posture and gaze.

The premise of the proposal is that a *static observer* assumption biases
circadian metrics. Testing that claim requires an explicit alternative, and
the alternative must be falsifiable rather than decorative. Three nested
models are therefore provided, and every downstream result is reported under
all three so the reader can see how much of the effect is model artefact:

  M0  `StaticObserver`   -- the current standard: seated, 1.2 m, fixed gaze.
  M1  `MarkovOccupant`   -- an activity chain (desk / meeting / walking /
                            away) with activity-conditional gaze distributions
                            calibrated from published eye-tracking summaries.
  M2  `LightAwareOccupant` -- M1 plus gaze aversion from high-luminance
                            regions, which is the empirically documented
                            behaviour (Sarey Khanie et al., 2017) and which
                            introduces a *feedback loop* between the
                            controller and the occupant that M0 and M1 cannot
                            represent.

M2 is the model that makes the control problem interesting and also the model
whose parameters are least well constrained. Its parameters are exposed and
swept in `scripts/04_sensitivity.py`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

ACTIVITIES = ("desk", "meeting", "walking", "away")


@dataclass
class Pose:
    eye: np.ndarray
    yaw: float
    pitch: float
    activity: str


class StaticObserver:
    """M0: the standard-compliance observer. Seated, fixed position and gaze."""

    def __init__(self, room, yaw: float = 0.0, eye_height: float = 1.2,
                 depth_fraction: float = 0.5):
        self.room = room
        self.yaw = yaw
        self.eye = np.array([0.5 * room.width,
                             depth_fraction * room.depth,
                             eye_height])

    def step(self, rng, dt_minutes: float, view_context=None) -> Pose:
        return Pose(self.eye.copy(), self.yaw, 0.0, "desk")


@dataclass
class OccupantParams:
    """Behavioural parameters. Defaults are plausible, not measured."""
    # Mean dwell time per activity, minutes
    dwell: dict = field(default_factory=lambda: {
        "desk": 42.0, "meeting": 25.0, "walking": 2.0, "away": 18.0})
    # Transition probabilities out of each activity
    transitions: dict = field(default_factory=lambda: {
        "desk": {"meeting": 0.25, "walking": 0.55, "away": 0.20},
        "meeting": {"desk": 0.70, "walking": 0.25, "away": 0.05},
        "walking": {"desk": 0.55, "meeting": 0.25, "away": 0.20},
        "away": {"desk": 0.80, "meeting": 0.15, "walking": 0.05}})
    # Gaze: (mean yaw offset from the workstation heading, sd), degrees
    gaze_yaw: dict = field(default_factory=lambda: {
        "desk": (0.0, 32.0), "meeting": (0.0, 55.0),
        "walking": (0.0, 70.0), "away": (0.0, 0.0)})
    # Gaze pitch: negative = looking down at a task surface or screen
    gaze_pitch: dict = field(default_factory=lambda: {
        "desk": (-18.0, 10.0), "meeting": (-6.0, 12.0),
        "walking": (-8.0, 14.0), "away": (0.0, 0.0)})
    eye_height_seated: float = 1.20
    eye_height_standing: float = 1.55
    aversion_gain: float = 0.0      # degrees of yaw per unit log-luminance ratio
    aversion_threshold: float = 3.6  # log10(cd/m2) at which aversion begins


class MarkovOccupant:
    """M1: activity chain with activity-conditional gaze."""

    def __init__(self, room, params: OccupantParams | None = None,
                 workstation: tuple[float, float] | None = None,
                 workstation_yaw: float = 0.0):
        self.room = room
        self.par = params or OccupantParams()
        self.ws = np.array(workstation if workstation is not None
                           else (0.5 * room.width, 0.55 * room.depth))
        self.ws_yaw = workstation_yaw
        self.activity = "desk"
        self.position = self.ws.copy()
        self.target = self.ws.copy()

    # -- internals ---------------------------------------------------------
    def _maybe_switch(self, rng, dt_minutes: float) -> None:
        rate = dt_minutes / max(self.par.dwell[self.activity], 1e-6)
        if rng.random() < 1.0 - np.exp(-rate):
            opts = self.par.transitions[self.activity]
            keys = list(opts)
            self.activity = str(rng.choice(keys, p=np.array([opts[k] for k in keys])))
            if self.activity in ("walking", "away"):
                self.target = np.array([rng.uniform(0.6, self.room.width - 0.6),
                                        rng.uniform(0.6, self.room.depth - 0.6)])
            else:
                self.target = self.ws.copy()

    def _move(self, dt_minutes: float) -> None:
        speed = 1.1 * 60.0 * dt_minutes / 60.0  # m per step at 1.1 m/s
        d = self.target - self.position
        dist = float(np.linalg.norm(d))
        if dist > 1e-6:
            self.position = self.position + d / dist * min(speed, dist)

    def _eye_height(self) -> float:
        return (self.par.eye_height_standing if self.activity in ("walking", "away")
                else self.par.eye_height_seated)

    # -- API ---------------------------------------------------------------
    def step(self, rng, dt_minutes: float, view_context=None) -> Pose:
        self._maybe_switch(rng, dt_minutes)
        self._move(dt_minutes)
        mu_y, sd_y = self.par.gaze_yaw[self.activity]
        mu_p, sd_p = self.par.gaze_pitch[self.activity]
        yaw = self.ws_yaw + mu_y + rng.normal(0.0, sd_y)
        pitch = float(np.clip(mu_p + rng.normal(0.0, sd_p), -70.0, 60.0))
        eye = np.array([self.position[0], self.position[1], self._eye_height()])
        return Pose(eye, float(yaw), pitch, self.activity)


class LightAwareOccupant(MarkovOccupant):
    """M2: M1 plus luminance-driven gaze aversion.

    `view_context` must supply `probe(eye, yaw, pitch) -> peak log10 luminance`.
    The occupant rotates away from directions whose peak luminance exceeds a
    threshold, at a rate set by `aversion_gain`. Setting the gain to zero
    recovers M1 exactly, which is what makes the comparison clean.
    """

    def __init__(self, room, params: OccupantParams | None = None, **kw):
        # The caller's params object is copied, never mutated: sweep scripts
        # reuse a template and an in-place edit would silently contaminate
        # every subsequent arm of the sweep.
        params = (copy.deepcopy(params) if params is not None
                  else OccupantParams(aversion_gain=18.0))
        super().__init__(room, params, **kw)

    def step(self, rng, dt_minutes: float, view_context=None) -> Pose:
        pose = super().step(rng, dt_minutes, view_context)
        # Gain zero recovers M1 exactly. This branch is what makes the
        # aversion ablation interpretable, and is asserted by
        # tests/test_experiment_layer.py::test_m2_zero_gain_reduces_to_m1.
        if (view_context is None or self.activity == "away"
                or self.par.aversion_gain == 0.0):
            return pose
        best = pose
        peak = view_context.probe(pose.eye, pose.yaw, pose.pitch)
        if peak <= self.par.aversion_threshold:
            return pose
        excess = peak - self.par.aversion_threshold
        for sign in (1.0, -1.0):
            trial_yaw = pose.yaw + sign * self.par.aversion_gain * excess
            trial_peak = view_context.probe(pose.eye, trial_yaw, pose.pitch)
            if trial_peak < peak:
                peak, best = trial_peak, Pose(pose.eye, float(trial_yaw),
                                              pose.pitch, pose.activity)
        return best


def make_occupant(kind: str, room, **kw):
    """Factory: 'static' (M0), 'markov' (M1), 'light_aware' (M2)."""
    if kind == "static":
        return StaticObserver(room, **kw)
    if kind == "markov":
        return MarkovOccupant(room, **kw)
    if kind == "light_aware":
        return LightAwareOccupant(room, **kw)
    raise ValueError(f"unknown occupant model {kind!r}")

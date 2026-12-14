"""
Controllers for the circadian lighting environment.

Two baselines and one learner. The baselines are not straw men: `RuleBased`
is a faithful implementation of what a good integrative-lighting sequence of
operations does today (schedule the spectrum, close the blind on glare, dim to
a photopic setpoint), and any reinforcement learning result must be reported
against it rather than against a do-nothing controller.

`CEMPolicy` uses the cross-entropy method over a linear-Gaussian policy. This
is a deliberate choice over deep policy-gradient methods for the pilot: with
~60 steps per episode and a handful of observation features the sample
complexity of PPO buys nothing, CEM has two hyperparameters instead of ten,
and it is reproducible on a CPU in minutes. `scripts/03_run_control.py`
documents how to swap in Stable-Baselines3 PPO for the full study.
"""

from __future__ import annotations

import numpy as np


class FixedAction:
    """Constant control -- the null controller."""

    def __init__(self, action=(0.0, 0.5, 0.4, 0.5)):
        self.a = np.asarray(action, float)

    def act(self, obs, env=None):
        return self.a


class RuleBased:
    """Current good practice: scheduled spectrum, glare-triggered shading.

    * Blinds deploy when the glare proxy exceeds a threshold and retract with
      hysteresis, so the controller does not oscillate.
    * Electric light dims toward a photopic setpoint using the exterior
      diffuse signal as a proxy for daylight availability.
    * CCT follows a fixed daily ramp: cool until mid-afternoon, warm after.
    """

    def __init__(self, glare_close: float = 0.38, glare_open: float = 0.28,
                 setpoint_lux: float = 500.0):
        self.glare_close, self.glare_open = glare_close, glare_open
        self.setpoint = setpoint_lux
        self.shade = 0.0

    def act(self, obs, env=None):
        hour = float(np.arctan2(obs[0], obs[1]) * 24.0 / (2 * np.pi)) % 24.0
        glare = obs[8]
        if glare > self.glare_close:
            self.shade = min(1.0, self.shade + 0.34)
        elif glare < self.glare_open:
            self.shade = max(0.0, self.shade - 0.17)
        ev_est = np.expm1(obs[7] * 10.0)
        dim = float(np.clip((self.setpoint - ev_est) / self.setpoint, 0.05, 1.0))
        mix = 1.0 if hour < 15.0 else (0.5 if hour < 18.0 else 0.05)
        slat = 0.5 + 0.25 * (obs[4])       # tilt with solar altitude
        return np.array([self.shade, np.clip(slat, 0, 1), dim, mix])


class LinearPolicy:
    """Deterministic linear policy squashed into the unit action box."""

    def __init__(self, n_obs: int, n_act: int, theta: np.ndarray | None = None):
        self.n_obs, self.n_act = n_obs, n_act
        self.theta = (np.zeros((n_act, n_obs + 1)) if theta is None
                      else theta.reshape(n_act, n_obs + 1))

    @property
    def flat(self) -> np.ndarray:
        return self.theta.ravel()

    def act(self, obs, env=None):
        x = np.concatenate([np.asarray(obs, float), [1.0]])
        return 1.0 / (1.0 + np.exp(-np.clip(self.theta @ x, -30, 30)))


def rollout(env, policy, seed: int | None = None) -> tuple[float, dict]:
    """Run one episode; returns (total reward, episode summary)."""
    obs = env.reset(seed=seed)
    total, done = 0.0, False
    while not done:
        obs, r, done, _ = env.step(policy.act(obs, env))
        total += r
    return total, env.episode_summary()


def cem_train(env_factory, n_iterations: int = 12, population: int = 24,
              elite_frac: float = 0.25, episodes_per_candidate: int = 2,
              init_sigma: float = 0.7, sigma_decay: float = 0.92,
              seed: int = 0, verbose: bool = True) -> tuple[LinearPolicy, list]:
    """Cross-entropy method over linear policy parameters.

    Each candidate is evaluated on the *same* set of episode seeds within an
    iteration, which removes weather luck from the ranking -- without this,
    CEM reliably selects the policy that happened to get a sunny day.
    """
    rng = np.random.default_rng(seed)
    probe = env_factory()
    n_obs, n_act = len(probe.OBS_NAMES), probe.ACTION_DIM
    dim = n_act * (n_obs + 1)
    mean, sigma = np.zeros(dim), np.full(dim, init_sigma)
    history = []

    for it in range(n_iterations):
        seeds = rng.integers(0, 10_000, size=episodes_per_candidate)
        samples = rng.normal(mean, sigma, size=(population, dim))
        scores = np.empty(population)
        for i, s in enumerate(samples):
            pol = LinearPolicy(n_obs, n_act, s)
            scores[i] = np.mean([rollout(env_factory(), pol, seed=int(sd))[0]
                                 for sd in seeds])
        n_elite = max(2, int(round(elite_frac * population)))
        elite = samples[np.argsort(scores)[-n_elite:]]
        mean = elite.mean(0)
        sigma = np.maximum(elite.std(0), 0.05) * sigma_decay ** it
        history.append(dict(iteration=it, best=float(scores.max()),
                            mean=float(scores.mean()),
                            elite_mean=float(scores[np.argsort(scores)[-n_elite:]].mean())))
        if verbose:
            print(f"  CEM iter {it:2d}  best={scores.max():7.2f} "
                  f"mean={scores.mean():7.2f}", flush=True)
    return LinearPolicy(n_obs, n_act, mean), history


def evaluate(env_factory, policy, n_episodes: int = 12, seed: int = 1000
             ) -> dict[str, np.ndarray]:
    """Evaluate a controller on held-out weather seeds."""
    rows = []
    for i in range(n_episodes):
        _, summary = rollout(env_factory(), policy, seed=seed + i)
        rows.append(summary)
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows], float) for k in keys}

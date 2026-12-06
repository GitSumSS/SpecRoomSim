"""
Surrogate models for eye-level melanopic EDI.

The model ladder is designed so that each rung isolates one claim:

  1. `ConstantDERBaseline`  -- what a designer does today: assume a fixed
     melanopic/photopic ratio for the space and scale photopic illuminance.
     Any proposed method must beat this or it has no reason to exist.
  2. `ChannelIntegralModel` -- a linear/polynomial map from the three
     cosine-weighted colour-channel integrals of the image. This is the
     *colorimetric* estimator and it is the correct null hypothesis for
     "can a camera see melanopic light?".
  3. `ImageFeatureMLP`      -- adds spatial structure (region-wise channel
     integrals). Tests whether *where* the light comes from carries
     information about *what* the light is, which is the actual novel claim.
  4. `TorchCNN`             -- the full convolutional model of the proposal,
     used when PyTorch is available. Its architecture is fixed here so the
     paper and the code cannot drift apart.
  5. `ScalarSurrogate`      -- design parameters to melanopic EDI, with no
     image at all: the CAD plug-in use case.

Rungs 1-3 and 5 run on NumPy/scikit-learn and therefore execute in any
environment; rung 4 is optional. The scientific conclusions of the pilot are
reported from rungs 1-3 and 5 so that they are reproducible without a GPU.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from .render import fisheye_directions

_EPS = 1e-6


# --------------------------------------------------------------------------
# Feature extraction
# --------------------------------------------------------------------------
def cosine_weights(resolution: int, fov_deg: float = 180.0) -> np.ndarray:
    """Per-pixel cos(theta) * dOmega weights matching the renderer."""
    dirs, omega, valid = fisheye_directions(resolution, fov_deg)
    return (np.clip(dirs[:, 2], 0.0, None) * omega * valid
            ).reshape(resolution, resolution)


def channel_integrals(images: np.ndarray) -> np.ndarray:
    """(N, C) cosine-weighted integral of each colour channel.

    This is exactly the irradiance the camera would report if it were a
    cosine-corrected three-channel meter at the eye.
    """
    res = images.shape[-1]
    w = cosine_weights(res)
    return np.einsum("ncij,ij->nc", images, w)


def region_integrals(images: np.ndarray, n_rings: int = 3, n_sectors: int = 4
                     ) -> np.ndarray:
    """(N, C * n_rings * n_sectors) channel integrals over field-of-view regions.

    Rings are concentric in eccentricity (foveal to peripheral), sectors are
    angular (upper / lower / left / right at the default setting). This gives a
    model the chance to notice, for example, that a bright *upper peripheral*
    region is sky rather than lamp.
    """
    res = images.shape[-1]
    w = cosine_weights(res)
    lin = (np.arange(res) + 0.5) / res * 2.0 - 1.0
    u, v = np.meshgrid(lin, -lin, indexing="xy")
    r = np.hypot(u, v)
    theta = (np.arctan2(v, u) + 2 * np.pi) % (2 * np.pi)
    ring = np.clip((r * n_rings).astype(int), 0, n_rings - 1)
    sector = np.clip((theta / (2 * np.pi) * n_sectors).astype(int), 0, n_sectors - 1)
    feats = []
    for a in range(n_rings):
        for b in range(n_sectors):
            m = ((ring == a) & (sector == b) & (r <= 1.0)) * w
            feats.append(np.einsum("ncij,ij->nc", images, m))
    return np.concatenate(feats, axis=1)


def image_features(images: np.ndarray) -> np.ndarray:
    """Log-compressed global + regional features, robust across 4 decades."""
    g = channel_integrals(images)
    reg = region_integrals(images)
    ratios = g / np.maximum(g.sum(1, keepdims=True), _EPS)
    return np.concatenate([np.log1p(np.maximum(g, 0.0)),
                           np.log1p(np.maximum(reg, 0.0)),
                           ratios], axis=1)


def _clip_to_training_range(pred_log: np.ndarray, lo: float, hi: float,
                            margin: float = 0.25) -> np.ndarray:
    """Bound a log-space prediction to the dynamic range that was trained on.

    Every estimator here regresses log1p(mEDI) and inverts with expm1, which
    amplifies log-space extrapolation error exponentially: an over-prediction
    of 4.5 in log space turns 3000 lx into 268000 lx. That never fired while
    the solar disc was missing from the image, because the observable simply
    had no signature for the bright tail and the model returned a bounded (if
    wrong) diffuse-consistent value. Once the disc is in the image, the ~4% of
    views that contain it sit outside the training envelope of most partitions
    and the inverse transform explodes -- RMSE above 100000 lx on views whose
    true value is a few thousand.

    Refusing to extrapolate beyond the trained dynamic range is what a
    deployed estimator should do anyway, so the guard is not a patch over the
    physics; `margin` allows a modest extension in log space (about 28% in
    linear terms) rather than a hard clamp at the training extremes.
    """
    return np.clip(pred_log, lo - margin, hi + margin)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------
class ConstantDERBaseline:
    """melanopic EDI = k * photopic vertical illuminance, k fitted on train."""

    def __init__(self):
        self.k = 1.0

    def fit(self, ev: np.ndarray, medi: np.ndarray) -> "ConstantDERBaseline":
        self.k = float(np.sum(ev * medi) / max(np.sum(ev * ev), _EPS))
        return self

    def predict(self, ev: np.ndarray) -> np.ndarray:
        return self.k * np.asarray(ev, float)


class ChannelIntegralModel:
    """Polynomial regression on the three cosine-weighted channel integrals."""

    def __init__(self, degree: int = 2, alpha: float = 1e-3):
        self.pipe = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=degree, include_bias=False),
            Ridge(alpha=alpha))

    @staticmethod
    def _x(images):
        return np.log1p(np.maximum(channel_integrals(images), 0.0))

    def fit(self, images, medi):
        y = np.log1p(medi)
        self._lo, self._hi = float(y.min()), float(y.max())
        self.pipe.fit(self._x(images), y)
        return self

    def predict(self, images):
        return np.expm1(_clip_to_training_range(
            self.pipe.predict(self._x(images)), self._lo, self._hi))


class ImageFeatureMLP:
    """MLP on global + regional channel integrals."""

    def __init__(self, hidden=(256, 128), alpha: float = 1e-3,
                 max_iter: int = 600, seed: int = 0):
        self.pipe = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                         max_iter=max_iter, early_stopping=True,
                         n_iter_no_change=25, random_state=seed))

    def fit(self, images, medi):
        y = np.log1p(medi)
        self._lo, self._hi = float(y.min()), float(y.max())
        self.pipe.fit(image_features(images), y)
        return self

    def predict(self, images):
        return np.expm1(_clip_to_training_range(
            self.pipe.predict(image_features(images)), self._lo, self._hi))


class ScalarSurrogate:
    """Design parameters -> melanopic EDI, for use inside a CAD plug-in."""

    def __init__(self, hidden=(256, 256, 128), alpha: float = 1e-3,
                 max_iter: int = 800, seed: int = 0):
        self.pipe = make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha,
                         max_iter=max_iter, early_stopping=True,
                         n_iter_no_change=30, random_state=seed))

    @staticmethod
    def _x(features):
        f = np.asarray(features, float).copy()
        # angular inputs enter as sine/cosine so that +180 and -180 agree
        yaw, pitch = np.radians(f[:, 23]), np.radians(f[:, 24])
        az = np.radians(f[:, 11])
        extra = np.stack([np.sin(yaw), np.cos(yaw), np.sin(pitch), np.cos(pitch),
                          np.sin(az), np.cos(az)], axis=1)
        f[:, [13, 14]] = np.log1p(np.maximum(f[:, [13, 14]], 0.0))
        return np.concatenate([f, extra], axis=1)

    def fit(self, features, medi):
        y = np.log1p(medi)
        self._lo, self._hi = float(y.min()), float(y.max())
        self.pipe.fit(self._x(features), y)
        return self

    def predict(self, features):
        return np.expm1(_clip_to_training_range(
            self.pipe.predict(self._x(features)), self._lo, self._hi))


# --------------------------------------------------------------------------
# Optional PyTorch CNN
# --------------------------------------------------------------------------
TORCH_CNN_SOURCE = '''
import torch, torch.nn as nn

class SpecRoomCNN(nn.Module):
    """Fisheye HDR -> log melanopic EDI.

    Design notes that matter physically:
      * inputs are log1p-compressed, because eye-level radiance spans five
        decades and a linear-domain network spends all its capacity on the
        solar disc;
      * a fixed cosine-weight channel is concatenated to the input so the
        network does not have to learn the projection geometry;
      * the head predicts log melanopic EDI *and* log photopic illuminance;
        the auxiliary photopic task is easy and regularises the hard one;
      * a final scalar branch accepts the same design parameters used by the
        ScalarSurrogate, so the CNN can be run with or without them.
    """

    def __init__(self, in_channels=3, n_scalar=0, width=32):
        super().__init__()
        c = in_channels + 1  # + cosine weight map
        def block(i, o, s=2):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=s, padding=1),
                                 nn.GroupNorm(8, o), nn.SiLU())
        self.stem = nn.Sequential(block(c, width, 1), block(width, width))
        self.body = nn.Sequential(block(width, 2 * width),
                                  block(2 * width, 4 * width),
                                  block(4 * width, 4 * width))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.scalar = (nn.Sequential(nn.Linear(n_scalar, 64), nn.SiLU())
                       if n_scalar else None)
        head_in = 4 * width + (64 if n_scalar else 0)
        self.head = nn.Sequential(nn.Linear(head_in, 128), nn.SiLU(),
                                  nn.Linear(128, 2))

    def forward(self, img, cos_map, scalars=None):
        x = torch.log1p(img.clamp(min=0))
        x = torch.cat([x, cos_map.expand(x.shape[0], 1, -1, -1)], 1)
        x = self.pool(self.body(self.stem(x))).flatten(1)
        if self.scalar is not None and scalars is not None:
            x = torch.cat([x, self.scalar(scalars)], 1)
        return self.head(x)  # [:, 0] log mEDI, [:, 1] log Ev
'''


def write_torch_model(path: str = "specroomsim_cnn.py") -> str:
    """Emit the reference CNN as a standalone file (PyTorch not required here)."""
    with open(path, "w") as f:
        f.write(TORCH_CNN_SOURCE)
    return path


# --------------------------------------------------------------------------
# Evaluation helpers
# --------------------------------------------------------------------------
def metrics(y_true: np.ndarray, y_pred: np.ndarray,
            threshold: float = 250.0) -> dict[str, float]:
    """Error metrics, including the one that actually matters for practice.

    Absolute error in lux is dominated by the bright tail; relative error is
    dominated by the dark tail. Compliance agreement -- do predicted and true
    values fall on the same side of the 250 lx recommendation -- is the
    decision a designer actually makes, so it is reported alongside.
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.maximum(np.asarray(y_pred, float), 0.0)
    err = y_pred - y_true
    rel = err / np.maximum(y_true, 1.0)
    ss_res = float(np.sum((np.log1p(y_pred) - np.log1p(y_true)) ** 2))
    ss_tot = float(np.sum((np.log1p(y_true) - np.log1p(y_true).mean()) ** 2))
    return {
        "mae_lx": float(np.mean(np.abs(err))),
        "rmse_lx": float(np.sqrt(np.mean(err ** 2))),
        "median_abs_rel": float(np.median(np.abs(rel))),
        "p90_abs_rel": float(np.percentile(np.abs(rel), 90)),
        "bias_lx": float(np.mean(err)),
        "r2_log": 1.0 - ss_res / max(ss_tot, _EPS),
        "compliance_agreement": float(np.mean((y_pred >= threshold)
                                              == (y_true >= threshold))),
    }


def timed_predict(model, x, repeats: int = 3) -> tuple[np.ndarray, float]:
    """Return predictions and the per-sample inference time in milliseconds."""
    best = np.inf
    y = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        y = model.predict(x)
        best = min(best, time.perf_counter() - t0)
    return y, 1000.0 * best / max(len(y), 1)

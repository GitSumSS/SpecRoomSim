"""
Dataset generation for the surrogate-learning experiments.

Each record pairs an *observable* (a fisheye HDR camera image plus, optionally,
scalar design parameters) with a *label* (melanopic EDI, photopic vertical
illuminance, melanopic DER) computed from the same full-spectrum radiance
field. Splits are made by *scene*, never by view, so that no room appears in
both training and test -- view-level splitting would leak and is the most
common way this class of study reports optimistic numbers.
"""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from . import render as R
from . import scene as SC
from .photometry import SpectralGrid

FEATURE_NAMES = [
    "width", "depth", "height", "window_wall_fraction", "sill_height",
    "head_height", "visible_transmittance", "rho_wall", "rho_ceiling",
    "rho_floor", "solar_altitude", "solar_azimuth", "cloudiness",
    "diffuse_horizontal", "direct_normal", "ground_reflectance",
    "shade_position", "slat_angle", "dimming", "tunable_mix",
    "eye_x", "eye_y", "eye_z", "yaw", "pitch",
]


def scalar_features(room: SC.RoomSpec, sky: SC.SkyState, ctrl: SC.ControlState,
                    eye: np.ndarray, yaw: float, pitch: float) -> np.ndarray:
    """Design-parameter feature vector -- the input a surrogate would get in a
    CAD plug-in, where no image is available."""
    return np.array([
        room.width, room.depth, room.height, room.window_wall_fraction,
        room.sill_height, room.head_height, room.visible_transmittance,
        room.rho_wall, room.rho_ceiling, room.rho_floor,
        sky.solar_altitude, sky.solar_azimuth, sky.cloudiness,
        sky.diffuse_horizontal, sky.direct_normal, sky.ground_reflectance,
        ctrl.shade_position, ctrl.slat_angle, ctrl.dimming, ctrl.tunable_mix,
        eye[0], eye[1], eye[2], yaw, pitch,
    ], dtype=np.float32)


def generate(n_scenes: int = 200, views_per_scene: int = 8,
             resolution: int = 32, camera: str = "srgb",
             spectral_step: float = 10.0, seed: int = 0,
             progress: bool = False, return_spectra: bool = False) -> dict[str, np.ndarray]:
    """Generate a paired image/label dataset.

    Returns a dict of arrays:
        images   (N, C, res, res) float32, linear HDR camera response
        features (N, F) float32 scalar design parameters
        medi     (N,) float32 melanopic EDI [lx]          <- primary target
        ev       (N,) float32 photopic vertical illuminance [lx]
        der      (N,) float32 melanopic DER
        scene_id (N,) int32   group label for leak-free splitting
        sun      (N,) bool    solar disc inside the field of view
        tint     (N,) <U16    glazing tint (for stratified error analysis)
    """
    rng = np.random.default_rng(seed)
    grid = SpectralGrid(spectral_step)
    images, feats, medi, ev, der, sid, sun, tint = [], [], [], [], [], [], [], []
    spectra = []

    for s in range(n_scenes):
        room = SC.sample_room(rng)
        patches = SC.build_patches(room, grid)
        for _ in range(views_per_scene):
            sky = SC.sample_sky(rng)
            ctrl = SC.sample_control(rng)
            rad = SC.solve_radiosity(patches, room, sky, ctrl, grid)
            eye = np.array([rng.uniform(0.7, room.width - 0.7),
                            rng.uniform(0.7, room.depth - 0.7),
                            rng.uniform(1.05, 1.65)])
            yaw = float(rng.uniform(-180.0, 180.0))
            pitch = float(rng.uniform(-45.0, 30.0))
            out = R.render_view(patches, rad, room, sky, ctrl, grid,
                                eye, yaw, pitch, resolution=resolution,
                                camera=camera)
            images.append(out["image"])
            feats.append(scalar_features(room, sky, ctrl, eye, yaw, pitch))
            medi.append(out["mel_edi"])
            ev.append(out["e_v"])
            der.append(out["mel_der"])
            sid.append(s)
            sun.append(out["sun_visible"])
            tint.append(room.glazing_tint)
            if return_spectra:
                spectra.append(out["e_lambda"])
        if progress and (s + 1) % 20 == 0:
            print(f"  scene {s + 1}/{n_scenes}", flush=True)

    result = {
        "images": np.stack(images).astype(np.float32),
        "features": np.stack(feats).astype(np.float32),
        "medi": np.asarray(medi, np.float32),
        "ev": np.asarray(ev, np.float32),
        "der": np.asarray(der, np.float32),
        "scene_id": np.asarray(sid, np.int32),
        "sun": np.asarray(sun, bool),
        "tint": np.asarray(tint),
    }
    if return_spectra:
        result["e_lambda"] = np.stack(spectra).astype(np.float64)   # eye-plane spectral irradiance on the grid
        result["wavelengths"] = grid.wl.copy()
    return result


def group_split(scene_id: np.ndarray, fractions=(0.7, 0.15, 0.15),
                seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split indices by scene so that no room is shared across splits."""
    rng = np.random.default_rng(seed)
    scenes = np.unique(scene_id)
    rng.shuffle(scenes)
    n = len(scenes)
    n_tr = int(round(fractions[0] * n))
    n_va = int(round(fractions[1] * n))
    groups = (scenes[:n_tr], scenes[n_tr:n_tr + n_va], scenes[n_tr + n_va:])
    return tuple(np.where(np.isin(scene_id, g))[0] for g in groups)


def save(path: str, data: dict) -> None:
    np.savez_compressed(path, **data)


def load(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}

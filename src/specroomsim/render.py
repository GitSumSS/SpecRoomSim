"""
Gaze-resolved hemispherical rendering and eye-level metric extraction.

Given a solved radiosity field, this module produces, for an occupant at a
given eye position with a given head/gaze orientation:

  1. an equisolid-angle fisheye HDR image in camera RGB (the *observable*),
  2. the exact melanopic EDI and photopic vertical illuminance at the eye
     (the *label*), obtained by cosine-weighted integration of the full
     spectral radiance field over the same hemisphere,
  3. a retinally weighted variant in which the field of view is weighted by a
     user-supplied directional sensitivity function.

Why this matters for the research design
----------------------------------------
Because (1) and (2) are generated from the *same* radiance field, the learning
problem is exactly the scientific question: melanopic EDI is a spectral
integral, an RGB image is a three-channel projection of that same spectrum,
and the map from one to the other is many-to-one. Any error a network makes is
attributable to metameric ambiguity rather than to a mismatch between input
and target. This is what makes the failure analysis in Aim 1 interpretable.

That claim is load-bearing. Earlier revisions of this renderer added the
direct solar beam to the eye irradiance but never to the camera image, so on
views with the solar disc in the field of view the estimator was asked to
reconstruct a component its input did not contain. The beam is now deposited
into the angular radiance field before either output is taken, so the
invariant that makes the docstring true is enforced by
`test_luminance_map_integrates_to_vertical_illuminance`:

    E_v == sum_pixels cos(theta) * omega * L_pixel

holds to floating-point accuracy whether or not the sun is visible. Any
quantity computed from the field satisfies the same identity by linearity.
"""

from __future__ import annotations

import numpy as np

from . import scene as SC
from .photometry import SpectralGrid, K_M

# --------------------------------------------------------------------------
# Camera spectral sensitivities
# --------------------------------------------------------------------------
def camera_sensitivities(grid: SpectralGrid, kind: str = "srgb") -> np.ndarray:
    """(3, B) spectral sensitivities of the imaging device.

    'srgb'      : linear sRGB primaries derived from CIE 1931 CMFs -- the best
                  case, a colorimetrically characterised camera.
    'broad'     : heavily overlapping, low-selectivity filters typical of a
                  cheap CMOS sensor -- the realistic case for a ceiling camera.
    'rgb_plus'  : sRGB plus a narrowband 480 nm channel; the hardware
                  intervention proposed in Aim 1 (a four-channel sensor).
    """
    from . import spd as SPD
    xb, yb, zb = (np.interp(grid.wl, SPD.WAVELENGTHS, c) for c in SPD.xyz_cmfs())
    xyz = np.stack([xb, yb, zb])
    m = np.array([[3.2406, -1.5372, -0.4986],
                  [-0.9689, 1.8758, 0.0415],
                  [0.0557, -0.2040, 1.0570]])
    srgb = np.clip(m @ xyz, 0.0, None)
    if kind == "srgb":
        return srgb
    if kind == "broad":
        centers, widths = (600.0, 540.0, 465.0), (90.0, 85.0, 70.0)
        return np.stack([np.exp(-0.5 * ((grid.wl - c) / w) ** 2)
                         for c, w in zip(centers, widths)])
    if kind.startswith("rgb_plus"):
        # "rgb_plus" is the 480 nm / sigma 12 nm channel used in the study; the form
        # "rgb_plus:<centre_nm>:<sigma_nm>" varies it for the sensitivity analysis.
        centre, sigma = 480.0, 12.0
        if ":" in kind:
            _, c, w = kind.split(":")
            centre, sigma = float(c), float(w)
        extra = np.exp(-0.5 * ((grid.wl - centre) / sigma) ** 2)
        return np.vstack([srgb, extra[None, :]])
    raise ValueError(f"unknown camera kind {kind!r}")


# --------------------------------------------------------------------------
# View geometry
# --------------------------------------------------------------------------
def view_basis(yaw_deg: float, pitch_deg: float) -> np.ndarray:
    """Orthonormal (right, up, forward) basis for a head orientation.

    yaw is measured from the +y axis (looking into the room) toward +x;
    pitch is positive upward.
    """
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    fwd = np.array([np.sin(yaw) * np.cos(pitch), np.cos(yaw) * np.cos(pitch),
                    np.sin(pitch)])
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    nr = np.linalg.norm(right)
    right = np.array([1.0, 0.0, 0.0]) if nr < 1e-6 else right / nr
    up = np.cross(right, fwd)
    return np.stack([right, up, fwd])


def fisheye_directions(resolution: int, fov_deg: float = 180.0
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equisolid-angle fisheye sampling of a cone of half-angle fov/2.

    Returns (dirs_local, solid_angle, valid_mask), each on an
    (resolution, resolution) image grid flattened to (P,) / (P, 3).
    """
    half = np.radians(fov_deg) / 2.0
    lin = (np.arange(resolution) + 0.5) / resolution * 2.0 - 1.0
    u, v = np.meshgrid(lin, -lin, indexing="xy")
    r = np.hypot(u, v)
    valid = r <= 1.0
    theta = 2.0 * np.arcsin(np.clip(r * np.sin(half / 2.0), -1.0, 1.0))
    phi = np.arctan2(v, u)
    dirs = np.stack([np.sin(theta) * np.cos(phi),
                     np.sin(theta) * np.sin(phi),
                     np.cos(theta)], axis=-1)
    # Equisolid projection: each pixel subtends an equal solid angle.
    omega_total = 2.0 * np.pi * (1.0 - np.cos(half))
    omega = np.where(valid, omega_total / max(valid.sum(), 1), 0.0)
    return dirs.reshape(-1, 3), omega.ravel(), valid.ravel()


def trace_shoebox(origin: np.ndarray, dirs_world: np.ndarray,
                  room: SC.RoomSpec) -> tuple[np.ndarray, np.ndarray]:
    """Intersect rays with the interior of the shoebox.

    Returns (face_code, hit_point) for every direction. Analytic, so the whole
    image is traced in one vectorised expression.
    """
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([room.width, room.depth, room.height])
    with np.errstate(divide="ignore", invalid="ignore"):
        t_lo = (lo - origin) / dirs_world
        t_hi = (hi - origin) / dirs_world
    t_all = np.where(dirs_world > 0, t_hi, t_lo)
    t_all = np.where(np.abs(dirs_world) < 1e-9, np.inf, t_all)
    axis = np.argmin(t_all, axis=1)
    t = np.take_along_axis(t_all, axis[:, None], 1)[:, 0]
    hit = origin + t[:, None] * dirs_world
    pos_side = np.take_along_axis(dirs_world, axis[:, None], 1)[:, 0] > 0
    face = np.select(
        [(axis == 2) & (~pos_side), (axis == 2) & pos_side,
         (axis == 1) & (~pos_side), (axis == 1) & pos_side,
         (axis == 0) & (~pos_side), (axis == 0) & pos_side],
        [SC.FACE_FLOOR, SC.FACE_CEILING, SC.FACE_FRONT, SC.FACE_BACK,
         SC.FACE_LEFT, SC.FACE_RIGHT])
    return face, hit


def patch_lookup(face: np.ndarray, hit: np.ndarray, p: SC.Patches) -> np.ndarray:
    """Nearest-patch index for each ray hit, restricted to the correct face."""
    idx = np.zeros(len(face), dtype=np.int64)
    for code in range(6):
        sel = face == code
        if not sel.any():
            continue
        cand = np.where(p.face == code)[0]
        d = ((hit[sel][:, None, :] - p.centers[cand][None, :, :]) ** 2).sum(-1)
        idx[sel] = cand[np.argmin(d, axis=1)]
    return idx


# --------------------------------------------------------------------------
# The main entry point
# --------------------------------------------------------------------------
def render_view(p: SC.Patches, radiance: np.ndarray, room: SC.RoomSpec,
                sky: SC.SkyState, ctrl: SC.ControlState, grid: SpectralGrid,
                eye: np.ndarray, yaw: float, pitch: float,
                resolution: int = 64, fov_deg: float = 180.0,
                camera: str = "srgb",
                directional_weight: np.ndarray | None = None) -> dict:
    """Render one gaze-resolved view and compute its eye-level metrics.

    Returns a dict with keys:
        image        (C, res, res) HDR camera response, linear, unclipped
        luminance    (res, res) photopic luminance map [cd/m2]
        mel_edi      melanopic EDI at the eye [lx]
        e_v          photopic vertical illuminance at the eye [lx]
        mel_der      melanopic DER of the light arriving at the eye
        dgp          simplified daylight glare probability, DGPs
        dgp_contrast DGP with the contrast term, approximated position index
        sun_visible  whether the solar disc falls inside the field of view
    """
    dirs_local, omega, valid = fisheye_directions(resolution, fov_deg)
    basis = view_basis(yaw, pitch)
    dirs_world = dirs_local @ basis            # rows of basis are r, u, f

    face, hit = trace_shoebox(eye, dirs_world, room)
    idx = patch_lookup(face, hit, p)

    # geom_w is the pure geometric weight, cos(theta) * omega, and is what
    # relates a pixel radiance to its contribution to eye irradiance. cos_w
    # additionally carries the directional sensitivity hypothesis. Keeping the
    # two separate is what lets the solar disc be deposited into the field
    # once and picked up correctly by every downstream integral.
    geom_w = np.clip(dirs_local[:, 2], 0.0, None) * valid * omega
    cos_w = geom_w if directional_weight is None else geom_w * directional_weight

    # Solar disc seen directly through the aperture, deposited into the pixel
    # that contains it rather than added to the label alone.
    sun_visible = False
    beam_radiance: np.ndarray | None = None
    beam_pixel = -1
    s = SC.sun_direction(sky)
    if sky.solar_altitude > 0 and sky.direct_normal > 0:
        _, tau_beam = SC.shade_transmittance(ctrl, s)
        if tau_beam > 0 and s[1] < -1e-6:
            t = eye[1] / (-s[1])
            hp = eye + t * s
            half = 0.5 * room.window_wall_fraction * room.width
            through = (abs(hp[0] - 0.5 * room.width) <= half
                       and room.sill_height <= hp[2] <= room.head_height)
            cos_sun = float(basis[2] @ s)
            in_fov = cos_sun > np.cos(np.radians(fov_deg) / 2.0)
            if through and in_fov:
                sun_visible = True
                from . import spd as SPD
                glz = grid.resample(SPD.glazing_transmittance(
                    room.visible_transmittance, room.glazing_tint))
                am = 1.0 / max(np.sin(np.radians(max(sky.solar_altitude, 2.0))), 0.05)
                shape = grid.resample(SPD.direct_sun(am, sky.turbidity)) * glz
                ev = grid.illuminance(shape)
                if ev > 0:
                    # Spectral irradiance the disc delivers normal to itself.
                    beam = shape * (sky.direct_normal * tau_beam / ev)
                    beam_pixel, beam_radiance = _deposit_beam(
                        dirs_local, valid, geom_w, basis, s, beam, cos_sun)
                    if beam_radiance is None:
                        # Degenerate geometry: the disc sits on the horizon of
                        # the field of view where cos(theta) -> 0 and no finite
                        # pixel radiance reproduces it. Its contribution is
                        # cos_sun * beam -> 0, so dropping it is correct.
                        sun_visible = bool(cos_sun > 1e-9)

    # Per-pixel spectral radiance -> camera response, luminance, eye irradiance.
    # All three are taken from the same field, which is the whole point.
    sens = camera_sensitivities(grid, camera)
    dwl = grid.wl[1] - grid.wl[0]
    rgb_table = np.einsum("cb,nb->nc", sens, radiance) * dwl
    img_flat = rgb_table[idx] * valid[:, None]
    lum_flat = grid.luminance(radiance)[idx] * valid
    e_lambda = (cos_w[:, None] * radiance[idx]).sum(0)

    if beam_radiance is not None:
        img_flat[beam_pixel] += (sens @ beam_radiance) * dwl
        lum_flat[beam_pixel] += float(grid.luminance(beam_radiance))
        e_lambda = e_lambda + cos_w[beam_pixel] * beam_radiance

    img = img_flat.T.reshape(-1, resolution, resolution)
    lum = lum_flat.reshape(resolution, resolution)

    e_v = float(grid.illuminance(e_lambda))
    mel_edi = float(grid.melanopic_edi(e_lambda))
    dgp = dgp_simplified(e_v)

    return {
        "image": img.astype(np.float32),
        "luminance": lum.astype(np.float32),
        "mel_edi": mel_edi,
        "e_v": e_v,
        "mel_der": mel_edi / e_v if e_v > 1e-6 else 0.0,
        "dgp": dgp,
        "dgp_contrast": dgp_contrast(lum, e_v, resolution, fov_deg),
        "sun_visible": sun_visible,
        "sun_pixel": beam_pixel,
        "e_lambda": e_lambda,
    }


def _deposit_beam(dirs_local: np.ndarray, valid: np.ndarray, geom_w: np.ndarray,
                  basis: np.ndarray, sun_world: np.ndarray, beam: np.ndarray,
                  cos_sun: float) -> tuple[int, np.ndarray | None]:
    """Spectral radiance representing the solar disc, and the pixel to hold it.

    The disc subtends about 0.53 deg. A 32x32 equisolid fisheye over a 180 deg
    field has pixels of roughly 5.6 deg, so the disc is far smaller than a
    pixel and cannot be resolved. It is instead deposited as a sub-pixel energy
    term: the radiance assigned to the containing pixel is whatever reproduces
    the disc's irradiance contribution exactly,

        L = beam * cos_sun / (cos(theta_k) * omega_k)

    so that `geom_w[k] * L == beam * cos_sun`, the term the label previously
    received on its own. Two consequences are worth stating in the manuscript.

    First, the observable is radiometrically exact but not photographically
    plausible: one pixel carries a radiance roughly two orders of magnitude
    above its neighbours, where a real camera would bloom, clip, or smear the
    disc across a point-spread function. The noise experiment applies exposure
    and saturation on top of this, which is where that gap is modelled.

    Second, the directional weighting cancels. The pixel contributes
    `cos_w[k] * L`, and `cos_w[k] = geom_w[k] * w_k`, so the weighted
    contribution is `beam * cos_sun * w_k` -- the disc is weighted by the
    retinal sensitivity of the direction it actually occupies. The previous
    code applied the directional weight to the diffuse field only.
    """
    s_local = basis @ sun_world                  # world -> (right, up, forward)
    d2 = ((dirs_local - s_local) ** 2).sum(1)
    d2 = np.where(valid, d2, np.inf)
    k = int(np.argmin(d2))
    if not np.isfinite(d2[k]) or geom_w[k] <= 1e-12:
        return -1, None
    return k, beam * (max(cos_sun, 0.0) / geom_w[k])


def dgp_simplified(e_v: float) -> float:
    """Simplified daylight glare probability, DGPs (Wienold, 2007).

    DGPs = 6.22e-5 * E_v + 0.184. It is valid only when no high-luminance
    source (in practice, the solar disc or its specular reflection) lies in
    the field of view; `render_view` returns `sun_visible` so that the caller
    can detect exactly that case, and `dgp_contrast` supplies the contrast
    term when it applies. Reported values are clipped to [0, 1].
    """
    return float(np.clip(6.22e-5 * max(e_v, 0.0) + 0.184, 0.0, 1.0))


def dgp_contrast(luminance: np.ndarray, e_v: float, resolution: int,
                 fov_deg: float = 180.0, source_factor: float = 4.0,
                 position_index_decay: float = 1.6) -> float:
    """Full DGP including the contrast term (Wienold & Christoffersen, 2006).

    DGP = 5.87e-5 E_v + 0.0918 log10(1 + sum_i L_i^2 w_i / (E_v^1.87 P_i^2)) + 0.16

    Glare sources are pixels brighter than `source_factor` times the mean
    field luminance. The Guth position index is approximated by an
    exponential in eccentricity, P = exp(k * sigma). This is an
    approximation, not the tabulated Guth index: it preserves the monotone
    penalty on sources near the line of sight without claiming the accuracy
    of an evalglare run. It is used only as a controller penalty; reported
    glare results in the proposal are to be recomputed with evalglare.
    """
    dirs, omega, valid = fisheye_directions(resolution, fov_deg)
    lum = np.asarray(luminance, float).ravel()
    if e_v <= 1.0 or not valid.any():
        return 0.0
    mean_l = float(lum[valid].mean())
    src = valid & (lum > source_factor * max(mean_l, 1e-3))
    if not src.any():
        return dgp_simplified(e_v)
    sigma = np.arccos(np.clip(dirs[:, 2], -1.0, 1.0))
    p_index = np.exp(position_index_decay * sigma)
    term = np.sum(lum[src] ** 2 * omega[src] / (e_v ** 1.87 * p_index[src] ** 2))
    return float(np.clip(5.87e-5 * e_v + 0.0918 * np.log10(1.0 + term) + 0.16,
                         0.0, 1.0))


def cosine_reference_edi(p: SC.Patches, radiance: np.ndarray, room: SC.RoomSpec,
                         grid: SpectralGrid, eye: np.ndarray, yaw: float,
                         pitch: float, resolution: int = 128) -> float:
    """High-resolution reference melanopic EDI, for convergence testing.

    Diffuse field only: this takes no sky or control state and therefore cannot
    place the solar disc. It is a valid reference for angular convergence only
    on views where `render_view` reports `sun_visible is False`.
    """
    dirs_local, omega, valid = fisheye_directions(resolution, 180.0)
    basis = view_basis(yaw, pitch)
    face, hit = trace_shoebox(eye, dirs_local @ basis, room)
    idx = patch_lookup(face, hit, p)
    w = np.clip(dirs_local[:, 2], 0.0, None) * valid * omega
    return float(grid.melanopic_edi((w[:, None] * radiance[idx]).sum(0)))


def khademagha_weight(dirs_local: np.ndarray,
                      upper_gain: float = 1.4, lower_gain: float = 0.7
                      ) -> np.ndarray:
    """Illustrative directional sensitivity weighting of the field of view.

    Khademagha et al. (2016, 2018) argue that ipRGC-mediated responses are not
    uniform across the retina and that light from the *upper* field of view is
    disproportionately effective. No standardised weighting function exists.
    This function is therefore a *hypothesis carrier*, not a validated model:
    it lets the sensitivity of every downstream result to the directional
    assumption be quantified explicitly (Aim 3), which is the honest way to
    handle a parameter the field has not yet settled.
    """
    elevation = dirs_local[:, 1]                # +up in the local frame
    return np.where(elevation >= 0, upper_gain, lower_gain)

"""
Parametric architectural scene and full-spectrum radiosity solver.

Geometry is a shoebox room with one glazed facade, a shading device and a
ceiling array of tunable-white luminaires. The room is convex, so patch-to-
patch visibility is unobstructed and form factors have a closed-form
point-to-point approximation -- this is what makes the whole pipeline fast
enough to generate tens of thousands of labelled scenes without a ray tracer.

Coordinate system
-----------------
    x : room width      [0, W]
    y : room depth      [0, D], the glazed facade is the y = 0 wall
    z : height          [0, H]
    +y points into the room, away from the window.

Physical content
----------------
  * Every patch carries a *full spectral* radiosity, so the melanopic
    consequences of glazing tint, surface colour and lamp spectrum are
    propagated through inter-reflection rather than assumed.
  * The window is a Lambertian emitter fed by a sky/ground vertical
    irradiance; the direct solar beam is handled separately as a projected
    sunlit footprint plus a solar disc visible through the aperture.
  * Venetian blinds are modelled by a slat-angle-dependent direct-beam cutoff
    and a diffuse transmittance; roller shades by a scalar transmittance.

This is deliberately a *reduced-order* model. It is used as a controlled
simulation testbed for the estimator comparisons in the accompanying study;
its numerical checks do not establish physical accuracy in occupied buildings.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import spd as SPD
from .photometry import SpectralGrid


# --------------------------------------------------------------------------
# Parameter containers
# --------------------------------------------------------------------------
@dataclass
class RoomSpec:
    """Static architectural parameters of a space."""
    width: float = 6.0                 # m, x
    depth: float = 8.0                 # m, y
    height: float = 3.0                # m, z
    window_wall_fraction: float = 0.55  # glazed fraction of the facade
    sill_height: float = 0.9           # m
    head_height: float = 2.6           # m
    visible_transmittance: float = 0.62
    glazing_tint: str = "clear"
    rho_wall: float = 0.60
    rho_ceiling: float = 0.80
    rho_floor: float = 0.25
    wall_family: str = "neutral"
    ceiling_family: str = "neutral"
    floor_family: str = "warm"
    n_luminaire_rows: int = 3
    n_luminaire_cols: int = 2
    luminaire_flux: float = 4000.0     # lm per luminaire at full output
    patch_size: float = 0.6            # m, target patch edge length


@dataclass
class SkyState:
    """Time-varying exterior conditions."""
    solar_altitude: float = 45.0       # degrees above horizon
    solar_azimuth: float = 0.0         # degrees from facade normal (-y dir)
    cloudiness: float = 0.0            # 0 clear .. 1 overcast
    turbidity: float = 0.1
    diffuse_horizontal: float = 20000.0  # lx
    direct_normal: float = 60000.0     # lx
    ground_reflectance: float = 0.20


@dataclass
class ControlState:
    """The actions available to a controller."""
    shade_position: float = 0.0        # 0 open .. 1 fully deployed
    slat_angle: float = 0.0            # degrees, venetian blinds
    shade_type: str = "venetian"       # "venetian" | "roller" | "none"
    dimming: float = 0.0               # 0 .. 1
    tunable_mix: float = 0.5           # 0 warm .. 1 cool


@dataclass
class Patches:
    """Discretised surfaces of the room."""
    centers: np.ndarray                # (N, 3)
    normals: np.ndarray                # (N, 3)
    areas: np.ndarray                  # (N,)
    face: np.ndarray                   # (N,) int code, see FACE_*
    is_window: np.ndarray              # (N,) bool
    is_luminaire: np.ndarray           # (N,) bool
    reflectance: np.ndarray            # (N, B) spectral
    form_factors: np.ndarray = field(repr=False, default=None)  # (N, N)


FACE_FLOOR, FACE_CEILING, FACE_FRONT, FACE_BACK, FACE_LEFT, FACE_RIGHT = range(6)
FACE_NAMES = ["floor", "ceiling", "window_wall", "back_wall", "left_wall", "right_wall"]


# --------------------------------------------------------------------------
# Random scene sampling
# --------------------------------------------------------------------------
def sample_room(rng: np.random.Generator) -> RoomSpec:
    """Draw a room from the design space used for dataset generation."""
    return RoomSpec(
        width=float(rng.uniform(4.0, 9.0)),
        depth=float(rng.uniform(5.0, 11.0)),
        height=float(rng.uniform(2.7, 3.6)),
        window_wall_fraction=float(rng.uniform(0.20, 0.85)),
        sill_height=float(rng.uniform(0.4, 1.1)),
        head_height=float(rng.uniform(2.2, 2.9)),
        visible_transmittance=float(rng.uniform(0.30, 0.75)),
        glazing_tint=str(rng.choice(["clear", "lowe", "bronze",
                                     "electrochromic", "bluish"],
                                    p=[0.35, 0.30, 0.15, 0.10, 0.10])),
        rho_wall=float(rng.uniform(0.35, 0.80)),
        rho_ceiling=float(rng.uniform(0.60, 0.90)),
        rho_floor=float(rng.uniform(0.10, 0.45)),
        wall_family=str(rng.choice(["neutral", "warm", "cool", "green"],
                                   p=[0.5, 0.25, 0.15, 0.10])),
        ceiling_family="neutral",
        floor_family=str(rng.choice(["warm", "neutral", "cool"],
                                    p=[0.5, 0.3, 0.2])),
        n_luminaire_rows=int(rng.integers(2, 5)),
        n_luminaire_cols=int(rng.integers(1, 4)),
        luminaire_flux=float(rng.uniform(2500.0, 6000.0)),
    )


def sample_sky(rng: np.random.Generator) -> SkyState:
    """Draw exterior conditions spanning clear, intermediate and overcast."""
    alt = float(rng.uniform(3.0, 75.0))
    cloud = float(rng.beta(1.2, 1.2))
    # Rough clear-sky magnitudes, scaled down with cloud cover.
    dni = max(0.0, 95000.0 * np.sin(np.radians(alt)) ** 0.4 * (1.0 - cloud) ** 2.2)
    dhi = 3000.0 + 42000.0 * np.sin(np.radians(alt)) ** 0.6 * (0.25 + 0.75 * cloud)
    return SkyState(
        solar_altitude=alt,
        solar_azimuth=float(rng.uniform(-85.0, 85.0)),
        cloudiness=cloud,
        turbidity=float(rng.uniform(0.05, 0.35)),
        diffuse_horizontal=float(dhi * rng.uniform(0.85, 1.15)),
        direct_normal=float(dni * rng.uniform(0.85, 1.15)),
        ground_reflectance=float(rng.uniform(0.10, 0.35)),
    )


def sample_control(rng: np.random.Generator) -> ControlState:
    return ControlState(
        shade_position=float(rng.uniform(0.0, 1.0)),
        slat_angle=float(rng.uniform(-75.0, 75.0)),
        shade_type=str(rng.choice(["venetian", "roller", "none"], p=[0.5, 0.3, 0.2])),
        dimming=float(rng.uniform(0.0, 1.0)),
        tunable_mix=float(rng.uniform(0.0, 1.0)),
    )


# --------------------------------------------------------------------------
# Discretisation
# --------------------------------------------------------------------------
def _grid_1d(length: float, target: float) -> tuple[np.ndarray, float]:
    n = max(2, min(12, int(round(length / target))))
    edges = np.linspace(0.0, length, n + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, length / n


def build_patches(room: RoomSpec, grid: SpectralGrid) -> Patches:
    """Discretise the six room surfaces and assign spectral reflectances."""
    W, D, H = room.width, room.depth, room.height
    xs, dx = _grid_1d(W, room.patch_size)
    ys, dy = _grid_1d(D, room.patch_size)
    zs, dz = _grid_1d(H, room.patch_size)

    centers, normals, areas, faces = [], [], [], []

    def add(cs, n, a, code):
        centers.append(cs)
        normals.append(np.tile(np.asarray(n, float), (len(cs), 1)))
        areas.append(np.full(len(cs), a))
        faces.append(np.full(len(cs), code))

    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    add(np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], 1),
        (0, 0, 1), dx * dy, FACE_FLOOR)
    add(np.stack([gx.ravel(), gy.ravel(), np.full(gx.size, H)], 1),
        (0, 0, -1), dx * dy, FACE_CEILING)

    gx2, gz = np.meshgrid(xs, zs, indexing="ij")
    add(np.stack([gx2.ravel(), np.zeros(gx2.size), gz.ravel()], 1),
        (0, 1, 0), dx * dz, FACE_FRONT)
    add(np.stack([gx2.ravel(), np.full(gx2.size, D), gz.ravel()], 1),
        (0, -1, 0), dx * dz, FACE_BACK)

    gy2, gz2 = np.meshgrid(ys, zs, indexing="ij")
    add(np.stack([np.zeros(gy2.size), gy2.ravel(), gz2.ravel()], 1),
        (1, 0, 0), dy * dz, FACE_LEFT)
    add(np.stack([np.full(gy2.size, W), gy2.ravel(), gz2.ravel()], 1),
        (-1, 0, 0), dy * dz, FACE_RIGHT)

    centers = np.concatenate(centers)
    normals = np.concatenate(normals)
    areas = np.concatenate(areas)
    faces = np.concatenate(faces)

    # Window aperture on the y = 0 wall
    half = 0.5 * room.window_wall_fraction * W
    is_window = ((faces == FACE_FRONT)
                 & (np.abs(centers[:, 0] - 0.5 * W) <= half)
                 & (centers[:, 2] >= room.sill_height)
                 & (centers[:, 2] <= room.head_height))

    # Luminaires occupy a subset of ceiling patches
    is_lum = np.zeros(len(centers), bool)
    ceil_idx = np.where(faces == FACE_CEILING)[0]
    if len(ceil_idx):
        tx = np.linspace(W / (room.n_luminaire_cols + 1), W, room.n_luminaire_cols,
                         endpoint=False)
        ty = np.linspace(D / (room.n_luminaire_rows + 1), D, room.n_luminaire_rows,
                         endpoint=False)
        for px in tx:
            for py in ty:
                d2 = ((centers[ceil_idx, 0] - px) ** 2
                      + (centers[ceil_idx, 1] - py) ** 2)
                is_lum[ceil_idx[np.argmin(d2)]] = True

    # Spectral reflectances
    B = grid.wl.size
    rho = np.zeros((len(centers), B))
    wall_rho = grid.resample(SPD.spectral_reflectance(room.rho_wall, room.wall_family))
    ceil_rho = grid.resample(SPD.spectral_reflectance(room.rho_ceiling, room.ceiling_family))
    floor_rho = grid.resample(SPD.spectral_reflectance(room.rho_floor, room.floor_family))
    rho[faces == FACE_FLOOR] = floor_rho
    rho[faces == FACE_CEILING] = ceil_rho
    for f in (FACE_FRONT, FACE_BACK, FACE_LEFT, FACE_RIGHT):
        rho[faces == f] = wall_rho
    rho[is_window] = 0.08 * np.ones(B)          # interior reflection off glass
    rho[is_lum] = 0.55 * np.ones(B)             # luminaire lens

    p = Patches(centers, normals, areas, faces, is_window, is_lum, rho)
    p.form_factors = compute_form_factors(p)
    return p


def compute_form_factors(p: Patches) -> np.ndarray:
    """Point-to-point form factors for a convex enclosure.

    F_ij ~ cos(theta_i) cos(theta_j) A_j / (pi r^2), zeroed for back-facing or
    coplanar pairs and row-normalised so that sum_j F_ij = 1 (closure).
    """
    c, n, a = p.centers, p.normals, p.areas
    d = c[None, :, :] - c[:, None, :]
    r2 = np.sum(d * d, axis=-1)
    np.fill_diagonal(r2, np.inf)
    r = np.sqrt(r2)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = d / r[..., None]
    ci = np.einsum("ijk,ik->ij", u, n)
    cj = np.einsum("ijk,jk->ij", -u, n)
    f = np.clip(ci, 0, None) * np.clip(cj, 0, None) * a[None, :] / (np.pi * r2)
    np.fill_diagonal(f, 0.0)
    rowsum = f.sum(1, keepdims=True)
    return np.where(rowsum > 1e-9, f / np.maximum(rowsum, 1e-9), 0.0)


# --------------------------------------------------------------------------
# Sources
# --------------------------------------------------------------------------
def sun_direction(sky: SkyState) -> np.ndarray:
    """Unit vector pointing from the room toward the sun (exterior is -y)."""
    alt = np.radians(sky.solar_altitude)
    az = np.radians(sky.solar_azimuth)
    return np.array([np.sin(az) * np.cos(alt), -np.cos(az) * np.cos(alt), np.sin(alt)])


def shade_transmittance(ctrl: ControlState, sun_dir: np.ndarray) -> tuple[float, float]:
    """Return (diffuse, direct-beam) transmittance of the shading layer."""
    if ctrl.shade_type == "none" or ctrl.shade_position <= 0.0:
        return 1.0, 1.0
    cover = float(np.clip(ctrl.shade_position, 0.0, 1.0))
    if ctrl.shade_type == "roller":
        tau = 0.12
        return 1.0 - cover * (1.0 - tau), 1.0 - cover * (1.0 - 0.02)
    # Venetian: profile angle vs slat angle determines beam cutoff
    horiz = np.hypot(sun_dir[0], sun_dir[1])
    profile = np.degrees(np.arctan2(sun_dir[2], max(horiz, 1e-6)))
    closed = np.clip((abs(profile + ctrl.slat_angle) - 15.0) / 45.0, 0.0, 1.0)
    tau_beam = 1.0 - cover * closed
    tau_diff = 1.0 - cover * (0.55 + 0.35 * abs(ctrl.slat_angle) / 90.0)
    return float(np.clip(tau_diff, 0.02, 1.0)), float(np.clip(tau_beam, 0.0, 1.0))


def window_radiance(room: RoomSpec, sky: SkyState, ctrl: ControlState,
                    grid: SpectralGrid) -> np.ndarray:
    """Spectral radiance leaving the interior face of the glazing [W/(m2 sr nm)]."""
    tau_diff, _ = shade_transmittance(ctrl, sun_direction(sky))
    glz = grid.resample(SPD.glazing_transmittance(room.visible_transmittance,
                                                 room.glazing_tint))
    air_mass = 1.0 / max(np.sin(np.radians(max(sky.solar_altitude, 2.0))), 0.05)
    sky_shape = grid.resample(SPD.sky_diffuse(air_mass, sky.turbidity, sky.cloudiness))
    ground_shape = grid.resample(
        SPD.spectral_reflectance(sky.ground_reflectance, "warm")) * sky_shape

    # Vertical exterior illuminance: half sky dome + half ground-reflected
    e_sky = 0.5 * sky.diffuse_horizontal
    e_gnd = 0.5 * sky.ground_reflectance * (
        sky.diffuse_horizontal
        + sky.direct_normal * max(np.sin(np.radians(sky.solar_altitude)), 0.0))

    def scale_to_lux(shape, lux):
        ev = grid.illuminance(shape)
        return shape * (lux / ev) if ev > 0 else shape * 0.0

    e_lambda = scale_to_lux(sky_shape, e_sky) + scale_to_lux(ground_shape, e_gnd)
    return e_lambda * glz * tau_diff / np.pi


def luminaire_radiance(room: RoomSpec, ctrl: ControlState,
                       grid: SpectralGrid, n_lum: int) -> np.ndarray:
    """Spectral radiance of one luminaire lens [W/(m2 sr nm)]."""
    if ctrl.dimming <= 0.0 or n_lum == 0:
        return np.zeros(grid.wl.size)
    shape = grid.resample(SPD.tunable_white(ctrl.tunable_mix))
    lm_per_w = grid.illuminance(shape)          # lm/W for unit spectral scale
    flux = room.luminaire_flux * ctrl.dimming   # lm per luminaire
    radiant = shape * (flux / lm_per_w) if lm_per_w > 0 else shape * 0.0
    area = 0.6 * 0.6                             # nominal luminous opening
    return radiant / (np.pi * area)


def sunlit_patches(p: Patches, room: RoomSpec, sky: SkyState,
                   ctrl: ControlState) -> np.ndarray:
    """Boolean mask of patches reached by the unobstructed solar beam."""
    s = sun_direction(sky)
    if sky.solar_altitude <= 0 or sky.direct_normal <= 0:
        return np.zeros(len(p.centers), bool)
    _, tau_beam = shade_transmittance(ctrl, s)
    if tau_beam <= 0.0:
        return np.zeros(len(p.centers), bool)
    if s[1] >= -1e-6:                            # sun behind the facade
        return np.zeros(len(p.centers), bool)
    t = p.centers[:, 1] / (-s[1])                # travel to the y = 0 plane
    hit = p.centers + t[:, None] * s
    half = 0.5 * room.window_wall_fraction * room.width
    inside = ((np.abs(hit[:, 0] - 0.5 * room.width) <= half)
              & (hit[:, 2] >= room.sill_height)
              & (hit[:, 2] <= room.head_height))
    facing = (p.normals @ s) > 0.05
    return inside & facing & (t > 0.05) & (~p.is_window)


# --------------------------------------------------------------------------
# Radiosity
# --------------------------------------------------------------------------
def solve_radiosity(p: Patches, room: RoomSpec, sky: SkyState, ctrl: ControlState,
                    grid: SpectralGrid, n_bounces: int = 6) -> np.ndarray:
    """Return per-patch outgoing spectral radiance [W/(m2 sr nm)], shape (N, B)."""
    n, B = len(p.centers), grid.wl.size
    emitted = np.zeros((n, B))

    emitted[p.is_window] = window_radiance(room, sky, ctrl, grid)
    n_lum = int(p.is_luminaire.sum())
    emitted[p.is_luminaire] += luminaire_radiance(room, ctrl, grid, n_lum)

    # Direct solar beam deposited on interior surfaces
    lit = sunlit_patches(p, room, sky, ctrl)
    if lit.any():
        s = sun_direction(sky)
        _, tau_beam = shade_transmittance(ctrl, s)
        glz = grid.resample(SPD.glazing_transmittance(room.visible_transmittance,
                                                      room.glazing_tint))
        air_mass = 1.0 / max(np.sin(np.radians(max(sky.solar_altitude, 2.0))), 0.05)
        beam_shape = grid.resample(SPD.direct_sun(air_mass, sky.turbidity)) * glz
        ev = grid.illuminance(beam_shape)
        beam = beam_shape * (sky.direct_normal * tau_beam / ev) if ev > 0 else beam_shape
        cos_inc = np.clip(p.normals[lit] @ s, 0.0, 1.0)
        # Lambertian re-emission of the absorbed beam
        emitted[lit] += (cos_inc[:, None] * beam[None, :] * p.reflectance[lit]) / np.pi

    radiance = emitted.copy()
    incident = np.zeros((n, B))
    for _ in range(n_bounces):
        incident = p.form_factors @ radiance
        radiance = emitted + p.reflectance * incident
    return radiance

"""SpecRoomSim: reproducible imaging-based melanopic EDI estimation experiments.

The package deliberately has no metrological calibration side effects at import.
CIE constants are defined explicitly in :mod:`specroomsim.photometry` and are not
silently re-fitted to the synthetic D65 implementation.
"""
from __future__ import annotations

__version__ = "0.3.0"

from . import photometry, spd  # noqa: E402

__all__ = [
    "photometry", "spd", "scene", "render", "occupant", "dataset", "models",
    "circadian", "env", "agents", "cnn_torch",
]

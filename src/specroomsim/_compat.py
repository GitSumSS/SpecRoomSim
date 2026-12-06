"""Small compatibility shims.

NumPy 2.0 renamed ``np.trapz`` to ``np.trapezoid`` and removed the old name.
Importing ``np.trapezoid`` therefore fails on NumPy 1.x, and importing
``np.trapz`` fails on 2.x. Every spectral integral in this package runs
through the name resolved here, so the code works on both and the declared
``numpy>=1.24`` dependency stays honest.
"""
from __future__ import annotations

try:                                    # NumPy >= 2.0
    from numpy import trapezoid
except ImportError:                     # NumPy 1.x
    from numpy import trapz as trapezoid

__all__ = ["trapezoid"]

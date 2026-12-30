"""Special-relativistic calculations."""

from __future__ import annotations
import math
from .constants import C


def lorentz_factor(speed_m_s: float) -> float:
    """Return gamma for a speed strictly below c."""
    if not math.isfinite(speed_m_s):
        raise ValueError("Speed must be finite.")
    if abs(speed_m_s) >= C:
        raise ValueError("A massive spacecraft must have |v| < c.")
    beta = speed_m_s / C
    return 1.0 / math.sqrt(1.0 - beta * beta)


def proper_time_constant_velocity(coordinate_time_s: float, speed_m_s: float) -> float:
    """Proper time elapsed aboard a craft at constant inertial-frame speed."""
    if coordinate_time_s < 0 or not math.isfinite(coordinate_time_s):
        raise ValueError("Coordinate time must be finite and non-negative.")
    return coordinate_time_s / lorentz_factor(speed_m_s)


def coordinate_time_constant_velocity(proper_time_s: float, speed_m_s: float) -> float:
    """Coordinate-frame time elapsed when onboard proper time is known."""
    if proper_time_s < 0 or not math.isfinite(proper_time_s):
        raise ValueError("Proper time must be finite and non-negative.")
    return proper_time_s * lorentz_factor(speed_m_s)

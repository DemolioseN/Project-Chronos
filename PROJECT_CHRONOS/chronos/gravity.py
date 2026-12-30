"""Schwarzschild exterior clock-rate calculations."""

from __future__ import annotations
import math
from .constants import C, G


def newtonian_escape_velocity_m_s(mass_kg: float, radius_m: float) -> float:
    """Return the Newtonian escape speed from radius_m around mass_kg."""
    horizon_radius_m = schwarzschild_radius(mass_kg)
    if radius_m <= 0 or not math.isfinite(radius_m):
        raise ValueError("Radius must be finite and positive.")
    if radius_m <= horizon_radius_m:
        raise ValueError("Radius must be outside the Schwarzschild radius.")
    return math.sqrt(2.0 * G * mass_kg / radius_m)


def newtonian_circular_orbit_speed_m_s(mass_kg: float, radius_m: float) -> float:
    """Return the Newtonian tangential speed for a circular orbit."""
    horizon_radius_m = schwarzschild_radius(mass_kg)
    if radius_m <= horizon_radius_m or not math.isfinite(radius_m):
        raise ValueError("Orbit radius must be finite and outside the horizon.")
    return math.sqrt(G * mass_kg / radius_m)


def schwarzschild_radius(mass_kg: float) -> float:
    if mass_kg <= 0 or not math.isfinite(mass_kg):
        raise ValueError("Mass must be finite and positive.")
    return 2.0 * G * mass_kg / (C * C)


def stationary_clock_rate(mass_kg: float, radius_m: float) -> float:
    """
    Return d(proper time)/d(coordinate time) for a stationary clock
    outside a spherical, nonrotating mass in Schwarzschild spacetime.
    """
    rs = schwarzschild_radius(mass_kg)
    if radius_m <= rs:
        raise ValueError("Radius must be outside the Schwarzschild radius.")
    return math.sqrt(1.0 - rs / radius_m)


def radial_moving_clock_rate(
    mass_kg: float, radius_m: float, dr_dt_m_s: float
) -> float:
    """
    Return d(tau)/dt for radial motion in Schwarzschild coordinates.

    Formula:
      sqrt(1 - rs/r - (dr/dt)^2 / (c^2 * (1-rs/r)))
    """
    rs = schwarzschild_radius(mass_kg)
    if radius_m <= rs:
        raise ValueError("Radius must be outside the Schwarzschild radius.")
    if not math.isfinite(dr_dt_m_s):
        raise ValueError("Radial coordinate velocity must be finite.")
    f = 1.0 - rs / radius_m
    radicand = f - (dr_dt_m_s * dr_dt_m_s) / (C * C * f)
    if radicand < 0:
        raise ValueError(
            "This coordinate velocity is not timelike at this radius."
        )
    return math.sqrt(radicand)


def orbital_moving_clock_rate(
    mass_kg: float,
    radius_m: float,
    radial_velocity_m_s: float,
    tangential_velocity_m_s: float,
) -> float:
    """Return dτ/dt for equatorial motion in Schwarzschild coordinates."""
    rs = schwarzschild_radius(mass_kg)
    if not math.isfinite(radius_m) or radius_m <= rs:
        raise ValueError("Radius must be outside the Schwarzschild radius.")
    if not math.isfinite(radial_velocity_m_s) or not math.isfinite(
        tangential_velocity_m_s
    ):
        raise ValueError("Velocity components must be finite.")
    f = 1.0 - rs / radius_m
    radicand = (
        f
        - radial_velocity_m_s**2 / (C * C * f)
        - tangential_velocity_m_s**2 / (C * C)
    )
    if radicand < 0:
        raise ValueError("This coordinate velocity is not timelike at this radius.")
    return math.sqrt(radicand)

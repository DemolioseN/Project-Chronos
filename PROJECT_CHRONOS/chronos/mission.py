"""Radial/orbital mission integration, clock accumulation, and result export."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .constants import C, G, STANDARD_GRAVITY
from .gravity import (
    newtonian_circular_orbit_speed_m_s,
    orbital_moving_clock_rate,
    radial_moving_clock_rate,
)

Number = Union[float, int]
State = Tuple[float, float, float]
OrbitState = Tuple[float, float, float, float, float]


@dataclass
class MissionConfig:
    central_mass_kg: float
    start_radius_m: float
    dry_mass_kg: float = 2_000.0
    fuel_mass_kg: float = 8_000.0
    thrust_n: float = 100_000.0
    specific_impulse_s: float = 300.0
    duration_s: float = 6 * 3600.0
    steps: int = 1_200
    target_radius_m: Optional[float] = None
    thrust_direction: str = "outward"
    initial_radial_velocity_m_s: float = 0.0
    minimum_radius_m: Optional[float] = None


@dataclass
class OrbitMissionConfig:
    central_mass_kg: float
    body_radius_m: float
    initial_altitude_m: float = 400_000.0
    dry_mass_kg: float = 2_000.0
    fuel_mass_kg: float = 8_000.0
    thrust_n: float = 100_000.0
    specific_impulse_s: float = 300.0
    duration_s: float = 6 * 3600.0
    steps: int = 2_400
    destination_altitude_m: float = 1_000_000.0
    thrust_direction: str = "prograde"


@dataclass
class HohmannTransferConfig:
    central_mass_kg: float
    body_radius_m: float
    initial_altitude_m: float = 400_000.0
    destination_altitude_m: float = 1_000_000.0
    dry_mass_kg: float = 2_000.0
    fuel_mass_kg: float = 8_000.0
    specific_impulse_s: float = 300.0
    steps: int = 1_200


@dataclass
class HohmannTransferPlan:
    initial_radius_m: float
    destination_radius_m: float
    transfer_semi_major_axis_m: float
    initial_circular_speed_m_s: float
    departure_transfer_speed_m_s: float
    departure_delta_v_m_s: float
    arrival_transfer_speed_m_s: float
    destination_circular_speed_m_s: float
    arrival_delta_v_m_s: float
    total_delta_v_m_s: float
    transfer_time_s: float


@dataclass
class MissionResult:
    coordinate_time_s: np.ndarray
    radius_m: np.ndarray
    radial_coordinate_velocity_m_s: np.ndarray
    proper_time_s: np.ndarray
    clock_rate: np.ndarray
    acceleration_m_s2: Optional[np.ndarray] = None
    mass_kg: Optional[np.ndarray] = None
    fuel_remaining_kg: Optional[np.ndarray] = None
    thrust_n: Optional[np.ndarray] = None
    altitude_m: Optional[np.ndarray] = None
    target_radius_m: Optional[float] = None
    destination_reached: bool = False
    termination_reason: str = "duration elapsed"
    config: Optional[
        Union[MissionConfig, OrbitMissionConfig, HohmannTransferConfig]
    ] = None
    position_x_m: Optional[np.ndarray] = None
    position_y_m: Optional[np.ndarray] = None
    velocity_x_m_s: Optional[np.ndarray] = None
    velocity_y_m_s: Optional[np.ndarray] = None
    maneuver_delta_v_m_s: Optional[np.ndarray] = None
    transfer_plan: Optional[HohmannTransferPlan] = None


def _validate_config(config: MissionConfig) -> None:
    finite_values = (
        config.central_mass_kg,
        config.start_radius_m,
        config.dry_mass_kg,
        config.fuel_mass_kg,
        config.thrust_n,
        config.specific_impulse_s,
        config.duration_s,
        config.initial_radial_velocity_m_s,
    )
    if not all(math.isfinite(value) for value in finite_values):
        raise ValueError("Mission parameters must be finite.")
    if config.central_mass_kg <= 0:
        raise ValueError("Central mass must be positive.")
    if config.dry_mass_kg <= 0 or config.fuel_mass_kg < 0:
        raise ValueError("Dry mass must be positive and fuel mass non-negative.")
    if config.thrust_n < 0 or config.specific_impulse_s <= 0:
        raise ValueError("Thrust must be non-negative and specific impulse positive.")
    if (
        config.duration_s <= 0
        or not isinstance(config.steps, int)
        or config.steps < 2
    ):
        raise ValueError("Duration must be positive and steps must be >= 2.")
    if config.thrust_direction not in ("outward", "inward"):
        raise ValueError("Thrust direction must be 'outward' or 'inward'.")

    horizon_radius_m = 2.0 * G * config.central_mass_kg / (C * C)
    if config.start_radius_m <= horizon_radius_m:
        raise ValueError("Starting radius must be outside the Schwarzschild radius.")
    if config.target_radius_m is not None:
        if not math.isfinite(config.target_radius_m):
            raise ValueError("Target radius must be finite.")
        if config.target_radius_m <= horizon_radius_m:
            raise ValueError("Target radius must be outside the Schwarzschild radius.")
    if config.minimum_radius_m is not None:
        if not math.isfinite(config.minimum_radius_m):
            raise ValueError("Minimum radius must be finite.")
        if config.minimum_radius_m <= horizon_radius_m:
            raise ValueError("Minimum radius must be outside the Schwarzschild radius.")
        if config.start_radius_m < config.minimum_radius_m:
            raise ValueError("Starting radius cannot be below the minimum radius.")
        if (
            config.target_radius_m is not None
            and config.target_radius_m < config.minimum_radius_m
        ):
            raise ValueError("Target radius cannot be below the minimum radius.")


def _interpolate_state(start: State, end: State, fraction: float) -> State:
    return (
        start[0] + fraction * (end[0] - start[0]),
        start[1] + fraction * (end[1] - start[1]),
        start[2] + fraction * (end[2] - start[2]),
    )


def _interpolate_orbit_state(
    start: OrbitState, end: OrbitState, fraction: float
) -> OrbitState:
    return (
        start[0] + fraction * (end[0] - start[0]),
        start[1] + fraction * (end[1] - start[1]),
        start[2] + fraction * (end[2] - start[2]),
        start[3] + fraction * (end[3] - start[3]),
        start[4] + fraction * (end[4] - start[4]),
    )


def _radius_crossing_fraction(
    start: OrbitState, end: OrbitState, target_radius_m: float
) -> float:
    """Find the linearly interpolated state fraction on a target-radius circle."""
    start_radius_m = math.hypot(start[0], start[1])
    end_radius_m = math.hypot(end[0], end[1])
    increasing = end_radius_m > start_radius_m
    lower = 0.0
    upper = 1.0
    for _ in range(50):
        fraction = 0.5 * (lower + upper)
        x_m = start[0] + fraction * (end[0] - start[0])
        y_m = start[1] + fraction * (end[1] - start[1])
        radius_m = math.hypot(x_m, y_m)
        if (radius_m < target_radius_m) == increasing:
            lower = fraction
        else:
            upper = fraction
    return 0.5 * (lower + upper)


def _validate_orbit_config(config: OrbitMissionConfig) -> None:
    finite_values = (
        config.central_mass_kg,
        config.body_radius_m,
        config.initial_altitude_m,
        config.dry_mass_kg,
        config.fuel_mass_kg,
        config.thrust_n,
        config.specific_impulse_s,
        config.duration_s,
        config.destination_altitude_m,
    )
    if not all(math.isfinite(value) for value in finite_values):
        raise ValueError("Orbital mission parameters must be finite.")
    if config.central_mass_kg <= 0:
        raise ValueError("Central mass must be positive.")
    horizon_radius_m = 2.0 * G * config.central_mass_kg / (C * C)
    if config.body_radius_m <= horizon_radius_m:
        raise ValueError("Body radius must be outside the Schwarzschild radius.")
    if config.initial_altitude_m < 0 or config.destination_altitude_m < 0:
        raise ValueError("Initial and destination altitudes must be non-negative.")
    if config.dry_mass_kg <= 0 or config.fuel_mass_kg < 0:
        raise ValueError("Dry mass must be positive and fuel mass non-negative.")
    if config.thrust_n < 0 or config.specific_impulse_s <= 0:
        raise ValueError("Thrust must be non-negative and specific impulse positive.")
    if (
        config.duration_s <= 0
        or not isinstance(config.steps, int)
        or config.steps < 2
    ):
        raise ValueError("Duration must be positive and steps must be >= 2.")
    if config.thrust_direction not in (
        "prograde",
        "retrograde",
        "radial_outward",
        "radial_inward",
    ):
        raise ValueError(
            "Thrust direction must be prograde, retrograde, radial_outward, "
            "or radial_inward."
        )


def plan_hohmann_transfer(
    central_mass_kg: float,
    initial_radius_m: float,
    destination_radius_m: float,
) -> HohmannTransferPlan:
    """Return the two-impulse Hohmann transfer between circular orbit radii."""
    values = (central_mass_kg, initial_radius_m, destination_radius_m)
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Mass and orbital radii must be finite.")
    if central_mass_kg <= 0:
        raise ValueError("Central mass must be positive.")
    horizon_radius_m = 2.0 * G * central_mass_kg / (C * C)
    if initial_radius_m <= horizon_radius_m or destination_radius_m <= horizon_radius_m:
        raise ValueError("Both orbit radii must be outside the Schwarzschild radius.")
    if initial_radius_m == destination_radius_m:
        raise ValueError("Initial and destination orbit radii must differ.")

    mu = G * central_mass_kg
    transfer_axis_m = 0.5 * (initial_radius_m + destination_radius_m)
    initial_circular_speed_m_s = math.sqrt(mu / initial_radius_m)
    departure_transfer_speed_m_s = math.sqrt(
        mu * (2.0 / initial_radius_m - 1.0 / transfer_axis_m)
    )
    arrival_transfer_speed_m_s = math.sqrt(
        mu * (2.0 / destination_radius_m - 1.0 / transfer_axis_m)
    )
    destination_circular_speed_m_s = math.sqrt(mu / destination_radius_m)
    departure_delta_v_m_s = (
        departure_transfer_speed_m_s - initial_circular_speed_m_s
    )
    arrival_delta_v_m_s = (
        destination_circular_speed_m_s - arrival_transfer_speed_m_s
    )
    transfer_time_s = math.pi * math.sqrt(transfer_axis_m**3 / mu)
    return HohmannTransferPlan(
        initial_radius_m=initial_radius_m,
        destination_radius_m=destination_radius_m,
        transfer_semi_major_axis_m=transfer_axis_m,
        initial_circular_speed_m_s=initial_circular_speed_m_s,
        departure_transfer_speed_m_s=departure_transfer_speed_m_s,
        departure_delta_v_m_s=departure_delta_v_m_s,
        arrival_transfer_speed_m_s=arrival_transfer_speed_m_s,
        destination_circular_speed_m_s=destination_circular_speed_m_s,
        arrival_delta_v_m_s=arrival_delta_v_m_s,
        total_delta_v_m_s=abs(departure_delta_v_m_s) + abs(arrival_delta_v_m_s),
        transfer_time_s=transfer_time_s,
    )


def run_hohmann_transfer(config: HohmannTransferConfig) -> MissionResult:
    """Simulate an ideal two-impulse transfer between circular orbits.

    Impulses are instantaneous. Coast motion uses Newtonian two-body gravity;
    proper time uses the Schwarzschild clock rate along the coast trajectory.
    """
    numeric_values = (
        config.central_mass_kg,
        config.body_radius_m,
        config.initial_altitude_m,
        config.destination_altitude_m,
        config.dry_mass_kg,
        config.fuel_mass_kg,
        config.specific_impulse_s,
    )
    if not all(math.isfinite(value) for value in numeric_values):
        raise ValueError("Transfer parameters must be finite.")
    if config.body_radius_m <= 0:
        raise ValueError("Body radius must be positive.")
    if config.initial_altitude_m <= 0 or config.destination_altitude_m <= 0:
        raise ValueError("Both orbit altitudes must be positive.")
    if config.dry_mass_kg <= 0 or config.fuel_mass_kg < 0:
        raise ValueError("Dry mass must be positive and fuel mass non-negative.")
    if config.specific_impulse_s <= 0:
        raise ValueError("Specific impulse must be positive.")
    if not isinstance(config.steps, int) or config.steps < 2:
        raise ValueError("Steps must be an integer >= 2.")

    initial_radius_m = config.body_radius_m + config.initial_altitude_m
    destination_radius_m = config.body_radius_m + config.destination_altitude_m
    plan = plan_hohmann_transfer(
        config.central_mass_kg, initial_radius_m, destination_radius_m
    )
    exhaust_velocity_m_s = config.specific_impulse_s * STANDARD_GRAVITY
    initial_mass_kg = config.dry_mass_kg + config.fuel_mass_kg
    mass_after_departure_kg = initial_mass_kg * math.exp(
        -abs(plan.departure_delta_v_m_s) / exhaust_velocity_m_s
    )
    mass_after_arrival_kg = mass_after_departure_kg * math.exp(
        -abs(plan.arrival_delta_v_m_s) / exhaust_velocity_m_s
    )
    required_fuel_kg = initial_mass_kg - mass_after_arrival_kg
    if mass_after_arrival_kg < config.dry_mass_kg:
        raise ValueError(
            "Insufficient fuel for this transfer; approximately "
            f"{required_fuel_kg:.1f} kg is required."
        )

    initial_state: OrbitState = (
        initial_radius_m,
        0.0,
        0.0,
        plan.initial_circular_speed_m_s
        + plan.departure_delta_v_m_s,
        0.0,
    )
    departure_mass_kg = mass_after_departure_kg

    def derivative(state: OrbitState) -> OrbitState:
        x_m, y_m, vx_m_s, vy_m_s, _ = state
        radius_m = math.hypot(x_m, y_m)
        acceleration_scale = -G * config.central_mass_kg / radius_m**3
        radial_velocity_m_s = (x_m * vx_m_s + y_m * vy_m_s) / radius_m
        speed_sq = vx_m_s**2 + vy_m_s**2
        tangential_speed_m_s = math.sqrt(
            max(0.0, speed_sq - radial_velocity_m_s**2)
        )
        clock_rate = orbital_moving_clock_rate(
            config.central_mass_kg,
            radius_m,
            radial_velocity_m_s,
            tangential_speed_m_s,
        )
        return (
            vx_m_s,
            vy_m_s,
            acceleration_scale * x_m,
            acceleration_scale * y_m,
            clock_rate,
        )

    def rk4_step(state: OrbitState, step_s: float) -> OrbitState:
        k1 = derivative(state)
        k2_state: OrbitState = (
            state[0] + 0.5 * step_s * k1[0],
            state[1] + 0.5 * step_s * k1[1],
            state[2] + 0.5 * step_s * k1[2],
            state[3] + 0.5 * step_s * k1[3],
            state[4] + 0.5 * step_s * k1[4],
        )
        k2 = derivative(k2_state)
        k3_state: OrbitState = (
            state[0] + 0.5 * step_s * k2[0],
            state[1] + 0.5 * step_s * k2[1],
            state[2] + 0.5 * step_s * k2[2],
            state[3] + 0.5 * step_s * k2[3],
            state[4] + 0.5 * step_s * k2[4],
        )
        k3 = derivative(k3_state)
        k4_state: OrbitState = (
            state[0] + step_s * k3[0],
            state[1] + step_s * k3[1],
            state[2] + step_s * k3[2],
            state[3] + step_s * k3[3],
            state[4] + step_s * k3[4],
        )
        k4 = derivative(k4_state)
        return (
            state[0] + step_s * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0,
            state[1] + step_s * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0,
            state[2] + step_s * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6.0,
            state[3] + step_s * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) / 6.0,
            state[4] + step_s * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]) / 6.0,
        )

    samples: List[Tuple[float, OrbitState, float, float]] = [
        (
            0.0,
            (
                initial_radius_m,
                0.0,
                0.0,
                plan.initial_circular_speed_m_s,
                0.0,
            ),
            initial_mass_kg,
            0.0,
        ),
        (0.0, initial_state, departure_mass_kg, plan.departure_delta_v_m_s),
    ]
    state = initial_state
    sample_times = np.linspace(0.0, plan.transfer_time_s, config.steps)
    for previous_time_s, next_time_s in zip(sample_times[:-1], sample_times[1:]):
        state = rk4_step(state, float(next_time_s - previous_time_s))
        samples.append(
            (float(next_time_s), state, departure_mass_kg, 0.0)
        )

    arrival_x_m, arrival_y_m, arrival_vx_m_s, arrival_vy_m_s, arrival_tau_s = state
    radius_m = math.hypot(arrival_x_m, arrival_y_m)
    tangent_x = -arrival_y_m / radius_m
    tangent_y = arrival_x_m / radius_m
    if arrival_x_m * arrival_vy_m_s - arrival_y_m * arrival_vx_m_s < 0:
        tangent_x = -tangent_x
        tangent_y = -tangent_y
    transfer_speed_m_s = math.hypot(arrival_vx_m_s, arrival_vy_m_s)
    arrival_delta_v_m_s = (
        plan.destination_circular_speed_m_s - transfer_speed_m_s
    )
    circularized_state: OrbitState = (
        arrival_x_m,
        arrival_y_m,
        arrival_vx_m_s + arrival_delta_v_m_s * tangent_x,
        arrival_vy_m_s + arrival_delta_v_m_s * tangent_y,
        arrival_tau_s,
    )
    samples.append(
        (
            plan.transfer_time_s,
            circularized_state,
            mass_after_arrival_kg,
            arrival_delta_v_m_s,
        )
    )

    time_array = np.asarray([sample[0] for sample in samples])
    states = [sample[1] for sample in samples]
    state_array = np.asarray(states)
    x_array, y_array = state_array[:, 0], state_array[:, 1]
    vx_array, vy_array = state_array[:, 2], state_array[:, 3]
    proper_time_array = state_array[:, 4]
    radius_array = np.hypot(x_array, y_array)
    radial_velocity_array = (
        x_array * vx_array + y_array * vy_array
    ) / radius_array
    mass_array = np.asarray([sample[2] for sample in samples])
    fuel_array = mass_array - config.dry_mass_kg
    acceleration_array = G * config.central_mass_kg / radius_array**2
    rate_array = np.asarray(
        [
            derivative(state)[4]
            for state in states
        ]
    )
    maneuver_array = np.asarray([sample[3] for sample in samples])
    thrust_array = np.zeros_like(time_array)

    return MissionResult(
        coordinate_time_s=time_array,
        radius_m=radius_array,
        radial_coordinate_velocity_m_s=radial_velocity_array,
        proper_time_s=proper_time_array,
        clock_rate=rate_array,
        acceleration_m_s2=acceleration_array,
        mass_kg=mass_array,
        fuel_remaining_kg=fuel_array,
        thrust_n=thrust_array,
        altitude_m=radius_array - config.body_radius_m,
        target_radius_m=destination_radius_m,
        destination_reached=True,
        termination_reason="circular destination orbit achieved",
        config=config,
        position_x_m=x_array,
        position_y_m=y_array,
        velocity_x_m_s=vx_array,
        velocity_y_m_s=vy_array,
        maneuver_delta_v_m_s=maneuver_array,
        transfer_plan=plan,
    )


def run_orbital_mission(config: OrbitMissionConfig) -> MissionResult:
    """Integrate a 2D Newtonian orbit with thrust and Schwarzschild clock rates.

    The spacecraft begins in a circular orbit. Gravity and thrust evolve its
    Cartesian state using Newtonian dynamics; proper time uses the equatorial
    Schwarzschild metric along that path.
    """
    _validate_orbit_config(config)

    start_radius_m = config.body_radius_m + config.initial_altitude_m
    target_radius_m = config.body_radius_m + config.destination_altitude_m
    initial_orbital_speed_m_s = newtonian_circular_orbit_speed_m_s(
        config.central_mass_kg, start_radius_m
    )
    initial_state: OrbitState = (
        start_radius_m,
        0.0,
        0.0,
        initial_orbital_speed_m_s,
        0.0,
    )
    direction = config.thrust_direction
    mass_flow_kg_s = (
        config.thrust_n / (config.specific_impulse_s * STANDARD_GRAVITY)
        if config.thrust_n > 0
        else 0.0
    )
    burn_duration_s = (
        config.fuel_mass_kg / mass_flow_kg_s if mass_flow_kg_s > 0 else 0.0
    )

    def vehicle_mass(time_s: float) -> float:
        burned_time_s = min(max(time_s, 0.0), burn_duration_s)
        return (
            config.dry_mass_kg
            + config.fuel_mass_kg
            - mass_flow_kg_s * burned_time_s
        )

    def derivative(time_s: float, state: OrbitState) -> OrbitState:
        x_m, y_m, vx_m_s, vy_m_s, _ = state
        radius_m = math.hypot(x_m, y_m)
        radial_x = x_m / radius_m
        radial_y = y_m / radius_m
        tangent_x = -radial_y
        tangent_y = radial_x
        angular_momentum = x_m * vy_m_s - y_m * vx_m_s
        if angular_momentum < 0:
            tangent_x = -tangent_x
            tangent_y = -tangent_y

        thrust_x = 0.0
        thrust_y = 0.0
        engine_on = mass_flow_kg_s > 0 and time_s < burn_duration_s
        if engine_on:
            if direction == "prograde":
                thrust_x, thrust_y = tangent_x, tangent_y
            elif direction == "retrograde":
                thrust_x, thrust_y = -tangent_x, -tangent_y
            elif direction == "radial_outward":
                thrust_x, thrust_y = radial_x, radial_y
            else:
                thrust_x, thrust_y = -radial_x, -radial_y

        mass_kg = vehicle_mass(time_s)
        gravity_scale = -G * config.central_mass_kg / radius_m**3
        acceleration_x = (
            gravity_scale * x_m + config.thrust_n * thrust_x / mass_kg
            if engine_on
            else gravity_scale * x_m
        )
        acceleration_y = (
            gravity_scale * y_m + config.thrust_n * thrust_y / mass_kg
            if engine_on
            else gravity_scale * y_m
        )
        radial_velocity_m_s = (
            x_m * vx_m_s + y_m * vy_m_s
        ) / radius_m
        total_speed_sq = vx_m_s * vx_m_s + vy_m_s * vy_m_s
        tangential_speed_m_s = math.sqrt(
            max(0.0, total_speed_sq - radial_velocity_m_s**2)
        )
        clock_rate = orbital_moving_clock_rate(
            config.central_mass_kg,
            radius_m,
            radial_velocity_m_s,
            tangential_speed_m_s,
        )
        return vx_m_s, vy_m_s, acceleration_x, acceleration_y, clock_rate

    def rk4_step(time_s: float, state: OrbitState, step_s: float) -> OrbitState:
        k1 = derivative(time_s, state)
        k2_state: OrbitState = (
            state[0] + 0.5 * step_s * k1[0],
            state[1] + 0.5 * step_s * k1[1],
            state[2] + 0.5 * step_s * k1[2],
            state[3] + 0.5 * step_s * k1[3],
            state[4] + 0.5 * step_s * k1[4],
        )
        k2 = derivative(time_s + 0.5 * step_s, k2_state)
        k3_state: OrbitState = (
            state[0] + 0.5 * step_s * k2[0],
            state[1] + 0.5 * step_s * k2[1],
            state[2] + 0.5 * step_s * k2[2],
            state[3] + 0.5 * step_s * k2[3],
            state[4] + 0.5 * step_s * k2[4],
        )
        k3 = derivative(time_s + 0.5 * step_s, k3_state)
        k4_state: OrbitState = (
            state[0] + step_s * k3[0],
            state[1] + step_s * k3[1],
            state[2] + step_s * k3[2],
            state[3] + step_s * k3[3],
            state[4] + step_s * k3[4],
        )
        k4 = derivative(time_s + step_s, k4_state)
        return (
            state[0] + step_s * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0,
            state[1] + step_s * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0,
            state[2] + step_s * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6.0,
            state[3] + step_s * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) / 6.0,
            state[4] + step_s * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4]) / 6.0,
        )

    times = [0.0]
    states = [initial_state]
    state = initial_state
    reached_destination = math.isclose(
        target_radius_m, start_radius_m, abs_tol=1e-6
    )
    termination_reason = (
        "destination radius reached" if reached_destination else "duration elapsed"
    )
    current_time_s = 0.0

    if not reached_destination:
        nominal_times = np.linspace(0.0, config.duration_s, config.steps)
        for sample_end_s in nominal_times[1:]:
            while current_time_s < sample_end_s:
                step_s = sample_end_s - current_time_s
                if current_time_s < burn_duration_s:
                    step_s = min(step_s, burn_duration_s - current_time_s)
                if step_s <= 0:
                    break

                next_state = rk4_step(current_time_s, state, step_s)
                previous_radius_m = math.hypot(state[0], state[1])
                next_radius_m = math.hypot(next_state[0], next_state[1])
                event_fraction: Optional[float] = None
                event_reason: Optional[str] = None
                if (
                    (previous_radius_m - target_radius_m)
                    * (next_radius_m - target_radius_m)
                    <= 0
                    and previous_radius_m != next_radius_m
                ):
                    event_fraction = _radius_crossing_fraction(
                        state, next_state, target_radius_m
                    )
                    event_reason = "destination radius reached"
                elif next_radius_m <= config.body_radius_m:
                    event_fraction = _radius_crossing_fraction(
                        state, next_state, config.body_radius_m
                    )
                    event_reason = "surface impact"

                if event_fraction is not None and event_reason is not None:
                    event_state = _interpolate_orbit_state(
                        state, next_state, event_fraction
                    )
                    current_time_s += step_s * event_fraction
                    times.append(current_time_s)
                    states.append(event_state)
                    state = event_state
                    reached_destination = (
                        event_reason == "destination radius reached"
                    )
                    termination_reason = event_reason
                    break

                current_time_s += step_s
                state = next_state

            if termination_reason != "duration elapsed":
                break
            times.append(float(sample_end_s))
            states.append(state)

    time_array = np.asarray(times)
    state_array = np.asarray(states)
    x_array = state_array[:, 0]
    y_array = state_array[:, 1]
    vx_array = state_array[:, 2]
    vy_array = state_array[:, 3]
    proper_time_array = state_array[:, 4]
    radius_array = np.hypot(x_array, y_array)
    radial_velocity_array = (
        x_array * vx_array + y_array * vy_array
    ) / radius_array
    mass_array = np.asarray([vehicle_mass(time_s) for time_s in time_array])
    fuel_array = np.maximum(mass_array - config.dry_mass_kg, 0.0)
    engine_mask = (time_array < burn_duration_s) & (mass_flow_kg_s > 0)
    thrust_array = np.where(engine_mask, config.thrust_n, 0.0)
    derivative_array = np.asarray(
        [
            derivative(
                float(time_s),
                (
                    float(state[0]),
                    float(state[1]),
                    float(state[2]),
                    float(state[3]),
                    float(state[4]),
                ),
            )
            for time_s, state in zip(time_array, state_array)
        ]
    )
    acceleration_array = np.hypot(
        derivative_array[:, 2], derivative_array[:, 3]
    )
    clock_rate_array = derivative_array[:, 4]
    altitude_array = radius_array - config.body_radius_m

    return MissionResult(
        coordinate_time_s=time_array,
        radius_m=radius_array,
        radial_coordinate_velocity_m_s=radial_velocity_array,
        proper_time_s=proper_time_array,
        clock_rate=clock_rate_array,
        acceleration_m_s2=acceleration_array,
        mass_kg=mass_array,
        fuel_remaining_kg=fuel_array,
        thrust_n=thrust_array,
        altitude_m=altitude_array,
        target_radius_m=target_radius_m,
        destination_reached=reached_destination,
        termination_reason=termination_reason,
        config=config,
        position_x_m=x_array,
        position_y_m=y_array,
        velocity_x_m_s=vx_array,
        velocity_y_m_s=vy_array,
    )


def run_radial_mission(config: MissionConfig) -> MissionResult:
    """Integrate a radial Newtonian thrust trajectory and Schwarzschild clock.

    The trajectory uses Newtonian gravity and the ideal rocket equation with
    constant specific impulse. The proper-time rate uses the radial Schwarzschild
    metric, so this is an educational hybrid model, not a self-consistent GR
    trajectory or a flight dynamics model.
    """
    _validate_config(config)

    direction = 1.0 if config.thrust_direction == "outward" else -1.0
    mass_flow_kg_s = (
        config.thrust_n / (config.specific_impulse_s * STANDARD_GRAVITY)
        if config.thrust_n > 0
        else 0.0
    )
    burn_duration_s = (
        config.fuel_mass_kg / mass_flow_kg_s if mass_flow_kg_s > 0 else 0.0
    )
    dry_mass_kg = config.dry_mass_kg
    initial_state: State = (
        config.start_radius_m,
        config.initial_radial_velocity_m_s,
        0.0,
    )

    def vehicle_mass(time_s: float) -> float:
        burned_time_s = min(max(time_s, 0.0), burn_duration_s)
        return dry_mass_kg + config.fuel_mass_kg - mass_flow_kg_s * burned_time_s

    def derivative(time_s: float, state: State) -> State:
        radius_m, velocity_m_s, _ = state
        mass_kg = vehicle_mass(time_s)
        engine_on = mass_flow_kg_s > 0 and time_s < burn_duration_s
        thrust = config.thrust_n if engine_on else 0.0
        acceleration_m_s2 = (
            -G * config.central_mass_kg / (radius_m * radius_m)
            + direction * thrust / mass_kg
        )
        rate = radial_moving_clock_rate(
            config.central_mass_kg, radius_m, velocity_m_s
        )
        return velocity_m_s, acceleration_m_s2, rate

    def rk4_step(time_s: float, state: State, step_s: float) -> State:
        k1 = derivative(time_s, state)
        k2_state: State = (
            state[0] + 0.5 * step_s * k1[0],
            state[1] + 0.5 * step_s * k1[1],
            state[2] + 0.5 * step_s * k1[2],
        )
        k2 = derivative(time_s + 0.5 * step_s, k2_state)
        k3_state: State = (
            state[0] + 0.5 * step_s * k2[0],
            state[1] + 0.5 * step_s * k2[1],
            state[2] + 0.5 * step_s * k2[2],
        )
        k3 = derivative(time_s + 0.5 * step_s, k3_state)
        k4_state: State = (
            state[0] + step_s * k3[0],
            state[1] + step_s * k3[1],
            state[2] + step_s * k3[2],
        )
        k4 = derivative(time_s + step_s, k4_state)
        return (
            state[0] + step_s * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6.0,
            state[1] + step_s * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6.0,
            state[2] + step_s * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6.0,
        )

    times = [0.0]
    radii = [initial_state[0]]
    velocities = [initial_state[1]]
    proper_times = [initial_state[2]]
    state = initial_state
    current_time_s = 0.0
    reached_destination = (
        config.target_radius_m is not None
        and math.isclose(config.target_radius_m, config.start_radius_m, abs_tol=1e-6)
    )
    termination_reason = (
        "destination reached" if reached_destination else "duration elapsed"
    )
    minimum_radius = config.minimum_radius_m

    if not reached_destination:
        nominal_times = np.linspace(0.0, config.duration_s, config.steps)
        for sample_end_s in nominal_times[1:]:
            while current_time_s < sample_end_s:
                step_s = sample_end_s - current_time_s
                if current_time_s < burn_duration_s:
                    step_s = min(step_s, burn_duration_s - current_time_s)
                if step_s <= 0:
                    break

                next_state = rk4_step(current_time_s, state, step_s)
                event_fraction: Optional[float] = None
                event_reason: Optional[str] = None
                target = config.target_radius_m
                if target is not None:
                    if direction > 0 and state[0] < target <= next_state[0]:
                        event_fraction = (target - state[0]) / (
                            next_state[0] - state[0]
                        )
                    elif direction < 0 and state[0] > target >= next_state[0]:
                        event_fraction = (target - state[0]) / (next_state[0] - state[0])
                    if event_fraction is not None:
                        event_reason = "destination reached"

                if (
                    event_fraction is None
                    and minimum_radius is not None
                    and next_state[0] <= minimum_radius
                ):
                    event_fraction = (
                        (minimum_radius - state[0]) / (next_state[0] - state[0])
                    )
                    event_reason = "minimum radius reached"

                if event_fraction is not None and event_reason is not None:
                    event_state = _interpolate_state(state, next_state, event_fraction)
                    current_time_s += step_s * event_fraction
                    state = event_state
                    reached_destination = event_reason == "destination reached"
                    termination_reason = event_reason
                    times.append(current_time_s)
                    radii.append(state[0])
                    velocities.append(state[1])
                    proper_times.append(state[2])
                    break

                current_time_s += step_s
                state = next_state

            if termination_reason != "duration elapsed":
                break
            times.append(float(sample_end_s))
            radii.append(state[0])
            velocities.append(state[1])
            proper_times.append(state[2])

    time_array = np.asarray(times)
    radius_array = np.asarray(radii)
    velocity_array = np.asarray(velocities)
    proper_time_array = np.asarray(proper_times)

    mass_array = np.asarray([vehicle_mass(time_s) for time_s in time_array])
    fuel_array = np.maximum(mass_array - dry_mass_kg, 0.0)
    engine_mask = (time_array < burn_duration_s) & (mass_flow_kg_s > 0)
    thrust_array = np.where(engine_mask, config.thrust_n, 0.0)
    acceleration_array = (
        -G * config.central_mass_kg / (radius_array * radius_array)
        + direction * thrust_array / mass_array
    )
    rate_array = np.asarray(
        [
            radial_moving_clock_rate(
                config.central_mass_kg, float(radius), float(velocity)
            )
            for radius, velocity in zip(radius_array, velocity_array)
        ]
    )
    altitude_array = (
        radius_array - config.minimum_radius_m
        if config.minimum_radius_m is not None
        else None
    )

    return MissionResult(
        coordinate_time_s=time_array,
        radius_m=radius_array,
        radial_coordinate_velocity_m_s=velocity_array,
        proper_time_s=proper_time_array,
        clock_rate=rate_array,
        acceleration_m_s2=acceleration_array,
        mass_kg=mass_array,
        fuel_remaining_kg=fuel_array,
        thrust_n=thrust_array,
        altitude_m=altitude_array,
        target_radius_m=config.target_radius_m,
        destination_reached=reached_destination,
        termination_reason=termination_reason,
        config=config,
    )


def export_mission_csv(result: MissionResult, path: str) -> None:
    """Write sampled mission state to a CSV file."""
    acceleration = result.acceleration_m_s2
    mass = result.mass_kg
    fuel = result.fuel_remaining_kg
    thrust = result.thrust_n
    if acceleration is None or mass is None or fuel is None or thrust is None:
        raise ValueError("CSV export requires a propulsion mission result.")

    with open(path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            (
                "coordinate_time_s",
                "radius_m",
                "altitude_m",
                "position_x_m",
                "position_y_m",
                "velocity_x_m_s",
                "velocity_y_m_s",
                "radial_velocity_m_s",
                "maneuver_delta_v_m_s",
                "acceleration_m_s2",
                "proper_time_s",
                "clock_rate",
                "mass_kg",
                "fuel_remaining_kg",
                "thrust_n",
            )
        )
        for index in range(len(result.coordinate_time_s)):
            writer.writerow(
                (
                    result.coordinate_time_s[index],
                    result.radius_m[index],
                    (
                        result.altitude_m[index]
                        if result.altitude_m is not None
                        else ""
                    ),
                    (
                        result.position_x_m[index]
                        if result.position_x_m is not None
                        else ""
                    ),
                    (
                        result.position_y_m[index]
                        if result.position_y_m is not None
                        else ""
                    ),
                    (
                        result.velocity_x_m_s[index]
                        if result.velocity_x_m_s is not None
                        else ""
                    ),
                    (
                        result.velocity_y_m_s[index]
                        if result.velocity_y_m_s is not None
                        else ""
                    ),
                    result.radial_coordinate_velocity_m_s[index],
                    (
                        result.maneuver_delta_v_m_s[index]
                        if result.maneuver_delta_v_m_s is not None
                        else 0.0
                    ),
                    acceleration[index],
                    result.proper_time_s[index],
                    result.clock_rate[index],
                    mass[index],
                    fuel[index],
                    thrust[index],
                )
            )


def export_mission_json(result: MissionResult, path: str) -> None:
    """Write mission configuration, status, and sampled state to JSON."""
    if result.config is None:
        raise ValueError("JSON export requires a propulsion mission result.")

    samples: List[Dict[str, Union[Number, None]]] = []
    acceleration = result.acceleration_m_s2
    mass = result.mass_kg
    fuel = result.fuel_remaining_kg
    thrust = result.thrust_n
    if acceleration is None or mass is None or fuel is None or thrust is None:
        raise ValueError("JSON export requires a propulsion mission result.")
    for index in range(len(result.coordinate_time_s)):
        samples.append(
            {
                "coordinate_time_s": float(result.coordinate_time_s[index]),
                "radius_m": float(result.radius_m[index]),
                "altitude_m": (
                    float(result.altitude_m[index])
                    if result.altitude_m is not None
                    else None
                ),
                "position_x_m": (
                    float(result.position_x_m[index])
                    if result.position_x_m is not None
                    else None
                ),
                "position_y_m": (
                    float(result.position_y_m[index])
                    if result.position_y_m is not None
                    else None
                ),
                "velocity_x_m_s": (
                    float(result.velocity_x_m_s[index])
                    if result.velocity_x_m_s is not None
                    else None
                ),
                "velocity_y_m_s": (
                    float(result.velocity_y_m_s[index])
                    if result.velocity_y_m_s is not None
                    else None
                ),
                "radial_velocity_m_s": float(
                    result.radial_coordinate_velocity_m_s[index]
                ),
                "maneuver_delta_v_m_s": (
                    float(result.maneuver_delta_v_m_s[index])
                    if result.maneuver_delta_v_m_s is not None
                    else 0.0
                ),
                "acceleration_m_s2": float(acceleration[index]),
                "proper_time_s": float(result.proper_time_s[index]),
                "clock_rate": float(result.clock_rate[index]),
                "mass_kg": float(mass[index]),
                "fuel_remaining_kg": float(fuel[index]),
                "thrust_n": float(thrust[index]),
            }
        )

    payload = {
        "config": asdict(result.config),
        "transfer_plan": (
            asdict(result.transfer_plan)
            if result.transfer_plan is not None
            else None
        ),
        "destination_reached": result.destination_reached,
        "termination_reason": result.termination_reason,
        "samples": samples,
    }
    with open(path, "w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=2)


def run_radial_test_mission(
    mass_kg: float,
    start_radius_m: float,
    radial_velocity_m_s: float,
    duration_s: float,
    steps: int = 2000,
) -> MissionResult:
    """Integrate proper time along a prescribed constant-velocity profile."""
    if duration_s <= 0 or steps < 2:
        raise ValueError("Duration must be positive and steps must be >= 2.")
    t = np.linspace(0.0, duration_s, steps)
    r = start_radius_m + radial_velocity_m_s * t
    if np.any(r <= 0):
        raise ValueError("The prescribed trajectory reaches non-positive radius.")

    rates = np.array(
        [
            radial_moving_clock_rate(mass_kg, float(radius), radial_velocity_m_s)
            for radius in r
        ]
    )
    dt = t[1] - t[0]
    tau = np.zeros_like(t)
    tau[1:] = np.cumsum(0.5 * (rates[:-1] + rates[1:]) * dt)
    return MissionResult(
        t,
        r,
        np.full_like(t, radial_velocity_m_s),
        tau,
        rates,
    )

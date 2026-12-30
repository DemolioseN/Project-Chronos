"""Matplotlib mission dashboard with optional interactive mission controls."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional, Union

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.widgets import Button, RadioButtons, Slider

from .mission import (
    HohmannTransferConfig,
    MissionConfig,
    MissionResult,
    OrbitMissionConfig,
    run_hohmann_transfer,
    run_orbital_mission,
    run_radial_mission,
)


def plot_mission(
    result: MissionResult,
    central_mass_label: str = "central mass",
    interactive_config: Optional[
        Union[MissionConfig, OrbitMissionConfig, HohmannTransferConfig]
    ] = None,
) -> None:
    if isinstance(result.config, HohmannTransferConfig):
        model_label = "Hohmann Transfer"
    elif isinstance(result.config, OrbitMissionConfig):
        model_label = "Orbital"
    else:
        model_label = "Radial"
    fig = plt.figure(figsize=(12, 13))
    fig.suptitle(
        f"PROJECT CHRONOS — {model_label} Mission Dashboard\n{central_mass_label}",
        fontsize=14,
    )
    grid = fig.add_gridspec(
        5, 1, left=0.10, right=0.97, top=0.91, bottom=0.39, hspace=0.55
    )
    axes = [fig.add_subplot(grid[index]) for index in range(5)]

    def update_dashboard(mission: MissionResult) -> None:
        time_hours = mission.coordinate_time_s / 3_600.0
        altitude_km = (
            mission.altitude_m / 1_000.0
            if mission.altitude_m is not None
            else mission.radius_m / 1_000.0
        )
        proper_hours = mission.proper_time_s / 3_600.0

        axes[0].clear()
        if (
            isinstance(
                mission.config, (OrbitMissionConfig, HohmannTransferConfig)
            )
            and mission.position_x_m is not None
            and mission.position_y_m is not None
        ):
            axes[0].plot(
                mission.position_x_m / 1_000.0,
                mission.position_y_m / 1_000.0,
                label="Spacecraft path",
            )
            axes[0].scatter(
                mission.position_x_m[0] / 1_000.0,
                mission.position_y_m[0] / 1_000.0,
                marker="o",
                label="Start",
            )
            axes[0].scatter(
                mission.position_x_m[-1] / 1_000.0,
                mission.position_y_m[-1] / 1_000.0,
                marker="x",
                label="Current position",
            )
            axes[0].add_patch(
                Circle(
                    (0, 0),
                    mission.config.body_radius_m / 1_000.0,
                    color="tab:blue",
                    alpha=0.25,
                    label=central_mass_label,
                )
            )
            if mission.target_radius_m is not None:
                axes[0].add_patch(
                    Circle(
                        (0, 0),
                        mission.target_radius_m / 1_000.0,
                        fill=False,
                        linestyle="--",
                        color="tab:orange",
                        label="Destination radius",
                    )
                )
            axes[0].set_aspect("equal", adjustable="datalim")
            axes[0].set_xlabel("x from body center (km)")
            axes[0].set_ylabel("y from body center (km)")
        else:
            axes[0].plot(time_hours, altitude_km, label="Spacecraft")
            if mission.target_radius_m is not None:
                surface_radius_m = (
                    mission.config.minimum_radius_m
                    if isinstance(mission.config, MissionConfig)
                    and mission.config.minimum_radius_m is not None
                    else 0.0
                )
                axes[0].axhline(
                    (mission.target_radius_m - surface_radius_m) / 1_000.0,
                    color="tab:orange",
                    linestyle="--",
                    label="Destination",
                )
            axes[0].set_ylabel(
                "Altitude above surface (km)"
                if mission.altitude_m is not None
                else "Radius (km)"
            )
            axes[0].set_xlabel("Coordinate time (hours)")
        axes[0].legend(loc="best")
        axes[0].grid(True)

        axes[1].clear()
        axes[1].plot(time_hours, proper_hours, label="Onboard proper time")
        axes[1].plot(time_hours, time_hours, linestyle="--", label="Coordinate time")
        axes[1].set_ylabel("Elapsed time (hours)")
        axes[1].legend(loc="best")
        axes[1].grid(True)

        axes[2].clear()
        if mission.velocity_x_m_s is not None and mission.velocity_y_m_s is not None:
            speed_km_s = (
                mission.velocity_x_m_s**2 + mission.velocity_y_m_s**2
            ) ** 0.5 / 1_000.0
            axes[2].plot(time_hours, speed_km_s, label="Orbital speed")
            axes[2].set_ylabel("Speed (km/s)")
        else:
            axes[2].plot(
                time_hours,
                mission.radial_coordinate_velocity_m_s / 1_000.0,
                label="Radial velocity",
            )
            axes[2].set_ylabel("Velocity (km/s)")
        axes[2].legend(loc="best")
        axes[2].grid(True)

        axes[3].clear()
        if mission.mass_kg is not None:
            axes[3].plot(time_hours, mission.mass_kg, label="Vehicle mass")
        if mission.fuel_remaining_kg is not None:
            axes[3].plot(
                time_hours,
                mission.fuel_remaining_kg,
                label="Fuel remaining",
            )
        axes[3].set_ylabel("Mass (kg)")
        axes[3].legend(loc="best")
        axes[3].grid(True)

        axes[4].clear()
        axes[4].plot(time_hours, mission.clock_rate)
        axes[4].set_ylabel("Clock rate (dτ/dt)")
        axes[4].set_xlabel("Coordinate time (hours)")
        axes[4].grid(True)
        if mission.transfer_plan is not None:
            axes[4].text(
                0.02,
                0.05,
                f"Δv total: {mission.transfer_plan.total_delta_v_m_s:.1f} m/s",
                transform=axes[4].transAxes,
            )

        status = (
            f"Destination reached — {mission.termination_reason}"
            if mission.destination_reached
            else f"Destination not reached — {mission.termination_reason}"
        )
        fig.suptitle(
            f"PROJECT CHRONOS — {model_label} Mission Dashboard\n"
            f"{central_mass_label} | {status}",
            fontsize=14,
        )
        fig.canvas.draw_idle()

    update_dashboard(result)
    if interactive_config is not None:
        if isinstance(interactive_config, HohmannTransferConfig):
            initial_altitude_slider = Slider(
                fig.add_axes((0.19, 0.31, 0.52, 0.025)),
                "Initial altitude (km)",
                1.0,
                20_000.0,
                valinit=interactive_config.initial_altitude_m / 1_000.0,
            )
            destination_altitude_slider = Slider(
                fig.add_axes((0.19, 0.27, 0.52, 0.025)),
                "Destination altitude (km)",
                1.0,
                100_000.0,
                valinit=interactive_config.destination_altitude_m / 1_000.0,
            )
            fuel_slider = Slider(
                fig.add_axes((0.19, 0.23, 0.52, 0.025)),
                "Fuel (kg)",
                0.0,
                max(20_000.0, interactive_config.fuel_mass_kg),
                valinit=interactive_config.fuel_mass_kg,
            )
            button = Button(fig.add_axes((0.40, 0.15, 0.22, 0.05)), "Plan transfer")

            def run_hohmann_from_controls(_event: object) -> None:
                del _event
                updated_config = replace(
                    interactive_config,
                    initial_altitude_m=initial_altitude_slider.val * 1_000.0,
                    destination_altitude_m=(
                        destination_altitude_slider.val * 1_000.0
                    ),
                    fuel_mass_kg=fuel_slider.val,
                )
                try:
                    update_dashboard(run_hohmann_transfer(updated_config))
                except ValueError as error:
                    fig.suptitle(
                        f"PROJECT CHRONOS — {model_label} Dashboard\n{error}",
                        fontsize=14,
                    )
                    fig.canvas.draw_idle()

            button.on_clicked(run_hohmann_from_controls)
            setattr(
                fig,
                "_chronos_widgets",
                (
                    initial_altitude_slider,
                    destination_altitude_slider,
                    fuel_slider,
                    button,
                ),
            )
        else:
            if isinstance(interactive_config, OrbitMissionConfig):
                destination_altitude_km = (
                    interactive_config.destination_altitude_m / 1_000.0
                )
                direction_options = (
                    "prograde",
                    "retrograde",
                    "radial_outward",
                    "radial_inward",
                )
            else:
                minimum_radius = interactive_config.minimum_radius_m or 0.0
                target_radius = (
                    interactive_config.target_radius_m
                    if interactive_config.target_radius_m is not None
                    else interactive_config.start_radius_m
                )
                destination_altitude_km = max(
                    0.0, (target_radius - minimum_radius) / 1_000.0
                )
                direction_options = ("outward", "inward")
            duration_slider = Slider(
                fig.add_axes((0.19, 0.31, 0.52, 0.025)),
                "Duration (h)",
                min(1.0, interactive_config.duration_s / 3_600.0),
                max(24.0, interactive_config.duration_s / 3_600.0),
                valinit=interactive_config.duration_s / 3_600.0,
            )
            thrust_slider = Slider(
                fig.add_axes((0.19, 0.27, 0.52, 0.025)),
                "Thrust (kN)",
                0.0,
                max(500.0, interactive_config.thrust_n / 1_000.0),
                valinit=interactive_config.thrust_n / 1_000.0,
            )
            fuel_slider = Slider(
                fig.add_axes((0.19, 0.23, 0.52, 0.025)),
                "Fuel (kg)",
                0.0,
                max(20_000.0, interactive_config.fuel_mass_kg),
                valinit=interactive_config.fuel_mass_kg,
            )
            destination_slider = Slider(
                fig.add_axes((0.19, 0.19, 0.52, 0.025)),
                "Destination altitude (km)",
                0.0,
                max(200_000.0, destination_altitude_km),
                valinit=destination_altitude_km,
            )
            direction_axis = fig.add_axes((0.77, 0.18, 0.19, 0.16))
            direction_radio = RadioButtons(
                direction_axis,
                direction_options,
                active=direction_options.index(interactive_config.thrust_direction),
            )
            button = Button(fig.add_axes((0.40, 0.10, 0.22, 0.05)), "Run mission")

            def run_from_controls(_event: object) -> None:
                del _event
                if isinstance(interactive_config, OrbitMissionConfig):
                    updated_config = replace(
                        interactive_config,
                        duration_s=duration_slider.val * 3_600.0,
                        thrust_n=thrust_slider.val * 1_000.0,
                        fuel_mass_kg=fuel_slider.val,
                        destination_altitude_m=(
                            destination_slider.val * 1_000.0
                        ),
                        thrust_direction=direction_radio.value_selected,
                    )
                    update_dashboard(run_orbital_mission(updated_config))
                else:
                    updated_config = replace(
                        interactive_config,
                        duration_s=duration_slider.val * 3_600.0,
                        thrust_n=thrust_slider.val * 1_000.0,
                        fuel_mass_kg=fuel_slider.val,
                        target_radius_m=(
                            minimum_radius + destination_slider.val * 1_000.0
                        ),
                        thrust_direction=direction_radio.value_selected,
                    )
                    update_dashboard(run_radial_mission(updated_config))

            button.on_clicked(run_from_controls)
            setattr(
                fig,
                "_chronos_widgets",
                (
                    duration_slider,
                    thrust_slider,
                    fuel_slider,
                    destination_slider,
                    direction_radio,
                    button,
                ),
            )

    plt.show()

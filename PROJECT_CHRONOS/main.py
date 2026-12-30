"""Run the CHRONOS idealized Earth Hohmann transfer simulation."""

import argparse

from chronos.constants import EARTH_MASS, EARTH_RADIUS, C
from chronos.gravity import newtonian_circular_orbit_speed_m_s
from chronos.mission import (
    HohmannTransferConfig,
    export_mission_csv,
    export_mission_json,
    run_hohmann_transfer,
)
from chronos.multiverse import list_hypotheses
from chronos.relativity import lorentz_factor, proper_time_constant_velocity
from chronos.visualization import plot_mission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-altitude-km", type=float, default=400.0)
    parser.add_argument("--target-altitude-km", type=float, default=1_000.0)
    parser.add_argument("--dry-mass-kg", type=float, default=2_000.0)
    parser.add_argument("--fuel-kg", type=float, default=8_000.0)
    parser.add_argument("--specific-impulse-s", type=float, default=300.0)
    parser.add_argument("--steps", type=int, default=1_200)
    parser.add_argument("--csv", metavar="PATH", help="Export sampled mission data as CSV.")
    parser.add_argument("--json", metavar="PATH", help="Export mission data as JSON.")
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Print and export without opening the dashboard.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = HohmannTransferConfig(
        central_mass_kg=EARTH_MASS,
        body_radius_m=EARTH_RADIUS,
        initial_altitude_m=args.initial_altitude_km * 1_000.0,
        destination_altitude_m=args.target_altitude_km * 1_000.0,
        dry_mass_kg=args.dry_mass_kg,
        fuel_mass_kg=args.fuel_kg,
        specific_impulse_s=args.specific_impulse_s,
        steps=args.steps,
    )
    mission = run_hohmann_transfer(config)
    plan = mission.transfer_plan
    if (
        plan is None
        or mission.mass_kg is None
        or mission.fuel_remaining_kg is None
        or mission.altitude_m is None
        or mission.velocity_x_m_s is None
        or mission.velocity_y_m_s is None
    ):
        raise RuntimeError("Hohmann transfer did not return the expected results.")

    final_speed_m_s = (
        mission.velocity_x_m_s[-1] ** 2 + mission.velocity_y_m_s[-1] ** 2
    ) ** 0.5
    speed = 0.90 * C
    coordinate_year_s = 365.25 * 24 * 3600.0
    onboard_year_s = proper_time_constant_velocity(coordinate_year_s, speed)

    print("=" * 62)
    print("PROJECT CHRONOS — IDEALIZED TWO-BURN HOHMANN TRANSFER")
    print("=" * 62)
    print("\nTRANSFER SUMMARY")
    print(f"Initial circular orbit altitude: {config.initial_altitude_m / 1_000:.1f} km")
    print(f"Initial circular speed: {plan.initial_circular_speed_m_s:.3f} m/s")
    print(
        f"Destination circular orbit altitude: "
        f"{config.destination_altitude_m / 1_000:.1f} km"
    )
    print(f"Departure burn Δv: {plan.departure_delta_v_m_s:.3f} m/s")
    print(f"Arrival circularization Δv: {plan.arrival_delta_v_m_s:.3f} m/s")
    print(f"Total Δv: {plan.total_delta_v_m_s:.3f} m/s")
    print(f"Transfer coast time: {plan.transfer_time_s / 3_600:.3f} hours")
    print(f"Final altitude: {mission.altitude_m[-1] / 1_000:.3f} km")
    print(f"Final speed: {final_speed_m_s:.3f} m/s")
    print(f"Target circular speed: {plan.destination_circular_speed_m_s:.3f} m/s")
    print(
        f"Fuel used: {config.fuel_mass_kg - mission.fuel_remaining_kg[-1]:.3f} kg"
    )
    print(f"Fuel remaining: {mission.fuel_remaining_kg[-1]:.3f} kg")
    print(f"Onboard elapsed time: {mission.proper_time_s[-1]:.6f} seconds")
    print(f"Final clock-rate ratio dτ/dt: {mission.clock_rate[-1]:.12f}")
    print(f"Mission status: {mission.termination_reason}")

    print("\nSEPARATE RELATIVITY REFERENCE")
    print(f"At 90% light speed, Lorentz factor: {lorentz_factor(speed):.6f}")
    print(
        "This reference is not the spacecraft's speed; the simulated transfer "
        "remains at orbital velocities."
    )

    if args.csv:
        export_mission_csv(mission, args.csv)
        print(f"CSV data written to {args.csv}")
    if args.json:
        export_mission_json(mission, args.json)
        print(f"JSON data written to {args.json}")

    print("\nMULTIVERSE RESEARCH CATALOG")
    for item in list_hypotheses():
        print(f"- {item.name}: {item.status}")
        print(f"  Claim: {item.claim}")
        print(f"  Evidence: {item.evidence_summary}")
        print(f"  Testability: {item.testability}")
        print(f"  Observable predictions:")
        for prediction in item.observable_predictions:
            print(f"    - {prediction}")
        print("  Test methods:")
        for method in item.test_methods:
            print(f"    - {method}")
        print("  What could count against a specific model:")
        for criterion in item.falsification_criteria:
            print(f"    - {criterion}")
        print(f"  Travel assessment: {item.travel_assessment}")
        print(f"  Limitation: {item.limitation}")
        print("  Sources:")
        for source in item.sources:
            print(f"    - {source.citation}")
            print(f"      {source.url}")
            print(f"      Relevance: {source.relevance}")

    if not args.no_plot:
        plot_mission(mission, "Earth", interactive_config=config)


if __name__ == "__main__":
    main()

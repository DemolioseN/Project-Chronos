import csv
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chronos.constants import C, EARTH_MASS, EARTH_RADIUS, G, STANDARD_GRAVITY
from chronos.relativity import lorentz_factor, proper_time_constant_velocity
from chronos.gravity import (
    newtonian_circular_orbit_speed_m_s,
    schwarzschild_radius,
    stationary_clock_rate,
    radial_moving_clock_rate,
    newtonian_escape_velocity_m_s,
    orbital_moving_clock_rate,
)
from chronos.mission import (
    HohmannTransferConfig,
    MissionConfig,
    OrbitMissionConfig,
    export_mission_csv,
    export_mission_json,
    run_orbital_mission,
    plan_hohmann_transfer,
    run_hohmann_transfer,
    run_radial_mission,
)
from chronos.multiverse import list_hypotheses


class TestRelativity(unittest.TestCase):
    def test_gamma_at_rest(self):
        self.assertAlmostEqual(lorentz_factor(0.0), 1.0)

    def test_gamma_at_point_nine_c(self):
        self.assertAlmostEqual(lorentz_factor(0.9 * C), 2.2941573387, places=8)

    def test_proper_time_is_less_than_coordinate_time(self):
        self.assertLess(proper_time_constant_velocity(1000.0, 0.8 * C), 1000.0)

    def test_rejects_light_speed(self):
        with self.assertRaises(ValueError):
            lorentz_factor(C)


class TestMultiverseCatalog(unittest.TestCase):
    def test_entries_include_evidence_and_testability_fields(self):
        hypotheses = list_hypotheses()

        self.assertGreaterEqual(len(hypotheses), 3)
        self.assertEqual(len({item.name for item in hypotheses}), len(hypotheses))
        for item in hypotheses:
            with self.subTest(hypothesis=item.name):
                self.assertTrue(item.claim)
                self.assertTrue(item.evidence_summary)
                self.assertTrue(item.observable_predictions)
                self.assertTrue(item.test_methods)
                self.assertTrue(item.falsification_criteria)
                self.assertTrue(item.testability)
                self.assertTrue(item.travel_assessment)
                self.assertTrue(item.sources)
                for source in item.sources:
                    self.assertTrue(source.citation)
                    self.assertTrue(source.url.startswith("https://"))
                    self.assertTrue(source.relevance)

    def test_catalog_distinguishes_hypothesis_tests_from_travel_evidence(self):
        catalog_text = " ".join(
            " ".join(
                (
                    item.evidence_summary,
                    item.testability,
                    item.travel_assessment,
                    " ".join(item.falsification_criteria),
                    item.limitation,
                )
            )
            for item in list_hypotheses()
        ).lower()

        self.assertIn("no known", catalog_text)
        self.assertIn("travel", catalog_text)
        self.assertIn("null", catalog_text)


class TestGravity(unittest.TestCase):
    def test_earth_schwarzschild_radius(self):
        self.assertGreater(schwarzschild_radius(EARTH_MASS), 0.008)
        self.assertLess(schwarzschild_radius(EARTH_MASS), 0.009)

    def test_stationary_clock_rate_outside_earth(self):
        rate = stationary_clock_rate(EARTH_MASS, EARTH_RADIUS)
        self.assertGreater(rate, 0.999999)
        self.assertLess(rate, 1.0)

    def test_rejects_inside_horizon(self):
        with self.assertRaises(ValueError):
            stationary_clock_rate(EARTH_MASS, schwarzschild_radius(EARTH_MASS) * 0.9)

    def test_radial_rate_at_zero_velocity(self):
        stationary = stationary_clock_rate(EARTH_MASS, EARTH_RADIUS + 400_000)
        moving = radial_moving_clock_rate(
            EARTH_MASS, EARTH_RADIUS + 400_000, 0.0
        )
        self.assertAlmostEqual(stationary, moving)

    def test_earth_escape_velocity(self):
        escape_speed = newtonian_escape_velocity_m_s(EARTH_MASS, EARTH_RADIUS)
        self.assertAlmostEqual(escape_speed, 11_186.0, delta=10.0)
        with self.assertRaises(ValueError):
            newtonian_escape_velocity_m_s(
                EARTH_MASS, schwarzschild_radius(EARTH_MASS)
            )

    def test_circular_orbit_speed_and_clock_rate(self):
        radius_m = EARTH_RADIUS + 400_000.0
        speed_m_s = newtonian_circular_orbit_speed_m_s(EARTH_MASS, radius_m)
        clock_rate = orbital_moving_clock_rate(
            EARTH_MASS, radius_m, 0.0, speed_m_s
        )
        expected_rate = (
            1.0 - 3.0 * G * EARTH_MASS / (radius_m * C * C)
        ) ** 0.5

        self.assertAlmostEqual(speed_m_s, (G * EARTH_MASS / radius_m) ** 0.5)
        self.assertAlmostEqual(clock_rate, expected_rate)


class TestMission(unittest.TestCase):
    def make_config(self, **overrides):
        values = {
            "central_mass_kg": EARTH_MASS,
            "start_radius_m": EARTH_RADIUS + 400_000.0,
            "dry_mass_kg": 1_000.0,
            "fuel_mass_kg": 100.0,
            "thrust_n": 10_000.0,
            "specific_impulse_s": 300.0,
            "duration_s": 20.0,
            "steps": 201,
            "minimum_radius_m": EARTH_RADIUS,
        }
        values.update(overrides)
        return MissionConfig(**values)

    def test_thrust_changes_velocity_and_consumes_fuel(self):
        config = self.make_config()
        result = run_radial_mission(config)
        expected_fuel_burn = (
            config.thrust_n / (config.specific_impulse_s * STANDARD_GRAVITY)
        ) * config.duration_s

        self.assertGreater(result.radial_coordinate_velocity_m_s[-1], 0.0)
        self.assertAlmostEqual(
            result.fuel_remaining_kg[-1],
            config.fuel_mass_kg - expected_fuel_burn,
            places=8,
        )
        self.assertLess(result.mass_kg[-1], result.mass_kg[0])

    def test_engine_shuts_off_at_fuel_depletion(self):
        config = self.make_config(fuel_mass_kg=1.0, duration_s=5.0, steps=101)
        result = run_radial_mission(config)

        self.assertEqual(result.fuel_remaining_kg[-1], 0.0)
        self.assertAlmostEqual(result.mass_kg[-1], config.dry_mass_kg)
        self.assertEqual(result.thrust_n[-1], 0.0)
        self.assertTrue(any(thrust == 0.0 for thrust in result.thrust_n))

    def test_unpowered_radial_motion_conserves_newtonian_energy(self):
        config = self.make_config(
            fuel_mass_kg=0.0,
            thrust_n=0.0,
            initial_radial_velocity_m_s=1_000.0,
            duration_s=600.0,
            steps=301,
            minimum_radius_m=None,
        )
        result = run_radial_mission(config)
        specific_energy = [
            0.5 * velocity**2 - G * config.central_mass_kg / radius
            for velocity, radius in zip(
                result.radial_coordinate_velocity_m_s, result.radius_m
            )
        ]
        relative_energy_drift = (
            max(specific_energy) - min(specific_energy)
        ) / abs(specific_energy[0])

        self.assertLess(relative_energy_drift, 1e-8)

    def test_destination_and_surface_events_stop_integration(self):
        config = self.make_config(
            fuel_mass_kg=0.0,
            thrust_n=0.0,
            initial_radial_velocity_m_s=1_000.0,
            duration_s=100.0,
            steps=11,
            target_radius_m=EARTH_RADIUS + 401_000.0,
        )
        arrived = run_radial_mission(config)
        self.assertTrue(arrived.destination_reached)
        self.assertEqual(arrived.termination_reason, "destination reached")
        self.assertAlmostEqual(arrived.radius_m[-1], config.target_radius_m)
        self.assertLess(arrived.coordinate_time_s[-1], config.duration_s)

        impact_config = self.make_config(
            fuel_mass_kg=0.0,
            thrust_n=0.0,
            initial_radial_velocity_m_s=-1_000.0,
            duration_s=1_000.0,
            steps=101,
            minimum_radius_m=EARTH_RADIUS,
        )
        impact = run_radial_mission(impact_config)
        self.assertEqual(impact.termination_reason, "minimum radius reached")
        self.assertAlmostEqual(impact.radius_m[-1], EARTH_RADIUS)
        self.assertLess(impact.coordinate_time_s[-1], impact_config.duration_s)

    def test_csv_and_json_exports_include_mission_samples(self):
        result = run_radial_mission(self.make_config())
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = os.path.join(temp_dir, "mission.csv")
            json_path = os.path.join(temp_dir, "mission.json")
            export_mission_csv(result, csv_path)
            export_mission_json(result, json_path)

            with open(csv_path, newline="", encoding="utf-8") as csv_file:
                csv_rows = list(csv.reader(csv_file))
            with open(json_path, encoding="utf-8") as json_file:
                payload = json.load(json_file)

        self.assertEqual(len(csv_rows), len(result.coordinate_time_s) + 1)
        self.assertEqual(len(payload["samples"]), len(result.coordinate_time_s))
        self.assertIn("fuel_remaining_kg", payload["samples"][0])
        self.assertIn("altitude_m", payload["samples"][0])
        self.assertEqual(payload["config"]["thrust_n"], result.config.thrust_n)

    def test_rejects_invalid_propulsion_parameters(self):
        with self.assertRaises(ValueError):
            run_radial_mission(self.make_config(fuel_mass_kg=-1.0))
        with self.assertRaises(ValueError):
            run_radial_mission(
                self.make_config(target_radius_m=EARTH_RADIUS - 1.0)
            )

    def test_unpowered_circular_orbit_conserves_energy_and_angular_momentum(self):
        radius_m = EARTH_RADIUS + 400_000.0
        speed_m_s = newtonian_circular_orbit_speed_m_s(EARTH_MASS, radius_m)
        period_s = 2.0 * 3.141592653589793 * radius_m / speed_m_s
        config = OrbitMissionConfig(
            central_mass_kg=EARTH_MASS,
            body_radius_m=EARTH_RADIUS,
            initial_altitude_m=400_000.0,
            dry_mass_kg=1_000.0,
            fuel_mass_kg=0.0,
            thrust_n=0.0,
            duration_s=2.0 * period_s,
            steps=3_000,
        )
        result = run_orbital_mission(config)
        energy = [
            0.5 * (vx**2 + vy**2) - G * EARTH_MASS / radius
            for vx, vy, radius in zip(
                result.velocity_x_m_s,
                result.velocity_y_m_s,
                result.radius_m,
            )
        ]
        angular_momentum = [
            x * vy - y * vx
            for x, y, vx, vy in zip(
                result.position_x_m,
                result.position_y_m,
                result.velocity_x_m_s,
                result.velocity_y_m_s,
            )
        ]

        self.assertLess((max(energy) - min(energy)) / abs(energy[0]), 1e-9)
        self.assertLess(
            (max(angular_momentum) - min(angular_momentum))
            / abs(angular_momentum[0]),
            1e-9,
        )
        self.assertLess(max(result.radius_m) - min(result.radius_m), 1.0)

    def test_prograde_burn_changes_orbit_and_exports_cartesian_data(self):
        config = OrbitMissionConfig(
            central_mass_kg=EARTH_MASS,
            body_radius_m=EARTH_RADIUS,
            initial_altitude_m=400_000.0,
            dry_mass_kg=1_000.0,
            fuel_mass_kg=100.0,
            thrust_n=10_000.0,
            duration_s=60.0,
            steps=121,
            destination_altitude_m=5_000_000.0,
        )
        result = run_orbital_mission(config)
        initial_energy = (
            0.5 * (result.velocity_x_m_s[0] ** 2 + result.velocity_y_m_s[0] ** 2)
            - G * EARTH_MASS / result.radius_m[0]
        )
        final_energy = (
            0.5 * (result.velocity_x_m_s[-1] ** 2 + result.velocity_y_m_s[-1] ** 2)
            - G * EARTH_MASS / result.radius_m[-1]
        )

        self.assertGreater(final_energy, initial_energy)
        self.assertLess(result.fuel_remaining_kg[-1], config.fuel_mass_kg)
        self.assertGreater(result.radius_m[-1], result.radius_m[0])

        with tempfile.TemporaryDirectory() as temp_dir:
            json_path = os.path.join(temp_dir, "orbit.json")
            export_mission_json(result, json_path)
            with open(json_path, encoding="utf-8") as json_file:
                payload = json.load(json_file)

        self.assertIn("position_x_m", payload["samples"][0])
        self.assertIn("velocity_y_m_s", payload["samples"][0])

    def test_orbital_destination_event_stops_at_target_radius(self):
        config = OrbitMissionConfig(
            central_mass_kg=EARTH_MASS,
            body_radius_m=EARTH_RADIUS,
            initial_altitude_m=400_000.0,
            dry_mass_kg=1_000.0,
            fuel_mass_kg=100.0,
            thrust_n=10_000.0,
            duration_s=300.0,
            steps=601,
            destination_altitude_m=401_000.0,
        )
        result = run_orbital_mission(config)

        self.assertTrue(result.destination_reached)
        self.assertEqual(result.termination_reason, "destination radius reached")
        self.assertAlmostEqual(
            result.altitude_m[-1], config.destination_altitude_m, delta=1e-3
        )
        self.assertLess(result.coordinate_time_s[-1], config.duration_s)

    def test_hohmann_transfer_circularizes_at_destination_orbit(self):
        config = HohmannTransferConfig(
            central_mass_kg=EARTH_MASS,
            body_radius_m=EARTH_RADIUS,
            initial_altitude_m=400_000.0,
            destination_altitude_m=1_000_000.0,
            dry_mass_kg=2_000.0,
            fuel_mass_kg=8_000.0,
            specific_impulse_s=300.0,
            steps=1_200,
        )
        result = run_hohmann_transfer(config)
        plan = result.transfer_plan
        final_speed_m_s = (
            result.velocity_x_m_s[-1] ** 2 + result.velocity_y_m_s[-1] ** 2
        ) ** 0.5
        final_energy = (
            0.5 * final_speed_m_s**2
            - G * EARTH_MASS / result.radius_m[-1]
        )
        expected_energy = -G * EARTH_MASS / (2.0 * plan.destination_radius_m)
        exhaust_velocity_m_s = config.specific_impulse_s * STANDARD_GRAVITY
        expected_final_mass = (
            (config.dry_mass_kg + config.fuel_mass_kg)
            * math.exp(-plan.total_delta_v_m_s / exhaust_velocity_m_s)
        )

        self.assertTrue(result.destination_reached)
        self.assertEqual(
            result.termination_reason, "circular destination orbit achieved"
        )
        self.assertAlmostEqual(
            result.radius_m[-1], plan.destination_radius_m, delta=1.0
        )
        self.assertAlmostEqual(
            final_speed_m_s, plan.destination_circular_speed_m_s, delta=0.01
        )
        self.assertAlmostEqual(final_energy, expected_energy, delta=1.0)
        self.assertAlmostEqual(result.mass_kg[-1], expected_final_mass, places=6)
        self.assertGreater(result.fuel_remaining_kg[-1], 0.0)
        self.assertNotEqual(result.maneuver_delta_v_m_s[1], 0.0)
        self.assertNotEqual(result.maneuver_delta_v_m_s[-1], 0.0)

    def test_hohmann_plan_handles_raise_and_lower_transfers(self):
        lower_radius_m = EARTH_RADIUS + 400_000.0
        higher_radius_m = EARTH_RADIUS + 1_000_000.0
        raise_plan = plan_hohmann_transfer(
            EARTH_MASS, lower_radius_m, higher_radius_m
        )
        lower_plan = plan_hohmann_transfer(
            EARTH_MASS, higher_radius_m, lower_radius_m
        )

        self.assertGreater(raise_plan.departure_delta_v_m_s, 0.0)
        self.assertGreater(raise_plan.arrival_delta_v_m_s, 0.0)
        self.assertLess(lower_plan.departure_delta_v_m_s, 0.0)
        self.assertLess(lower_plan.arrival_delta_v_m_s, 0.0)
        self.assertAlmostEqual(
            raise_plan.total_delta_v_m_s,
            lower_plan.total_delta_v_m_s,
            places=8,
        )

    def test_hohmann_transfer_rejects_insufficient_fuel(self):
        config = HohmannTransferConfig(
            central_mass_kg=EARTH_MASS,
            body_radius_m=EARTH_RADIUS,
            initial_altitude_m=400_000.0,
            destination_altitude_m=1_000_000.0,
            dry_mass_kg=2_000.0,
            fuel_mass_kg=1.0,
        )

        with self.assertRaisesRegex(ValueError, "Insufficient fuel"):
            run_hohmann_transfer(config)

    def test_hohmann_transfer_export_includes_plan_and_burns(self):
        config = HohmannTransferConfig(EARTH_MASS, EARTH_RADIUS, steps=50)
        result = run_hohmann_transfer(config)
        with tempfile.TemporaryDirectory() as temp_dir:
            json_path = os.path.join(temp_dir, "hohmann.json")
            export_mission_json(result, json_path)
            with open(json_path, encoding="utf-8") as json_file:
                payload = json.load(json_file)

        self.assertIsNotNone(payload["transfer_plan"])
        self.assertTrue(
            any(sample["maneuver_delta_v_m_s"] != 0.0 for sample in payload["samples"])
        )


if __name__ == "__main__":
    unittest.main()

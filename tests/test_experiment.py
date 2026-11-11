"""Tests of application proxies using supplied, measured carriage positions.

These tests do not execute or replace a physics solver. They check that the
experiment credits measured travel and enforces the same interlocks for each
control policy.
"""

import math
import unittest

from solarclean.experiment import Config, Experiment


class ExperimentTests(unittest.TestCase):
    def fixed_experiment(self, **overrides):
        options = {"dust_profile": (100.0, 50.0), "policy": "fixed_moderate"}
        options.update(overrides)
        return Experiment(Config(**options))

    def test_measured_sweep_splits_fractional_zone_overlaps(self):
        experiment = self.fixed_experiment()
        # A measured speed of 0.1 m/s saturates the proxy's residence factor.
        fraction = 0.92 * math.sqrt(0.80)
        experiment.command()
        experiment.observe(0.5, dt=5.0)
        self.assertAlmostEqual(experiment.remaining_dust[0], 100 * (1 - 0.5 * fraction))
        self.assertEqual(experiment.remaining_dust[1], 50)
        experiment.command()
        experiment.observe(1.25, dt=7.5)
        self.assertAlmostEqual(experiment.remaining_dust[0], 100 * (1 - fraction))
        self.assertAlmostEqual(experiment.remaining_dust[1], 50 * (1 - 0.25 * fraction))
        self.assertAlmostEqual(experiment.swept_to, 1.25)
        self.assertAlmostEqual(experiment.elapsed_s, 12.5)

    def test_cleaning_proxy_uses_actual_speed_instead_of_target_speed(self):
        experiment = self.fixed_experiment()
        command = experiment.command()
        self.assertEqual(command.speed_mps, 0.16)
        telemetry = experiment.observe(0.5, dt=1.0)
        fraction = 0.92 * math.sqrt(0.80) * (0.15 / 0.5)
        self.assertAlmostEqual(experiment.remaining_dust[0], 100 * (1 - fraction * 0.5))
        self.assertAlmostEqual(telemetry["actual_speed_mps"], 0.5)

    def test_backward_jitter_and_duplicate_samples_do_not_double_credit_cleaning(self):
        experiment = self.fixed_experiment()
        experiment.command()
        experiment.observe(0.5, dt=5.0)
        remaining = tuple(experiment.remaining_dust)
        for position in (0.4, 0.49, 0.5, 0.5):
            experiment.observe(position, dt=0.1)
            self.assertEqual(tuple(experiment.remaining_dust), remaining)
        self.assertEqual(experiment.swept_to, 0.5)
        self.assertGreater(experiment.energy_wh, 0)

    def test_unpowered_travel_cannot_earn_cleaning_credit_later(self):
        experiment = self.fixed_experiment()
        experiment.observe(0.5, dt=5.0)
        self.assertEqual(experiment.remaining_dust, [100, 50])
        self.assertEqual(experiment.energy_wh, 0)
        experiment.command()
        experiment.observe(0.75, dt=2.5)
        fraction = 0.92 * math.sqrt(0.80)
        self.assertAlmostEqual(experiment.remaining_dust[0], 100 * (1 - 0.25 * fraction))

    def test_command_power_integrates_energy_and_capacity_discharge(self):
        experiment = self.fixed_experiment(battery_capacity_wh=20)
        experiment.command()
        telemetry = experiment.observe(0.1, dt=2)
        expected_power = 12 + 30 * (0.16 / 0.30) ** 2 + 45 * 0.80 ** 2
        expected_energy = expected_power * 2 / 3600
        self.assertAlmostEqual(telemetry["power_proxy_w"], expected_power)
        self.assertAlmostEqual(experiment.energy_wh, expected_energy)
        self.assertAlmostEqual(experiment.battery, 80 - 100 * expected_energy / 20)
        self.assertAlmostEqual(telemetry["brush_target_rpm"], 240)

    def test_stationary_carriage_gets_no_cleaning_and_stall_latches(self):
        experiment = self.fixed_experiment(stall_timeout_s=0.5)
        experiment.command()
        first = experiment.observe(0.0, dt=0.25)
        self.assertEqual(first["status"], "running")
        second = experiment.observe(0.0, dt=0.25)
        self.assertEqual(second["status"], "blocked_travel")
        self.assertEqual(experiment.remaining_dust, [100, 50])
        self.assertGreater(experiment.energy_wh, 0)
        self.assertEqual(len(experiment.events), 1)
        command = experiment.command()
        self.assertEqual((command.brush_percent, command.speed_mps), (0, 0))
        energy_at_stop = experiment.energy_wh
        experiment.observe(0.1, dt=0.25)
        self.assertEqual(experiment.energy_wh, energy_at_stop)
        self.assertEqual(experiment.remaining_dust, [100, 50])
        self.assertEqual(experiment.stop_reason, "blocked_travel")

    def test_motion_resets_stall_timer(self):
        experiment = self.fixed_experiment(stall_timeout_s=1.0)
        experiment.command()
        experiment.observe(0, dt=0.6)
        experiment.observe(0.1, dt=0.1)
        experiment.observe(0.1, dt=0.6)
        self.assertIsNone(experiment.stop_reason)

    def test_emergency_and_edge_stops_are_latched_with_one_event(self):
        for argument, reason in (("emergency", "emergency_stop"),
                                 ("edge_detected", "edge_detected")):
            with self.subTest(reason=reason):
                experiment = self.fixed_experiment()
                experiment.command()
                stopped = experiment.command(**{argument: True})
                self.assertEqual(stopped.reason, reason)
                self.assertEqual((stopped.brush_percent, stopped.speed_mps), (0, 0))
                self.assertEqual(experiment.command().reason, reason)
                self.assertEqual(len(experiment.events), 1)
                self.assertEqual(experiment.events[0]["reason"], reason)

    def test_out_of_bounds_and_completion_stop_before_next_command(self):
        for position, reason in ((-0.021, "rail_bounds_violation"),
                                 (2.021, "rail_bounds_violation"),
                                 (1.998, "completed")):
            with self.subTest(position=position):
                experiment = self.fixed_experiment()
                experiment.observe(position)
                command = experiment.command()
                self.assertEqual(command.reason, reason)
                self.assertEqual((command.brush_percent, command.speed_mps), (0, 0))

    def test_final_speed_target_is_limited_by_remaining_distance(self):
        experiment = self.fixed_experiment(dt=10.0)
        experiment.observe(1.5)
        command = experiment.command()
        self.assertAlmostEqual(command.speed_mps, 0.05)
        self.assertLessEqual(command.speed_mps * experiment.config.dt,
                             experiment.config.length_m - experiment.x)

    def test_all_policies_share_battery_and_thermal_interlocks(self):
        for policy in ("fuzzy", "fixed_moderate", "fixed_intensive"):
            for battery, temperature, reason in (
                (15, 30, "low_battery"),
                (80, 55, "high_temperature"),
                (15, 55, "low_battery_and_high_temperature"),
            ):
                with self.subTest(policy=policy, battery=battery, temperature=temperature):
                    experiment = Experiment(Config(policy=policy, battery_percent=battery,
                                                   temperature_c=temperature))
                    command = experiment.command()
                    self.assertEqual(command.reason, reason)
                    self.assertEqual((command.brush_percent, command.speed_mps), (0, 0))

    def test_capacity_discharge_triggers_next_command_interlock(self):
        experiment = self.fixed_experiment(battery_percent=15.01, battery_capacity_wh=0.01)
        self.assertGreater(experiment.command().speed_mps, 0)
        experiment.observe(0.01, dt=1)
        self.assertEqual(experiment.battery, 0)
        self.assertEqual(experiment.command().reason, "low_battery")

    def test_sensor_reads_current_initial_zone_and_manual_override(self):
        experiment = self.fixed_experiment()
        experiment.command()
        experiment.observe(0.5, dt=5)
        self.assertEqual(experiment.dust_sensor, 100)
        experiment.observe(1.1, dt=6)
        self.assertEqual(experiment.dust_sensor, 50)
        experiment.manual_dust = 37
        self.assertEqual(experiment.dust_sensor, 37)
        experiment.manual_dust = None
        self.assertEqual(experiment.dust_sensor, 50)

    def test_config_rejects_empty_invalid_and_nonfinite_values(self):
        for dust_profile in ((), (-1,), (101,), (float("nan"),), (float("inf"),)):
            with self.subTest(dust_profile=dust_profile):
                with self.assertRaises(ValueError):
                    Config(dust_profile=dust_profile)
        for name in ("zone_length_m", "battery_capacity_wh", "dt", "max_brush_rpm", "stall_timeout_s"):
            for value in (0, -1, float("nan"), float("inf")):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        Config(**{name: value})
        for changes in ({"battery_percent": -1}, {"battery_percent": 101},
                        {"temperature_c": -1}, {"temperature_c": 81},
                        {"policy": "unknown"}):
            with self.subTest(changes=changes):
                with self.assertRaises(ValueError):
                    Config(**changes)

    def test_observe_rejects_invalid_pose_and_timestep_without_advancing(self):
        experiment = self.fixed_experiment()
        for position, dt in ((float("nan"), 1), (float("inf"), 1),
                             (0, 0), (0, -1), (0, float("nan")), (0, float("inf"))):
            with self.subTest(position=position, dt=dt):
                with self.assertRaises(ValueError):
                    experiment.observe(position, dt)
                self.assertEqual(experiment.elapsed_s, 0)
                self.assertEqual(experiment.x, 0)


if __name__ == "__main__":
    unittest.main()

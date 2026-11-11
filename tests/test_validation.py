"""Synthetic file fixtures test the log checker; no physics execution is implied."""

import csv
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import validate_isaac


class ValidationTests(unittest.TestCase):
    def fixture(self, directory, scenario="normal", poses=(0.0, 3.0, 6.0), summary_changes=None, commands=None):
        directory.mkdir(parents=True, exist_ok=True)
        reason = validate_isaac.EXPECTED_STOPS[scenario]
        summary = {"backend": "isaac_sim_physx", "scenario": scenario, "status": reason,
                   "physics_steps": 2, "pose_samples": 2, "actual_position_m": poses[-1]}
        summary.update(summary_changes or {})
        (directory / "summary.json").write_text(json.dumps(summary))
        (directory / "manifest.json").write_text(json.dumps({"config": {"dust_profile": [5] * 6, "zone_length_m": 1}}))
        with (directory / "telemetry.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("x_m", "brush_command_percent", "speed_command_mps", "status"))
            for index, pose in enumerate(poses):
                brush, speed = commands or (0.0, 0.0)
                writer.writerow((pose, brush, speed, reason if index == len(poses) - 1 else "running"))

    def test_expected_stops_pass_for_each_scenario(self):
        with tempfile.TemporaryDirectory() as temporary:
            for scenario in validate_isaac.EXPECTED_STOPS:
                with self.subTest(scenario=scenario):
                    directory = Path(temporary) / scenario
                    poses = (0, 1, 6) if scenario in ("normal", "heavy_dust") else (0, 1, 2)
                    if scenario in ("low_battery", "overheated"):
                        poses = (0, 0, 0)
                    self.fixture(directory, scenario, poses=poses)
                    result = validate_isaac.validate_result(directory, scenario)
                    self.assertTrue(result["passed"], result["errors"])
                    self.assertEqual(result["telemetry_rows"], 3)

    def test_missing_artifacts_and_nonzero_launcher_exit_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = validate_isaac.validate_result(temporary, "normal", returncode=2)
            self.assertFalse(result["passed"])
            errors = " ".join(result["errors"])
            self.assertIn("return code", errors)
            self.assertIn("summary.json", errors)
            self.assertIn("manifest.json", errors)
            self.assertIn("telemetry.csv", errors)

    def test_wrong_stop_and_no_physics_evidence_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            for changes in ({"status": "timeout"}, {"physics_steps": 0}, {"pose_samples": 0},
                            {"physics_steps": True}, {"backend": "controller_only"},
                            {"error": "scene construction failed"}, {"pose_samples": 999},
                            {"physics_steps": float("nan")}):
                with self.subTest(changes=changes):
                    self.fixture(Path(temporary), summary_changes=changes)
                    self.assertFalse(validate_isaac.validate_result(temporary, "normal")["passed"])

    def test_nonfinite_and_out_of_bounds_poses_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            for pose in (float("nan"), float("inf"), -0.021, 6.021):
                with self.subTest(pose=pose):
                    self.fixture(Path(temporary), poses=(0, pose, 1))
                    result = validate_isaac.validate_result(temporary, "normal")
                    self.assertFalse(result["passed"])
                    self.assertIn("telemetry row 2", " ".join(result["errors"]))

    def test_initial_safety_stop_rejects_any_nonzero_or_nonfinite_motor_command(self):
        with tempfile.TemporaryDirectory() as temporary:
            for scenario in ("low_battery", "overheated"):
                for command in ((1, 0), (0, 0.1), (float("nan"), 0), (0, float("inf"))):
                    with self.subTest(scenario=scenario, command=command):
                        self.fixture(Path(temporary), scenario=scenario, poses=(0, 0), commands=command)
                        self.assertFalse(validate_isaac.validate_result(temporary, scenario)["passed"])

    def test_bad_json_and_missing_csv_columns_fail_without_traceback(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.fixture(directory)
            (directory / "summary.json").write_text("{")
            (directory / "telemetry.csv").write_text("unrelated\nvalue\n")
            result = validate_isaac.validate_result(directory, "normal")
            self.assertFalse(result["passed"])
            self.assertIn("required telemetry columns", " ".join(result["errors"]))

    def test_completion_requires_pose_near_end_of_panel(self):
        with tempfile.TemporaryDirectory() as temporary:
            for scenario in ("normal", "heavy_dust"):
                with self.subTest(scenario=scenario):
                    self.fixture(Path(temporary), scenario=scenario, poses=(0, 1, 2))
                    result = validate_isaac.validate_result(temporary, scenario)
                    self.assertFalse(result["passed"])
                    self.assertIn("before reaching the panel end", " ".join(result["errors"]))

    def test_final_motor_commands_must_be_zero_for_every_scenario(self):
        with tempfile.TemporaryDirectory() as temporary:
            for scenario in validate_isaac.EXPECTED_STOPS:
                with self.subTest(scenario=scenario):
                    self.fixture(Path(temporary), scenario=scenario, commands=(10, 0.1))
                    result = validate_isaac.validate_result(temporary, scenario)
                    self.assertFalse(result["passed"])
                    self.assertIn("last telemetry row", " ".join(result["errors"]))

    def test_final_summary_pose_must_match_last_telemetry_sample(self):
        with tempfile.TemporaryDirectory() as temporary:
            self.fixture(Path(temporary), summary_changes={"actual_position_m": 5.99})
            result = validate_isaac.validate_result(temporary, "normal")
            self.assertFalse(result["passed"])
            self.assertIn("pose disagrees with summary", " ".join(result["errors"]))

    def test_macos_fails_before_spawning_or_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "no_simulation_results"
            with patch.object(validate_isaac.platform, "system", return_value="Darwin"), patch.object(validate_isaac.subprocess, "run") as spawn, contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as exit_result:
                    validate_isaac.main(["--output-dir", str(output)])
            self.assertEqual(exit_result.exception.code, 2)
            spawn.assert_not_called()
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

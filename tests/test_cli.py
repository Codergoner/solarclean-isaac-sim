"""GPU-free CLI checks; these never import or launch Isaac Sim."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_isaac


class CliTests(unittest.TestCase):
    def config(self, *arguments):
        return run_isaac.make_config(run_isaac.parser().parse_args(list(arguments)))

    def test_scenario_presets_and_explicit_overrides(self):
        self.assertEqual(self.config("--scenario", "heavy_dust").dust_profile, (90.0,) * 6)
        self.assertEqual(self.config("--scenario", "low_battery").battery_percent, 12.0)
        self.assertEqual(self.config("--scenario", "overheated").temperature_c, 60.0)
        config = self.config("--scenario", "heavy_dust", "--dust-profile", "10, 30,90", "--battery", "45", "--temperature", "40", "--policy", "fixed_intensive", "--capacity-wh", "20")
        self.assertEqual(config.dust_profile, (10.0, 30.0, 90.0))
        self.assertEqual(config.battery_percent, 45.0)
        self.assertEqual(config.temperature_c, 40.0)
        self.assertEqual(config.policy, "fixed_intensive")
        self.assertEqual(config.battery_capacity_wh, 20.0)

    def test_invalid_numeric_configuration_is_rejected_before_launch(self):
        for arguments in (
            ("--dust-profile", ""), ("--dust-profile", "1,,3"),
            ("--dust-profile", "100,101"), ("--dust-profile", "nan"),
            ("--battery", "-1"), ("--battery", "101"),
            ("--temperature", "81"), ("--temperature", "nan"),
            ("--capacity-wh", "0"), ("--capacity-wh", "inf"),
            ("--duration", "0"), ("--duration", "-1"),
            ("--duration", "nan"), ("--duration", "inf"),
        ):
            with self.subTest(arguments=arguments):
                with self.assertRaises(ValueError):
                    self.config(*arguments)

    def test_headless_screenshot_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "GUI viewport"):
            self.config("--headless", "--screenshot")

    def test_environment_report_does_not_claim_gpu_compatibility(self):
        with patch.object(run_isaac.platform, "system", return_value="Darwin"), patch.object(run_isaac.importlib.util, "find_spec", return_value=None):
            report = run_isaac.environment_report()
        self.assertFalse(report["supported_os_family"])
        self.assertFalse(report["isaacsim_package_found"])
        self.assertIn("not_checked", report["gpu_compatibility"])

    def test_environment_cli_does_not_call_run(self):
        stream = io.StringIO()
        with patch.object(run_isaac, "run") as launch, contextlib.redirect_stdout(stream):
            result = run_isaac.main(["--check-environment"])
        self.assertEqual(result, 0)
        launch.assert_not_called()
        self.assertEqual(json.loads(stream.getvalue())["target_isaac_sim"], "6.2.0")

    def test_help_is_available_without_isaac_and_creates_no_run_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [sys.executable, str(Path(run_isaac.__file__)), "--help"],
                cwd=temporary, text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0)
            self.assertIn("--check-environment", result.stdout)
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_macos_launch_fails_before_creating_evidence_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "must_not_exist"
            arguments = run_isaac.parser().parse_args(["--output-dir", str(output)])
            with patch.object(run_isaac.platform, "system", return_value="Darwin"):
                with self.assertRaisesRegex(RuntimeError, "cannot run natively on macOS"):
                    run_isaac.run(arguments, run_isaac.make_config(arguments))
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()

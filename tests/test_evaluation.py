"""Reproducibility checks for the report's controller-only experiment."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import evaluate


class EvaluationTests(unittest.TestCase):
    def test_report_comparison_totals(self):
        summary = evaluate.summarize(evaluate.zone_rows())
        # Values rounded in the supplied report; tolerances match its precision.
        expected = {
            "fuzzy": (0.513, 185.6, 44.4, 139.0),
            "fixed_moderate": (0.514, 216.0, 37.5, 127.3),
            "fixed_intensive": (0.797, 237.5, 60.0, 140.0),
        }
        for policy, (energy, removal, duration, heavy_removal) in expected.items():
            with self.subTest(policy=policy):
                result = summary["policies"][policy]
                self.assertAlmostEqual(result["energy_proxy_wh"], energy, delta=0.0006)
                self.assertAlmostEqual(result["removed_dust_index_proxy"], removal, delta=0.06)
                self.assertAlmostEqual(result["duration_s"], duration, delta=0.06)
                self.assertAlmostEqual(result["heavy_zone_removed_dust_index_proxy"], heavy_removal, delta=0.06)
                self.assertAlmostEqual(
                    result["removed_dust_index_proxy"] + result["remaining_dust_index_proxy"],
                    sum(evaluate.DUST_PROFILE),
                )

    def test_original_seven_scenarios(self):
        scenarios = evaluate.scenario_rows()
        self.assertEqual(len(scenarios), 7)
        # The report rounds commands to one brush decimal and three speed decimals.
        expected = ((15.5, 0.269), (50.0, 0.190), (84.5, 0.072), (63.0, 0.078), (50.0, 0.074), (0.0, 0.0), (0.0, 0.0))
        for row, (brush, speed) in zip(scenarios, expected):
            with self.subTest(scenario=row["scenario"]):
                self.assertAlmostEqual(row["brush_percent"], brush, delta=0.06)
                self.assertAlmostEqual(row["speed_mps"], speed, delta=0.0006)
                self.assertEqual(row["backend"], "controller_only")
                self.assertEqual(row["calibration"], "uncalibrated")
        self.assertTrue(all(row["safety_interlock"] for row in scenarios[-2:]))
        self.assertTrue(all(row["brush_percent"] == row["speed_mps"] == 0 for row in scenarios[-2:]))

    def test_original_proxy_formulas_and_stops(self):
        self.assertAlmostEqual(evaluate.electric_energy(1, 80, 0.16), 0.08564814814814815)
        self.assertAlmostEqual(evaluate.cleaning_effect(100, 80, 0.16), 77.14434522374276)
        self.assertEqual(evaluate.cleaning_effect(100, 0, 0.2), 0)
        self.assertEqual(evaluate.cleaning_effect(100, 80, 0), 0)
        self.assertEqual(evaluate.electric_energy(1, 80, 0), 0)
        self.assertAlmostEqual(evaluate.electric_energy(2, 80, 0.16), 2 * evaluate.electric_energy(1, 80, 0.16))

    def test_all_rules_export_actual_controller_mapping(self):
        rules = evaluate.rule_rows()
        self.assertEqual(len(rules), 27)
        combinations = {
            (row["dust_class_index"], row["battery_class_index"], row["temperature_class_index"])
            for row in rules
        }
        self.assertEqual(len(combinations), 27)
        for row in rules:
            self.assertEqual(
                (row["brush_class_index"], row["speed_class_index"]),
                evaluate.rule_map(row["dust_class_index"], row["battery_class_index"], row["temperature_class_index"]),
            )

    def test_artifacts_are_deterministic_and_truthfully_labelled(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "comparison"
            summary = evaluate.evaluate(output)
            files = {path.name: path.read_bytes() for path in output.iterdir()}
            self.assertEqual(set(files), {"scenarios.csv", "zone_comparison.csv", "rule_base.csv", "summary.json", "overview.svg"})
            self.assertEqual(summary["backend"], "controller_only")
            self.assertEqual(summary["calibration"], "uncalibrated")
            self.assertIs(summary["physics_simulation_executed"], False)
            self.assertEqual(json.loads((output / "summary.json").read_text()), summary)
            for filename, expected_count in (("scenarios.csv", 7), ("zone_comparison.csv", 18), ("rule_base.csv", 27)):
                with (output / filename).open(newline="") as handle:
                    self.assertEqual(len(list(csv.DictReader(handle))), expected_count)
            ET.fromstring(files["overview.svg"])
            self.assertIn(b"uncalibrated", files["overview.svg"])
            self.assertIn(b"proxy", files["overview.svg"])
            evaluate.evaluate(output)
            self.assertEqual(files, {path.name: path.read_bytes() for path in output.iterdir()})

    def test_cli_rejects_a_file_as_output_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "existing_file"
            output.write_text("preserve me", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(Path(evaluate.__file__)), "--output-dir", str(output)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("Evaluation failed", result.stderr)
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(output.read_text(), "preserve me")


if __name__ == "__main__":
    unittest.main()

"""Regression tests for the report controller and its simulator-facing API."""

from dataclasses import FrozenInstanceError
from itertools import product
from math import fsum
import unittest

from solarclean.controller import (
    BATTERY, BRUSH, DUST, FuzzyController, RULES, SPEED, TEMP, U, U_SET,
    V, V_SET, inference, rule_map, trap, tri,
)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.controller = FuzzyController()

    def test_report_scenarios(self):
        # Table 4.2 is rounded to 0.1% and 0.001 m/s. Exact fixtures below also
        # preserve the supplied prototype's finer numerical output.
        scenarios = (
            ((10, 90, 28), (15.529617304492511, 0.26895374220374224)),
            ((50, 70, 42), (50.0, 0.19)),
            ((90, 90, 28), (84.4703826955075, 0.07185686015831134)),
            ((85, 90, 51), (63.01954441192755, 0.07814671737389911)),
            ((85, 25, 30), (50.0, 0.07388892546827529)),
            ((80, 90, 60), (0.0, 0.0)),
            ((80, 12, 30), (0.0, 0.0)),
        )
        for inputs, expected in scenarios:
            with self.subTest(inputs=inputs):
                outputs = inference(*inputs)
                self.assertAlmostEqual(outputs[0], expected[0], places=10)
                self.assertAlmostEqual(outputs[1], expected[1], places=12)

    def test_all_27_rule_mappings(self):
        expected = (
            (0, 1), (0, 1), (0, 0), (0, 2), (0, 2), (0, 1),
            (0, 2), (0, 2), (0, 1),
            (0, 0), (0, 0), (0, 0), (1, 1), (1, 1), (0, 0),
            (1, 1), (1, 1), (0, 0),
            (1, 0), (1, 0), (0, 0), (2, 0), (2, 0), (1, 0),
            (2, 0), (2, 0), (1, 0),
        )
        antecedents = tuple(product(range(3), repeat=3))
        self.assertEqual(len(RULES), 27)
        self.assertEqual(len({(r.dust, r.battery, r.temperature) for r in RULES}), 27)
        for rule, inputs, output in zip(RULES, antecedents, expected):
            with self.subTest(antecedents=inputs):
                self.assertEqual((rule.dust, rule.battery, rule.temperature), inputs)
                self.assertEqual((rule.brush, rule.speed), output)
                self.assertEqual(rule_map(*inputs), output)

    def test_safety_interlocks_are_inclusive_and_report_reasons(self):
        for dust in (0, 50, 100):
            for battery, temperature, reason in (
                (15, 0, "low_battery"),
                (0, 54.999, "low_battery"),
                (100, 55, "high_temperature"),
                (100, 80, "high_temperature"),
                (15, 55, "low_battery_and_high_temperature"),
            ):
                with self.subTest(dust=dust, battery=battery, temperature=temperature):
                    result = self.controller.infer(dust, battery, temperature)
                    self.assertEqual(result.outputs, (0.0, 0.0))
                    self.assertEqual(result.stop_reason, reason)
                    self.assertTrue(result.stopped)
                    self.assertEqual(result.active_rules, ())
        for inputs in ((100, 15.000001, 30), (100, 100, 54.999999)):
            result = self.controller.infer(*inputs)
            self.assertFalse(result.stopped)
            self.assertGreater(result.brush_percent, 0.0)
            self.assertGreater(result.speed_mps, 0.0)

    def test_invalid_sensor_values(self):
        for index, maximum in enumerate((100, 100, 80)):
            for value in (-0.001, maximum + 0.001, float("nan"), float("inf"),
                          -float("inf"), 10 ** 500):
                inputs = [50, 90, 30]
                inputs[index] = value
                with self.subTest(index=index, value=value):
                    with self.assertRaises(ValueError):
                        self.controller.infer(*inputs)
            for value in (True, False, "50", None, [], complex(1, 0)):
                inputs = [50, 90, 30]
                inputs[index] = value
                with self.subTest(index=index, value=value):
                    with self.assertRaises(TypeError):
                        self.controller.infer(*inputs)
        # Validate every sensor even when an interlock would command a stop.
        with self.assertRaises(ValueError):
            self.controller.infer(-1, 0, 60)
        with self.assertRaises(TypeError):
            self.controller.infer("unavailable", 0, 60)

    def test_membership_shapes_and_endpoint_coverage(self):
        self.assertEqual([m(0) for m in DUST], [1.0, 0.0, 0.0])
        self.assertEqual([m(100) for m in DUST], [0.0, 0.0, 1.0])
        self.assertEqual([m(50) for m in DUST], [0.0, 1.0, 0.0])
        self.assertEqual([m(42.5) for m in TEMP], [0.0, 1.0, 0.0])
        self.assertEqual([m(80) for m in TEMP], [0.0, 0.0, 1.0])
        self.assertEqual([m(0.19) for m in SPEED], [0.0, 1.0, 0.0])
        self.assertEqual([m(100) for m in BRUSH], [0.0, 0.0, 1.0])
        self.assertAlmostEqual(tri(37.5, 25, 50, 75), 0.5)
        self.assertAlmostEqual(trap(32.5, 0, 0, 20, 45), 0.5)
        for memberships, maximum in ((DUST, 100), (BATTERY, 100), (TEMP, 80)):
            for step in range(maximum * 10 + 1):
                x = step / 10.0
                grades = [m(x) for m in memberships]
                self.assertTrue(all(0 <= grade <= 1 for grade in grades))
                self.assertGreater(max(grades), 0.0)

    def test_sample_grids_match_report_resolution(self):
        self.assertEqual(len(U), 1001)
        self.assertEqual(len(V), 1201)
        self.assertEqual((U[0], U[-1]), (0.0, 100.0))
        self.assertEqual((V[0], V[-1]), (0.0, 0.3))
        self.assertAlmostEqual(U[1] - U[0], 0.1)
        self.assertAlmostEqual(V[1] - V[0], 0.00025)

    def test_normal_policy_increases_brushing_and_slows_for_heavy_dust(self):
        light = self.controller.infer(10, 90, 28)
        medium = self.controller.infer(50, 90, 28)
        heavy = self.controller.infer(90, 90, 28)
        self.assertLess(light.brush_percent, medium.brush_percent)
        self.assertLess(medium.brush_percent, heavy.brush_percent)
        self.assertGreater(light.speed_mps, medium.speed_mps)
        self.assertGreater(medium.speed_mps, heavy.speed_mps)
        self.assertLess(self.controller.infer(90, 25, 28).brush_percent, heavy.brush_percent)
        self.assertLess(self.controller.infer(90, 90, 51).brush_percent, heavy.brush_percent)

    def test_overlapping_rule_diagnostics_and_immutable_results(self):
        result = self.controller.infer(35, 35, 35)
        self.assertEqual(len(result.active_rules), 8)
        for activation in result.active_rules:
            rule = activation.rule
            self.assertAlmostEqual(activation.strength,
                                   min(DUST[rule.dust](35), BATTERY[rule.battery](35),
                                       TEMP[rule.temperature](35)))
        with self.assertRaises(FrozenInstanceError):
            result.brush_percent = 10
        with self.assertRaises(FrozenInstanceError):
            result.active_rules[0].strength = 0

    def test_consequent_aggregation_matches_original_per_rule_algorithm(self):
        # Independent slow aggregation follows the original prototype literally:
        # clip every fired rule before taking max. It guards the optimization
        # that combines firing strengths by consequent before sampling outputs.
        for inputs in ((35, 35, 35), (63, 63, 49), (77, 16, 54), (0, 100, 0)):
            grades = [tuple(m(value) for m in sets)
                      for sets, value in zip((DUST, BATTERY, TEMP), inputs)]
            expected = []
            for samples, curves, attribute in ((U, U_SET, "brush"), (V, V_SET, "speed")):
                aggregate = [0.0] * len(samples)
                for rule in RULES:
                    strength = min(grades[0][rule.dust], grades[1][rule.battery],
                                   grades[2][rule.temperature])
                    curve = curves[getattr(rule, attribute)]
                    aggregate = [max(existing, min(strength, membership))
                                 for existing, membership in zip(aggregate, curve)]
                expected.append(fsum(x * m for x, m in zip(samples, aggregate)) / fsum(aggregate))
            actual = inference(*inputs)
            self.assertAlmostEqual(actual[0], expected[0], places=12)
            self.assertAlmostEqual(actual[1], expected[1], places=14)

    def test_fuzzy_transitions_are_continuous_outside_interlocks(self):
        epsilon = 1e-5
        for index, boundaries in ((0, (20, 25, 45, 50, 55, 75, 80)),
                                  (1, (20, 25, 45, 50, 55, 75, 80)),
                                  (2, (25, 30, 40, 42.5, 45))):
            for boundary in boundaries:
                left = [60, 70, 35]
                right = left.copy()
                left[index] = boundary - epsilon
                right[index] = boundary + epsilon
                low = inference(*left)
                high = inference(*right)
                with self.subTest(input=index, boundary=boundary):
                    self.assertLess(abs(low[0] - high[0]), 0.001)
                    self.assertLess(abs(low[1] - high[1]), 0.00001)


if __name__ == "__main__":
    unittest.main()

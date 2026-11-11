"""The report's 27-rule Mamdani controller, with no third-party dependencies.

Dust is a normalized index, battery is percent, and temperature is degrees C.
Brush duty is percent; travel speed is metres per second. The membership
functions, output sample grids, and interlocks match the supplied prototype.
These are demonstration control settings, not validated hardware limits.
"""

from dataclasses import dataclass
from functools import partial
from itertools import product
from math import fsum, isfinite
from numbers import Real
from typing import Callable, Optional, Tuple


def tri(x: float, a: float, b: float, c: float) -> float:
    """Scalar triangular membership, including the prototype's shoulders."""
    rise = 1.0 if b == a else (x - a) / (b - a)
    fall = 1.0 if c == b else (c - x) / (c - b)
    return max(0.0, min(rise, fall))


def trap(x: float, a: float, b: float, c: float, d: float) -> float:
    """Scalar trapezoidal membership, including flat left/right shoulders."""
    rise = 1.0 if b == a else max(0.0, min(1.0, (x - a) / (b - a)))
    fall = 1.0 if d == c else max(0.0, min(1.0, (d - x) / (d - c)))
    return min(rise, fall)


Membership = Callable[[float], float]
DUST: Tuple[Membership, ...] = (
    partial(trap, a=0, b=0, c=20, d=45),
    partial(tri, a=25, b=50, c=75),
    partial(trap, a=55, b=80, c=100, d=100),
)
BATTERY: Tuple[Membership, ...] = DUST
TEMP: Tuple[Membership, ...] = (
    partial(trap, a=0, b=0, c=25, d=40),
    partial(tri, a=30, b=42.5, c=55),
    partial(trap, a=45, b=60, c=80, d=80),
)
BRUSH: Tuple[Membership, ...] = (
    partial(trap, a=0, b=0, c=15, d=40),
    partial(tri, a=25, b=50, c=75),
    partial(trap, a=60, b=85, c=100, d=100),
)
SPEED: Tuple[Membership, ...] = (
    partial(trap, a=0, b=0, c=0.10, d=0.17),
    partial(tri, a=0.12, b=0.19, c=0.26),
    partial(trap, a=0.22, b=0.27, c=0.30, d=0.30),
)
U: Tuple[float, ...] = tuple(i * 0.1 for i in range(1001))
V: Tuple[float, ...] = tuple(i * 0.00025 for i in range(1201))
U_SET: Tuple[Tuple[float, ...], ...] = tuple(tuple(m(x) for x in U) for m in BRUSH)
V_SET: Tuple[Tuple[float, ...], ...] = tuple(tuple(m(x) for x in V) for m in SPEED)
BATTERY_STOP_PERCENT = 15.0
TEMPERATURE_STOP_C = 55.0


def rule_map(d: int, b: int, t: int) -> Tuple[int, int]:
    """Map low/medium/high (0/1/2) antecedents to brush/speed classes."""
    if any(isinstance(value, bool) or not isinstance(value, int) or value not in (0, 1, 2)
           for value in (d, b, t)):
        raise ValueError("rule class indices must be integers 0, 1, or 2")
    reduction = int(b == 0) + int(t == 2)
    return max(0, min(2, d - reduction)), max(0, min(2, 2 - d - reduction))


@dataclass(frozen=True)
class Rule:
    """One rule; class indices are low/cool/slow=0, medium/warm=1, high/hot/fast=2."""

    dust: int
    battery: int
    temperature: int
    brush: int
    speed: int


RULES: Tuple[Rule, ...] = tuple(
    Rule(d, b, t, *rule_map(d, b, t)) for d, b, t in product(range(3), repeat=3)
)


@dataclass(frozen=True)
class RuleActivation:
    """A rule and its positive minimum-antecedent firing strength."""

    rule: Rule
    strength: float


@dataclass(frozen=True)
class ControlResult:
    brush_percent: float
    speed_mps: float
    stop_reason: Optional[str]
    active_rules: Tuple[RuleActivation, ...]

    @property
    def stopped(self) -> bool:
        return self.stop_reason is not None

    @property
    def outputs(self) -> Tuple[float, float]:
        return self.brush_percent, self.speed_mps


def _sensor(name: str, value: Real, maximum: float) -> float:
    # Reject strings and booleans instead of silently treating them as sensors.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, not {type(value).__name__}")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite and between 0 and {maximum:g}") from exc
    if not isfinite(number) or not 0.0 <= number <= maximum:
        raise ValueError(f"{name} must be finite and between 0 and {maximum:g}")
    return number


def _centroid(samples: Tuple[float, ...], sets: Tuple[Tuple[float, ...], ...],
              heights: Tuple[float, ...]) -> float:
    # max_i min(h_i, membership_i(x)) is unchanged when rules sharing a
    # consequent are first combined with max. This avoids scanning all 27
    # clipped output sets at every inference while preserving Mamdani math.
    aggregate = tuple(max(min(height, curve[index]) for height, curve in zip(heights, sets))
                      for index in range(len(samples)))
    denominator = fsum(aggregate)
    if denominator < 1e-6:
        return 0.0
    return fsum(x * membership for x, membership in zip(samples, aggregate)) / denominator


class FuzzyController:
    """Stateless, reusable controller suitable for an Isaac simulation callback.

    ``infer`` raises TypeError for nonnumeric inputs and ValueError for nonfinite
    or out-of-range inputs. All three inputs are validated before the interlock
    is checked, so an invalid dust reading cannot be hidden by a low battery.
    """

    def infer(self, dust: Real, battery: Real, temperature: Real) -> ControlResult:
        dust = _sensor("dust", dust, 100.0)
        battery = _sensor("battery", battery, 100.0)
        temperature = _sensor("temperature", temperature, 80.0)
        low_battery = battery <= BATTERY_STOP_PERCENT
        high_temperature = temperature >= TEMPERATURE_STOP_C
        if low_battery or high_temperature:
            reason = ("low_battery_and_high_temperature" if low_battery and high_temperature
                      else "low_battery" if low_battery else "high_temperature")
            return ControlResult(0.0, 0.0, reason, ())

        dust_grades = tuple(m(dust) for m in DUST)
        battery_grades = tuple(m(battery) for m in BATTERY)
        temperature_grades = tuple(m(temperature) for m in TEMP)
        brush_heights = [0.0, 0.0, 0.0]
        speed_heights = [0.0, 0.0, 0.0]
        active = []
        for rule in RULES:
            strength = min(dust_grades[rule.dust], battery_grades[rule.battery],
                           temperature_grades[rule.temperature])
            if strength > 0.0:
                active.append(RuleActivation(rule, strength))
                brush_heights[rule.brush] = max(brush_heights[rule.brush], strength)
                speed_heights[rule.speed] = max(speed_heights[rule.speed], strength)

        if not active:
            return ControlResult(0.0, 0.0, "no_rule_activation", ())
        brush = _centroid(U, U_SET, tuple(brush_heights))
        speed = _centroid(V, V_SET, tuple(speed_heights))
        return ControlResult(brush, speed, None, tuple(active))


_DEFAULT_CONTROLLER = FuzzyController()


def inference(dust: Real, battery: Real, temperature: Real) -> Tuple[float, float]:
    """Compatibility function returning ``(brush_percent, speed_mps)``."""
    return _DEFAULT_CONTROLLER.infer(dust, battery, temperature).outputs


__all__ = [
    "BATTERY", "BATTERY_STOP_PERCENT", "BRUSH", "ControlResult", "DUST",
    "FuzzyController", "RULES", "Rule", "RuleActivation", "SPEED", "TEMP",
    "TEMPERATURE_STOP_C", "U", "U_SET", "V", "V_SET", "inference", "rule_map",
    "trap", "tri",
]

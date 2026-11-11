"""Application models shared by the Isaac front end and GPU-free tests.

Pose must come from the simulator. This module does not simulate rigid bodies.
Dust, electrical draw and battery discharge are explicitly uncalibrated proxies.
"""
from dataclasses import dataclass
import math
from numbers import Real

from .controller import FuzzyController


@dataclass(frozen=True)
class Config:
    dust_profile: tuple = (5.0, 20.0, 35.0, 55.0, 75.0, 90.0)
    zone_length_m: float = 1.0
    battery_percent: float = 80.0
    temperature_c: float = 30.0
    battery_capacity_wh: float = 40.0
    dt: float = 1.0 / 60.0
    max_brush_rpm: float = 300.0
    stall_timeout_s: float = 1.5
    policy: str = "fuzzy"

    def __post_init__(self):
        if not self.dust_profile:
            raise ValueError("dust_profile must contain at least one zone")
        for value in self.dust_profile:
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 100:
                raise ValueError("dust indices must be finite and in [0, 100]")
        object.__setattr__(self, "dust_profile", tuple(float(value) for value in self.dust_profile))
        for name in ("zone_length_m", "battery_capacity_wh", "dt", "max_brush_rpm", "stall_timeout_s"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
                raise ValueError(name + " must be positive and finite")
        FuzzyController().infer(0, self.battery_percent, self.temperature_c)
        if self.policy not in ("fuzzy", "fixed_moderate", "fixed_intensive"):
            raise ValueError("unknown control policy")

    @property
    def length_m(self):
        return len(self.dust_profile) * self.zone_length_m


@dataclass(frozen=True)
class Command:
    brush_percent: float
    speed_mps: float
    reason: str = "running"
    active_rules: int = 0


class Experiment:
    """One forward cleaning pass; a new object starts a new experiment.

    A virtual look-ahead dust sensor reads the initial dust in the current zone.
    Removal is accumulated only over newly swept distance, preventing duplicate
    cleaning credit during jitter, backward motion, or a repeated pose sample.
    """

    def __init__(self, config=None):
        self.config = config or Config()
        self.controller = FuzzyController()
        self.battery = self.config.battery_percent
        self.temperature = self.config.temperature_c
        self.remaining_dust = list(self.config.dust_profile)
        self.elapsed_s = 0.0
        self.energy_wh = 0.0
        self.x = 0.0
        self.swept_to = 0.0
        self.stalled_s = 0.0
        self.stop_reason = None
        self.events = []
        self.manual_dust = None
        self.last_command = Command(0.0, 0.0, "ready")

    @property
    def zone_index(self):
        return min(len(self.remaining_dust) - 1,
                   max(0, int(self.x / self.config.zone_length_m)))

    @property
    def dust_sensor(self):
        return self.config.dust_profile[self.zone_index] if self.manual_dust is None else self.manual_dust

    def stop(self, reason):
        if self.stop_reason is None:
            self.stop_reason = reason
            self.events.append({"time_s": self.elapsed_s, "x_m": self.x, "reason": reason})
        self.last_command = Command(0.0, 0.0, self.stop_reason)
        return self.last_command

    def command(self, *, emergency=False, edge_detected=False):
        if self.stop_reason:
            return self.stop(self.stop_reason)
        if emergency:
            return self.stop("emergency_stop")
        if edge_detected:
            return self.stop("edge_detected")
        if self.x < -0.02 or self.x > self.config.length_m + 0.02:
            return self.stop("rail_bounds_violation")
        if self.x >= self.config.length_m - 0.005:
            return self.stop("completed")
        result = self.controller.infer(self.dust_sensor, self.battery, self.temperature)
        if result.stop_reason:
            return self.stop(result.stop_reason)
        u, v = result.brush_percent, result.speed_mps
        if self.config.policy == "fixed_moderate":
            u, v = 80.0, 0.16
        elif self.config.policy == "fixed_intensive":
            u, v = 85.0, 0.10
        # Reduce the final target as the physical end limit approaches.
        v = min(v, max(0.0, (self.config.length_m - self.x) / self.config.dt))
        self.last_command = Command(u, v, active_rules=len(result.active_rules))
        return self.last_command

    def observe(self, actual_x_m, dt=None):
        """Advance proxies after one actual physics step, using measured carriage x."""
        dt = self.config.dt if dt is None else dt
        if any(isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value)
               for value in (actual_x_m, dt)) or dt <= 0:
            raise ValueError("pose and positive timestep must be finite")
        previous_x = self.x
        self.x = float(actual_x_m)
        self.elapsed_s += dt
        u, v = self.last_command.brush_percent, self.last_command.speed_mps
        # Command-based motor model. This is NOT solver work/torque measurement.
        power_w = 0.0 if u == 0 and v == 0 else 12 + 30 * (v / 0.3) ** 2 + 45 * (u / 100) ** 2
        delta_wh = power_w * dt / 3600.0
        self.energy_wh += delta_wh
        self.battery = max(0.0, self.battery - 100 * delta_wh / self.config.battery_capacity_wh)
        end = min(self.config.length_m, max(0.0, self.x))
        start = self.swept_to
        # Only moving brush passes receive cleaning credit. Mark uncleaned,
        # unpowered travel as swept as well; it cannot earn credit retrospectively.
        if end > start:
            if u > 0 and v > 0:
                actual_speed = max(1e-9, abs(self.x - previous_x) / dt)
                fraction = min(0.99, 0.92 * math.sqrt(u / 100) * min(1.0, 0.15 / actual_speed))
                for i, initial in enumerate(self.config.dust_profile):
                    left = i * self.config.zone_length_m
                    overlap = max(0.0, min(end, left + self.config.zone_length_m) - max(start, left))
                    removal = initial * fraction * overlap / self.config.zone_length_m
                    self.remaining_dust[i] = max(0.0, self.remaining_dust[i] - removal)
            self.swept_to = end
        if v > 0.02 and abs(self.x - previous_x) / dt < 0.005:
            self.stalled_s += dt
        else:
            self.stalled_s = 0.0
        if self.stalled_s >= self.config.stall_timeout_s:
            self.stop("blocked_travel")
        return self.telemetry((self.x - previous_x) / dt, power_w)

    def telemetry(self, actual_speed_mps=0.0, power_w=0.0):
        return {
            "time_s": self.elapsed_s, "x_m": self.x,
            "actual_speed_mps": actual_speed_mps,
            "zone": self.zone_index + 1, "dust_sensor_index": self.dust_sensor,
            "battery_percent": self.battery, "temperature_c": self.temperature,
            "brush_command_percent": self.last_command.brush_percent,
            "speed_command_mps": self.last_command.speed_mps,
            "brush_target_rpm": self.last_command.brush_percent / 100 * self.config.max_brush_rpm,
            "power_proxy_w": power_w, "energy_proxy_wh": self.energy_wh,
            "dust_removed_proxy_index": sum(self.config.dust_profile) - sum(self.remaining_dust),
            "active_rules": self.last_command.active_rules,
            "status": self.stop_reason or self.last_command.reason,
        }

    def summary(self):
        return {
            "backend": "isaac_sim_physx", "target_isaac_sim": "6.2.0",
            "policy": self.config.policy, "status": self.stop_reason or "interrupted",
            "elapsed_s": self.elapsed_s, "actual_position_m": self.x,
            "energy_proxy_wh": self.energy_wh, "battery_percent": self.battery,
            "dust_initial_indices": list(self.config.dust_profile),
            "dust_remaining_proxy_indices": self.remaining_dust,
            "dust_removed_proxy_index": sum(self.config.dust_profile) - sum(self.remaining_dust),
            "events": self.events,
            "model_notice": "Dust, battery and energy are uncalibrated application proxies; pose is read from PhysX. No sensor/performance validation is implied.",
        }

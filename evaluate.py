"""Reproduce the report's controller-only, uncalibrated numerical case study.

This program does not import Isaac Sim, step a physics scene, or establish measured
cleaning or energy performance. Run it separately from the Isaac application.
"""

from __future__ import annotations

import argparse
import csv
from html import escape
from itertools import product
import json
import math
from pathlib import Path
from typing import Callable

from solarclean.controller import inference, rule_map


BACKEND = "controller_only"
CALIBRATION = "uncalibrated"
SCENARIOS = (
    ("Light soiling", 10.0, 90.0, 28.0),
    ("Medium soiling", 50.0, 70.0, 42.0),
    ("Heavy soiling", 90.0, 90.0, 28.0),
    ("Hot panel", 85.0, 90.0, 51.0),
    ("Low battery", 85.0, 25.0, 30.0),
    ("Temperature stop", 80.0, 90.0, 60.0),
    ("Battery stop", 80.0, 12.0, 30.0),
)
DUST_PROFILE = (5.0, 20.0, 35.0, 55.0, 75.0, 90.0)
ZONE_LENGTH_M = 1.0
BATTERY_PERCENT = 80.0
TEMPERATURE_C = 30.0
POLICIES = ("fuzzy", "fixed_moderate", "fixed_intensive")
POLICY_LABELS = {
    "fuzzy": "SolarClean fuzzy",
    "fixed_moderate": "Fixed moderate",
    "fixed_intensive": "Fixed intensive",
}
FIXED_COMMANDS = {"fixed_moderate": (80.0, 0.16), "fixed_intensive": (85.0, 0.10)}


def cleaning_effect(dust: float, brush_percent: float, speed_mps: float) -> float:
    """Original illustrative dust-index proxy; constants are not calibrated."""
    if speed_mps < 1e-6 or brush_percent < 1e-6:
        return 0.0
    fraction = 0.92 * math.sqrt(brush_percent / 100) * min(1.0, 0.15 / speed_mps)
    return dust * min(fraction, 0.99)


def electric_energy(length_m: float, brush_percent: float, speed_mps: float) -> float:
    """Original illustrative energy proxy in Wh, not measured electrical draw."""
    if speed_mps < 1e-6:
        return 0.0
    power_w = 12 + 30 * (speed_mps / 0.3) ** 2 + 45 * (brush_percent / 100) ** 2
    return power_w * (length_m / speed_mps) / 3600


def scenario_rows() -> list[dict]:
    rows = []
    for name, dust, battery, temperature in SCENARIOS:
        brush, speed = inference(dust, battery, temperature)
        rows.append({
            "backend": BACKEND,
            "calibration": CALIBRATION,
            "scenario": name,
            "dust_index": dust,
            "battery_percent": battery,
            "temperature_c": temperature,
            "brush_percent": brush,
            "speed_mps": speed,
            "safety_interlock": battery <= 15.0 or temperature >= 55.0,
        })
    return rows


def zone_rows() -> list[dict]:
    rows = []
    for zone, dust in enumerate(DUST_PROFILE, start=1):
        for policy in POLICIES:
            brush, speed = (
                inference(dust, BATTERY_PERCENT, TEMPERATURE_C)
                if policy == "fuzzy" else FIXED_COMMANDS[policy]
            )
            # Every policy in this fixed, safe experiment must finish each zone.
            if speed <= 0.0:
                raise ValueError(f"{policy} stopped in safe comparison zone {zone}")
            removed = cleaning_effect(dust, brush, speed)
            rows.append({
                "backend": BACKEND,
                "calibration": CALIBRATION,
                "policy": policy,
                "zone": zone,
                "length_m": ZONE_LENGTH_M,
                "initial_dust_index": dust,
                "battery_percent": BATTERY_PERCENT,
                "temperature_c": TEMPERATURE_C,
                "brush_percent": brush,
                "speed_mps": speed,
                "energy_proxy_wh": electric_energy(ZONE_LENGTH_M, brush, speed),
                "removed_dust_index_proxy": removed,
                "remaining_dust_index_proxy": dust - removed,
                "duration_s": ZONE_LENGTH_M / speed,
            })
    return rows


def rule_rows() -> list[dict]:
    rows = []
    levels = ("Low", "Medium", "High")
    temperatures = ("Cool", "Warm", "Hot")
    speeds = ("Slow", "Medium", "Fast")
    for index, (dust, battery, temperature) in enumerate(product(range(3), repeat=3), start=1):
        brush, speed = rule_map(dust, battery, temperature)
        rows.append({
            "rule": index,
            "dust_class": levels[dust],
            "battery_class": levels[battery],
            "temperature_class": temperatures[temperature],
            "brush_class": levels[brush],
            "speed_class": speeds[speed],
            "dust_class_index": dust,
            "battery_class_index": battery,
            "temperature_class_index": temperature,
            "brush_class_index": brush,
            "speed_class_index": speed,
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    policies = {}
    for policy in POLICIES:
        selected = [row for row in rows if row["policy"] == policy]
        policies[policy] = {
            "label": POLICY_LABELS[policy],
            "energy_proxy_wh": sum(row["energy_proxy_wh"] for row in selected),
            "removed_dust_index_proxy": sum(row["removed_dust_index_proxy"] for row in selected),
            "remaining_dust_index_proxy": sum(row["remaining_dust_index_proxy"] for row in selected),
            "heavy_zone_removed_dust_index_proxy": sum(
                row["removed_dust_index_proxy"] for row in selected if row["initial_dust_index"] >= 75
            ),
            "duration_s": sum(row["duration_s"] for row in selected),
        }
    intensive_energy = policies["fixed_intensive"]["energy_proxy_wh"]
    return {
        "backend": BACKEND,
        "calibration": CALIBRATION,
        "physics_simulation_executed": False,
        "description": "Controller-only calculations with uncalibrated cleaning and energy proxies.",
        "limitations": [
            "No Isaac physics scene is run by this evaluation.",
            "Dust removal and electrical energy are hypothetical application-level proxies.",
            "Results do not establish measured performance, field savings, or a universal advantage.",
            "Traversal time is length / commanded speed, without acceleration or contact effects.",
        ],
        "experiment": {
            "initial_dust_profile": list(DUST_PROFILE),
            "zone_length_m": ZONE_LENGTH_M,
            "battery_percent": BATTERY_PERCENT,
            "temperature_c": TEMPERATURE_C,
            "heavy_zone_minimum_initial_dust_index": 75.0,
            "fixed_commands": {
                name: {"brush_percent": command[0], "speed_mps": command[1]}
                for name, command in FIXED_COMMANDS.items()
            },
        },
        "proxy_models": {
            "removed_dust_index": "D * min(0.92 * sqrt(U/100) * min(1, 0.15/V), 0.99); zero at stopped brush/travel",
            "energy_wh": "(12 + 30*(V/0.30)^2 + 45*(U/100)^2) * length/(3600*V); zero at stopped travel",
            "duration_s": "length / commanded speed",
        },
        "policies": policies,
        "fuzzy_energy_proxy_reduction_vs_fixed_intensive_percent": (
            100 * (1 - policies["fuzzy"]["energy_proxy_wh"] / intensive_energy)
        ),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _overview_svg(summary: dict) -> str:
    """Create a dependency-free visual with explicitly labelled proxy metrics."""
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="790" viewBox="0 0 1100 790">',
        '<rect width="1100" height="790" fill="#f3f7fb"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#173148}.title{font-size:26px;font-weight:700}'
        '.subtitle{font-size:14px}.label{font-size:13px}.small{font-size:12px}.charttitle{font-size:17px;font-weight:700}</style>',
        '<text x="36" y="45" class="title">SolarClean controller validation</text>',
        '<text x="36" y="73" class="subtitle">Controller-only · uncalibrated proxy models · no Isaac physics measurements</text>',
    ]

    def txt(x: float, y: float, value: object, kind: str = "label", anchor: str = "start") -> None:
        parts.append(f'<text x="{x:g}" y="{y:g}" class="{kind}" text-anchor="{anchor}">{escape(str(value))}</text>')

    dust_values = tuple(range(0, 101, 5))
    commands = [inference(dust, BATTERY_PERCENT, TEMPERATURE_C) for dust in dust_values]

    def line_chart(x: float, title: str, values: list[float], maximum: float, suffix: str, color: str) -> None:
        y, width, height = 140.0, 430.0, 190.0
        txt(x, 117, title, "charttitle")
        for fraction in (0.0, 0.5, 1.0):
            grid_y = y + height * (1 - fraction)
            parts.append(f'<line x1="{x:g}" y1="{grid_y:g}" x2="{x + width:g}" y2="{grid_y:g}" stroke="#d6e0e9"/>')
            txt(x - 8, grid_y + 4, f"{maximum * fraction:g}", "small", "end")
        for dust in (0, 25, 50, 75, 100):
            txt(x + width * dust / 100, y + height + 20, dust, "small", "middle")
        points = " ".join(f"{x + width * d / 100:.2f},{y + height * (1 - v / maximum):.2f}" for d, v in zip(dust_values, values))
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3"/>')
        txt(x + width / 2, y + height + 43, "Dust index (B = 80%, T = 30°C)", "label", "middle")
        txt(x, y - 5, suffix, "small")

    line_chart(90, "Brush command", [command[0] for command in commands], 100.0, "%", "#157c78")
    line_chart(615, "Travel speed command", [command[1] for command in commands], 0.30, "m/s", "#4275ba")

    colors = ("#157c78", "#4275ba", "#ba7c31")
    for index, (policy, color) in enumerate(zip(POLICIES, colors)):
        x = 80 + 335 * index
        parts.append(f'<rect x="{x}" y="404" width="15" height="15" rx="3" fill="{color}"/>')
        txt(x + 24, 417, POLICY_LABELS[policy])

    def bar_chart(x: float, title: str, metric: str, fmt: Callable[[float], str]) -> None:
        y, width, height = 490.0, 250.0, 180.0
        values = [summary["policies"][policy][metric] for policy in POLICIES]
        maximum = max(values) * 1.18
        txt(x, y - 30, title, "charttitle")
        parts.append(f'<line x1="{x}" y1="{y + height}" x2="{x + width}" y2="{y + height}" stroke="#aebecb"/>')
        for i, (value, color) in enumerate(zip(values, colors)):
            bar_x = x + 13 + 83 * i
            bar_height = height * value / maximum
            parts.append(f'<rect x="{bar_x:.2f}" y="{y + height - bar_height:.2f}" width="57" height="{bar_height:.2f}" rx="4" fill="{color}"/>')
            txt(bar_x + 28.5, y + height - bar_height - 8, fmt(value), "label", "middle")
            txt(bar_x + 28.5, y + height + 22, ("Fuzzy", "Moderate", "Intensive")[i], "small", "middle")

    bar_chart(80, "Energy proxy (Wh)", "energy_proxy_wh", lambda value: f"{value:.3f}")
    bar_chart(425, "Dust-index removed (proxy)", "removed_dust_index_proxy", lambda value: f"{value:.1f}")
    bar_chart(770, "Traversal duration (s)", "duration_s", lambda value: f"{value:.1f}")
    txt(36, 743, "Six 1-m zones: initial dust = [5, 20, 35, 55, 75, 90]. Same conditions for every policy.", "subtitle")
    txt(36, 766, "Proxy results show policy trade-offs; they do not establish measured energy savings or cleaning performance.", "subtitle")
    parts.append("</svg>\n")
    return "\n".join(parts)


def evaluate(output_dir: Path | str) -> dict:
    """Write deterministic CSV, JSON and SVG artifacts; return the summary."""
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = scenario_rows()
    zones = zone_rows()
    summary = summarize(zones)
    _write_csv(output_dir / "scenarios.csv", scenarios)
    _write_csv(output_dir / "zone_comparison.csv", zones)
    _write_csv(output_dir / "rule_base.csv", rule_rows())
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output_dir / "overview.svg").write_text(_overview_svg(summary), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results/controller_validation"), help="Directory for the five reproducible evaluation artifacts")
    arguments = parser.parse_args(argv)
    try:
        summary = evaluate(arguments.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print("Controller-only evaluation; cleaning and energy proxies are uncalibrated.")
    print("Policy              Energy proxy (Wh)  Removed index (proxy)  Duration (s)")
    for policy in POLICIES:
        result = summary["policies"][policy]
        print(f"{POLICY_LABELS[policy]:<20}{result['energy_proxy_wh']:>16.3f}{result['removed_dust_index_proxy']:>23.1f}{result['duration_s']:>14.1f}")
    print(f"Artifacts: {arguments.output_dir.expanduser().resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

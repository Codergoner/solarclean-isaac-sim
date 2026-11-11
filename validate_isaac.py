#!/usr/bin/env python3
"""Run six Isaac smoke scenarios using Isaac Sim's bundled Python environment.

Checks recorded poses and safety outcomes, not calibrated cleaning performance
or physical contact accuracy. No Isaac runs are attempted by this program's tests.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import subprocess
import sys


EXPECTED_STOPS = {
    "normal": "completed", "heavy_dust": "completed",
    "low_battery": "low_battery", "overheated": "high_temperature",
    "blocked": "blocked_travel", "edge_detection": "edge_detected",
}


def validate_result(run_dir: Path | str, scenario: str, returncode: int | None = 0) -> dict:
    """Inspect existing artifacts; this helper never generates simulation data."""
    if scenario not in EXPECTED_STOPS:
        raise ValueError("unknown scenario: " + scenario)
    run_dir = Path(run_dir)
    errors = []
    if returncode != 0:
        errors.append(f"launcher return code: {returncode!r}")

    def read_json(name):
        try:
            value = json.loads((run_dir / name).read_text(encoding="utf-8"))
            if not isinstance(value, dict):
                raise ValueError("expected JSON object")
            return value
        except (OSError, ValueError) as error:
            errors.append(f"{name}: {error}")
            return {}

    summary = read_json("summary.json")
    manifest = read_json("manifest.json")
    if summary.get("status") != EXPECTED_STOPS[scenario]:
        errors.append(f"expected stop {EXPECTED_STOPS[scenario]!r}, got {summary.get('status')!r}")
    if summary.get("scenario") != scenario:
        errors.append("summary scenario does not match requested scenario")
    if summary.get("backend") != "isaac_sim_physx":
        errors.append("summary backend must be isaac_sim_physx")
    counts = {}
    for name in ("physics_steps", "pose_samples"):
        count = summary.get(name)
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            errors.append(name + " must be a positive integer")
            count = 0
        counts[name] = count
    if "error" in summary:
        errors.append("launcher summary reports an error: " + str(summary["error"]))
    length = None
    try:
        config = manifest["config"]
        if not isinstance(config["dust_profile"], list) or not config["dust_profile"]:
            raise ValueError("dust_profile must be a nonempty list")
        length = len(config["dust_profile"]) * float(config["zone_length_m"])
        if not math.isfinite(length) or length <= 0:
            raise ValueError("panel length must be positive and finite")
    except (KeyError, TypeError, ValueError) as error:
        errors.append("manifest panel geometry: " + str(error))

    def check_pose(value, label):
        try:
            pose = float(value)
            if not math.isfinite(pose):
                raise ValueError("pose is not finite")
            if length is not None and not -0.02 <= pose <= length + 0.02:
                raise ValueError(f"pose {pose} outside [-0.02, {length + 0.02}]")
            return pose
        except (TypeError, ValueError) as error:
            errors.append(f"{label}: {error}")
            return None

    final_pose = check_pose(summary.get("actual_position_m"), "summary actual_position_m")
    if scenario in ("normal", "heavy_dust") and length is not None and final_pose is not None and final_pose < length - 0.02:
        errors.append("completion reported before reaching the panel end")

    def check_zero_commands(row, label):
        for name in ("brush_command_percent", "speed_command_mps"):
            try:
                if float(row[name]) != 0.0:
                    raise ValueError("expected zero motor target")
            except (TypeError, ValueError) as error:
                errors.append(f"{label} {name}: {error}")

    rows = 0
    try:
        with (run_dir / "telemetry.csv").open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            required = {"x_m", "brush_command_percent", "speed_command_mps", "status"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError("required telemetry columns are missing")
            for rows, row in enumerate(reader, start=1):
                check_pose(row["x_m"], f"telemetry row {rows}")
                if scenario in ("low_battery", "overheated"):
                    check_zero_commands(row, f"telemetry row {rows} initial interlock")
            if rows == 0:
                errors.append("telemetry contains no pose rows")
            else:
                if row["status"] != EXPECTED_STOPS[scenario]:
                    errors.append("last telemetry status does not match expected stop")
                check_zero_commands(row, "last telemetry row")
                recorded_final = check_pose(row["x_m"], "last telemetry pose")
                if final_pose is not None and recorded_final is not None and abs(final_pose - recorded_final) > 1e-6:
                    errors.append("last telemetry pose disagrees with summary")
            if rows < counts["pose_samples"]:
                errors.append("telemetry contains fewer rows than recorded pose_samples")
    except (OSError, csv.Error, ValueError) as error:
        errors.append("telemetry.csv: " + str(error))
    return {
        "scenario": scenario, "passed": not errors, "errors": errors,
        "returncode": returncode, "expected_stop": EXPECTED_STOPS[scenario],
        "actual_stop": summary.get("status"), **counts, "telemetry_rows": rows,
        "run_directory": str(run_dir.resolve()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="new/empty root for all six runs")
    parser.add_argument("--duration", type=float, default=120.0, help="maximum simulated seconds per run")
    args = parser.parse_args(argv)
    if platform.system() not in ("Linux", "Windows"):
        parser.exit(2, "SolarClean validation requires Isaac Sim on an NVIDIA Linux/Windows host; no runs were started.\n")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.exit(2, "--duration must be positive and finite\n")
    project = Path(__file__).resolve().parent
    root = (args.output_dir or project / "results" / (
        "isaac_validation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    )).expanduser().resolve()
    try:
        if root.exists() and (not root.is_dir() or any(root.iterdir())):
            raise ValueError("output root must be a new or empty directory")
        root.mkdir(parents=True, exist_ok=True)
        results = []
        for number, scenario in enumerate(EXPECTED_STOPS, start=1):
            run_dir = root / f"{number:02d}_{scenario}"
            command = [sys.executable, str(project / "run_isaac.py"), "--headless", "--exit-on-stop",
                       "--scenario", scenario, "--duration", str(args.duration), "--output-dir", str(run_dir)]
            print(f"[{number}/6] {scenario}", flush=True)
            execution_error = None
            try:
                with (root / f"{number:02d}_{scenario}.log").open("w", encoding="utf-8") as log:
                    completed = subprocess.run(command, cwd=project, stdout=log, stderr=subprocess.STDOUT, check=False)
                returncode = completed.returncode
            except OSError as error:
                returncode, execution_error = None, str(error)
            result = validate_result(run_dir, scenario, returncode)
            if execution_error:
                result["errors"].append(execution_error)
                result["passed"] = False
            results.append(result)
            print("  " + ("PASS" if result["passed"] else "FAIL: " + "; ".join(result["errors"])), flush=True)
        report = {
            "backend": "isaac_sim_physx", "calibration": "uncalibrated",
            "validation_kind": "recorded_pose_and_stop_smoke_checks",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "passed": all(result["passed"] for result in results), "scenarios": results,
            "notice": "Checks executed-run logs. Dust, energy and battery remain uncalibrated proxies; contact accuracy and physical stopping distance are not certified.",
        }
        destination = root / "validation_summary.json"
        destination.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print("Validation summary: " + str(destination))
        return 0 if report["passed"] else 1
    except (OSError, ValueError) as error:
        parser.exit(2, "SolarClean validation: " + str(error) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

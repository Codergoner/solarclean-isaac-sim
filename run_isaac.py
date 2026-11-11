#!/usr/bin/env python3
"""Run SolarClean using Isaac Sim 6.2's SimulationManager (PhysX backend).

Use Isaac Sim's python.sh / python.bat, not macOS system Python.
--check-environment and --help can be used without Isaac installed.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys
import time

from solarclean.experiment import Config, Experiment


SCENARIOS = ("normal", "heavy_dust", "low_battery", "overheated", "blocked", "edge_detection")


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--scenario", choices=SCENARIOS, default="normal")
    result.add_argument("--policy", choices=("fuzzy", "fixed_moderate", "fixed_intensive"), default="fuzzy")
    result.add_argument("--battery", type=float, default=None, help="override starting SOC (0..100)")
    result.add_argument("--temperature", type=float, default=None, help="override panel C (0..80)")
    result.add_argument("--dust-profile", default=None, help="comma-separated zone indices, e.g. 5,20,35,55,75,90")
    result.add_argument("--capacity-wh", type=float, default=40.0)
    result.add_argument("--duration", type=float, default=120.0, help="maximum simulated seconds")
    result.add_argument("--output-dir", type=Path, default=None, help="new/empty run directory")
    result.add_argument("--headless", action="store_true")
    result.add_argument("--exit-on-stop", action="store_true", help="close GUI after a terminal event")
    result.add_argument("--no-realtime", action="store_true", help="disable GUI wall-clock pacing")
    result.add_argument("--screenshot", action="store_true", help="capture final GUI viewport (GUI only)")
    result.add_argument("--check-environment", action="store_true", help="diagnose local platform without launching")
    return result


def make_config(args):
    dust = (90.0,) * 6 if args.scenario == "heavy_dust" else Config().dust_profile
    if args.dust_profile is not None:
        try:
            dust = tuple(float(value.strip()) for value in args.dust_profile.split(","))
        except ValueError as exc:
            raise ValueError("--dust-profile must be comma-separated numbers") from exc
    battery = 12.0 if args.scenario == "low_battery" else 80.0
    temperature = 60.0 if args.scenario == "overheated" else 30.0
    if args.battery is not None:
        battery = args.battery
    if args.temperature is not None:
        temperature = args.temperature
    if not math.isfinite(args.duration) or args.duration <= 0:
        raise ValueError("--duration must be positive and finite")
    if args.headless and args.screenshot:
        raise ValueError("--screenshot requires a GUI viewport; omit --headless")
    return Config(dust_profile=dust, battery_percent=battery, temperature_c=temperature,
                  battery_capacity_wh=args.capacity_wh, policy=args.policy)


def environment_report():
    supported_os = platform.system() in ("Linux", "Windows")
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "isaacsim_package_found": importlib.util.find_spec("isaacsim") is not None,
        "target_isaac_sim": "6.2.0", "target_python": "3.12",
        "supported_os_family": supported_os,
        "gpu_compatibility": "not_checked; run NVIDIA's Compatibility Checker on the simulation host",
        "note": "macOS can run evaluate.py and unit tests; run Isaac on supported NVIDIA Linux/Windows hardware.",
    }


def run(args, config):
    if platform.system() == "Darwin":
        raise RuntimeError("Isaac Sim cannot run natively on macOS. Transfer this folder to an NVIDIA Linux/Windows host. On this Mac run: python3 evaluate.py")
    try:
        from isaacsim import SimulationApp
    except ImportError as exc:
        raise RuntimeError("Isaac Sim is missing. Launch with Isaac Sim 6.2's python.sh / python.bat or its dedicated Python environment.") from exc

    output_dir = args.output_dir or Path(__file__).resolve().parent / "results" / (
        f"isaac_{args.scenario}_{args.policy}_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    output_dir = output_dir.expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory is not empty; choose a new directory to preserve prior run evidence")
    output_dir.mkdir(parents=True, exist_ok=True)
    app = SimulationApp({"headless": args.headless, "width": 1280, "height": 720,
                         "window_width": 1700, "window_height": 950,
                         "multi_gpu": False, "fast_shutdown": False})
    experiment = Experiment(config)
    scene = None
    timeline = None
    failure = None
    screenshot_error = None
    panel = None
    physics_steps = 0
    pose_samples = 0
    row = experiment.telemetry()
    try:
        # Every Omniverse/pxr import follows SimulationApp construction.
        import omni.timeline
        import omni.usd
        from isaacsim.core.simulation_manager import SimulationManager
        from isaacsim.core.rendering_manager import RenderingManager, ViewportManager
        from solarclean.isaac_scene import SolarCleanScene

        if not SimulationManager.switch_physics_engine("physx"):
            raise RuntimeError("Unable to activate PhysX backend")
        stage = omni.usd.get_context().get_stage()
        scene = SolarCleanScene(stage, config, blocked=args.scenario == "blocked")
        SimulationManager.setup_simulation(dt=config.dt, device="cpu")
        SimulationManager.enable_fabric(False)
        RenderingManager.set_dt(config.dt)
        timeline = omni.timeline.get_timeline_interface()
        if not args.headless:
            from solarclean.isaac_ui import ControlPanel
            panel = ControlPanel(experiment, timeline)
            ViewportManager.set_camera("/World/Camera")
        scene.export(output_dir / "solarclean_initial.usda")
        manifest = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "backend": "isaac_sim_physx", "target_version": "6.2.0",
            "scenario": args.scenario, "config": asdict(config),
            "notice": "Pose comes from physics. Dust, battery and energy are uncalibrated proxies. Edge scenario injects a virtual edge signal, not a raycast sensor.",
        }
        (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        timeline.play()
        app.update()  # initialize physics handles at zero motor targets
        row = experiment.telemetry()
        settled_steps = 0
        frame = 0
        with (output_dir / "telemetry.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            while app.is_running():
                frame_started = time.monotonic()
                if panel and panel.finish:
                    if experiment.stop_reason is None:
                        experiment.stop("user_finished")
                    # Continue stepping briefly so zero drives brake both bodies.
                    panel.paused = False
                    if not timeline.is_playing():
                        timeline.play()
                if panel and panel.emergency:
                    experiment.stop("emergency_stop")
                if timeline.is_stopped():
                    experiment.stop("external_timeline_stop")
                    break
                paused = (not timeline.is_playing() or
                          bool(panel and panel.paused and not experiment.stop_reason))
                if not paused and settled_steps < 30:
                    edge = args.scenario == "edge_detection" and experiment.x >= min(2.0, config.length_m / 2)
                    command = experiment.command(edge_detected=edge)
                    scene.apply_command(command)
                    SimulationManager.step(steps=1)
                    physics_steps += 1
                    row = experiment.observe(scene.measured_x())
                    pose_samples += 1
                    if experiment.elapsed_s >= args.duration and not experiment.stop_reason:
                        experiment.stop("timeout")
                    if experiment.stop_reason:
                        # Ensure the recorded terminal row shows zero targets.
                        scene.apply_command(experiment.command())
                        row = experiment.telemetry(row["actual_speed_mps"], row["power_proxy_w"])
                        settled_steps += 1
                    writer.writerow(row)
                    if frame % 60 == 0:
                        stream.flush()
                    if frame % 6 == 0 or experiment.stop_reason:
                        scene.update_dust(experiment.remaining_dust)
                RenderingManager.render()  # explicitly does NOT advance physics
                if panel and frame % 6 == 0:
                    panel.update(row)
                if settled_steps >= 30:
                    if args.headless or args.exit_on_stop or (panel and panel.finish):
                        break
                if not args.headless and not args.no_realtime:
                    time.sleep(max(0.0, config.dt - (time.monotonic() - frame_started)))
                frame += 1
        if experiment.stop_reason is None:
            experiment.stop("window_closed")
        scene.apply_command(experiment.command())
        timeline.pause()
        scene.export(output_dir / "solarclean_final.usda")
        if args.screenshot and app.is_running():
            try:
                from omni.kit.viewport.utility import get_active_viewport, capture_viewport_to_file

                async def capture():
                    viewport = get_active_viewport()
                    if viewport is None:
                        raise RuntimeError("No active viewport available")
                    helper = capture_viewport_to_file(viewport, file_path=str(output_dir / "final_view.png"))
                    await helper.wait_for_result(completion_frames=30)

                app.run_coroutine(capture())
                image_path = output_dir / "final_view.png"
                if not image_path.is_file() or image_path.stat().st_size == 0:
                    raise RuntimeError("Viewport capture did not produce an image")
            except Exception as exc:
                screenshot_error = str(exc)
                print("Screenshot unavailable: " + screenshot_error, file=sys.stderr)
    except KeyboardInterrupt:
        experiment.stop("keyboard_interrupt")
    except Exception as exc:
        experiment.stop("runtime_error")
        failure = exc
    finally:
        try:
            if timeline is not None:
                timeline.pause()
            experiment.command()  # publish the latched zero-command state
            result = experiment.summary()
            result["scenario"] = args.scenario
            result["physics_steps"] = physics_steps
            result["pose_samples"] = pose_samples
            result["physics_executed"] = physics_steps > 0
            result["screenshot_error"] = screenshot_error
            if failure:
                result["error"] = repr(failure)
            telemetry_path = output_dir / "telemetry.csv"
            if telemetry_path.is_file():
                # No physics step is implied by this final command-state row.
                # Retain the last measured speed rather than inventing zero motion.
                final_row = experiment.telemetry(row["actual_speed_mps"])
                with telemetry_path.open("a", newline="") as stream:
                    csv.DictWriter(stream, fieldnames=list(final_row)).writerow(final_row)
            (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        finally:
            app.close()
    print(json.dumps(result, indent=2))
    print("Run files: " + str(output_dir))
    if failure is not None:
        raise RuntimeError("Isaac runtime failed; see summary.json") from failure
    return result


def main(argv=None):
    arg_parser = parser()
    args = arg_parser.parse_args(argv)
    try:
        config = make_config(args)
        if args.check_environment:
            print(json.dumps(environment_report(), indent=2))
            return 0
        result = run(args, config)
        return 1 if result["status"] in ("runtime_error", "timeout", "rail_bounds_violation") else 0
    except (TypeError, ValueError, RuntimeError, OSError) as exc:
        arg_parser.exit(2, "SolarClean: " + str(exc) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())

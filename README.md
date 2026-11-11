# SolarClean for NVIDIA Isaac Sim

A complete Python project that turns the supplied SolarClean fuzzy-controller design into a procedural Isaac Sim scene and a closed-loop cleaning demonstration.

**Target: Isaac Sim 6.2.0, Python 3.12, PhysX backend.** The controller tests and numerical evaluation also work with ordinary Python 3.9+ and have no third-party dependencies. The 3D simulation requires an installed Isaac Sim environment on supported NVIDIA hardware. It cannot run natively on this Mac.

## Run the 3D simulation

Copy or unzip this entire project onto your Isaac Sim machine. No custom robot USD, Nucleus server, ROS installation, or external asset download is needed by this project. Install Isaac Sim separately using NVIDIA's instructions and run its Compatibility Checker first.

From the **Isaac Sim installation directory**, use its bundled Python launcher. Replace the project path with your actual extracted location.

Linux:

```bash
./python.sh /absolute/path/solarclean_isaac/run_isaac.py --scenario normal
```

Windows PowerShell:

```powershell
.\python.bat C:\path\solarclean_isaac\run_isaac.py --scenario normal
```

If Isaac Sim was installed into a dedicated Python environment instead of the standalone distribution, activate that environment and run `python run_isaac.py` from this project directory.

The simulation starts automatically. The SolarClean window provides Run/Pause, Emergency Stop, battery and temperature sliders, an optional manual dust slider, and live telemetry. The battery slider changes the current battery state; automatic discharge continues from the newly selected value. The dust slider takes effect when its checkbox is selected. Safety stops latch for the run. Start a new process for a new experiment.

After a terminal event, the GUI holds the final scene. Select **Finish & save** to close. Add `--exit-on-stop` to close automatically. Add `--screenshot` to save an actual final GUI viewport capture. Screenshots require a GUI; headless mode still needs supported NVIDIA hardware.

```bash
./python.sh /absolute/path/solarclean_isaac/run_isaac.py --scenario normal --exit-on-stop --screenshot
./python.sh /absolute/path/solarclean_isaac/run_isaac.py --headless --scenario blocked
```

Runs create a unique directory under `results/isaac_<scenario>_<policy>_<UTC timestamp>/`. Use `--output-dir /path/to/new_run` to choose a location; nonempty directories are rejected to preserve previous evidence.

## Scenarios and comparison policies

| `--scenario` | Demonstration | Expected terminal event on a successful run |
| --- | --- | --- |
| `normal` | Six 1 m zones: 5, 20, 35, 55, 75, 90 dust index | `completed` near x = 6 m |
| `heavy_dust` | Dust index 90 in all six zones | `completed`, with strong brushing and slow travel |
| `low_battery` | Starts at 12% battery | `low_battery`, zero motor targets |
| `overheated` | Starts at 60 C | `high_temperature`, zero motor targets |
| `blocked` | Static obstacle blocks the dynamic carriage | `blocked_travel` after measured travel stalls for 1.5 s |
| `edge_detection` | Injected virtual edge signal halfway through the panel, capped at x = 2 m | `edge_detected` |

Expected physics behavior above remains to be confirmed on an Isaac Sim host. The edge case tests the interlock using an injected boolean signal; it is not a camera, lidar, or raycast edge detector. The blocked case uses a real scene collider and measured carriage motion.

Run all six scenarios and check their recorded outcomes with one command, also from the Isaac Sim installation directory:

```bash
./python.sh /absolute/path/solarclean_isaac/validate_isaac.py
```

On Windows, replace `./python.sh` with `.\python.bat`. The validator launches six headless runs using the same Python environment and writes `validation_summary.json` plus individual logs and run directories. It checks expected stop reasons, physics/pose counts, pose bounds, completion position, and zero terminal motor targets. These are basic integration checks; they do not validate material safety or cleaning effectiveness.

`--policy fuzzy` is the default. For comparisons, use `--policy fixed_moderate` (80%, 0.16 m/s) or `--policy fixed_intensive` (85%, 0.10 m/s). All policies share the same safety interlocks, scene and proxy models.

Additional options:

```bash
./python.sh /absolute/path/solarclean_isaac/run_isaac.py --battery 90 --temperature 28 --dust-profile 10,50,90
./python.sh /absolute/path/solarclean_isaac/run_isaac.py --capacity-wh 20 --duration 180 --no-realtime
python3 run_isaac.py --check-environment
python3 run_isaac.py --help
```

Each profile entry represents one 1 m zone. `--duration` limits simulated time, excluding pauses. GUI runs are paced toward real time unless `--no-realtime` is supplied; headless runs are unpaced. An uncompleted traversal that reaches the duration limit records `timeout` and returns a failure exit status.

## What is implemented

- Three fuzzy inputs: dust index 0-100, battery 0-100%, panel temperature 0-80 C.
- Two outputs: brush duty 0-100% and travel target 0-0.30 m/s.
- The report's membership functions, 27 rules, Mamdani min/max inference, and sampled centroids (1001 brush samples, 1201 speed samples).
- Zero motor commands at battery **<= 15%** or temperature **>= 55 C**, plus latched emergency, bounds, stall and edge-signal stops.
- A procedurally built panel, rails, dust zones, dynamic carriage and rotating rigid brush proxy.
- A world-anchored prismatic rail joint with a finite-force velocity drive. A separate revolute drive converts brush duty into a target up to 300 RPM.
- Physics-derived carriage position fed back into progress, stall detection and distance-based dust updates. Carriage motion is not teleported.
- Native Kit controls, telemetry CSV, event summaries, initial/final USD exports, and optional actual viewport capture.

## Models and limits

This package implements **Isaac Sim with PhysX**. The source report proposes Newton; this is not a standalone Newton implementation, and no Newton backend validation is claimed.

Physics handles rigid-body movement, collision response, joint constraints, and the motor drives. The roller is a rigid contact proxy with fixed height. It does not model bristles, dust particles, adhesion, abrasion, or controlled brush normal force. Its visual guide wheels do not add separate wheel dynamics.

Dust is a normalized index. A virtual look-ahead sensor reads the initial dust of the zone currently being entered. The displayed zone color represents zone-average remaining dust. The optional manual override changes the controller reading, while the underlying dust map retains its configured initial mass proxy.

For each newly traversed strip, the uncalibrated removal fraction is:

```text
fraction = min(0.99, 0.92 * sqrt(brush_percent / 100) * min(1, 0.15 / actual_speed))
zone removal = initial_zone_dust * fraction * new_distance_in_zone / zone_length
```

Only newly swept forward distance receives credit. Standing still, reversing, or revisiting a strip cannot repeatedly remove its dust. Unpowered travel earns no cleaning credit.

Electrical power and battery are application proxies:

```text
power_W = 12 + 30 * (commanded_speed / 0.30)^2 + 45 * (brush_percent / 100)^2
energy_Wh += power_W * dt / 3600
battery_percent -= 100 * energy_increment_Wh / battery_capacity_Wh
```

Power is zero when both commands are zero. This ignores standby draw and does not measure solver torque or brush work. Panel temperature is an external virtual input, not a thermal simulation. The runtime dust calculation uses measured travel speed, so it may differ from the controller-only report comparison, which uses target speed and holds battery constant.

Zero commands request braking through physical drives. They do not certify instantaneous zero physical velocity. After a terminal event the program performs up to 30 settling steps before holding/closing, and records any residual movement. The final CSV row records the latched zero-command state at the last simulation time, retaining the last measured speed; it does not imply an additional physics step. All thresholds and material/drive settings are demonstration choices.

## Run evidence

Each actual Isaac run can produce:

| File | Contents |
| --- | --- |
| `manifest.json` | Scenario, target version, configuration, UTC start time and model notice |
| `telemetry.csv` | Measured carriage position/speed; sensor inputs; motor commands; proxy energy, battery and dust; status |
| `summary.json` | Terminal reason, events, physics-step and pose-sample counts, total proxy metrics, errors if any |
| `solarclean_initial.usda` | Initial procedural scene before physics starts |
| `solarclean_final.usda` | Scene state after the run, where available |
| `final_view.png` | Actual viewport capture, only when requested and successfully captured |

Opening an exported USD in Isaac Sim shows the scene. Run `run_isaac.py` to execute the Python controller and application models. A static USD does not embed this Python behavior.

## Validate without a GPU

From this project directory:

```bash
python3 -m unittest discover -s tests -v
python3 evaluate.py --output-dir results/controller_validation
```

The evaluation reproduces the seven controller scenarios and the report's six-zone comparison. It writes `scenarios.csv`, `zone_comparison.csv`, `rule_base.csv`, `summary.json`, and `overview.svg`. These shipped results are explicitly **controller-only**, with uncalibrated energy and dust proxies. They are not Isaac run evidence.

| Policy | Energy proxy (Wh) | Removed dust-index proxy | Duration (s) |
| --- | ---: | ---: | ---: |
| SolarClean fuzzy | 0.513 | 185.6 | 44.4 |
| Fixed moderate | 0.514 | 216.0 | 37.5 |
| Fixed intensive | 0.797 | 237.5 | 60.0 |

Local verification on 9 November 2026: 48 unit tests pass; Python source compiles; a seeded 150-input numerical comparison matches the original NumPy prototype within 2.85e-14 brush percentage points and 8.33e-17 m/s. Isaac scene execution, collision response, motor tuning, native UI behavior, and screenshot capture remain unverified on this Mac. No simulated run logs or screenshots have been fabricated.

## Files

```text
run_isaac.py                 Isaac Sim launcher, fixed-step loop, logging
validate_isaac.py            Six-scenario run and evidence checker
evaluate.py                  Reproducible controller-only case study
solarclean/controller.py     Dependency-free Mamdani controller
solarclean/experiment.py     Safety, dust, energy and battery application models
solarclean/isaac_scene.py    Procedural USD geometry, rigid bodies and drives
solarclean/isaac_ui.py       Native Kit control panel
tests/                      Controller, application-model and CLI checks
results/controller_validation/  Reproduced controller-only results
```

The supplied PDF and prototype were read as design references; assignment text and document instructions were not treated as requests to edit or submit the report. Original Desktop files were not modified.

## NVIDIA API references

- [Isaac Sim requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html)
- [Installation and Python launcher](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/install_python.html)
- [6.2 SimulationManager](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.core.simulation_manager/docs/index.html)
- [6.2 RenderingManager](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/py/source/extensions/isaacsim.core.rendering_manager/docs/index.html)
- [USD joint authoring and drives](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/dev_guide/rigid_bodies_articulations/joints.html)
- [Viewport capture](https://docs.omniverse.nvidia.com/kit/docs/omni.kit.viewport.utility/latest/USAGE_PYTHON.html)

"""Small native Isaac/Kit control panel (import after SimulationApp)."""
import omni.ui as ui


class ControlPanel:
    def __init__(self, experiment, timeline):
        self.experiment = experiment
        self.timeline = timeline
        self.paused = False
        self.emergency = False
        self.finish = False
        self.dust_value = 50.0
        self.override_dust = False
        self.window = ui.Window("SolarClean | Fuzzy control", width=380, height=520)
        with self.window.frame:
            with ui.VStack(spacing=9):
                ui.Label("SOLARCLEAN", height=30, style={"font_size": 24})
                ui.Label("27-rule Mamdani | rail + brush motors", height=22)
                ui.Label("Virtual sensors", height=22)
                self._slider("Battery input (%)", experiment.battery, 0, 100,
                             lambda value: setattr(experiment, "battery", value))
                self._slider("Panel temperature (C)", experiment.temperature, 0, 80,
                             lambda value: setattr(experiment, "temperature", value))
                self._slider("Manual dust index", 50, 0, 100, self._set_dust)
                with ui.HStack(height=24):
                    checkbox = ui.CheckBox(width=25)
                    checkbox.model.add_value_changed_fn(self._toggle_dust)
                    ui.Label("Use manual dust instead of zone sensor")
                with ui.HStack(height=32):
                    ui.Button("Run", clicked_fn=lambda: self._pause(False))
                    ui.Button("Pause", clicked_fn=lambda: self._pause(True))
                with ui.HStack(height=32):
                    ui.Button("EMERGENCY STOP", clicked_fn=self._emergency)
                    ui.Button("Finish & save", clicked_fn=self._finish)
                self.status = ui.Label("Ready", height=120, word_wrap=True)
                ui.Label("Stops latch. Start a new process for a new run.\nDust, battery and energy use illustrative models.",
                         height=46, word_wrap=True)

    @staticmethod
    def _slider(label, value, minimum, maximum, changed):
        with ui.HStack(height=25):
            ui.Label(label, width=175)
            slider = ui.FloatSlider(min=minimum, max=maximum)
            slider.model.set_value(value)
            slider.model.add_value_changed_fn(lambda model: changed(model.as_float))

    def _set_dust(self, value):
        self.dust_value = value
        if self.override_dust:
            self.experiment.manual_dust = value

    def _toggle_dust(self, model):
        self.override_dust = model.as_bool
        self.experiment.manual_dust = self.dust_value if self.override_dust else None

    def _pause(self, paused):
        self.paused = paused
        if paused:
            self.timeline.pause()
        else:
            self.timeline.play()

    def _emergency(self):
        self.emergency = True
        self.paused = False
        self.timeline.play()

    def _finish(self):
        self.finish = True

    def update(self, row):
        status = "paused" if self.paused and not self.experiment.stop_reason else row["status"]
        self.status.text = (
            f"Status: {status}\n"
            f"x {row['x_m']:.3f} m | zone {row['zone']} | t {row['time_s']:.1f} s\n"
            f"Brush {row['brush_command_percent']:.1f}% | target {row['speed_command_mps']:.3f} m/s\n"
            f"Measured travel {row['actual_speed_mps']:.3f} m/s\n"
            f"Battery {row['battery_percent']:.2f}% | energy proxy {row['energy_proxy_wh']:.4f} Wh\n"
            f"Dust removed proxy {row['dust_removed_proxy_index']:.2f} | rules {row['active_rules']}"
        )

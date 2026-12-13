"""One focused Chrome window, direct fresh capture, configurable UI reset sequence."""

import json
import math
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter
import cv2
import numpy as np
from agent.pipeline import Engine, frame_age
from agent.detection import Detector, warm_models, DEFAULT_OBSTACLE_CHECKPOINT, DEFAULT_PLAYER_CHECKPOINT
from agent.capture import ScreenSource, GameOverDetector
from agent.state import GameState
from .env import Sample, TransitionTimingError
from agent.controls import ChromeController

DESKTOP_LOCK = Lock()


class GameplayHUDLost(TransitionTimingError):
    """Gameplay ended or became unrecognizable before a valid observation."""


def load_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text())
    region = config["region"]
    for name in ("left", "top", "width", "height"):
        if type(region[name]) is not int:
            raise ValueError("Capture region must use integer screen coordinates")
    if min(region["width"], region["height"]) <= 0:
        raise ValueError("Capture dimensions must be positive")
    commands = config["reset_commands"]
    if not isinstance(commands, list) or not 1 <= len(commands) <= 30:
        raise ValueError("Provide 1 to 30 reset commands")
    dismiss = config.get("revive_dismiss")
    if dismiss is not None:
        if (not isinstance(dismiss, dict) or dismiss.get("type") != "click"
                or not all(isinstance(dismiss.get(axis), (int, float))
                           and 0 <= dismiss[axis] < 1 for axis in ("x", "y"))):
            raise ValueError("Revive dismissal requires a click inside the gameplay crop")
        if not any(command["type"] == "click" for command in commands):
            raise ValueError("Revive dismissal requires a configured start click")
    for command in commands:
        kind = command["type"]
        if kind == "wait":
            if not math.isfinite(command["seconds"]) or not 0 < command["seconds"] <= 60:
                raise ValueError("Reset waits must be in (0, 60] seconds")
        elif kind == "click":
            if not 0 <= command["x"] <= 1 or not 0 <= command["y"] <= 1:
                raise ValueError("Reset clicks must be crop-relative coordinates in [0, 1]")
        elif kind == "press":
            if not isinstance(command["key"], str) or not command["key"]:
                raise ValueError("Reset key must be nonempty")
        elif kind == "hotkey":
            if (not isinstance(command["keys"], list) or not command["keys"]
                    or not all(isinstance(key, str) and key for key in command["keys"])):
                raise ValueError("Reset hotkey requires a list of keys")
        else:
            raise ValueError(f"Unknown reset command: {kind}")
    config["template_path"] = str(path.parent / config["game_over"]["template"])
    for name in ("start_ui", "gameplay_ui"):
        if name not in config:
            raise ValueError("UI calibration required: run scripts/rl.py calibrate-ui --config " + str(path))
        config[name]["template_path"] = str(path.parent / config[name]["template"])
    if "opening_ui" in config:
        opening = config["opening_ui"]
        opening["template_path"] = str(path.parent / opening["template"])
        if not all(0 <= opening["click"][axis] < 1 for axis in ("x", "y")):
            raise ValueError("Opening screen click must be inside the gameplay crop")
    if "restart_ui" in config:
        restart = config["restart_ui"]
        restart["template_path"] = str(path.parent / restart["template"])
        if not all(0 <= restart["click"][axis] < 1 for axis in ("x", "y")):
            raise ValueError("Restart click must be inside the gameplay crop")
    if "restart_continue_ui" in config:
        prompt = config["restart_continue_ui"]
        prompt["template_path"] = str(path.parent / prompt["template"])
    for group in ("tutorial", "terminal_alternatives"):
        for marker in config.get(group, []):
            marker["template_path"] = str(path.parent / marker["template"])
    for name, default in (("reset_timeout", 15.0), ("freeze_seconds", 5.0),
                          ("motion_threshold", 0.005), ("freeze_timeout_seconds", 60.0),
                          ("terminal_grace_seconds", 8.0)):
        value = config.get(name, default)
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite")
    return config


class VisualBackend:
    def __init__(self, config, checkpoint=DEFAULT_OBSTACLE_CHECKPOINT):
        self.config = config
        terminal = config["game_over"]
        template = cv2.imread(config["template_path"])
        if template is None:
            raise ValueError("Cannot read configured game-over template")
        self.terminal = GameOverDetector(template, terminal["roi"],
                                         terminal.get("threshold", 0.94))
        self.start_ui = self._ui_detector(config["start_ui"])
        self.opening_ui = None
        if "opening_ui" in config:
            self.opening_ui = self._ui_detector(config["opening_ui"])
        self.gameplay_ui = self._ui_detector(config["gameplay_ui"])
        self.detector = Detector(checkpoint)
        self.player_localizer = None
        player_weights = DEFAULT_PLAYER_CHECKPOINT
        if player_weights.is_file():
            from agent.player_vision import LearnedPlayerLocalizer

            self.player_localizer = LearnedPlayerLocalizer(player_weights, self.detector.device)
        # Warm the same input shape that live capture will use.
        region = config["region"]
        self.warmup_ms = warm_models(
            self.detector, self.player_localizer,
            np.zeros((region["height"], region["width"], 3), np.uint8),
        )
        print("READY — RL models warmed; gameplay can start.", flush=True)
        self.controller = None
        self.closed = False
        self.engine = None
        self.last_image = None
        self.last_motion = None
        self.last_state_timestamp = None
        self.revive_pending = False

    @staticmethod
    def _ui_detector(spec):
        template = cv2.imread(spec["template_path"])
        if template is None:
            raise ValueError("Cannot read calibrated UI template: " + spec["template_path"])
        return GameOverDetector(template, spec["roi"], spec.get("threshold", 0.94),
                                normalize=spec.get("normalize", False))

    def _begin_episode(self, deadline, *, restart_ui=None):
        frame = self._wait_for_ui(self.gameplay_ui, "gameplay HUD", deadline,
                                  require_motion=True, alternative=restart_ui,
                                  stop_on_terminal=restart_ui is not None)
        if frame is None:
            raise GameplayHUDLost("Episode ended before its first valid gameplay observation")
        self.terminal.reset()
        _, score = self.terminal.update(frame.image, frame.timestamp)
        if score >= self.terminal.threshold:
            raise RuntimeError("Gameplay HUD marker also matches the game-over UI; recalibrate-ui")
        # A new engine clears tracks, player flow, and all episode histories.
        # Ad frames were used only for UI matching, never perception or replay.
        self.engine = Engine(detector=self.detector,
                             settings=dict(automatic_geometry=False))
        self.engine.player.localizer = self.player_localizer
        frame, sample = self._process_fresh(frame)
        self.last_image = self._small_image(frame.image)
        self.last_motion = frame.timestamp
        self.controller.check()
        terminal, score = self.terminal.update(frame.image, frame.timestamp)
        if score >= self.terminal.threshold:
            raise RuntimeError("Gameplay HUD marker also matches the game-over UI; recalibrate-ui")
        self.last_state_timestamp = sample.state.timestamp
        self.last_gameplay_timestamp = sample.state.timestamp
        return Sample(sample.state, terminal, score)

    @staticmethod
    def _small_image(image):
        return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (80, 45))

    def _moving(self, current, previous):
        """Use the same normalized frame-change threshold for reset and play."""
        if previous is None:
            return False
        delta = np.abs(current.astype(np.float32) - previous.astype(np.float32)).mean() / 255
        return bool(delta > self.config.get("motion_threshold", 0.005))

    def _wait_for_ui(self, detector, label, deadline, require_motion=False, alternative=None,
                     stop_on_terminal=False):
        print(f"RESET: waiting for {label}; ads/loading are excluded from the episode.", flush=True)
        detector.reset()
        if alternative is not None:
            alternative.reset()
        if stop_on_terminal:
            self.terminal.reset()
        previous = None
        while monotonic() < deadline:
            self.controller.check()
            frame = self.source()
            matched, _ = detector.update(frame.image, frame.timestamp)
            if alternative is not None:
                already_at_menu, _ = alternative.update(frame.image, frame.timestamp)
                if already_at_menu:
                    return None
            if stop_on_terminal and not matched:
                terminal, _ = self.terminal.update(frame.image, frame.timestamp)
                if terminal:
                    return None
            small = self._small_image(frame.image)
            moving = self._moving(small, previous)
            previous = small
            if matched and (moving or not require_motion):
                return frame
            self.controller.wait(0.1)
        raise RuntimeError(f"Reset timed out waiting for {label}; ad may need dismissal or UI calibration")

    def act(self, action):
        self.controller.check()
        age = monotonic() - self.last_state_timestamp
        if age > 0.5:
            raise TransitionTimingError(
                f"Source observation is stale before action ({age * 1000:.0f} ms); control stopped")
        return self.controller.act(action)

    def _match_lifecycle(self, frame):
        started = perf_counter()
        terminal, score = self.terminal.update(frame.image, frame.timestamp)
        playing, hud_score = self.gameplay_ui.update(frame.image, frame.timestamp)
        self.observation_ui_ms = getattr(self, "observation_ui_ms", 0) + (perf_counter() - started) * 1000
        return terminal, score, playing, hud_score

    def _resolve_lifecycle(self, frame, during_play):
        terminal, score, _, hud_score = self._match_lifecycle(frame)
        if hud_score >= self.gameplay_ui.threshold and score < self.terminal.threshold:
            return frame, score, None
        if not during_play:
            raise GameplayHUDLost("Gameplay HUD lost while starting the episode")
        # A crash animation can start between the first capture and a freshness retry.
        # Wait for confirmed death or persistent HUD recovery on either capture.
        wait_started = frame.timestamp
        deadline = monotonic() + self.config.get("terminal_grace_seconds", 8.0)
        while not terminal:
            if monotonic() >= deadline:
                raise GameplayHUDLost(
                    "Gameplay HUD disappeared without confirmed game over; transition was not recorded")
            self.controller.wait(0.1)
            frame = self.source()
            terminal, score, playing, _ = self._match_lifecycle(frame)
            if playing and score < self.terminal.threshold:
                return frame, score, None
        state = GameState(frame.timestamp, frame.image.shape[:2],
                          observation_age=max(0.0, monotonic() - frame.timestamp),
                          timestamp_quality=frame.timestamp_quality)
        return frame, score, Sample(state, True, score, terminal_at=self.last_gameplay_timestamp,
                                    observation_wait_seconds=max(0.0, frame.timestamp - wait_started))

    def _process_fresh(self, frame, *, during_play=False):
        # Recover from an isolated capture or inference spike before returning a sample.
        score = 0.0
        for attempt in range(3):
            if during_play or attempt:
                frame, score, terminal = self._resolve_lifecycle(frame, during_play)
                if terminal is not None:
                    terminal.state.timings["freshness_retries"] = attempt
                    if attempt:
                        terminal.state.timings["terminal_during_freshness_retry"] = 1
                    return frame, terminal
            age = frame_age(frame)
            if age <= self.engine.max_age:
                state = self.engine.process(frame)
                age = state.observation_age
                if 0 <= age <= self.engine.max_age:
                    state.timings["freshness_retries"] = attempt
                    return frame, Sample(state, terminal_score=score)
            if attempt < 2:
                self.controller.check()
                frame = self.source()
        raise TransitionTimingError(
            f"RL capture remained stale after three frames ({age:.2f}s); "
            "transition was not recorded"
        )

    def _sample(self):
        self.controller.check()
        frame, sample = self._process_fresh(self.source(), during_play=True)
        if sample.terminal:
            return sample, False
        self.last_gameplay_timestamp = sample.state.timestamp
        small = self._small_image(frame.image)
        moving = self._moving(small, self.last_image)
        if moving:
            self.last_motion = frame.timestamp
        self.last_image = small
        self.controller.check()
        return sample, moving

    def observe(self, after):
        self.observation_ui_ms = 0.0
        self.controller.wait(max(0.0, after - monotonic()))
        sample, _ = self._sample()
        if sample.state.timestamp < after:
            raise RuntimeError("Capture timestamp precedes action boundary")
        if not sample.terminal and sample.state.timestamp - self.last_motion > self.config.get("freeze_seconds", 5.0):
            # Revive/ad offers may hold the scene before the final death UI appears.
            # Send no keys while waiting, and require the configured death evidence.
            wait_started = monotonic()
            last_motion = self.last_motion
            # Count from the last motion, including the initial freeze detection delay.
            deadline = last_motion + self.config.get("freeze_timeout_seconds", 60.0)
            print("Gameplay stopped moving; waiting for the revive offer/game-over screen.", flush=True)
            while monotonic() < deadline:
                self.controller.wait(0.1)
                sample, _ = self._sample()
                if sample.terminal:
                    sample.terminal_at = last_motion
                    sample.observation_wait_seconds = max(0.0, sample.state.timestamp - wait_started)
                    break
            else:
                raise RuntimeError("Gameplay appears frozen; no game-over detected after the revive grace period")
        self.last_state_timestamp = sample.state.timestamp
        self.revive_pending = sample.terminal
        return sample

    def close(self):
        self.closed = True
        self.source.close()


class ChromeBackend(VisualBackend):
    def __init__(self, config, checkpoint=DEFAULT_OBSTACLE_CHECKPOINT):
        super().__init__(config, checkpoint)
        self.source = ScreenSource(config["region"], fps=60)
        self.locked = False

    def _open(self):
        if self.closed:
            raise RuntimeError("Backend is closed")
        if not self.locked:
            if not DESKTOP_LOCK.acquire(blocking=False):
                raise RuntimeError("Only one desktop Chrome backend may run at once")
            self.locked = True
            try:
                self.controller = ChromeController()
            except Exception:
                self.close()
                raise

    def reset(self):
        self._open()
        deadline = monotonic() + self.config.get("reset_timeout", 90.0)
        guarded_start = False
        commands = self.config["reset_commands"]
        dismiss = self.config.get("revive_dismiss")
        at_menu = bool(dismiss and self.engine is None)
        if dismiss and self.revive_pending:
            # Reconfirm the revive screen immediately before clicking the corner.
            revive = self._wait_for_ui(self.terminal, "revive screen or PLAY menu",
                                       deadline, alternative=self.start_ui)
            if revive is not None:
                self.controller.reset_game([dismiss], self.config["region"])
            self.revive_pending = False
            at_menu = True
        if at_menu:
            # The saved PLAY marker was captured on the post-death menu.
            for index, command in enumerate(commands):
                if command["type"] == "click":
                    commands = commands[index:]
                    break
        for command in commands:
            # Reload may show an interstitial before the configured start click.
            # Never deliver that click until the actual start menu is recognized.
            if command["type"] == "click" and not guarded_start:
                menu = self._wait_for_ui(self.start_ui, "PLAY or opening screen",
                                         deadline, alternative=self.opening_ui)
                if menu is None:
                    command = dict(type="click", **self.config["opening_ui"]["click"])
                guarded_start = True
            self.controller.reset_game([command], self.config["region"])
        return self._begin_episode(deadline)

    def close(self):
        try:
            super().close()
            if self.controller is not None:
                self.controller.close()
        finally:
            if self.locked:
                DESKTOP_LOCK.release()
                self.locked = False

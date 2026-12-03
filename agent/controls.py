"""Focused Chrome input and explicitly opted-in observer control diagnostics."""

import ctypes
from ctypes import wintypes
import json
import math
import platform
import subprocess
from time import monotonic, sleep

KEYS = (None, "left", "right", "up", "down")


class ChromeController:
    """Check focus before every event; never activate or switch windows automatically."""

    def __init__(self):
        import pyautogui

        self.keyboard = pyautogui
        self.keyboard.PAUSE = 0.02
        self.keyboard.FAILSAFE = True
        self.target = self.foreground()

    def foreground(self):
        if platform.system() == "Windows":
            import psutil

            user32 = ctypes.windll.user32
            user32.GetForegroundWindow.restype = wintypes.HWND
            user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
            window = user32.GetForegroundWindow()
            pid = wintypes.DWORD()
            user32.GetWindowThreadProcessId(window, ctypes.byref(pid))
            if not pid.value or psutil.Process(pid.value).name().lower() != "chrome.exe":
                raise RuntimeError("Chrome must be focused; keyboard control stopped")
            return int(window)
        if platform.system() == "Darwin":
            from AppKit import NSWorkspace

            app = NSWorkspace.sharedWorkspace().frontmostApplication()
            if app is None or app.bundleIdentifier() != "com.google.Chrome":
                raise RuntimeError("Chrome must be focused; keyboard control stopped")
            return app.processIdentifier()
        raise RuntimeError("Live RL controls currently support Windows and macOS")

    def check(self):
        if self.foreground() != self.target:
            raise RuntimeError("The selected Chrome instance lost focus; control stopped")

    def wait(self, seconds):
        end = monotonic() + seconds
        while monotonic() < end:
            self.check()
            sleep(min(0.05, max(0.0, end - monotonic())))

    def act(self, action):
        self.check()
        issued = monotonic()
        if KEYS[action] is not None:
            self.keyboard.press(KEYS[action])
        return issued, monotonic()

    def reset_game(self, commands, region):
        for command in commands:
            self.check()
            if command["type"] == "wait":
                self.wait(command["seconds"])
            elif command["type"] == "press":
                self.keyboard.press(command["key"])
            elif command["type"] == "hotkey":
                self.keyboard.hotkey(*command["keys"])
            elif command["type"] == "click":
                # Click locations are normalized to the configured gameplay crop.
                x = region["left"] + round(command["x"] * region["width"])
                y = region["top"] + round(command["y"] * region["height"])
                self.keyboard.click(x, y)

    def close(self):
        # press()/hotkey() release immediately; no held keys survive a transition.
        pass


# Explicit, bounded keyboard diagnostics; never used by the normal observer.
SCHEDULE = (
    (5.0, "LEFT", 0),
    (8.0, "RIGHT", 1),
    (11.0, "RIGHT", 2),
    (14.0, "LEFT", 1),
    (17.0, "JUMP", 1),
    (20.0, "ROLL", 1),
)
KEY_CODES = {"LEFT": 123, "RIGHT": 124, "JUMP": 126, "ROLL": 125}


def read_schedule(path, duration):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not 1 <= len(rows) <= 12:
        raise ValueError("Control schedule must contain 1 to 12 timed arrow taps")
    schedule = []
    previous = -1.0
    for row in rows:
        if not isinstance(row, list) or len(row) != 2:
            raise ValueError("Each control schedule row must be [seconds, action]")
        offset, action = row
        if (type(offset) not in (int, float) or not math.isfinite(offset)
                or not 0.5 <= offset < duration or offset - previous < 0.75
                or not isinstance(action, str) or action not in KEY_CODES):
            raise ValueError("Use valid arrows and increasing offsets at least 0.75 s apart")
        schedule.append((float(offset), action, None))
        previous = offset
    return tuple(schedule)


def enable_control_check(args):
    """Only this explicit mode requests keyboard access; normal runs stay read-only."""
    args.trial_schedule = None
    if args.control_schedule is not None:
        args.trial_schedule = read_schedule(args.control_schedule, args.duration)
    check_access()
    args.headless = True  # Opening a preview could take focus away from Chrome.
    args.video = True
    if args.trial_schedule is None:
        start = "Start in the center lane. Taps are timed from the first observed frame."
    else:
        start = "Taps are timed from the first confirmed gameplay HUD frame."
    print(f"CONTROL CHECK ON. {start} Do not steer manually. "
          "Switch away from Chrome to stop further taps.", flush=True)


def check_access():
    result = subprocess.run(
        ["osascript", "-e", 'tell application "System Events" to return UI elements enabled'],
        capture_output=True,
        text=True,
        timeout=5,
    )
    if result.returncode or result.stdout.strip() != "true":
        raise RuntimeError(
            "Control check needs Accessibility permission for Terminal/VS Code "
            "and permission to automate System Events. " + result.stderr.strip()
        )


def send_arrow(action):
    # Never activate Chrome: switching to another app stops the check.
    script = f"""tell application "System Events"
        set frontApp to name of first application process whose frontmost is true
        if frontApp is not "Google Chrome" then
            error "Chrome is not focused; control check stopped"
        end if
        key code {KEY_CODES[action]}
    end tell"""
    result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=3)
    if result.returncode:
        raise RuntimeError(result.stderr.strip())


class ControlValidation:
    def __init__(self, output, sender=None, schedule=None, max_lateness=1.0):
        self.path = output / "controls.jsonl"
        self.sender = sender or send_arrow
        self.schedule = SCHEDULE if schedule is None else schedule
        self.max_lateness = max_lateness
        self.timed_trial = schedule is not None
        self.initial_lane = 1 if schedule is None else None
        self.start = None
        self.index = 0
        self.pending = None
        self.aborted = False

    def _write(self, event):
        with self.path.open("a") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")

    def update(self, state, frame_id, gameplay_visible=True):
        if not gameplay_visible:
            if self.start is not None and not self.aborted and self.index < len(self.schedule):
                self.aborted = True
                self._write(dict(event="stopped", timestamp=state.timestamp,
                                 reason="Gameplay HUD disappeared"))
            return
        if self.start is None:
            self.start = state.timestamp
            self._write(
                dict(
                    event="start",
                    timestamp=self.start,
                    initial_lane_assumption=self.initial_lane,
                    ground_truth=False,
                )
            )
        elapsed = state.timestamp - self.start
        if self.pending and state.timestamp >= self.pending["sample_after"]:
            self._write(
                dict(
                    event="observation",
                    timestamp=state.timestamp,
                    frame_id=str(frame_id),
                    action=self.pending["action"],
                    command_expected_lane=self.pending["lane"],
                    lane_candidates=list(state.player.lane_candidates),
                    confirmed_lane=state.player.lane,
                    lane_reason=state.player.lane_reason,
                    player_bbox=state.player.bbox,
                    ground_truth=False,
                )
            )
            self.pending = None
        if self.aborted or self.index == len(self.schedule):
            return
        due, action, lane = self.schedule[self.index]
        if elapsed < due:
            return
        self.index += 1
        error = None
        sent = False
        issued_at = None
        dispatch_finished_at = None
        try:
            if elapsed - due > self.max_lateness:
                raise RuntimeError("Missed command deadline; check stopped without catching up")
            # Capture time is not dispatch time: inference can consume the remaining budget.
            issued_at = monotonic()
            if self.timed_trial and issued_at - self.start - due > self.max_lateness:
                raise RuntimeError("Missed dispatch deadline; check stopped without catching up")
            self.sender(action)
            sent = True
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
            self.aborted = True
        finally:
            if issued_at is not None:
                dispatch_finished_at = monotonic()
        self._write(
            dict(
                event="command",
                timestamp=state.timestamp,
                scheduled_offset_s=due,
                issued_at=issued_at,
                dispatch_finished_at=dispatch_finished_at,
                action=action,
                sent=sent,
                error=error,
                command_expected_lane=lane,
                ground_truth=False,
            )
        )
        print(f'CONTROL CHECK: {action}: {"sent" if sent else error}', flush=True)
        if sent:
            # Wait for a later captured frame, not the pre-command observation.
            self.pending = dict(
                action=action, lane=lane,
                sample_after=(dispatch_finished_at if self.timed_trial
                              else state.timestamp + state.observation_age) + 0.6
            )

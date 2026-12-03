"""Shared observer: streaming logs, display, metrics and opt-in live control check."""

import argparse
from collections import deque
import json
import math
import os
from pathlib import Path
import platform
try:
    import resource
except ImportError:
    resource = None
import statistics
import subprocess
from time import monotonic, sleep, time_ns

import cv2
from .pipeline import Engine, LiveEngine, StateLog, write_schema
from .detection import Detector, warm_models, DEFAULT_OBSTACLE_CHECKPOINT, DEFAULT_PLAYER_CHECKPOINT
from .visualization import render, render_live, toggle_key
from .capture import VideoRecorder, GameOverDetector

ROOT = Path(__file__).resolve().parents[1]
WINDOW_TITLE = "Subway observer | Q: stop | B/P/S: overlays"


def hardware_info():
    import torch
    import ultralytics

    info = dict(
        system=platform.platform(),
        processor=platform.processor(),
        python=platform.python_version(),
        torch=torch.__version__,
        ultralytics=ultralytics.__version__,
        cpu_count=os.cpu_count(),
    )
    if platform.system() == "Darwin":
        for key, command in [
            ("ram_bytes", "hw.memsize"),
            ("processor", "machdep.cpu.brand_string"),
        ]:
            value = subprocess.run(
                ["sysctl", "-n", command], capture_output=True, text=True, check=True
            ).stdout.strip()
            info[key] = int(value) if key == "ram_bytes" else value
    else:
        try:
            info["ram_bytes"] = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
        except (AttributeError, ValueError, OSError):
            info["ram_bytes"] = None
    return info


class Metrics:
    """Keep totals and a small sample window instead of storing every frame."""

    def __init__(self):
        self.started = monotonic()
        self.count = 0
        self.total = {}
        self.samples = {}
        self.warm_started = None
        self.warm_total = {}

    def add(self, values):
        self.count += 1
        for key, value in values.items():
            if key.endswith("_ms") and isinstance(value, (int, float)):
                self.total[key] = self.total.get(key, 0.0) + value
                self.samples.setdefault(key, deque(maxlen=512)).append(value)
                if self.count > 3:
                    self.warm_total[key] = self.warm_total.get(key, 0.0) + value
        if self.count == 3:
            self.warm_started = monotonic()

    def summary(self):
        elapsed = monotonic() - self.started
        if resource is not None:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_bytes = rss if platform.system() == "Darwin" else rss * 1024
        else:
            # Windows exposes peak working-set memory through psutil.
            import psutil

            rss_bytes = psutil.Process().memory_info().peak_wset
        # The first three frames are excluded from steady-state timing.
        means = {name: total / self.count for name, total in self.total.items()}
        medians = {name: statistics.median(samples) for name, samples in self.samples.items()}
        warm_means = {name: total / (self.count - 3) for name, total in self.warm_total.items()}
        return dict(
            processed_frames=self.count,
            elapsed_seconds=elapsed,
            processed_fps=self.count / elapsed if elapsed else 0.0,
            peak_process_rss_bytes=rss_bytes,
            mean_ms=means,
            median_last_512_ms=medians,
            steady_frames=max(0, self.count - 3),
            steady_processed_fps=(
                (self.count - 3) / (monotonic() - self.warm_started)
                if self.warm_started and self.count > 3
                else None
            ),
            steady_mean_ms=warm_means,
            note="Processed FPS includes reading/capture waits, state estimation, rendering and logging; model loading is reported separately. Peak RSS includes Python, model and allocator retention.",
        )


def add_common_options(parser, calibration=True):
    parser.add_argument(
        "--checkpoint", type=Path, default=DEFAULT_OBSTACLE_CHECKPOINT
    )
    if calibration:
        parser.add_argument("--calibration", type=Path)
    else:
        parser.set_defaults(calibration=None)
    player_checkpoint = DEFAULT_PLAYER_CHECKPOINT
    parser.add_argument(
        "--player-checkpoint",
        type=Path,
        default=player_checkpoint if player_checkpoint.is_file() else None,
        help="Player detector checkpoint (defaults to the installed player model)",
    )
    parser.add_argument(
        "--template-player", action="store_true", help="Use the template tracker for comparison"
    )
    parser.add_argument(
        "--settings", type=Path, help="Optional provisional engine/timing settings JSON"
    )
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--video",
        action="store_true",
        help="Save annotated observation.mp4 in the run folder (adds encoding work)",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--preview-every",
        type=int,
        default=0,
        help="Save separate overlay PNG every N processed frames",
    )


def live_arguments():
    """Parse live options here so the entrypoint only contains capture steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--region", type=int, nargs=4, metavar=("LEFT", "TOP", "WIDTH", "HEIGHT"))
    parser.add_argument("--monitor", type=int, default=1)
    parser.add_argument("--capture-fps", type=float, default=20.0)
    parser.add_argument("--gameplay-hud", type=Path, help="RL setup JSON matching the capture area")
    parser.add_argument("--control-schedule", type=Path,
                        help="Timed arrow taps JSON for --validate-controls")
    parser.add_argument(
        "--duration", type=float, default=30.0, help="Bounded session duration in seconds"
    )
    parser.add_argument(
        "--countdown", type=float, default=5.0, help="Time to switch to Chrome before selection"
    )
    parser.add_argument(
        "--start-delay",
        type=int,
        default=15,
        help="Countdown after selection, before capture starts",
    )
    parser.add_argument(
        "--validate-controls",
        action="store_true",
        help="Opt-in Chrome arrow-key/lane check; start in center lane and keep Chrome focused",
    )
    add_common_options(parser, calibration=False)
    parser.set_defaults(video=True)
    parser.add_argument(
        "--no-video",
        dest="video",
        action="store_false",
        help="Disable the default annotated MP4 recording",
    )
    args = parser.parse_args()
    if args.control_schedule and not args.validate_controls:
        parser.error("--control-schedule requires --validate-controls")
    if args.control_schedule and not args.gameplay_hud:
        parser.error("--control-schedule requires --gameplay-hud")
    if not math.isfinite(args.duration) or args.duration <= 0:
        parser.error("Duration must be positive and finite")
    if not math.isfinite(args.countdown) or args.countdown < 0 or args.start_delay < 0:
        parser.error("Countdowns must be finite and nonnegative")
    return args


def run(frames, args, mode, mailbox=None):
    control_check = getattr(args, "validate_controls", False)
    schedule = getattr(args, "trial_schedule", None)
    hud_config = getattr(args, "gameplay_hud", None)
    simple_live = mode == "live" and (not control_check or schedule is not None or hud_config is not None)
    if control_check and mode != "live":
        raise ValueError("Keyboard validation is only supported in live mode")
    if args.preview_every < 0:
        raise ValueError("Preview interval cannot be negative")
    output = args.output or ROOT / f"models/evaluation/engine_{mode}_{time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    calibration = json.loads(args.calibration.read_text()) if args.calibration and not simple_live else None
    settings = json.loads(args.settings.read_text()) if args.settings else None
    started = monotonic()
    detector = Detector(args.checkpoint, device=args.device)
    model_load_ms = (monotonic() - started) * 1000
    if simple_live:
        max_age = float((settings or {}).get("max_observation_age", 0.5))
        if not math.isfinite(max_age) or max_age <= 0:
            raise ValueError("Maximum observation age must be positive and finite")
        hud = None
        if hud_config is not None:
            marker = json.loads(hud_config.read_text())["gameplay_ui"]
            template = cv2.imread(str(hud_config.parent / marker["template"]))
            if template is None:
                raise ValueError("Cannot read the configured gameplay HUD template")
            hud = GameOverDetector(template, marker["roi"], marker.get("threshold", 0.94))
        engine = LiveEngine(detector, max_age, gameplay_hud=hud)
    else:
        engine = Engine(detector, calibration, settings)
    render_frame = render_live if simple_live else render
    if getattr(args, "player_checkpoint", None) and not getattr(args, "template_player", False):
        from .player_vision import LearnedPlayerLocalizer

        engine.player.localizer = LearnedPlayerLocalizer(args.player_checkpoint, detector.device)
    validator = None
    if control_check:
        validator = ControlValidation(output, schedule=schedule,
                                      max_lateness=0.15 if schedule is not None else 1.0)
    write_schema(output / "observation_schema.json")
    metrics = Metrics()
    toggles = {}
    status, error = "completed", None
    wall_start = monotonic()
    first_timestamp = None
    stale_dropped = 0
    warmup_ms = None
    geometry_valid_frames = 0
    geometry_failure_reasons = {}
    player_localized_frames = 0
    player_estimated_lane_frames = 0
    video = VideoRecorder(output / "observation.mp4") if getattr(args, "video", False) else None
    print(f"{mode}: {detector.device}, logs -> {output}", flush=True)
    if video is not None:
        print(f'VIDEO ON — saving {output / "observation.mp4"}', flush=True)
    try:
        # Every frame follows the same path in replay and live observation.
        with StateLog(output / "states.jsonl") as log:
            if mode == "live":
                frames = iter(frames)
                warmup = next(frames, None)
                if warmup is None:
                    raise RuntimeError("No frames available to warm up live models")
                warmup_ms = warm_models(detector, engine.player.localizer,
                                        warmup.image, warmup.timestamp)
                print("READY — live models warmed; start the round in Chrome.", flush=True)
            for frame in frames:
                before = monotonic()
                if (
                    mode == "live"
                    and before - frame.captured_at + frame.capture_ms / 1000 > engine.max_age
                ):
                    # Skip old captures instead of showing an ever-growing delay.
                    stale_dropped += 1
                    continue
                if first_timestamp is None:
                    first_timestamp = frame.timestamp
                speed = getattr(args, "speed", 0.0)
                if mode == "replay" and speed > 0:
                    waiting = monotonic()
                    sleep(
                        max(
                            0.0,
                            wall_start + (frame.timestamp - first_timestamp) / speed - monotonic(),
                        )
                    )
                    # A replay delivery wait is not historical camera/compute latency.
                    frame.captured_at += monotonic() - waiting
                    before = monotonic()
                state = engine.process(frame)
                if state.calibration_valid:
                    geometry_valid_frames += 1
                else:
                    geometry_reason = state.calibration_reason
                    geometry_failure_reasons[geometry_reason] = (
                        geometry_failure_reasons.get(geometry_reason, 0) + 1
                    )
                if state.player.bbox is not None:
                    player_localized_frames += 1
                if state.player.estimated_lane in (0, 1, 2):
                    player_estimated_lane_frames += 1
                if mode == "live" and metrics.count == 0:
                    print(
                        f"OBSERVING — first frame processed ({frame.image.shape[1]}×{frame.image.shape[0]}). "
                        "The preview timestamps and terminal frame count show progress.",
                        flush=True,
                    )
                state.timings["processed_fps"] = metrics.count / max(
                    1e-9, monotonic() - metrics.started
                )
                if mailbox is not None:
                    state.timings["capture_fps"] = mailbox.captured / max(
                        1e-9, monotonic() - mailbox.started_at
                    )
                show = not args.headless
                save = args.preview_every and metrics.count % args.preview_every == 0
                if show or save or video is not None:
                    # Render on a copy; source screenshots are never annotated in place.
                    drawn = render_frame(
                        frame.image, state, engine.geometry, toggles,
                        getattr(detector, "class_names", None),
                    )
                    if video is not None:
                        video_start = monotonic()
                        video.write(drawn, frame.timestamp)
                        state.timings["video_ms"] = (monotonic() - video_start) * 1000
                    if save:
                        destination = (
                            output
                            / f"overlay_{metrics.count:06d}_{Path(str(frame.frame_id)).stem}.png"
                        )
                        if not cv2.imwrite(str(destination), drawn):
                            raise OSError(f"Cannot save overlay: {destination}")
                    if show:
                        cv2.imshow(WINDOW_TITLE, drawn)
                        key = cv2.waitKey(1) & 0xFF
                        try:
                            closed = cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE) < 1
                        except cv2.error:
                            closed = True
                        if key in (27, ord("q")) or closed:
                            status = "stopped"
                            break
                        toggle_key(toggles, key)
                state.timings["display_age_ms"] = (
                    monotonic() - frame.captured_at
                ) * 1000 + frame.capture_ms
                log.write(state, frame.frame_id)
                if validator is not None:
                    validator.update(state, frame.frame_id,
                                     gameplay_visible=hud_config is None or engine.gameplay_visible)
                metrics.add(dict(state.timings, loop_ms=(monotonic() - before) * 1000))
                if metrics.count % 25 == 0:
                    geometry_status = (
                        "OK" if state.calibration_valid else state.calibration_reason
                    )
                    lane = state.player.lane
                    if lane is None:
                        lane = state.player.estimated_lane
                    player_status = (
                        ("LEFT", "CENTER", "RIGHT")[lane]
                        if lane in (0, 1, 2) else "UNKNOWN"
                    )
                    player_detail = (
                        " (SCREEN ESTIMATE)" if state.player.estimated_lane is not None
                        else ": " + state.player.lane_reason
                    )
                    print(
                        f"{metrics.count} frames | "
                        f"{metrics.count/(monotonic()-metrics.started):.1f} FPS | "
                        f"player: {player_status}{player_detail}"
                        + (f" | action: {state.recommendation.action}" if simple_live
                           else f" | manual calibration: {geometry_status}"),
                        flush=True,
                    )
    except KeyboardInterrupt:
        status = "interrupted"
    except Exception as exc:
        status, error = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        primary_failed = error is not None
        cleanup_error = None
        try:
            if video is not None:
                video.close()
        except Exception as exc:
            cleanup_error = exc
        try:
            if not args.headless:
                cv2.destroyAllWindows()
        except Exception as exc:
            if cleanup_error is None:
                cleanup_error = exc
        if cleanup_error is not None and error is None:
            status, error = "failed", f"{type(cleanup_error).__name__}: {cleanup_error}"
        report = dict(
            status=status,
            error=error,
            mode=mode,
            hardware=hardware_info(),
            device=detector.device,
            checkpoint=str(args.checkpoint),
            checkpoint_classes=list(getattr(detector, "class_names", ())),
            fallback_reason=detector.fallback_reason,
            model_load_ms=model_load_ms,
            warmup_ms=warmup_ms,
            timings=metrics.summary(),
            tracker=engine.tracker.metrics,
            vision=dict(
                geometry_valid_frames=geometry_valid_frames,
                geometry_failed_frames=metrics.count - geometry_valid_frames,
                geometry_failure_reasons=geometry_failure_reasons,
                player_localized_frames=player_localized_frames,
                player_estimated_lane_frames=player_estimated_lane_frames,
                caveat="Estimated player lanes and automatic geometry are unverified; not control accuracy.",
            ),
            stale_frames_skipped=stale_dropped,
            captured_frames=mailbox.captured if mailbox else None,
            capture_fps=(
                mailbox.captured / max(1e-9, monotonic() - mailbox.started_at) if mailbox else None
            ),
            frame_drops=mailbox.dropped if mailbox else 0,
            video=(
                str(video.path)
                if video is not None and video.count and video.path.is_file()
                else None
            ),
            cleanup_error=str(cleanup_error) if cleanup_error is not None else None,
            control_validation=bool(validator),
            caveat=(
                "Opt-in scheduled keyboard validation; see controls.jsonl. "
                if validator
                else "No keyboard input. "
            )
            + "Replay timestamp quality is logged per row. Unknown player/geometry/TTC are not measured accuracy. "
            + ("Live model warmup is excluded from gameplay histories and frame timing."
               if mode == "live" else "Replay detector cold-start is included in first-frame loop timing."),
        )
        (output / "benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        if cleanup_error is not None and not primary_failed:
            raise cleanup_error
    return output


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

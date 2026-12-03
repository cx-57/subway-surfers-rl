"""Related regression tests, grouped by subsystem."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from agent.capture import Frame
from agent.runtime import Metrics, live_arguments, run


class EmptyDetector:
    last_timings = {"preprocess_ms": 1.0, "inference_ms": 2.0, "postprocess_ms": 1.0}
    device = "cpu"
    fallback_reason = None

    def detect(self, image, timestamp):
        return []


class RuntimeTests(unittest.TestCase):
    def test_best_general_checkpoint_is_default(self):
        with patch("sys.argv", ["observe_live.py"]):
            args = live_arguments()
        self.assertEqual(args.checkpoint.name, "best.pt")
        self.assertEqual(args.checkpoint.parent.parent.name, "blocking_train_audited")

    def test_live_defaults_keep_video_on_and_controls_off(self):
        with patch("sys.argv", ["observe_live.py"]):
            args = live_arguments()
        self.assertTrue(args.video)
        self.assertFalse(args.validate_controls)
        self.assertEqual(args.start_delay, 15)

    def test_invalid_live_duration_fails_before_requesting_keyboard_access(self):
        with patch(
            "sys.argv", ["observe_live.py", "--duration", "nan", "--validate-controls"]
        ), patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                live_arguments()
        self.assertEqual(error.exception.code, 2)

    def test_opt_in_live_check_logs_commands_and_lane_observations(self):
        def frames():
            # The initial capture warms models and is excluded from control time.
            for timestamp in (-1.0, 0.0, 5.0, 5.8):
                yield Frame(
                    np.zeros((60, 100, 3), np.uint8),
                    timestamp,
                    monotonic(),
                    frame_id=str(timestamp),
                )

        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), patch("agent.runtime.send_arrow"), redirect_stdout(io.StringIO()):
            args = self.args(folder)
            args.validate_controls = True
            output = run(frames(), args, "live")
            events = []
            for x in (output / "controls.jsonl").read_text().splitlines():
                events.append(json.loads(x))
            event_types = []
            for event in events:
                event_types.append(event["event"])
            self.assertEqual(event_types, ["start", "command", "observation"])
            self.assertEqual(events[1]["action"], "LEFT")
            self.assertTrue(events[1]["sent"])
            self.assertFalse(events[2]["ground_truth"])
            self.assertTrue(
                json.loads((output / "benchmark.json").read_text())["control_validation"]
            )

    def test_closing_window_stops_without_a_key(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), patch("agent.runtime.cv2.imshow"), patch(
            "agent.runtime.cv2.waitKey", return_value=-1
        ), patch(
            "agent.runtime.cv2.getWindowProperty", return_value=0
        ), patch(
            "agent.runtime.cv2.destroyAllWindows"
        ), redirect_stdout(
            io.StringIO()
        ):
            output = run(self.frames(), self.args(folder, False), "replay")
            self.assertEqual(
                json.loads((output / "benchmark.json").read_text())["status"], "stopped"
            )

    def test_replay_pacing_does_not_make_fresh_observations_stale(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), redirect_stdout(io.StringIO()):
            args = self.args(folder)
            args.speed = 2.0
            output = run(self.frames(), args, "replay")
            rows = []
            for x in (output / "states.jsonl").read_text().splitlines():
                rows.append(json.loads(x))
            self.assertLess(rows[-1]["state"]["observation_age"], 0.1)

    def args(self, folder, headless=True):
        return SimpleNamespace(
            output=Path(folder) / "result",
            calibration=None,
            settings=None,
            checkpoint="unused",
            device="cpu",
            headless=headless,
            preview_every=0,
            speed=0.0,
        )

    def frames(self):
        for n in range(2):
            yield Frame(np.zeros((60, 100, 3), np.uint8), float(n), monotonic(), frame_id=str(n))

    def test_terminal_progress_exposes_actual_geometry_failure(self):
        output_text = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), redirect_stdout(output_text):
            frames = []
            for index in range(25):
                frames.append(Frame(
                    np.zeros((60, 100, 3), np.uint8), float(index), monotonic(),
                    frame_id=f"frame_{index:06d}.jpg",
                ))
            output = run(frames, self.args(folder), "replay")
            benchmark = json.loads((output / "benchmark.json").read_text())
        self.assertIn("manual calibration: No measured lane calibration", output_text.getvalue())
        self.assertIn("player: UNKNOWN", output_text.getvalue())
        self.assertEqual(benchmark["vision"]["geometry_valid_frames"], 0)
        self.assertEqual(benchmark["vision"]["geometry_failed_frames"], 25)
        self.assertEqual(benchmark["vision"]["player_estimated_lane_frames"], 0)

    def test_headless_logs_real_states_and_writes_benchmark(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), redirect_stdout(io.StringIO()):
            output = run(self.frames(), self.args(folder), "replay")
            rows = []
            for line in (output / "states.jsonl").read_text().splitlines():
                rows.append(json.loads(line))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[-1]["state"]["recommendation"]["action"], "UNKNOWN")
            benchmark = json.loads((output / "benchmark.json").read_text())
            self.assertEqual(benchmark["timings"]["processed_frames"], 2)
            self.assertEqual(benchmark["status"], "completed")

    def test_gui_toggle_then_quit_closes_display_and_keeps_partial_log(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), patch("agent.runtime.cv2.imshow"), patch(
            "agent.runtime.cv2.waitKey", side_effect=[ord("b"), ord("q")]
        ), patch(
            "agent.runtime.cv2.getWindowProperty", return_value=1
        ), patch(
            "agent.runtime.cv2.destroyAllWindows"
        ), redirect_stdout(
            io.StringIO()
        ):
            output = run(self.frames(), self.args(folder, False), "replay")
            benchmark = json.loads((output / "benchmark.json").read_text())
            self.assertEqual(benchmark["status"], "stopped")
            self.assertEqual(len((output / "states.jsonl").read_text().splitlines()), 1)

    def test_source_failure_records_failed_status(self):
        def bad_frames():
            yield next(self.frames())
            raise OSError("Recording unavailable")

        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(OSError, "Recording unavailable"):
                run(bad_frames(), self.args(folder), "replay")
            result = json.loads((Path(folder) / "result/benchmark.json").read_text())
            self.assertEqual(result["status"], "failed")

    def test_metrics_separate_fps_from_latency_and_exclude_initial_three(self):
        m = Metrics()
        for value in [100.0, 100.0, 100.0, 10.0, 10.0]:
            m.add(dict(inference_ms=value, processed_fps=25.0))
        report = m.summary()
        self.assertNotIn("processed_fps", report["mean_ms"])
        self.assertEqual(report["steady_mean_ms"]["inference_ms"], 10.0)
        self.assertEqual(report["steady_frames"], 2)

    def test_video_cleanup_failure_preserves_primary_error_and_report(self):
        def bad_frames():
            raise ValueError("primary source failure")
            yield

        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), patch("agent.runtime.VideoRecorder") as video, redirect_stdout(io.StringIO()):
            args = self.args(folder)
            args.video = True
            video.return_value.close.side_effect = OSError("encoder cleanup")
            video.return_value.count = 0
            with self.assertRaisesRegex(ValueError, "primary source failure"):
                run(bad_frames(), args, "replay")
            report = json.loads((Path(folder) / "result/benchmark.json").read_text())
            self.assertIn("primary source failure", report["error"])
            self.assertIn("encoder cleanup", report["cleanup_error"])
            self.assertIsNone(report["video"])

    def test_cleanup_failure_alone_is_reported_and_raised(self):
        with tempfile.TemporaryDirectory() as folder, patch(
            "agent.runtime.Detector", return_value=EmptyDetector()
        ), patch("agent.runtime.VideoRecorder") as video, redirect_stdout(io.StringIO()):
            args = self.args(folder)
            args.video = True
            video.return_value.close.side_effect = OSError("encoder cleanup")
            video.return_value.count = 0
            with self.assertRaisesRegex(OSError, "encoder cleanup"):
                run(iter(()), args, "replay")
            report = json.loads((Path(folder) / "result/benchmark.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertIsNone(report["video"])


import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.runtime import ControlValidation, read_schedule
from agent.state import GameState


class ControlValidationTests(unittest.TestCase):
    def test_timed_trial_stops_if_gameplay_hud_disappears(self):
        with tempfile.TemporaryDirectory() as folder:
            sent = []
            validation = ControlValidation(Path(folder), sent.append,
                                           schedule=((0.5, "JUMP", None),))
            state = GameState(10, (100, 100))
            validation.update(state, "playing")
            state.timestamp = 10.4
            validation.update(state, "score_screen", gameplay_visible=False)
            state.timestamp = 10.5
            validation.update(state, "later_hud")
            self.assertTrue(validation.aborted)
            self.assertEqual(sent, [])

    def test_timed_trial_uses_custom_schedule_and_aborts_late_dispatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            schedule_path = path / "trial.json"
            schedule_path.write_text('[[1.0, "JUMP"], [2.0, "ROLL"]]')
            schedule = read_schedule(schedule_path, 3.0)
            sent = []
            validation = ControlValidation(path, sent.append, schedule=schedule, max_lateness=0.15)
            state = GameState(10.0, (100, 100))
            validation.update(state, "menu", gameplay_visible=False)
            self.assertFalse((path / "controls.jsonl").exists())
            validation.update(state, "start")
            state.timestamp = 11.05
            with patch("agent.runtime.monotonic", side_effect=[11.10, 11.12]):
                validation.update(state, "jump")
            state.timestamp = 12.2
            validation.update(state, "late")
            self.assertEqual(sent, ["JUMP"])
            self.assertTrue(validation.aborted)
            commands = [
                json.loads(line) for line in (path / "controls.jsonl").read_text().splitlines()
            ]
            self.assertEqual(commands[1]["scheduled_offset_s"], 1.0)
            self.assertIsNone(commands[1]["command_expected_lane"])

    def test_timed_trial_rejects_late_actual_dispatch_even_if_capture_is_timely(self):
        with tempfile.TemporaryDirectory() as folder:
            sent = []
            validation = ControlValidation(Path(folder), sent.append,
                                           schedule=((0.5, "JUMP", None),), max_lateness=.15)
            state = GameState(10, (100, 100))
            validation.update(state, "start")
            state.timestamp = 10.55
            with patch("agent.runtime.monotonic", side_effect=[10.75, 10.76]):
                validation.update(state, "late_processing")
            self.assertTrue(validation.aborted)
            self.assertEqual(sent, [])

    def test_schedule_rejects_unknown_actions_and_out_of_order_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial.json"
            for contents in ('[[1, "SPACE"]]', '[[2, "LEFT"], [1, "RIGHT"]]', '[[3, "JUMP"]]'):
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    read_schedule(path, 3.0)

    def test_dispatch_log_brackets_the_keypress(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            validation = ControlValidation(path, lambda action: None)
            state = GameState(100.0, (100, 100))
            validation.update(state, "start")
            state.timestamp = 105.0
            with patch("agent.runtime.monotonic", side_effect=[105.08, 105.13]):
                validation.update(state, "before_keypress")
            event = json.loads((path / "controls.jsonl").read_text().splitlines()[-1])
            self.assertEqual(event["issued_at"], 105.08)
            self.assertEqual(event["dispatch_finished_at"], 105.13)

    def test_commands_are_bounded_and_observations_are_not_ground_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            sent = []
            validation = ControlValidation(Path(folder), sent.append)
            state = GameState(100.0, (100, 100))
            validation.update(state, "first")
            state.timestamp = 105.0
            validation.update(state, "left")
            validation.update(state, "same_frame")
            self.assertEqual(sent, ["LEFT"])
            state.timestamp = 105.7
            state.player.lane_candidates = (0,)
            validation.update(state, "settled")
            events = []
            for x in (Path(folder) / "controls.jsonl").read_text().splitlines():
                events.append(json.loads(x))
            observation = next(x for x in events if x["event"] == "observation")
            self.assertEqual(observation["command_expected_lane"], 0)
            self.assertEqual(observation["lane_candidates"], [0])
            self.assertIsNone(state.player.lane)
            state.timestamp = 140.0
            validation.update(state, "late")
            self.assertEqual(sent, ["LEFT"])  # Never burst overdue commands.

    def test_focus_failure_aborts_remaining_commands(self):
        with tempfile.TemporaryDirectory() as folder:

            def failed(action):
                raise RuntimeError("Chrome is not focused")

            validation = ControlValidation(Path(folder), failed)
            state = GameState(0.0, (100, 100))
            validation.update(state, "start")
            state.timestamp = 5.0
            validation.update(state, "attempt")
            self.assertTrue(validation.aborted)
            state.timestamp = 8.0
            validation.update(state, "later")
            events = []
            for x in (Path(folder) / "controls.jsonl").read_text().splitlines():
                events.append(json.loads(x))
            self.assertEqual(sum(x["event"] == "command" for x in events), 1)
            self.assertFalse(events[-1]["sent"])


from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from agent import detection
from agent.capture import Frame
from agent.player_vision import LearnedPlayerLocalizer
from agent.runtime import run


class RecordingDetector:
    device = "cpu"
    fallback_reason = None
    last_timings = {}

    def __init__(self):
        self.inputs = []

    def detect(self, image, timestamp):
        self.inputs.append((image.shape, timestamp))
        return []


class EmptyPlayerModel:
    def __init__(self):
        self.inputs = []

    def predict(self, image, **options):
        self.inputs.append((image.shape, options))
        return [SimpleNamespace(boxes=[])]


def player_localizer():
    # Avoid checkpoint loading; run the real learned localizer preprocessing.
    player = LearnedPlayerLocalizer.__new__(LearnedPlayerLocalizer)
    player.model = EmptyPlayerModel()
    player.device = "cpu"
    player.last_diagnostics = {}
    return player


class WarmupTests(unittest.TestCase):
    def test_both_models_receive_their_actual_live_preprocessing_shape(self):
        detector = RecordingDetector()
        player = player_localizer()
        elapsed = detection.warm_models(detector, player, np.zeros((480, 1000, 3), np.uint8), 7.0)
        self.assertEqual(detector.inputs, [((480, 1000, 3), 7.0)])
        shape, options = player.model.inputs[0]
        self.assertEqual(shape, (480, 440, 3))
        self.assertEqual(options["imgsz"], 384)
        self.assertGreaterEqual(elapsed, 0)

    def test_template_localizer_is_not_advanced_by_warmup(self):
        class StatefulTemplate:
            def locate(self, image, timestamp):
                raise AssertionError("Warmup contaminated template optical-flow history")

        detector = RecordingDetector()
        detection.warm_models(detector, StatefulTemplate(), np.zeros((60, 100, 3), np.uint8))
        self.assertEqual(len(detector.inputs), 1)

    def test_all_live_modes_drop_warm_frame_before_processing_or_controls(self):
        for controls, schedule in ((False, None), (True, None), (True, ((5.0, "LEFT", 0),))):
            with self.subTest(controls=controls, schedule=schedule), tempfile.TemporaryDirectory() as folder:
                detector = RecordingDetector()
                player = player_localizer()
                args = SimpleNamespace(
                    output=Path(folder) / "result", calibration=None, settings=None,
                    checkpoint="unused", device="cpu", headless=True,
                    preview_every=0, speed=0.0, validate_controls=controls,
                    trial_schedule=schedule, player_checkpoint="unused-player",
                )

                def frames():
                    for timestamp in (7.0, 10.0):
                        yield Frame(np.zeros((60, 100, 3), np.uint8), timestamp,
                                    monotonic(), frame_id=str(timestamp))

                console = io.StringIO()
                with patch("agent.runtime.Detector", return_value=detector), patch(
                    "agent.player_vision.LearnedPlayerLocalizer.__init__",
                    lambda instance, *args: instance.__dict__.update(player.__dict__)
                ), patch("agent.runtime.send_arrow", side_effect=AssertionError("Unexpected key")), redirect_stdout(console):
                    output = run(frames(), args, "live")
                rows = [json.loads(row) for row in (output / "states.jsonl").read_text().splitlines()]
                self.assertEqual([row["state"]["timestamp"] for row in rows], [10.0])
                self.assertEqual(len(player.model.inputs), 2)
                self.assertIn("READY", console.getvalue())
                benchmark = json.loads((output / "benchmark.json").read_text())
                self.assertEqual(benchmark["timings"]["processed_frames"], 1)
                self.assertGreaterEqual(benchmark["warmup_ms"], 0)
                if controls:
                    events = [json.loads(row) for row in (output / "controls.jsonl").read_text().splitlines()]
                    self.assertEqual([event["event"] for event in events], ["start"])

"""Cold model setup must stay outside gameplay histories and logged samples."""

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

from agent import perception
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
        elapsed = perception.warm_models(detector, player, np.zeros((480, 1000, 3), np.uint8), 7.0)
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
        perception.warm_models(detector, StatefulTemplate(), np.zeros((60, 100, 3), np.uint8))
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
                ), patch("agent.control_validation.send_arrow", side_effect=AssertionError("Unexpected key")), redirect_stdout(console):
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


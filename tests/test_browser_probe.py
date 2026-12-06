"""Deterministic probe contracts; live gameplay remains a separate experiment."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from agent.rl.probe import decode_frame, distribution, probe, validate


def arguments(**changes):
    values = dict(game_url="https://poki.com/en/g/subway-surfers", viewport=[1428, 822],
                  load_seconds=1, probe_seconds=1, probe_click=None, probe_actions=False,
                  canvas_url=None, browser_channel="chromium", capture_method="page", output=None)
    values.update(changes)
    return SimpleNamespace(**values)


class BrowserProbeTests(unittest.TestCase):
    def test_capture_preserves_bgr_pixels_dimensions_and_clock_bounds(self):
        original = np.zeros((7, 13, 3), dtype=np.uint8)
        original[2:5, 3:9] = [10, 30, 200]
        ok, encoded = cv2.imencode(".png", original)
        self.assertTrue(ok)
        frame = decode_frame(encoded.tobytes(), 10, 10.025, 3)
        np.testing.assert_array_equal(frame.image, original)
        self.assertEqual(frame.timestamp, 10)
        self.assertEqual(frame.captured_at, 10.025)
        self.assertAlmostEqual(frame.capture_ms, 25)
        self.assertEqual(frame.timestamp_quality, "capture_start_bound")

    def test_invalid_capture_is_an_error(self):
        with self.assertRaisesRegex(RuntimeError, "undecodable"):
            decode_frame(b"not an image", 1, 2, 0)

    def test_unknown_target_cannot_receive_browser_inputs(self):
        for changes in (dict(probe_actions=True), dict(probe_click=[[.5, .65]])):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "canvas-url"):
                validate(arguments(**changes))
        validate(arguments(canvas_url=".gdn.poki.com/", probe_actions=True))

    def test_invalid_timing_dimensions_url_and_clicks_rejected(self):
        for changes in (dict(probe_seconds=float("nan")), dict(load_seconds=121),
                        dict(viewport=[0, 822]), dict(game_url="file:///tmp/game"),
                        dict(probe_click=[[1, .5]], canvas_url="game")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate(arguments(**changes))

    def test_percentiles_do_not_fabricate_empty_measurements(self):
        self.assertIsNone(distribution([]))
        self.assertEqual(distribution([4]), dict(median=4, p95=4))

    def test_failure_preserves_partial_report_and_original_error(self):
        async def fail(args, report, output):
            report["http_status"] = 200
            raise RuntimeError("browser failed")

        with TemporaryDirectory() as folder:
            output = Path(folder) / "probe"
            with patch("agent.rl.probe.experiment", fail), redirect_stdout(StringIO()):
                with self.assertRaisesRegex(RuntimeError, "browser failed"):
                    probe(arguments(output=output))
            report = json.loads((output / "probe.json").read_text())
            self.assertEqual(report["status"], "failed")
            self.assertEqual(report["http_status"], 200)
            for key in ("gameplay_verified", "controls_verified", "reset_verified", "isolation_verified"):
                self.assertFalse(report[key])
            with self.assertRaises(FileExistsError):
                probe(arguments(output=output))

    def test_capture_completion_does_not_certify_gameplay(self):
        async def capture(args, report, output):
            report["status"] = "captured"

        with TemporaryDirectory() as folder:
            with patch("agent.rl.probe.experiment", capture), redirect_stdout(StringIO()):
                report = probe(arguments(output=Path(folder) / "probe"))
            self.assertEqual(report["status"], "captured")
            self.assertFalse(report["gameplay_verified"])


if __name__ == "__main__":
    unittest.main()

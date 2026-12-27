import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from runner.latency import Latency, stats
from pixel_bc.lifecycle import verified_dispatches


class TestLatency(unittest.TestCase):
    def test_separate_game_receipt_from_playwright_return(self):
        trace = Latency()
        frame = SimpleNamespace(seq=3, stamp=1., capture_marks=(1.01,1.02,1.03,1.04,1.05),
                                captured=1.06)
        trace.observe(frame, 1.07)
        row = trace.sample(frame, 1.07, 1.08, 1.09)
        trace.pressed(row, 1.12, 1.13, 1.25)
        trace.callbacks.append(1.165)
        trace.observe(SimpleNamespace(stamp=1.14), 1.26)
        trace.observe(SimpleNamespace(stamp=1.19), 1.27)
        with TemporaryDirectory() as tmp:
            report = trace.finish(Path(tmp), [(1.13,1.25,"ArrowUp")], [(1.15,"ArrowUp")], {})
            data = json.loads((Path(tmp)/"timing.jsonl").read_text())
        self.assertEqual(data["seq"], 3)
        self.assertEqual(report["matched"], 1)
        for name, value in dict(frame_to_keydown=150, press_to_keydown=20,
                                keydown_to_callback=15, keydown_to_press_return=100,
                                frame_to_press_return=250, keydown_to_next_frame=40,
                                keydown_to_next_consumed=120, jpeg=10).items():
            self.assertAlmostEqual(data["ms"][name], value)
            self.assertAlmostEqual(report["ms"][name]["median"], value)

    def test_no_reuse_or_fabricated_feedback(self):
        trace = Latency()
        trace.actions = [(1., {}), (1.02, {})]
        trace.callbacks = [1.06,1.07]
        windows = [(1.02,1.05,"ArrowUp"), (1.05,1.08,"ArrowUp")]
        events = [(1.04,"ArrowUp"), (1.05,"ArrowDown")]
        with TemporaryDirectory() as tmp:
            report = trace.finish(Path(tmp), windows, events, {"optimizer":[]})
        self.assertEqual(verified_dispatches(windows, events), 1)
        self.assertEqual((report["matched"], report["unmatched"], report["extra_events"]), (1,1,1))
        self.assertNotIn("keydown_to_next_frame", trace.actions[0][1])
        self.assertFalse(trace.actions[1][1])
        self.assertIsNone(report["ms"]["optimizer"]["median"])
        self.assertEqual(stats([9,2,1])["maximum"], 9)

    def test_stale_observation_counted_without_policy_attempt(self):
        trace = Latency()
        trace.observe(SimpleNamespace(stamp=1., captured=1.45,
                      capture_marks=(1.4,1.41,1.42,1.43,1.44)), 1.47)
        with TemporaryDirectory() as tmp:
            report = trace.finish(Path(tmp), [], [], {})
        self.assertEqual(report["attempts"], 0)
        self.assertAlmostEqual(report["all_capture_ms"]["compositor_to_python"]["median"], 400)
        self.assertAlmostEqual(report["all_capture_ms"]["queue"]["median"], 20)

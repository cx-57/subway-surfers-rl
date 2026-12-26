"""Regression tests for delays observed between HUD loss and end screens."""
import unittest

from runner.rounds import RoundProbe
from runner.__main__ import quality


class TestRoundProbe(unittest.TestCase):
    def playing(self):
        probe = RoundProbe(15.)
        for i in range(30):
            probe.frame("gameplay_ui", bytes([i]), i/10., i/10.)
        return probe

    def test_end_animation_is_confirmed_late(self):
        probe = self.playing()
        for i in range(120):
            probe.frame("unknown", b"animation", 3.+i/10., 3.+i/10.)
        end = probe.frame("game_over", b"panel", 15., 15.)
        self.assertEqual(end, 3.)
        result = quality(probe, 15., [40]*30, [30]*30, 0, 0, [], 8)
        self.assertTrue(result["passed"], result)
        self.assertAlmostEqual(result["active_span_seconds"], 3.)

    def test_hud_recovers_and_missing_frames_still_count(self):
        probe = self.playing()
        for i in range(10):
            probe.frame("unknown", b"?", 3.+i/10., 3.+i/10.)
        probe.frame("gameplay_ui", b"play", 4., 4.)
        self.assertEqual(probe.frame("terminal_0", b"end", 4.1, 4.1), 4.1)
        self.assertFalse(quality(probe, 4.1, [40]*31, [], 0, 0, [], 8)["passed"])

    def test_timeout_or_stale_cannot_become_clean_terminal(self):
        for interruption in ("stale_capture", "start_ui"):
            probe = self.playing()
            probe.frame("unknown", b"?", 3., 3.)
            probe.frame(interruption, None, 3.1, 3.1)
            self.assertEqual(probe.frame("game_over", b"panel", 4., 4.), 4.)
        probe = self.playing()
        probe.frame("unknown", b"?", 3., 3.)
        self.assertEqual(probe.frame("game_over", b"panel", 19., 19.), 19.)
        self.assertFalse(quality(probe, 19., [40]*30, [], 0, 0, [], 8)["passed"])

    def test_no_frame_for_seconds_is_not_a_fade(self):
        probe = self.playing()
        probe.frame("unknown", b"?", 3., 3.)
        self.assertEqual(probe.frame("game_over", b"panel", 8., 8.), 8.)
        self.assertFalse(quality(probe, 8., [40]*30, [], 0, 0, [], 8)["passed"])


class TestGlyphs(unittest.TestCase):
    def test_real_template_at_one_pixel_offset(self):
        import json
        import numpy as np
        from pathlib import Path
        from runner.rounds import Tutorial
        path = Path(__file__).resolve().parents[1] / "config/rl.headless.json"
        tutorial = Tutorial(json.loads(path.read_text()), path)
        self.assertEqual(len(tutorial.markers), 5)
        for name, mask, ys, xs in tutorial.markers:
            frame = np.zeros((822,1428,3), dtype=np.uint8)
            h,w = mask.shape
            y,x = ys.start+4, xs.start+4
            frame[y:y+h,x:x+w] = mask[:,:,None]
            self.assertEqual(tutorial.match(frame), name)
        self.assertIsNone(tutorial.match(np.full_like(frame,255)))
        self.assertIsNone(tutorial.match(np.zeros_like(frame)))

    def test_restart_prompt_requires_real_glyphs(self):
        from pathlib import Path
        import numpy as np
        from runner.rounds import RunnerUI
        ui = RunnerUI(Path(__file__).resolve().parents[1] / "config/rl.headless.json")
        for key in ("game_over", "restart_continue_ui", "restart_ui"):
            spec, mask = ui.markers[key]
            frame = np.zeros((822,1428,3), np.uint8)
            y, x = round(spec["roi"][1]*822), round(spec["roi"][0]*1428)
            h,w = mask.shape
            frame[y+1:y+h+1,x+1:x+w+1] = mask[:,:,None]
            self.assertEqual(ui.classify(frame)[0], key)
        self.assertEqual(ui.classify(np.zeros_like(frame))[0], "unknown")


    def test_pulsing_continue_requires_both_markers(self):
        from pathlib import Path
        import numpy as np
        from runner.rounds import RunnerUI
        ui = RunnerUI(Path(__file__).resolve().parents[1] / "config/rl.headless.json")
        frame = np.zeros((822,1428,3), np.uint8)
        def draw(key, noise=0):
            spec, glyph = ui.markers[key]
            x, y = round(spec["roi"][0]*1428), round(spec["roi"][1]*822)
            h, w = glyph.shape
            change = np.random.default_rng(0).normal(0, noise, glyph.shape)
            frame[y+1:y+1+h,x:x+w] = np.clip(glyph+change,0,255)[:,:,None]
        draw("restart_continue_ui", 23)
        self.assertEqual(ui.classify(frame)[0], "unknown")
        spec, glyph = ui.markers["terminal_0"]
        x, y = round(spec["roi"][0]*1428), round(spec["roi"][1]*822)
        h, w = glyph.shape
        frame[y:y+h,x:x+w] = glyph[:,:,None]
        self.assertEqual(ui.classify(frame)[0], "restart_continue_ui")
        frame[700:] = 0
        self.assertEqual(ui.classify(frame)[0], "terminal_0")


class TestTutorial(unittest.IsolatedAsyncioTestCase):
    async def test_only_confirmed_visible_prompts_receive_verified_keys(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from runner.rounds import Tutorial

        tutorial = Tutorial({}, ".")
        tutorial.match = lambda image: image
        cues = ["jump", "jump", "jump", "jump", None, "left", "left", "done", "done", "game_over", "restart_ui"]
        times = [1., 1.2, 1.45, 1.56, 1.8, 2.2, 2.3, 2.6, 2.8, 3.5, 4.]
        frames = [SimpleNamespace(image=cue, stamp=t, seq=i)
                  for i, (cue, t) in enumerate(zip(cues, times))]
        received = []
        async def get(seq, timeout):
            time.return_value = frames[seq+1].stamp
            return frames[seq+1]
        async def press(key):
            received.append((time.return_value, key))
        ui = SimpleNamespace(classify=lambda image: (image if image in ("game_over", "restart_ui") else "gameplay_ui", {}))
        browser = SimpleNamespace(latest=SimpleNamespace(get=get), press=press)
        with patch("runner.rounds.monotonic", return_value=1.) as time, patch("runner.rounds.asyncio.sleep"):
            keys = await tutorial.complete(browser, ui, frames[0], received)
            self.assertEqual(keys, ["ArrowUp", "ArrowLeft"])
            self.assertEqual(time.return_value, 4.)
            time.return_value = 1.
            with self.assertRaisesRegex(RuntimeError, "did not match"):
                await tutorial.complete(browser, ui, frames[0], [])

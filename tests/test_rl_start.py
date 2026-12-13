"""Initial headless gameplay can end before an actor gets its first observation."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from agent.capture import Frame
from agent.rl.chrome import GameplayHUDLost, VisualBackend, load_config
from agent.rl.headless import TerminalScreens


class StartScreenTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(Path("config/rl.headless.json"))

    def screen(self, spec, brighten=False):
        image = np.zeros((822, 1428, 3), np.uint8)
        pixels = cv2.imread(spec["template_path"])
        if brighten:
            gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
            gray = np.clip(gray.astype(np.float32) * 1.5 - 55, 0, 255).astype(np.uint8)
            pixels = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        x1, y1, x2, y2 = spec["roi"]
        image[round(y1 * 822):round(y2 * 822), round(x1 * 1428):round(x2 * 1428)] = pixels
        return image

    def test_high_score_before_first_observation_requests_restart(self):
        backend = VisualBackend.__new__(VisualBackend)
        backend.config = self.config
        backend.controller = Mock()
        backend.gameplay_ui = backend._ui_detector(self.config["gameplay_ui"])
        high_score = self.config["terminal_alternatives"][0]
        revive = backend._ui_detector(dict(self.config["game_over"], template_path=self.config["template_path"]))
        backend.terminal = TerminalScreens(revive, [backend._ui_detector(high_score)])
        image = self.screen(high_score)
        backend.source = iter([Frame(image, 0, 0), Frame(image, .2, .2)]).__next__
        with patch("agent.rl.chrome.monotonic", side_effect=[0, .2, 1.1]):
            with self.assertRaises(GameplayHUDLost):
                backend._begin_episode(1, restart_ui=backend._ui_detector(self.config["restart_ui"]))

    def test_bright_continue_prompt_still_requires_confirmation(self):
        prompt = self.config["restart_continue_ui"]
        detector = VisualBackend._ui_detector(prompt)
        image = self.screen(prompt, brighten=True)
        self.assertFalse(detector.update(np.zeros_like(image), 1)[0])
        self.assertFalse(detector.update(image, 2)[0])
        self.assertTrue(detector.update(image, 2.2)[0])

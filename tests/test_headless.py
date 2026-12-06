"""Headless backend behavior without a network or desktop session."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np


class BrowserCaptureTests(unittest.TestCase):
    def test_browser_launch_mode_keeps_headless_default(self):
        from agent.rl.probe import chromium_options

        args = SimpleNamespace(browser_channel="chromium")
        self.assertEqual(chromium_options(args, 1000),
                         dict(channel="chromium", headless=True, timeout=1000))
        args.headed = True
        self.assertFalse(chromium_options(args, 1000)["headless"])
        args.browser_channel = "shell"
        with self.assertRaisesRegex(ValueError, "shell"):
            chromium_options(args, 1000)

    def session(self):
        from agent.rl.headless import BrowserSession

        session = BrowserSession(SimpleNamespace(viewport=[16, 12], capture_method="cdp"),
                                 dict(left=2, top=1, width=8, height=6))
        session.page = Mock()
        session.page.is_closed.return_value = False
        session.browser = Mock()
        session.browser.is_connected.return_value = True
        session.cdp = Mock()
        return session

    def test_capture_uses_configured_crop_without_resampling(self):
        import base64

        session = self.session()
        image = np.full((6, 8, 3), 42, np.uint8)
        _, encoded = cv2.imencode(".png", image)
        session.cdp.send.return_value = {"data": base64.b64encode(encoded).decode()}
        frame = session()
        np.testing.assert_array_equal(frame.image, image)
        self.assertEqual(session.cdp.send.call_args.args[1]["clip"],
                         dict(x=2, y=1, width=8, height=6, scale=1))

    def test_headed_cdp_corrects_uniform_retina_scale_and_reuses_it(self):
        import base64

        session = self.session()
        session.args.headed = True

        def encoded(height, width):
            _, png = cv2.imencode(".png", np.full((height, width, 3), 42, np.uint8))
            return {"data": base64.b64encode(png).decode()}

        session.cdp.send.side_effect = [encoded(12, 16), encoded(6, 8), encoded(6, 8)]
        self.assertEqual(session().image.shape, (6, 8, 3))
        self.assertEqual(session().image.shape, (6, 8, 3))
        self.assertEqual([call.args[1]["clip"]["scale"] for call in session.cdp.send.call_args_list],
                         [1, 0.5, 0.5])

    def test_inputs_go_only_to_the_owning_page(self):
        first, second = self.session(), self.session()
        issued, completed = first.act(3)
        self.assertLessEqual(issued, completed)
        first.page.keyboard.press.assert_called_once_with("ArrowUp", delay=40)
        second.page.keyboard.press.assert_not_called()
        first.act(0)
        self.assertEqual(first.page.keyboard.press.call_count, 1)

    def test_fractional_wait_rounds_up_to_the_action_boundary(self):
        session = self.session()
        session.wait(0.1205)
        session.page.wait_for_timeout.assert_called_once_with(121)

    def test_reset_leaves_an_already_expanded_game_alone(self):
        from time import monotonic

        session = self.session()
        session.args.game_url = "https://example.test"
        session.args.canvas_url = "/game"
        session.args.fullscreen_button = "Fullscreen"
        canvas = Mock()
        canvas.count.return_value = 1
        canvas.bounding_box.return_value = session.clip
        iframe = Mock(url="https://example.test/game")
        iframe.locator.return_value = canvas
        session.page.frames = [iframe]
        session.page.goto.return_value.ok = True

        session.load(monotonic() + 2)

        session.page.get_by_role.assert_not_called()
        session.click(dict(x=0.5, y=0.5), monotonic() + 2)
        self.assertEqual(canvas.click.call_args.kwargs["position"], dict(x=4, y=3))
        session.page.mouse.click.assert_not_called()


class EvaluationPlanTests(unittest.TestCase):
    def test_workers_share_a_total_budget_without_dropping_remainder(self):
        from agent.rl.parallel import assignments

        jobs = assignments(7, 3, ["noop", "random"])
        episodes = sorted((episode, policy) for batch in jobs for episode, policy in batch)
        self.assertEqual(episodes, [(i, ("noop", "random")[i % 2]) for i in range(7)])
        self.assertEqual(sorted(map(len, jobs)), [2, 2, 3])

    def test_too_many_policies_for_budget_is_rejected(self):
        from agent.rl.parallel import assignments

        with self.assertRaisesRegex(ValueError, "policy"):
            assignments(1, 1, ["noop", "random"])

    def test_policy_is_rotated_across_workers_when_counts_are_equal(self):
        from agent.rl.parallel import assignments

        for jobs in assignments(4, 2, ["noop", "random"]):
            self.assertEqual({policy for _, policy in jobs}, {"noop", "random"})


class TutorialTests(unittest.TestCase):
    def test_prompt_input_ends_on_completion_without_a_gameplay_action(self):
        from time import monotonic

        from agent.rl.headless import HeadlessBackend

        backend = HeadlessBackend.__new__(HeadlessBackend)
        backend.controller = Mock()
        backend.controller.timeout.return_value = 5000
        mask = np.ones((4, 4), dtype=bool)
        backend.tutorial = [(3, slice(0, 4), slice(0, 4), mask),
                            (0, slice(0, 4), slice(4, 8), mask)]
        instruction = np.zeros((4, 8, 3), np.uint8)
        instruction[:, :4] = 255
        completion = np.zeros_like(instruction)
        completion[:, 4:] = 255
        backend.source = Mock(clip=dict(x=0, y=0))
        backend.source.capture.side_effect = [
            SimpleNamespace(image=instruction, timestamp=1),
            SimpleNamespace(image=instruction, timestamp=1.4),
            SimpleNamespace(image=completion, timestamp=2),
        ]

        backend._complete_tutorial(monotonic() + 1)

        backend.controller.act.assert_called_once_with(3)
        self.assertEqual(backend.tutorial, [])


class TerminalScreenTests(unittest.TestCase):
    def test_calibrated_high_score_is_terminal_and_gameplay_is_not(self):
        from pathlib import Path

        from agent.rl.chrome import VisualBackend, load_config
        from agent.rl.headless import TerminalScreens

        config = load_config(Path("config/rl.headless.json"))
        spec = config["terminal_alternatives"][0]
        detector = VisualBackend._ui_detector(spec)
        primary = Mock(threshold=0.95)
        primary.update.return_value = False, 0.5
        screens = TerminalScreens(primary, [detector])
        image = np.zeros((822, 1428, 3), np.uint8)
        blank_match, blank_score = screens.update(image, 1)
        self.assertFalse(blank_match)
        self.assertLess(blank_score, screens.threshold)
        x1, y1, x2, y2 = spec["roi"]
        image[round(y1 * 822):round(y2 * 822), round(x1 * 1428):round(x2 * 1428)] = (
            cv2.imread(spec["template_path"]))
        self.assertFalse(screens.update(image, 2)[0])
        matched, score = screens.update(image, 2.2)
        self.assertTrue(matched)
        self.assertGreaterEqual(score, screens.threshold)

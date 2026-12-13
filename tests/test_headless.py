"""Headless backend behavior without a network or desktop session."""
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import cv2
import numpy as np


class BrowserCaptureTests(unittest.TestCase):
    def test_browser_launcher_surfaces_the_install_error(self):
        from io import StringIO

        from agent.rl.browser_pool import browser_server

        child = Mock(stdout=StringIO('{"error":"Executable doesn\'t exist at /missing/chromium"}\n'))
        with patch("agent.rl.browser_pool.subprocess.Popen", return_value=child):
            with self.assertRaisesRegex(RuntimeError, r"/missing/chromium.*playwright install chromium"):
                with browser_server(SimpleNamespace(browser_channel="chromium")):
                    self.fail("failed launcher returned an endpoint")
        child.stdin.close.assert_called_once()

    def test_shared_browser_client_closes_its_context_before_disconnecting(self):
        from time import monotonic

        from agent.rl.headless import BrowserSession

        args = SimpleNamespace(viewport=[16, 12], browser_endpoint="ws://127.0.0.1:4200/test")
        session = BrowserSession(args, dict(left=0, top=0, width=16, height=12))
        chromium = Mock()
        browser = chromium.connect.return_value
        context = browser.new_context.return_value
        calls = []
        context.close.side_effect = lambda: calls.append("context")
        browser.close.side_effect = lambda: calls.append("client")
        manager = MagicMock()
        manager.__enter__.return_value.chromium = chromium
        with patch("playwright.sync_api.sync_playwright", return_value=manager):
            session.open(monotonic() + 2)
            session.close()
        chromium.launch.assert_not_called()
        self.assertEqual(chromium.connect.call_args.args, (args.browser_endpoint,))
        browser.new_context.assert_called_once_with(viewport=dict(width=16, height=12),
                                                   device_scale_factor=1)
        self.assertEqual(calls, ["context", "client"])

    def test_grouping_keeps_visible_actor_and_remainder_in_own_browser(self):
        from contextlib import ExitStack

        from agent.rl.browser_pool import browser_endpoints

        args = SimpleNamespace(contexts_per_browser=2)
        server = MagicMock()
        server.__enter__.return_value = "ws://127.0.0.1:4200/test"
        with patch("agent.rl.browser_pool.browser_server", return_value=server) as start:
            with ExitStack() as stack:
                endpoints = browser_endpoints(stack, args, [True, False, False, False])
                self.assertEqual(endpoints, [None, server.__enter__.return_value,
                                             server.__enter__.return_value, None])
        start.assert_called_once()
        server.__exit__.assert_called_once()

    def test_actor_context_can_load_saved_browser_storage(self):
        from pathlib import Path
        from time import monotonic

        from agent.rl.headless import BrowserSession

        storage = Path("onboarded.json")
        args = SimpleNamespace(viewport=[16, 12], browser_channel="chromium",
                               browser_storage_state=storage)
        session = BrowserSession(args, dict(left=0, top=0, width=16, height=12))
        manager = MagicMock()
        chromium = manager.__enter__.return_value.chromium
        with patch("playwright.sync_api.sync_playwright", return_value=manager):
            session.open(monotonic() + 2)
            session.close()
        chromium.launch.return_value.new_context.assert_called_once_with(
            viewport=dict(width=16, height=12), device_scale_factor=1, storage_state=storage)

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

    def test_headed_cdp_resizes_retina_capture_without_scaling_the_page(self):
        import base64

        session = self.session()
        session.args.headed = True

        def encoded(height, width):
            _, png = cv2.imencode(".png", np.full((height, width, 3), 42, np.uint8))
            return {"data": base64.b64encode(png).decode()}

        session.cdp.send.side_effect = [encoded(12, 16), encoded(6, 8)]
        self.assertEqual(session().image.shape, (6, 8, 3))
        self.assertEqual(session().image.shape, (6, 8, 3))
        self.assertEqual([call.args[1]["clip"]["scale"] for call in session.cdp.send.call_args_list],
                         [1, 1])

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
        session.page.mouse.click.assert_called_once_with(
            session.clip["x"] + 4, session.clip["y"] + 3)
        canvas.click.assert_not_called()

    def test_reset_finds_replacement_canvas_after_navigation(self):
        from time import monotonic

        from playwright.sync_api import TimeoutError

        session = self.session()
        session.args.game_url = "https://example.test"
        session.args.canvas_url = "/game"
        session.args.fullscreen_button = "Fullscreen"
        session.page.goto.return_value.ok = True
        old_canvas, new_canvas = Mock(), Mock()
        old_canvas.count.return_value = new_canvas.count.return_value = 1
        new_canvas.bounding_box.return_value = session.clip
        frame = Mock(url="https://example.test/game")
        frame.locator.return_value = old_canvas
        session.page.frames = [frame]

        def replace_canvas(**_):
            session.page.frames = [Mock(url=frame.url, **{"locator.return_value": new_canvas})]
            raise TimeoutError("Initial canvas disappeared")

        old_canvas.bounding_box.side_effect = replace_canvas
        session.load(monotonic() + 2)

        self.assertIs(session.canvas, new_canvas)
        session.page.get_by_role.assert_not_called()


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

    def test_prompt_seen_during_cooldown_stays_eligible(self):
        from agent.rl.headless import HeadlessBackend

        backend = HeadlessBackend.__new__(HeadlessBackend)
        backend.controller = Mock()
        backend.controller.timeout.return_value = 5000
        mask = np.ones((4, 4), dtype=bool)
        backend.tutorial = [(action, slice(0, 4), slice(x, x + 4), mask)
                            for action, x in [(3, 0), (4, 4), (0, 8)]]
        images = []
        for x in (0, 4, 8):
            image = np.zeros((4, 12, 3), np.uint8)
            image[:, x:x + 4] = 255
            images.append(image)
        clock = 0

        def capture_frames():
            nonlocal clock
            for index, timestamp in [(0, 1), (1, 1.2), (1, 1.6), (1, 1.8), (2, 2)]:
                clock = timestamp
                yield SimpleNamespace(image=images[index], timestamp=timestamp)

        backend.source = Mock(clip=dict(x=0, y=0))
        backend.source.capture.side_effect = capture_frames()
        with patch("agent.rl.headless.monotonic", side_effect=lambda: clock):
            backend._complete_tutorial(3)

        self.assertEqual([call.args[0] for call in backend.controller.act.call_args_list], [3, 4])

    def test_persistent_prompt_retries_after_an_unacknowledged_input(self):
        from agent.rl.headless import HeadlessBackend

        backend = HeadlessBackend.__new__(HeadlessBackend)
        backend.controller = Mock()
        mask = np.ones((4, 4), dtype=bool)
        backend.tutorial = [(1, slice(0, 4), slice(0, 4), mask),
                            (0, slice(0, 4), slice(4, 8), mask)]
        prompt = np.zeros((4, 8, 3), np.uint8)
        prompt[:, :4] = 255
        done = np.zeros_like(prompt)
        done[:, 4:] = 255
        clock = 0
        sent = []
        backend.controller.act.side_effect = lambda action: sent.append((action, clock))

        def capture_frames():
            nonlocal clock
            for image, timestamp in [(prompt, 1), (prompt, 1.8), (prompt, 2.3),
                                     (prompt, 2.4), (done, 3)]:
                clock = timestamp
                yield SimpleNamespace(image=image, timestamp=timestamp)

        backend.source = Mock(clip=dict(x=0, y=0))
        backend.source.capture.side_effect = capture_frames()
        with patch("agent.rl.headless.monotonic", side_effect=lambda: clock):
            backend._complete_tutorial(4)

        self.assertEqual(sent, [(1, 1), (1, 2.3)])
        self.assertEqual(backend.tutorial, [])


class FastRestartTests(unittest.TestCase):
    def test_already_stale_capture_skips_perception(self):
        from agent.capture import Frame
        from agent.rl.headless import HeadlessBackend

        backend = HeadlessBackend.__new__(HeadlessBackend)
        backend.controller = Mock()
        backend.gameplay_ui = Mock(threshold=.96, **{"update.return_value": (True, 1.0)})
        backend.terminal = Mock(threshold=.96, **{"update.return_value": (False, 0.0)})
        backend.engine = Mock(max_age=.5)
        backend.engine.process.return_value = SimpleNamespace(observation_age=.1, timings={})
        image = np.zeros((4, 8, 3), np.uint8)
        fresh = Frame(image, 1.7, 1.7)
        backend.source = Mock(return_value=fresh)
        with patch("agent.pipeline.monotonic", return_value=1.8):
            frame, result = backend._process_fresh(Frame(image, 1.0, 1.0))
        backend.engine.process.assert_called_once_with(fresh)
        self.assertIs(frame, fresh)
        self.assertEqual(result.state.timings["freshness_retries"], 1)

    def backend(self):
        from agent.rl.headless import HeadlessBackend

        backend = HeadlessBackend.__new__(HeadlessBackend)
        backend.controller = Mock()
        backend.source = Mock(return_value=SimpleNamespace(image=None, timestamp=1))
        backend.revive_ui = Mock(threshold=0.96, **{"update.return_value": (True, 1.0)})
        backend.restart_continue_ui = backend.restart_score_ui = None
        backend.restart_ui = Mock(threshold=0.96, **{
            "update.side_effect": [(False, 0.5), (False, 0.5), (True, 1.0)],
        })
        backend.config = {
            "revive_dismiss": {"x": 0.2, "y": 0.3},
            "restart_ui": {"click": {"x": 0.58, "y": 0.92}},
        }
        return backend

    def test_dismisses_revive_once_then_clicks_confirmed_play(self):
        from time import monotonic

        backend = self.backend()
        self.assertTrue(backend._restart_in_page(monotonic() + 1))
        self.assertEqual([call.args[0] for call in backend.controller.click.call_args_list],
                         [{"x": 0.2, "y": 0.3}, {"x": 0.58, "y": 0.92}])

    def test_unknown_screen_falls_back_without_clicking(self):
        from time import monotonic

        backend = self.backend()
        backend.revive_ui.update.return_value = False, 0.5
        self.assertFalse(backend._restart_in_page(monotonic() + 1))
        backend.controller.click.assert_not_called()

    def test_restart_click_timeout_leaves_recovery_to_the_caller(self):
        from time import monotonic
        from playwright.sync_api import TimeoutError

        backend = self.backend()
        backend.controller.click.side_effect = TimeoutError("canvas unavailable")

        self.assertFalse(backend._restart_in_page(monotonic() + 1))
        backend.controller.click.assert_called_once()

    def test_confirmed_play_gets_time_to_click_after_a_slow_capture(self):
        backend = self.backend()
        backend.restart_ui.update.side_effect = [(True, 1.0)]
        clock = 0.0

        def capture():
            nonlocal clock
            clock = 1.3
            return SimpleNamespace(image=None, timestamp=1.3)

        def click(point, deadline):
            self.assertGreater(deadline, clock)

        backend.source.side_effect = capture
        backend.controller.click.side_effect = click
        with patch("agent.rl.headless.monotonic", side_effect=lambda: clock):
            self.assertTrue(backend._restart_in_page(10))
        backend.controller.click.assert_called_once()

    def test_high_score_waits_for_continue_before_pressing_space(self):
        from time import monotonic

        backend = self.backend()
        backend.restart_score_ui = Mock(threshold=0.96)
        backend.restart_score_ui.update.side_effect = [(False, 0.5), (True, 1.0)]
        backend.restart_continue_ui = Mock()
        backend.restart_continue_ui.update.side_effect = [(False, 0.7), (True, 1.0)]
        backend.restart_ui.update.side_effect = [(False, 0.5)] * 3 + [(True, 1.0)]
        self.assertTrue(backend._restart_in_page(monotonic() + 1))
        self.assertEqual([call.args[0] for call in backend.controller.click.call_args_list],
                         [{"x": 0.2, "y": 0.3}, {"x": 0.58, "y": 0.92}])
        backend.controller.page.keyboard.press.assert_called_once_with("Space")

    def test_reset_uses_play_without_reload_after_confirmed_death(self):
        backend = self.backend()
        backend.closed = False
        backend.revive_pending = True
        backend._begin_episode = Mock()
        backend._wait_for_ui = Mock()
        self.assertIs(backend.reset(), backend._begin_episode.return_value)
        self.assertFalse(backend.revive_pending)
        backend.controller.load.assert_not_called()
        backend._wait_for_ui.assert_not_called()

    def test_reset_uses_navigation_fallback_for_unknown_menu(self):
        backend = self.backend()
        backend.closed = False
        backend.revive_pending = True
        backend.start_ui = object()
        backend.opening_ui = None
        backend.start_point = {"x": 0.5, "y": 0.65}
        backend.tutorial = []
        backend.revive_ui.update.return_value = False, 0.5
        backend._begin_episode = Mock()
        backend._wait_for_ui = Mock()
        self.assertIs(backend.reset(), backend._begin_episode.return_value)
        backend.controller.load.assert_called_once()
        self.assertEqual(backend.controller.click.call_args.args[0], backend.start_point)

    def test_initial_gameplay_retries_after_recognized_revive(self):
        from time import monotonic

        from agent.rl.chrome import GameplayHUDLost, VisualBackend

        backend = self.backend()
        sample = object()
        with patch.object(VisualBackend, "_begin_episode",
                          side_effect=[GameplayHUDLost("stale during reset"), sample]) as start:
            self.assertIs(backend._begin_episode(monotonic() + 1), sample)
        self.assertEqual(start.call_count, 2)
        self.assertEqual([call.args[0] for call in backend.controller.click.call_args_list],
                         [{"x": 0.2, "y": 0.3}, {"x": 0.58, "y": 0.92}])

    def test_gameplay_start_retries_if_play_menu_returns(self):
        from time import monotonic

        from agent.rl.chrome import VisualBackend

        backend = self.backend()
        backend.gameplay_ui = Mock()
        def wait_for_ui(*_, alternative=None, **__):
            self.assertIs(alternative, backend.restart_ui)

        backend._wait_for_ui = Mock(side_effect=wait_for_ui)
        backend.restart_ui.update.side_effect = [(True, 1.0)]
        wait_for_gameplay = VisualBackend._begin_episode
        sample = object()
        deadline = monotonic() + 1

        def begin(*args, **kwargs):
            if not backend._wait_for_ui.called:
                return wait_for_gameplay(backend, *args, **kwargs)
            return sample

        with patch.object(VisualBackend, "_begin_episode", side_effect=begin):
            self.assertIs(backend._begin_episode(deadline), sample)
        backend.controller.click.assert_called_once()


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

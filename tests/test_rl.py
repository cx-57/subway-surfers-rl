"""Deterministic contract tests and actual SB3 replay/gradient/save/load smoke test.

No test sends desktop input or claims learned gameplay performance.
"""
import json
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import numpy as np
try:
    from stable_baselines3.common.env_checker import check_env
except ModuleNotFoundError as exc:
    raise unittest.SkipTest("Install requirements-rl.txt to run RL tests") from exc
from agent.state import GameState, PlayerState, Track
from agent.rl.env import Sample, SubwayEnv
from agent.capture import GameOverDetector
from agent.rl.observation import FIELDS, schema
from agent.rl.learning import evaluate, load_model, train


def state(timestamp, box=(40, 55, 60, 85)):
    return GameState(timestamp, (100, 100), player=PlayerState(bbox=box),
                     observation_age=0.01, timestamp_quality="monotonic")


class FakeBackend:
    """A clocked test fixture, not a browser/game simulator or benchmark."""

    def __init__(self):
        self.closed = False
        self.clock = 10.0
        self.steps = 0
        self.reset_count = 0
        self.actions = []

    def reset(self):
        self.clock = 10.0
        self.steps = 0
        self.reset_count += 1
        return Sample(state(self.clock))

    def act(self, action):
        self.actions.append(action)
        return self.clock + 0.01, self.clock + 0.02

    def observe(self, after):
        self.clock = after + 0.01
        self.steps += 1
        sample = state(self.clock, (40 + self.steps, 55, 60 + self.steps, 85))
        return Sample(sample, terminal=self.steps >= 4)

    def close(self):
        self.closed = True


class LifecycleTests(unittest.TestCase):
    def test_template_requires_persistent_match_and_resets_on_mismatch(self):
        rng = np.random.default_rng(0)
        image = rng.integers(0, 255, (100, 100, 3), dtype=np.uint8)
        detector = GameOverDetector(image[20:40, 10:50], (.1, .2, .5, .4))
        self.assertFalse(detector.update(image, 1)[0])
        self.assertTrue(detector.update(image, 1.2)[0])
        self.assertFalse(detector.update(np.zeros_like(image), 1.4)[0])
        self.assertFalse(detector.update(image, 1.6)[0])
        detector.reset()
        self.assertFalse(detector.update(image, 2)[0])

    def test_blank_terminal_patch_is_rejected(self):
        with self.assertRaises(ValueError):
            GameOverDetector(np.zeros((20, 20, 3), np.uint8), (0, 0, 1, 1))


class EnvironmentTests(unittest.TestCase):
    def test_jump_and_roll_have_only_the_configured_reward_cost(self):
        env = SubwayEnv(FakeBackend(), jump_roll_penalty=.005)
        env.reset()
        for action, reward in [(1, .15), (3, .145), (4, .145), (2, -.85)]:
            self.assertAlmostEqual(env.step(action)[1], reward)

    def test_delayed_game_over_excludes_offer_time_and_corrects_prior_survival_credit(self):
        backend = FakeBackend()
        env = SubwayEnv(backend)
        env.reset()
        _, initial_reward, _, _, _ = env.step(0)
        # Confirmed death appears several seconds later. Motion stopped before the
        # preceding sample, so its provisional survival credit must be retracted.
        delayed = Sample(state(17.0), True, 1.0, terminal_at=10.1,
                         observation_wait_seconds=6.0)
        with patch.object(backend, "observe", return_value=delayed):
            _, reward, terminated, truncated, info = env.step(0)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertAlmostEqual(info["survival_seconds"], .1)
        self.assertAlmostEqual(initial_reward + reward, -.9)
        self.assertEqual(info["terminal_wait_seconds"], 6.0)
        self.assertAlmostEqual(info["episode_wall_seconds"], 7.0)

    def test_unconfirmed_wait_cannot_bypass_timestamp_limits(self):
        backend = FakeBackend()
        env = SubwayEnv(backend)
        env.reset()
        sample = Sample(state(17), observation_wait_seconds=6)
        with patch.object(backend, "observe", return_value=sample):
            with self.assertRaisesRegex(RuntimeError, "terminal observation wait"):
                env.step(0)

    def test_gym_contract_and_survival_reward_terminal_and_reset(self):
        backend = FakeBackend()
        env = SubwayEnv(backend)
        check_env(env, warn=True)
        env.reset(seed=1)
        reward_sum = 0
        for action in range(4):
            _, reward, terminated, truncated, info = env.step(action)
            reward_sum += reward
            self.assertGreaterEqual(info["observation_timestamp"], info["action_finished_at"] + .12)
            self.assertFalse(truncated)
        self.assertTrue(terminated)
        self.assertAlmostEqual(reward_sum, info["survival_seconds"] - 1)
        with self.assertRaises(RuntimeError):
            env.step(0)
        observation, _ = env.reset()
        self.assertEqual(observation[FIELDS.index("player_velocity_known")], 0)
        env.close()
        self.assertTrue(backend.closed)

    def test_time_limit_is_truncation_and_invalid_actions_do_not_send_keys(self):
        backend = FakeBackend()
        env = SubwayEnv(backend, max_episode_seconds=.1)
        env.reset()
        with self.assertRaises(ValueError):
            env.step(5)
        self.assertEqual(backend.actions, [])
        _, _, terminated, truncated, _ = env.step(0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)

    def test_stale_pre_action_and_post_action_frames_are_rejected(self):
        backend = FakeBackend()
        env = SubwayEnv(backend)
        env.reset()
        with patch.object(backend, "observe", return_value=Sample(state(10.01))):
            with self.assertRaisesRegex(RuntimeError, "Unsynchronized"):
                env.step(1)
        env.reset()
        stale = state(10.2)
        stale.observation_age = .9
        with patch.object(backend, "observe", return_value=Sample(stale)):
            with self.assertRaisesRegex(RuntimeError, "stale"):
                env.step(1)
        with self.assertRaises(RuntimeError):
            env.step(0)

    def test_capture_failure_propagates_without_a_fabricated_transition(self):
        backend = FakeBackend()
        env = SubwayEnv(backend)
        env.reset()
        with patch.object(backend, "observe", side_effect=TimeoutError("capture failed")):
            with self.assertRaises(TimeoutError):
                env.step(0)
        self.assertEqual(env.steps, 0)
        self.assertTrue(env.finished)


class ChromeContractTests(unittest.TestCase):
    def hud_loss_backend(self, frames):
        from agent.capture import Frame
        from agent.rl.chrome import ChromeBackend

        backend = ChromeBackend.__new__(ChromeBackend)
        backend.config = dict(terminal_grace_seconds=1.0)
        backend.controller = Mock()
        rng = np.random.default_rng(42)
        hud = rng.integers(0, 255, (20, 20, 3), dtype=np.uint8)
        death = rng.integers(0, 255, (20, 20, 3), dtype=np.uint8)
        backend.gameplay_ui = GameOverDetector(hud, (0, 0, .2, .2))
        backend.terminal = GameOverDetector(death, (.8, .8, 1, 1))
        images = []
        for timestamp, playing, terminal in frames:
            image = np.zeros((100, 100, 3), np.uint8)
            if playing:
                image[:20, :20] = hud
            if terminal:
                image[80:, 80:] = death
            images.append(Frame(image, timestamp, timestamp))
        backend.source = iter(images).__next__
        backend.last_gameplay_timestamp = 10.0
        backend.last_motion = 10.0
        backend.last_image = None
        backend.engine = Mock(max_age=.5, **{"process.side_effect": lambda frame: state(frame.timestamp)})
        return backend

    def test_moving_crash_frames_wait_for_death_without_replay_or_survival_credit(self):
        backend = self.hud_loss_backend([
            (10.2, False, False), (10.4, False, True), (10.6, False, True)])
        with patch("agent.rl.chrome.monotonic", return_value=10.7):
            sample, moving = backend._sample()
        self.assertTrue(sample.terminal)
        self.assertEqual(sample.state.timestamp, 10.6)
        self.assertEqual(sample.terminal_at, 10.0)
        self.assertAlmostEqual(sample.observation_wait_seconds, .4)
        self.assertIsNone(sample.state.player.bbox)
        self.assertFalse(moving)

    def test_first_death_match_blocks_perception_even_when_hud_is_visible(self):
        backend = self.hud_loss_backend([(10.2, True, True), (10.4, True, True)])
        backend.engine.process.side_effect = AssertionError("mixed HUD/end screen reached perception")
        with patch("agent.rl.chrome.monotonic", return_value=10.45):
            sample, moving = backend._sample()
        self.assertTrue(sample.terminal)
        self.assertFalse(moving)
        self.assertAlmostEqual(sample.observation_wait_seconds, 0.2)

    def test_unconfirmed_hud_loss_aborts_without_inventing_death(self):
        from agent.rl.chrome import GameplayHUDLost

        backend = self.hud_loss_backend([(10.2, False, False)])
        with patch("agent.rl.chrome.monotonic", side_effect=[10.2, 11.3]):
            with self.assertRaisesRegex(GameplayHUDLost, "HUD"):
                backend._sample()

    def test_brief_hud_loss_can_recover_to_fresh_gameplay(self):
        backend = self.hud_loss_backend([
            (10.2, False, False), (10.3, True, False), (10.5, True, False)])
        with patch("agent.rl.chrome.monotonic", return_value=10.6), patch("agent.pipeline.monotonic", return_value=10.6):
            sample, _ = backend._sample()
        self.assertFalse(sample.terminal)
        self.assertEqual(sample.state.timestamp, 10.5)
        self.assertEqual(sample.observation_wait_seconds, 0)
        self.assertEqual(backend.last_gameplay_timestamp, 10.5)

    def test_freshness_retry_can_confirm_death_without_processing_crash_pixels(self):
        backend = self.hud_loss_backend([
            (10.2, True, False), (10.4, False, False),
            (10.5, False, True), (10.65, False, True)])
        stale = state(10.2)
        stale.observation_age = .6
        backend.engine = Mock(max_age=.5, **{"process.return_value": stale})
        with patch("agent.pipeline.monotonic", return_value=10.3), patch(
                "agent.rl.chrome.monotonic", return_value=10.7):
            sample, moving = backend._sample()
        self.assertTrue(sample.terminal)
        self.assertFalse(moving)
        self.assertEqual(sample.terminal_at, 10.0)
        self.assertEqual(sample.state.timestamp, 10.65)
        self.assertAlmostEqual(sample.observation_wait_seconds, .25)
        self.assertEqual(backend.engine.process.call_count, 1)

    def test_terminal_grace_configuration_must_be_positive_and_finite(self):
        from agent.rl.chrome import load_config
        config = dict(region=dict(left=0, top=0, width=100, height=100),
                      reset_commands=[dict(type="press", key="space")],
                      game_over=dict(template="death.png"),
                      start_ui=dict(template="start.png"),
                      gameplay_ui=dict(template="hud.png"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            for invalid in (0, -1, float("nan"), float("inf")):
                path.write_text(json.dumps(dict(config, terminal_grace_seconds=invalid)))
                with self.subTest(value=invalid), self.assertRaises(ValueError):
                    load_config(path)

    def test_static_revive_offer_waits_for_confirmed_death_without_more_keys(self):
        from agent.rl.chrome import ChromeBackend

        backend = ChromeBackend.__new__(ChromeBackend)
        backend.config = {}
        backend.controller = Mock()
        backend.last_motion = 10.0
        backend._sample = Mock(side_effect=[
            (Sample(state(15.1)), False),
            (Sample(state(15.3), True, 1.0), False),
        ])
        with patch("agent.rl.chrome.monotonic", return_value=15.1), redirect_stdout(io.StringIO()):
            sample = backend.observe(15.0)
        self.assertTrue(sample.terminal)
        self.assertEqual(sample.terminal_at, 10.0)
        self.assertAlmostEqual(sample.observation_wait_seconds, .2)
        backend.controller.act.assert_not_called()
        self.assertEqual(backend.last_state_timestamp, 15.3)

    def test_real_freeze_still_aborts_after_bounded_grace(self):
        from agent.rl.chrome import ChromeBackend

        backend = ChromeBackend.__new__(ChromeBackend)
        backend.config = {}
        backend.controller = Mock()
        backend.last_motion = 10.0
        backend._sample = Mock(return_value=(Sample(state(15.1)), False))
        with patch("agent.rl.chrome.monotonic", side_effect=[15.1, 15.1, 24.0, 69.9, 70.0]), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "revive grace period"):
                backend.observe(15.0)
        backend.controller.act.assert_not_called()
        self.assertEqual(backend._sample.call_count, 3)

    def test_reset_guards_start_click_then_waits_for_gameplay_before_creating_engine(self):
        from agent.capture import Frame
        from agent.rl.chrome import ChromeBackend

        backend = ChromeBackend.__new__(ChromeBackend)
        backend.config = dict(reset_commands=[dict(type="hotkey", keys=["ctrl", "r"]),
                                              dict(type="click", x=.5, y=.5)],
                              region=dict(left=0, top=0, width=100, height=100))
        backend.controller = Mock()
        backend.terminal = Mock(threshold=.94)
        backend.terminal.update.return_value = False, .1
        backend.start_ui = Mock()
        backend.gameplay_ui = Mock()
        backend.detector = Mock()
        backend._open = Mock()
        frame = Frame(np.zeros((100, 100, 3), np.uint8), 1.6, 1.6)
        backend._wait_for_ui = Mock(return_value=frame)
        backend.opening_ui = None
        backend.player_localizer = None
        with patch("agent.pipeline.monotonic", return_value=1.7), patch("agent.rl.chrome.Engine") as engine:
            engine.return_value.max_age = 0.5
            engine.return_value.process.return_value = state(1.6)
            sample = backend.reset()
        self.assertEqual(sample.state.timestamp, 1.6)
        self.assertEqual(backend._wait_for_ui.call_count, 2)
        self.assertIs(backend._wait_for_ui.call_args_list[0].args[0], backend.start_ui)
        self.assertIs(backend._wait_for_ui.call_args_list[1].args[0], backend.gameplay_ui)
        self.assertTrue(backend._wait_for_ui.call_args.kwargs["require_motion"])
        engine.assert_called_once()
        self.assertEqual(backend.terminal.reset.call_count, 1)
        self.assertEqual(backend.controller.reset_game.call_count, 2)

    def test_capture_retries_stale_inference_with_a_new_frame(self):
        from agent.rl.chrome import ChromeBackend

        backend = self.hud_loss_backend([(1.0, True, False), (1.2, True, False)])
        stale, fresh = state(1), state(1.2)
        stale.observation_age = 0.9
        backend.engine = Mock(max_age=0.5)
        backend.engine.process.side_effect = [stale, fresh]
        backend.controller = Mock()
        with patch("agent.pipeline.monotonic", return_value=1.3):
            frame, result = ChromeBackend._process_fresh(backend, backend.source())
        self.assertEqual(frame.timestamp, 1.2)
        self.assertIs(result.state, fresh)

    def test_animated_ads_do_not_satisfy_gameplay_ui_gate(self):
        from agent.capture import Frame
        from agent.rl.chrome import ChromeBackend

        backend = ChromeBackend.__new__(ChromeBackend)
        backend.config = {}
        backend.controller = Mock()
        template = np.random.default_rng(3).integers(0, 255, (20, 20, 3), dtype=np.uint8)
        detector = GameOverDetector(template, (.1, .1, .3, .3))
        frames = []
        for index, brightness in enumerate((0, 255, 80, 100)):
            image = np.full((100, 100, 3), brightness, np.uint8)
            if index >= 2:
                image[10:30, 10:30] = template
            frames.append(Frame(image, 1 + index * .2, 1 + index * .2))
        backend.source = Mock(side_effect=frames)
        with patch("agent.rl.chrome.monotonic", return_value=0), redirect_stdout(io.StringIO()):
            frame = backend._wait_for_ui(detector, "gameplay HUD", 90, require_motion=True)
        self.assertIs(frame, frames[-1])
        self.assertEqual(backend.source.call_count, 4)
        backend.controller.act.assert_not_called()
        backend.controller.reset_game.assert_not_called()

    def test_ad_ui_wait_is_bounded(self):
        from agent.rl.chrome import ChromeBackend

        backend = ChromeBackend.__new__(ChromeBackend)
        backend.config = {}
        backend.controller = Mock()
        detector = Mock()
        with patch("agent.rl.chrome.monotonic", return_value=91), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "ad may need dismissal"):
                backend._wait_for_ui(detector, "start menu", 90)
        backend.controller.reset_game.assert_not_called()

    def test_focus_loss_prevents_keyboard_event(self):
        from agent.controls import ChromeController

        controller = ChromeController.__new__(ChromeController)
        controller.keyboard = Mock()
        controller.target = 123
        controller.foreground = Mock(return_value=456)
        with self.assertRaisesRegex(RuntimeError, "lost focus"):
            controller.act(1)
        controller.keyboard.press.assert_not_called()

    def test_backend_waits_for_action_boundary_and_rejects_old_capture(self):
        from agent.rl.chrome import ChromeBackend

        backend = ChromeBackend.__new__(ChromeBackend)
        backend.controller = Mock()
        backend.config = {}
        backend.last_motion = 9
        backend._sample = Mock(return_value=(Sample(state(10.2)), True))
        with patch("agent.rl.chrome.monotonic", return_value=10):
            sample = backend.observe(10.1)
        backend.controller.wait.assert_called_once_with(unittest.mock.ANY)
        self.assertEqual(sample.state.timestamp, 10.2)
        backend._sample.return_value = Sample(state(10.05)), True
        with self.assertRaisesRegex(RuntimeError, "precedes"):
            backend.observe(10.1)


class LearningTests(unittest.TestCase):
    def test_replay_requires_matching_schema_before_loading(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            (output / "model.schema.json").write_text(json.dumps(schema()))
            replay = output / "other.replay.pkl"
            replay.write_bytes(b"not a replay")
            with patch("agent.rl.learning.DQN.load") as load:
                with self.assertRaisesRegex(ValueError, "schema"):
                    load_model(output / "model.zip", replay=replay)
                wrong = schema()
                wrong["revision"] = -1
                (output / "other.schema.json").write_text(json.dumps(wrong))
                with self.assertRaisesRegex(ValueError, "schema"):
                    load_model(output / "model.zip", replay=replay)
                load.assert_not_called()

    def test_in_memory_training_skips_file_logger_and_checkpoints(self):
        env = SubwayEnv(FakeBackend())
        try:
            with redirect_stdout(io.StringIO()), patch("agent.rl.learning.save_model") as save, patch(
                "agent.rl.learning.configure"
            ) as file_logger:
                model = train(env, None, steps=16, learning_starts=4,
                              checkpoint_every=1, buffer_size=32)
            self.assertEqual(model.num_timesteps, 16)
            self.assertGreater(model._n_updates, 0)
            save.assert_not_called()
            file_logger.assert_not_called()
        finally:
            env.close()

    def test_interrupted_run_preserves_only_completed_replay_transitions(self):
        backend = FakeBackend()
        original_observe = backend.observe

        def fail_capture(after):
            if len(backend.actions) > 6:
                raise RuntimeError("capture interrupted")
            return original_observe(after)

        backend.observe = fail_capture
        env = SubwayEnv(backend)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            output = Path(folder)
            with self.assertRaisesRegex(RuntimeError, "capture interrupted"):
                train(env, output, steps=16, learning_starts=4,
                      checkpoint_every=100, buffer_size=32)
            model = load_model(output / "dqn_final.zip", env,
                               output / "dqn_final.replay.pkl")
            self.assertEqual(model.replay_buffer.size(), 6)
            self.assertEqual(json.loads((output / "training.json").read_text())["status"], "interrupted")
            self.assertEqual(len((output / "transitions.jsonl").read_text().splitlines()), 6)
        env.close()

    def test_real_dqn_replay_gradients_checkpoint_resume_and_random_comparison(self):
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            output = Path(folder)
            env = SubwayEnv(FakeBackend())
            model = train(env, output, steps=48, learning_starts=8,
                          checkpoint_every=24, buffer_size=64)
            self.assertGreater(model._n_updates, 0)
            self.assertEqual(model.replay_buffer.size(), 48)
            self.assertTrue((output / "dqn_27.zip").exists())
            restored = load_model(output / "dqn_final.zip", env,
                                  output / "dqn_final.replay.pkl")
            self.assertEqual(restored.replay_buffer.size(), 48)
            resumed = train(env, output / "resumed", steps=8,
                            resume=output / "dqn_final.zip",
                            replay=output / "dqn_final.replay.pkl")
            self.assertEqual(resumed.num_timesteps, 56)
            self.assertEqual(resumed.replay_buffer.size(), 56)
            observation, _ = env.reset()
            np.testing.assert_array_equal(model.predict(observation, deterministic=True)[0],
                                          restored.predict(observation, deterministic=True)[0])
            summary = evaluate(env, restored, output, episodes=2)
            self.assertEqual(summary["episodes_per_policy"], 2)
            self.assertEqual(summary["random"]["truncations"], 0)
            self.assertAlmostEqual(summary["dqn_minus_random_survival_seconds"], 0)
            rows = (output / "transitions.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 48)
            manifest = output / "dqn_final.schema.json"
            altered = json.loads(manifest.read_text())
            altered["version"] = -1
            manifest.write_text(json.dumps(altered))
            with self.assertRaisesRegex(ValueError, "schema"):
                load_model(output / "dqn_final.zip")
            env.close()


if __name__ == "__main__":
    unittest.main()

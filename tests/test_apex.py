from contextlib import redirect_stdout
from io import StringIO
import json
import multiprocessing as mp
from pathlib import Path
import pickle
from queue import Queue
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np


def fixture_actor(args, config, index, settings, network, snapshot, messages, stop, shutdown):
    from agent.rl.observation import FIELDS

    headed, _, budget = settings
    observation = np.full(len(FIELDS), float(headed), dtype=np.float32)
    for _ in range(budget):
        messages.put((index, "transition", (observation, 0, 1., observation, False,
                                           False, 0, 100., 200.)))


def timed_actor(args, config, index, settings, network, snapshot, messages, stop, shutdown):
    from agent.rl.observation import FIELDS

    observation = np.zeros(len(FIELDS), dtype=np.float32)
    while not stop.is_set():
        messages.put((index, "transition", (observation, 0, 1., observation, False,
                                           False, 0, 100., 200.)), timeout=2)
        sleep(0.01)


class ApeXTests(unittest.TestCase):
    def test_cli_rejects_empty_game_url_before_creating_a_run(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            result = subprocess.run(
                [sys.executable, str(root / "scripts/rl.py"), "train", "--algorithm", "apex",
                 "--workers", "4", "--headed-workers", "0", "--game-url", "", "--output", str(output)],
                cwd=root, capture_output=True, text=True, timeout=20,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("--game-url is empty", result.stderr)
            self.assertFalse(output.exists())

    def test_timed_collection_finishes_before_step_cap_only_with_both_actors(self):
        from agent.rl.apex import train_apex

        output = StringIO()
        args = SimpleNamespace(workers=2, headed_workers=0, steps=512, buffer_size=512,
                               checkpoint_every=512, learning_starts=4, model=None, seed=0,
                               duration_seconds=.08)
        with patch("agent.rl.apex.run_actor", timed_actor), redirect_stdout(output):
            model = train_apex(args, {}, None)
        summary = json.loads(output.getvalue())
        self.assertEqual(summary["status"], "completed")
        self.assertLess(model.num_timesteps, args.steps)
        self.assertEqual(summary["sustained_window"]["actors_after_deadline"], [0, 1])
        self.assertTrue(all(summary["sustained_window"]["valid_steps_by_actor"]))

    def test_sustained_window_requires_every_actor_across_duration(self):
        from agent.rl.profiling import SustainedWindow

        run = SustainedWindow(actor_count=2, duration=125)
        run.add(0, 5)     # Before all actors are ready.
        run.add(1, 12)    # Interval starts here.
        run.add(0, 10)    # An earlier timestamp delivered from another process.
        for actor, clock in [(0, 13), (0, 72), (1, 80), (0, 132), (1, 136), (0, 137)]:
            run.add(actor, clock)
        self.assertFalse(run.ended)
        run.add(1, 138)
        self.assertTrue(run.ended)
        self.assertTrue(run.complete)
        report = run.summary(138)
        self.assertEqual(report["measured_seconds"], 125)
        self.assertEqual(report["valid_steps_by_actor"], [3, 3])

        empty = SustainedWindow(actor_count=2, duration=125)
        for actor, clock in [(0, 5), (1, 12), (0, 13), (1, 80), (0, 132),
                             (1, 136), (0, 137), (1, 138)]:
            empty.add(actor, clock)
        self.assertTrue(empty.ended)
        self.assertFalse(empty.complete)
        self.assertEqual(empty.summary(138)["buckets"][1]["valid_steps_by_actor"], [0, 1])

    def test_timing_recovery_resets_and_enqueues_only_the_valid_step(self):
        import torch

        from agent.rl.apex import run_actor
        from agent.rl.env import TransitionTimingError

        vector = np.zeros(8, np.float32)
        env = Mock()
        env.observation_space.shape = vector.shape
        env.backend.warmup_ms = 1
        env.backend.source.startup_ms = env.backend.source.navigation_ms = 1
        observation = (vector, {"observation_timestamp": monotonic()})
        env.step.side_effect = [
            TransitionTimingError("stale"),
            (vector + 1, 1., False, False, dict(
                observation_age=.01, profile={}, survival_seconds=.12, action_issued_at=monotonic())),
            TransitionTimingError("another isolated rejection"),
            (vector + 2, 1., False, False, dict(
                observation_age=.01, profile={}, survival_seconds=.12, action_issued_at=monotonic())),
            TransitionTimingError("stale again"),
            TransitionTimingError("still stale after reset"),
        ]
        env.reset.side_effect = [TransitionTimingError("initial frame stale"), observation,
                                 observation, observation, observation]
        messages = Queue()
        args = SimpleNamespace(seed=0, checkpoint=None, timing_retries=1,
                               action_seconds=.12, episode_seconds=5)
        with patch("agent.rl.apex.init_actor_process"), patch("agent.rl.headless.HeadlessBackend"), \
                patch("agent.rl.env.SubwayEnv", return_value=env):
            run_actor(args, {}, 0, (False, 0., 3), pickle.dumps(torch.nn.Linear(8, 5)),
                      Mock(), messages, Event(), Event())
        self.assertEqual(env.reset.call_count, 5)
        events = [messages.get_nowait() for _ in range(messages.qsize())]
        self.assertEqual([kind for _, kind, _ in events], ["transition", "transition", "error"])
        self.assertEqual([p[-1]["rejected_step_attempts"] for _, _, p in events[:2]], [1, 2])
        self.assertEqual(events[2][2][3], 4)
        self.assertIn("still stale after reset", events[2][2][1])
        self.assertEqual(env.step.call_count, 6)

    def test_actor_process_groups_keep_visible_actors_separate(self):
        from agent.rl.apex import actor_process_groups

        self.assertEqual(actor_process_groups(5, 1, 2), [(0,), (1, 2), (3, 4)])
        self.assertEqual(actor_process_groups(4, 0, 4), [(0, 1, 2, 3)])

    def test_profile_reports_complete_counts_and_maximum_after_sample_window_wraps(self):
        from agent.rl.profiling import Timings

        timings = Timings(limit=3)
        for duration in (200, 1, 5, 8):
            timings.add({"capture_ms": duration, "unavailable": None})
        capture = timings.summary()["capture_ms"]
        self.assertEqual((capture["count"], capture["samples"], capture["maximum"]), (4, 3, 200))
        self.assertEqual(capture["median"], 5)
        self.assertLess(capture["median"], capture["p90"])
        self.assertLess(capture["p90"], capture["p95"])
        self.assertLess(capture["p95"], capture["p99"])

    def test_spawned_mixed_actors_fill_one_replay_and_train_one_model(self):
        from agent.rl.apex import train_apex

        args = SimpleNamespace(workers=2, headed_workers=1, steps=8, buffer_size=32,
                               checkpoint_every=4, learning_starts=4, model=None, seed=0)
        output = StringIO()
        with TemporaryDirectory() as folder:
            path = Path(folder)
            with patch("agent.rl.apex.run_actor", fixture_actor), redirect_stdout(output):
                model = train_apex(args, {}, path)
            self.assertTrue((path / "dqn_4.zip").is_file())
            self.assertFalse((path / "dqn_4.replay.pkl").exists())
            self.assertTrue((path / "dqn_final.replay.pkl").is_file())
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "completed")
        self.assertEqual([row["valid_steps"] for row in report["actors"]], [4, 4])
        self.assertEqual(sorted(model.replay_buffer.observations[:8, 0, 0]), [0] * 4 + [1] * 4)
        self.assertEqual(report["optimizer_updates"], 2)

    def test_headed_actors_get_first_slots_and_lowest_exploration(self):
        from agent.rl.apex import actor_settings

        settings = actor_settings(4, 2, 10)
        self.assertEqual([headed for headed, _, _ in settings], [True, True, False, False])
        self.assertEqual(settings[0][1], settings[1][1])
        self.assertLess(settings[1][1], settings[2][1])
        self.assertEqual(sum(budget for _, _, budget in settings), 10)

    def test_all_actor_modes_read_the_same_complete_policy_revision(self):
        import torch

        from agent.rl.apex import PolicySnapshot

        torch.manual_seed(0)
        learner = torch.nn.Linear(3, 2)
        headed, headless = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
        snapshot = PolicySnapshot(mp.get_context("spawn"), learner)
        for version in range(2):
            if version:
                with torch.no_grad():
                    learner.weight.add_(2)
                    learner.bias.sub_(1)
                snapshot.publish(learner)
            batch = torch.ones(1, 3)
            for actor in (headed, headless):
                self.assertEqual(snapshot.read(actor, version - 1), version)
                torch.testing.assert_close(actor(batch), learner(batch))

    def test_priority_update_and_timeout_bootstrap(self):
        from agent.rl.apex import make_learner, optimize

        model = make_learner(64, 0)
        replay = model.replay_buffer
        observation = np.zeros(model.observation_space.shape, dtype=np.float32)
        for _ in range(32):
            replay.add(observation, observation, np.array([0]), np.array([5.]),
                       np.array([True]), [{"TimeLimit.truncated": True}])
        self.assertFalse(replay._get_samples(np.arange(32)).dones.any())
        before = model.q_net.q_net[-1].bias.detach().clone()
        optimize(model)
        self.assertGreater(replay.priorities.max(), 1)
        self.assertFalse(before.equal(model.q_net.q_net[-1].bias))
        from agent.rl.learning import load_model, save_model

        with TemporaryDirectory() as folder:
            path = Path(folder) / "apex"
            save_model(model, path)
            restored = load_model(path, replay=path.with_suffix(".replay.pkl"))
            np.testing.assert_array_equal(restored.replay_buffer.priorities, replay.priorities)
            self.assertEqual(restored.predict(observation, deterministic=True)[0],
                             model.predict(observation, deterministic=True)[0])

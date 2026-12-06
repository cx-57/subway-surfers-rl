from contextlib import redirect_stdout
from io import StringIO
import json
import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


def fixture_actor(args, config, index, settings, network, snapshot, messages, stop, shutdown):
    from agent.rl.observation import FIELDS

    headed, _, budget = settings
    observation = np.full(len(FIELDS), float(headed), dtype=np.float32)
    for _ in range(budget):
        messages.put((index, "transition", (observation, 0, 1., observation, False,
                                           False, 0, 100., 200.)))


class ApeXTests(unittest.TestCase):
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

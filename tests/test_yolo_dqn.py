"""YOLO/DQN contract tests. No game, downloads, or external inputs."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from agent.rl.observation import FIELDS, ObservationEncoder
from runner.dqn import DQNController, MOVES, observation
from runner.policy import Box, Tracker
from runner.workflow import main


PLAYER = Box("player", .99, (.48, .6, .52, .82))
TRAIN = Box("train", .95, (.45, .42, .55, .66))


def step(agent, stamp):
    decision = agent.decide(stamp, stamp + .01, PLAYER, [TRAIN])
    agent.applied(decision.action, stamp + .02)
    return decision.action


class TestDQN(unittest.TestCase):
    def test_original_schema_and_actions(self):
        self.assertEqual(MOVES, ("noop", "left", "right", "jump", "roll"))
        tracks = Tracker().update([TRAIN], 1.)
        state = observation(1., .05, PLAYER, tracks)
        values = dict(zip(FIELDS, ObservationEncoder().encode(state, 3)))
        self.assertEqual(values["previous_jump"], 1)
        self.assertEqual(values["player_center"], 1)
        self.assertEqual(values["player_lane_provisional"], 1)
        self.assertEqual(values["lane1.slot0.blocking_train"], 1)
        self.assertAlmostEqual(values["player_bottom"], .82)
        self.assertAlmostEqual(values["lane1.slot0.bottom"], .66)

    def test_interrupted_unverified_stale_and_vetoed(self):
        agent = DQNController(True)
        step(agent, 1.)
        step(agent, 1.1)
        agent.interrupt()
        agent.end_round(1.2, True)
        step(agent, 2.)
        with self.assertRaises(RuntimeError):
            agent.end_round(2.1, False)
        step(agent, 3.)
        agent.end_round(3.5, True)
        d = agent.decide(4., 4.01, PLAYER, [])
        agent.applied("left" if d.action=="noop" else "noop", 4.02)
        agent.end_round(4.1, True)
        step(agent, 5.)
        self.assertTrue(agent.waiting(5.01))
        agent.decide(5.1, 5.4, PLAYER, [])
        agent.end_round(5.2, True)
        self.assertEqual(agent.model.replay_buffer.size(), 0)
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            agent.publish(tmp)

    def test_delayed_confirmation_never_rewards_the_animation(self):
        from runner.rounds import RoundProbe
        agent = DQNController(True)
        probe = RoundProbe(15.)
        probe.frame("gameplay_ui", b"frame", 1., 1.)
        step(agent, 1.)
        for i in range(120):
            stamp = 1.1 + i/10
            probe.frame("unknown", b"fade", stamp, stamp)
            agent.uncertain = True
        end = probe.frame("terminal_0", b"end", 13.1, 13.1)
        agent.end_round(end, True)
        self.assertEqual(agent.transitions, 1)
        self.assertEqual(agent.deaths, 1)
        self.assertAlmostEqual(float(agent.model.replay_buffer.rewards[0, 0]), -.9, places=5)

    def test_train_save_reload_resume_and_greedy_evaluation(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            agent = DQNController(True, seed=42)
            initial = [p.detach().clone() for p in agent.model.q_net.parameters()]
            for episode in range(4):
                start = 1. + 3 * episode
                for i in range(20):
                    step(agent, start + i * .1)
                agent.end_round(start + 2., True)
            self.assertEqual(agent.transitions, 80)
            self.assertGreater(agent.report()["updates"], 0)
            self.assertTrue(any(not torch.equal(x, y) for x, y in
                                zip(initial, agent.model.q_net.parameters())))
            buffer = agent.model.replay_buffer
            self.assertEqual(int(buffer.dones[:80].sum()), 4)
            np.testing.assert_allclose(buffer.rewards[:2], .1, atol=1e-6)
            self.assertAlmostEqual(float(buffer.rewards[19, 0]), -.9, places=5)
            agent.publish(folder)
            path = folder / "dqn.zip"
            policy = DQNController(False, model=path)
            vector = ObservationEncoder().encode(observation(10., .01, PLAYER, Tracker().update([TRAIN], 10.)))
            expected = MOVES[agent.greedy(vector)]
            self.assertEqual(step(policy, 10.), expected)
            policy.end_round(10.1, True)
            self.assertEqual(policy.report()["updates"], 0)
            self.assertEqual(policy.model.num_timesteps, 80)
            resumed = DQNController(True, path, folder / "dqn.replay.pkl")
            self.assertEqual(resumed.model.replay_buffer.size(), 80)
            for i in range(4):
                step(resumed, 20. + i * .1)
            resumed.end_round(20.4, True)
            self.assertEqual(resumed.model.num_timesteps, 84)
            self.assertEqual(resumed.report()["updates"], 1)
            (folder / "dqn.schema.json").write_text("{}")
            with self.assertRaises(ValueError):
                DQNController(False, model=path)

    def test_setup_is_discarded_before_baseline(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            calls = []
            def trial(cmd, check):
                policy = cmd[cmd.index("--policy")+1]
                prepare = "--prepare-tutorial" in cmd
                calls.append((policy, prepare))
                dest = Path(cmd[cmd.index("--output")+1])
                dest.mkdir()
                if prepare:
                    report = dict(status="tutorial_completed", policy="tutorial", verified_keys=["ArrowUp"])
                else:
                    report = dict(status="finished",quality=dict(passed=True,verified_actions=int(policy!="noop")),
                                  median_completed_seconds=12 if policy=="reactive" else 3)
                (dest / "summary.json").write_text(json.dumps(report))
                return SimpleNamespace(returncode=0)
            with patch("runner.workflow.subprocess.run", side_effect=trial), patch("builtins.print"):
                self.assertEqual(main(["--output",str(root)]), 0)
            self.assertEqual(calls, [("noop", True), ("noop", False), ("reactive", False)])
            self.assertTrue((root / "tutorial/summary.json").exists())
            self.assertEqual(json.loads((root / "workflow.json").read_text())["baseline"]["quality"]["verified_actions"], 0)

    def test_workflow_keeps_evaluation_separate(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            calls = []
            def trial(cmd, check):
                policy = cmd[cmd.index("--policy")+1]
                calls.append(policy)
                dest = Path(cmd[cmd.index("--output")+1])
                dest.mkdir()
                report = dict(status="finished",quality=dict(passed=True,verified_actions=2),
                              median_completed_seconds=12 if policy=="dqn" else 3)
                if policy=="train-dqn":
                    report["model"] = str(dest / "dqn.zip")
                if policy=="dqn":
                    self.assertEqual(cmd[cmd.index("--model")+1], str(root / "train-dqn/dqn.zip"))
                (dest / "summary.json").write_text(json.dumps(report))
                return SimpleNamespace(returncode=0)
            with patch("runner.workflow.subprocess.run", side_effect=trial), patch("builtins.print"):
                self.assertEqual(main(["--policy","dqn","--output",str(root)]), 0)
            self.assertEqual(calls, ["noop", "train-dqn", "dqn"])


if __name__ == "__main__":
    unittest.main()

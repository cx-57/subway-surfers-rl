"""Offline stress test. Exercise the real learner with simulated obstacle boxes.

A random sequence of low and overhead barriers appears in the center lane.
Each tick is a separate obstacle. Clear it to get another tick or end the run.
No input to a browser and no writes to the live training directories.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from runner.dqn import DQNController
from runner.policy import Box

PLAYER = Box("player", .97, (.48, .63, .52, .82))
CUES = (("ground_barrier","jump"), ("overhead_barrier","roll"))


def obstacle(index, x):
    kind, needed = CUES[index]
    y = .77 if index == 0 else .64
    return Box(kind, .95, (x-.07, y-.13, x+.07, y)), needed


def score(agent, examples):
    correct = 0
    for i,(index,x) in enumerate(examples):
        agent.reset()
        box, needed = obstacle(index,x)
        decision = agent.decide(float(i), i+.025, PLAYER, [box])
        correct += decision.action == needed
    return correct/len(examples)


def simulate(seed, steps):
    rng = np.random.default_rng(seed)
    eval_rng = np.random.default_rng(seed+1000)
    examples = [(i%2, eval_rng.uniform(.49,.51)) for i in range(200)]
    agent = DQNController(True,seed=seed)
    agent.training = False
    before = score(agent, examples)
    agent.reset()
    agent.training = True
    for i in range(steps):
        box, needed = obstacle(rng.integers(2),rng.uniform(.49,.51))
        stamp = 1.+i*.1
        decision = agent.decide(stamp,stamp+.025,PLAYER,[box])
        agent.applied(decision.action,stamp+.04)
        if decision.action != needed:
            agent.end_round(stamp+.10,True)
    # Never label an arbitrary budget cutoff as a death.
    agent.interrupt()
    with TemporaryDirectory() as folder:
        agent.publish(Path(folder))
        path = Path(folder)/"dqn.zip"
        frozen = DQNController(False,path)
        after = score(frozen,examples)
        assert frozen.report()["updates"] == 0
        resumed = DQNController(True,path,path.with_suffix(".replay.pkl"))
        assert resumed.model.replay_buffer.size() == agent.transitions
        assert resumed.model.num_timesteps == agent.transitions
        assert len(agent.training_ms["target_sync"]) == agent.transitions//500
        return dict(seed=seed, before=before, after=after, **agent.report())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps",type=int,default=6000)
    parser.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    args = parser.parse_args()
    if args.steps < 500 or min(args.seeds)<0:
        parser.error("Use at least 500 ticks and nonnegative seeds")
    torch.set_num_threads(1)
    for seed in args.seeds:
        print(json.dumps(simulate(seed,args.steps)),flush=True)

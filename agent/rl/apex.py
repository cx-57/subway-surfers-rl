"""Local Ape-X actors with an asynchronous, centralized DQN learner."""

from collections import deque
import json
import multiprocessing as mp
import pickle
from queue import Empty, Full
import signal
from time import monotonic

import gymnasium as gym
import numpy as np
import psutil
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from agent.state import ACTIONS
from .observation import FIELDS
from .probe import distribution


class PrioritizedReplay(ReplayBuffer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.priorities = np.zeros(self.buffer_size, dtype=np.float32)
        self.max_priority = 1.0

    def add(self, *args, **kwargs):
        index = self.pos
        super().add(*args, **kwargs)
        self.priorities[index] = self.max_priority

    def sample_prioritized(self, size, rng):
        probabilities = self.priorities[:self.size()].astype(np.float64) ** 0.6
        probabilities /= probabilities.sum()
        indices = rng.choice(len(probabilities), size=size, p=probabilities)
        weights = (probabilities[indices] / probabilities.min()) ** -0.4
        return indices, self._get_samples(indices), self.to_torch(weights[:, None].astype(np.float32))

    def update_priorities(self, indices, errors):
        priorities = np.abs(errors) + 1e-5
        self.priorities[indices] = priorities
        self.max_priority = max(self.max_priority, float(priorities.max()))


class LearnerSpaces(gym.Env):
    """Supply SB3's checkpoint-compatible spaces without opening another game."""

    observation_space = gym.spaces.Box(-1.0, 1.0, shape=(len(FIELDS),), dtype=np.float32)
    action_space = gym.spaces.Discrete(len(ACTIONS))


def make_learner(buffer_size, seed):
    return DQN("MlpPolicy", LearnerSpaces(), device="cpu", seed=seed,
               learning_rate=1e-4, buffer_size=buffer_size,
               replay_buffer_class=PrioritizedReplay, policy_kwargs=dict(net_arch=[64, 64]))


def optimize(model, rng=None):
    replay = model.replay_buffer
    indices, batch, weights = replay.sample_prioritized(
        min(model.batch_size, replay.size()), rng if rng is not None else np.random.default_rng())
    with torch.no_grad():
        next_actions = model.q_net(batch.next_observations).argmax(dim=1, keepdim=True)
        next_values = model.q_net_target(batch.next_observations).gather(1, next_actions)
        targets = batch.rewards + model.gamma * (1 - batch.dones) * next_values
    values = model.q_net(batch.observations).gather(1, batch.actions.long())
    loss = (weights * F.smooth_l1_loss(values, targets, reduction="none")).mean()
    model.policy.optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.q_net.parameters(), model.max_grad_norm)
    model.policy.optimizer.step()
    replay.update_priorities(indices, (targets - values).detach().numpy().ravel())
    model._n_updates += 1


def actor_settings(workers, headed_workers, steps):
    if not 0 <= headed_workers <= workers <= steps or workers < 1:
        raise ValueError("Require 0 <= headed workers <= workers <= steps and at least one worker")
    base, extra = divmod(steps, workers)
    return [
        (index < headed_workers,
         0.01 if index < headed_workers else
         0.4 ** (1 + 3 * (workers - 1 - index) / max(1, workers - headed_workers - 1)),
         base + int(index < extra))
        for index in range(workers)
    ]


class PolicySnapshot:
    """Atomically publish a complete Q-network version to every actor."""

    def __init__(self, context, network):
        vector = parameters_to_vector(network.parameters()).detach().numpy()
        self.values = context.Array("f", vector)
        self.version = context.RawValue("q", 0)

    def publish(self, network):
        vector = parameters_to_vector(network.parameters()).detach().numpy()
        with self.values.get_lock():
            np.frombuffer(self.values.get_obj(), dtype=np.float32)[:] = vector
            self.version.value += 1

    def read(self, network, version):
        with self.values.get_lock():
            current = self.version.value
            if current != version:
                vector = np.frombuffer(self.values.get_obj(), dtype=np.float32).copy()
                vector_to_parameters(torch.from_numpy(vector), network.parameters())
        return current


def run_actor(args, config, index, settings, network, snapshot, messages, stop, shutdown):
    from .env import SubwayEnv
    from .headless import HeadlessBackend

    # Ctrl-C belongs to the coordinator so actors can close their browsers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    headed, epsilon, budget = settings
    rng = np.random.default_rng(args.seed + index)
    policy = pickle.loads(network).eval()
    version = -1

    def send(kind, payload):
        while not stop.is_set():
            try:
                messages.put((index, kind, payload), timeout=0.2)
                return
            except Full:
                continue

    env = None
    try:
        args.headed = headed
        env = SubwayEnv(HeadlessBackend(config, args.checkpoint, args),
                        action_seconds=args.action_seconds, max_episode_seconds=args.episode_seconds)
        obs, _ = env.reset(seed=args.seed + index)
        for step in range(budget):
            if stop.is_set():
                break
            version = snapshot.read(policy, version)
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                with torch.inference_mode():
                    action = int(policy(torch.from_numpy(obs[None])).argmax())
            after, reward, dead, truncated, info = env.step(action)
            send("transition", (obs, action, reward, after, dead, truncated, version,
                                info["observation_age"] * 1000,
                                (monotonic() - info["action_issued_at"]) * 1000))
            if step + 1 < budget and (dead or truncated) and not stop.is_set():
                obs, _ = env.reset()
            else:
                obs = after
    except Exception as error:
        send("error", f"{type(error).__name__}: {error}")
    finally:
        if shutdown.is_set():
            # The learner no longer needs unread messages from this actor.
            messages.cancel_join_thread()
        if env is not None:
            env.close()


def tree_rss_mib():
    root = psutil.Process()
    try:
        processes = [root, *root.children(recursive=True)]
    except (PermissionError, psutil.AccessDenied):
        return None
    sizes = []
    for process in processes:
        try:
            sizes.append(process.memory_info().rss)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return round(sum(sizes) / 2**20)


def train_apex(args, config, output):
    from .learning import load_model, save_model

    settings = actor_settings(args.workers, args.headed_workers, args.steps)
    if min(args.buffer_size, args.checkpoint_every) < 1 or args.learning_starts < 0:
        raise ValueError("Invalid training step/buffer limits")
    torch.set_num_threads(1)
    if args.model is not None:
        model = load_model(args.model, LearnerSpaces(), args.replay)
        if args.replay is None:
            model.replay_buffer = PrioritizedReplay(
                args.buffer_size, model.observation_space, model.action_space, device=model.device)
            model.buffer_size = args.buffer_size
        elif not isinstance(model.replay_buffer, PrioritizedReplay):
            raise ValueError("Ape-X replay resume requires an Ape-X replay checkpoint")
        model.replay_buffer_class = PrioritizedReplay
        model.num_timesteps = 0
        model._n_updates = 0
    else:
        model = make_learner(args.buffer_size, args.seed)
    rng = np.random.default_rng(args.seed)
    ctx = mp.get_context("spawn")
    snapshot = PolicySnapshot(ctx, model.q_net)
    network = pickle.dumps(model.q_net)
    shutdown = ctx.Event()
    stops = []
    messages = ctx.Queue(maxsize=max(16, args.workers * 2))
    processes = []
    rows = [
        dict(actor=i, headed=headed, epsilon=epsilon, budget=budget, valid_steps=0,
             deaths=0, time_limits=0, policy_version=None, error=None)
        for i, (headed, epsilon, budget) in enumerate(settings)
    ]
    ages = [deque(maxlen=2048) for _ in rows]
    latencies = [deque(maxlen=2048) for _ in rows]
    started = monotonic()
    last_progress = [started] * len(rows)
    timeout = 90 + config.get("reset_timeout", 90) + config.get("freeze_timeout_seconds", 60)
    rss = None
    next_measure = started
    next_checkpoint = args.checkpoint_every
    status = "failed"
    try:
        for index, spec in enumerate(settings):
            stop = ctx.Event()
            process = ctx.Process(target=run_actor, args=(
                args, config, index, spec, network, snapshot, messages, stop, shutdown))
            process.start()
            processes.append(process)
            stops.append(stop)
        while model.num_timesteps < args.steps:
            now = monotonic()
            if now >= next_measure:
                measured = tree_rss_mib()
                if measured is not None:
                    rss = max(rss or 0, measured)
                next_measure = now + 1
                for index, row in enumerate(rows):
                    if (row["error"] is None and row["valid_steps"] < row["budget"]
                            and now - last_progress[index] > timeout):
                        row["error"] = "Actor stopped producing valid transitions"
                        stops[index].set()
                        print(f"Actor {index} failed: {row['error']}", flush=True)
            if all(row["error"] or row["valid_steps"] == row["budget"] for row in rows):
                break
            try:
                index, kind, payload = messages.get(timeout=0.2)
            except Empty:
                for index, process in enumerate(processes):
                    row = rows[index]
                    if row["valid_steps"] < row["budget"] and row["error"] is None:
                        if not process.is_alive():
                            row["error"] = f"Actor exited early (code {process.exitcode})"
                continue
            last_progress[index] = monotonic()
            row = rows[index]
            if row["error"] is not None:
                continue
            if kind == "error":
                row["error"] = payload
                print(f"Actor {index} failed: {payload}", flush=True)
                continue
            obs, action, reward, after, dead, truncated, version, age, latency = payload
            model.replay_buffer.add(obs, after, np.array([action]), np.array([reward]),
                                    np.array([dead or truncated]), [{"TimeLimit.truncated": truncated}])
            row["valid_steps"] += 1
            row["deaths"] += int(dead)
            row["time_limits"] += int(truncated)
            row["policy_version"] = version
            ages[index].append(age)
            latencies[index].append(latency)
            model.num_timesteps += 1
            step = model.num_timesteps
            if step >= max(1, args.learning_starts) and step % 4 == 0:
                optimize(model, rng)
                if model._n_updates % 4 == 0:
                    snapshot.publish(model.q_net)
            if step % 500 == 0:
                model.q_net_target.load_state_dict(model.q_net.state_dict())
            if output is not None and step >= next_checkpoint:
                save_model(model, output / f"dqn_{step}", include_replay=False)
                next_checkpoint += args.checkpoint_every
        if model.num_timesteps != args.steps or any(row["error"] for row in rows):
            raise RuntimeError("Ape-X run incomplete; check the actor results")
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    finally:
        elapsed = monotonic() - started
        shutdown.set()
        for stop in stops:
            stop.set()
        deadline = monotonic() + 8
        for process in processes:
            process.join(max(0, deadline - monotonic()))
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join(2)
            if process.is_alive():
                process.kill()
                process.join()
        messages.close()
        for index, row in enumerate(rows):
            row["observation_age_ms"] = distribution(ages[index])
            row["action_to_observation_ms"] = distribution(latencies[index])
        summary = dict(status=status, algorithm="apex", elapsed_seconds=elapsed,
                       requested_steps=args.steps, valid_steps=model.num_timesteps,
                       valid_steps_per_second=model.num_timesteps / elapsed,
                       optimizer_updates=model._n_updates, policy_version=snapshot.version.value,
                       peak_sampled_tree_rss_mib=rss, actors=rows)
        if output is not None:
            (output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
            save_model(model, output / "dqn_final")
        print(json.dumps(summary, indent=2), flush=True)
    return model

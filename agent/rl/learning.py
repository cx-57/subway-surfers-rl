"""Small SB3 DQN runner and sequential random-policy comparison on one instance."""

import gzip
from io import BufferedReader, BufferedWriter
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import HumanOutputFormat, Logger, configure
from .observation import schema


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def save_model(model, path, *, include_replay=True):
    path = Path(path)
    # Finish all files before publishing any of them.
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        model.save(staged)
        suffixes = [".schema.json", ".zip"]
        if include_replay:
            with BufferedWriter(gzip.open(staged.with_suffix(".replay.pkl"), "wb", compresslevel=1)) as stream:
                model.save_replay_buffer(stream)
            suffixes.insert(0, ".replay.pkl")
        staged.with_suffix(".schema.json").write_text(json.dumps(schema(), indent=2) + "\n")
        for suffix in suffixes:
            staged.with_suffix(suffix).replace(path.with_suffix(suffix))


def require_schema(manifest):
    try:
        stored = json.loads(manifest.read_text())
    except (OSError, ValueError) as error:
        raise ValueError(f"Missing or invalid observation schema: {manifest}") from error
    if stored != json.loads(json.dumps(schema())):
        raise ValueError(f"Observation schema does not match this RL encoder: {manifest}")


def load_model(path, env=None, replay=None):
    path = Path(path)
    require_schema(path.with_suffix(".schema.json"))
    if replay is not None:
        replay = Path(replay)
        if not replay.name.endswith(".replay.pkl"):
            raise ValueError("Replay must have its original .replay.pkl name and schema sidecar")
        require_schema(replay.with_name(replay.name.removesuffix(".replay.pkl") + ".schema.json"))
    model = DQN.load(path, env=env, device="cpu")
    # A model and replay buffer must both match the same encoder contract.
    expected = schema()
    shape, actions = tuple(expected["shape"]), len(expected["actions"])
    if (tuple(model.observation_space.shape) != shape
            or model.action_space.n != actions):
        raise ValueError("Model observation dimensions do not match this RL encoder")
    if replay is not None:
        with Path(replay).open("rb") as stream:
            compressed = stream.read(2) == bytes((31, 139))
        if compressed:
            with BufferedReader(gzip.open(replay, "rb")) as stream:
                model.load_replay_buffer(stream)
        else:
            model.load_replay_buffer(replay)
        if (tuple(model.replay_buffer.observation_space.shape) != shape
                or model.replay_buffer.action_space.n != actions):
            raise ValueError("Replay observation dimensions do not match this RL encoder")
    return model


class TrainingLog(BaseCallback):
    def __init__(self, output, checkpoint_every):
        super().__init__()
        self.output = Path(output)
        self.checkpoint_every = checkpoint_every
        self.stream = None
        self.checkpoint_due = False

    def _on_training_start(self):
        self.stream = (self.output / "transitions.jsonl").open("a")

    def _on_step(self):
        for info in self.locals["infos"]:
            row = dict(info)
            row["training_step"] = self.num_timesteps
            row["exploration_rate"] = self.model.exploration_rate
            row["reward"] = float(self.locals["rewards"][0])
            self.stream.write(json.dumps(row, allow_nan=False, default=json_value) + "\n")
        self.stream.flush()
        if self.n_calls % self.checkpoint_every == 0:
            self.checkpoint_due = True
        return True

    def checkpoint_before_reset(self):
        if self.checkpoint_due:
            # The previous transition is stored and the next round hasn't started.
            save_model(self.model, self.output / f"dqn_{self.num_timesteps}")
            self.checkpoint_due = False

    def close(self):
        if self.stream is not None:
            self.stream.close()


def train(env, output, steps=10_000, seed=0, checkpoint_every=1000,
          learning_starts=500, buffer_size=20_000, resume=None, replay=None):
    if min(steps, checkpoint_every, buffer_size) < 1 or learning_starts < 0:
        raise ValueError("Invalid training step/buffer limits")
    if replay is not None and resume is None:
        raise ValueError("Restoring replay requires a model checkpoint")
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        (output / "observation_schema.json").write_text(json.dumps(schema(), indent=2) + "\n")
    if resume is not None:
        model = load_model(resume, env, replay)
    else:
        model = DQN("MlpPolicy", env, device="cpu", seed=seed, learning_rate=1e-4,
                    buffer_size=buffer_size, learning_starts=learning_starts,
                    batch_size=32, gamma=0.99, train_freq=4, gradient_steps=1,
                    target_update_interval=500, exploration_fraction=0.3,
                    exploration_final_eps=0.05, policy_kwargs=dict(net_arch=[64, 64]),
                    verbose=1)
    callback = None
    if output is None:
        model.set_logger(Logger(None, [HumanOutputFormat(sys.stdout)]))
    else:
        model.set_logger(configure(str(output), ["stdout", "csv"]))
        callback = TrainingLog(output, checkpoint_every)
        env.unwrapped.before_reset = callback.checkpoint_before_reset
    status, error = "completed", None
    try:
        model.learn(total_timesteps=steps, callback=callback,
                    reset_num_timesteps=resume is None, log_interval=1)
    except BaseException as exc:
        status, error = "interrupted", str(exc)
        raise
    finally:
        env.unwrapped.before_reset = None
        model.logger.close()
        if callback is not None:
            callback.close()
            # Preserve completed transitions even when focus or capture stops a run.
            save_model(model, output / "dqn_final")
            (output / "training.json").write_text(json.dumps(dict(
                status=status, error=error, timesteps=model.num_timesteps, seed=model.seed,
                requested_steps=steps, buffer_size=model.buffer_size,
                learning_starts=model.learning_starts,
            ), indent=2) + "\n")
        else:
            print(f"Training {status} at step {model.num_timesteps}. In-memory run.", flush=True)
    return model


def evaluate(env, model, output, episodes=5, seed=1000):
    """Alternate policy order; one desktop never serves two active environments."""
    if episodes < 1:
        raise ValueError("Evaluation episodes must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (output / "evaluation_episodes.jsonl").open("x") as stream:
        for episode in range(episodes):
            order = ("random", "dqn") if episode % 2 == 0 else ("dqn", "random")
            for policy in order:
                episode_seed = seed + episode
                rng = np.random.default_rng(episode_seed)
                observation, _ = env.reset(seed=episode_seed)
                total, steps = 0.0, 0
                while True:
                    if policy == "random":
                        action = int(rng.integers(env.action_space.n))
                    else:
                        action, _ = model.predict(observation, deterministic=True)
                        action = int(action)
                    observation, reward, terminated, truncated, info = env.step(action)
                    total += reward
                    steps += 1
                    if terminated or truncated:
                        break
                row = dict(policy=policy, episode=episode, seed=episode_seed, reward=total,
                           survival_seconds=info["survival_seconds"], steps=steps,
                           terminated=terminated, truncated=truncated)
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(f"{policy}: {row['survival_seconds']:.2f}s, reward {total:.2f}", flush=True)
    summary = dict(episodes_per_policy=episodes,
                   caveat="Live browser resets are not seeded game states; survival is UI-detector dependent.")
    for policy in ("random", "dqn"):
        group = [row for row in rows if row["policy"] == policy]
        survival = [row["survival_seconds"] for row in group]
        rewards = [row["reward"] for row in group]
        truncations = sum(row["truncated"] for row in group)
        summary[policy] = dict(mean_survival_seconds=float(np.mean(survival)),
                               std_survival_seconds=float(np.std(survival)),
                               mean_reward=float(np.mean(rewards)), truncations=truncations)
    summary["dqn_minus_random_survival_seconds"] = (
        summary["dqn"]["mean_survival_seconds"] - summary["random"]["mean_survival_seconds"])
    (output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary

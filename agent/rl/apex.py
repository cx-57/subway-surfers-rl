"""Local Ape-X actors with an asynchronous, centralized DQN learner."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from copy import copy
import json
import multiprocessing as mp
import pickle
from queue import Empty, Full
import signal
from threading import current_thread, main_thread
from time import monotonic

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.buffers import ReplayBuffer
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from agent.state import ACTIONS
from .observation import FIELDS
from .browser_pool import browser_count, browser_endpoints
from .profiling import SustainedWindow, SystemProfile, Timings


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


def actor_process_groups(workers, headed_workers, group_size):
    """Group headless actors in Python while keeping visible actors independent."""
    groups = [(index,) for index in range(headed_workers)]
    groups.extend(tuple(range(start, min(start + group_size, workers)))
                  for start in range(headed_workers, workers, group_size))
    return groups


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


def init_actor_process():
    # Ctrl-C belongs to the coordinator so actors can close their browsers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)


def run_actor_group(jobs):
    init_actor_process()
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = [pool.submit(run_actor, *job) for job in jobs]
        for future in futures:
            future.result()


def run_actor(args, config, index, settings, network, snapshot, messages, stop, shutdown):
    from .env import SubwayEnv, TransitionTimingError
    from .headless import HeadlessBackend

    if current_thread() is main_thread():
        init_actor_process()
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
    started = monotonic()
    stage = "startup"
    setup = {}
    resets = dict(attempts=0, successes=0)
    policy_ms = None
    step = rejected = consecutive_rejections = 0
    timing_retries = getattr(args, "timing_retries", 0)

    def reset(**kwargs):
        for attempt in range(timing_retries + 1):
            resets["attempts"] += 1
            try:
                result = env.reset(**kwargs)
            except TransitionTimingError:
                if attempt == timing_retries or stop.is_set():
                    raise
                continue
            resets["successes"] += 1
            return result

    try:
        args.headed = headed
        env = SubwayEnv(HeadlessBackend(config, args.checkpoint, args),
                        action_seconds=args.action_seconds, max_episode_seconds=args.episode_seconds,
                        profile=True, jump_roll_penalty=config.get("jump_roll_penalty", 0.0))
        setup = dict(model_startup_ms=(monotonic() - started) * 1000,
                     model_warmup_ms=env.backend.warmup_ms)
        # Materialize lazy PyTorch kernels before the game begins advancing.
        policy_started = monotonic()
        version = snapshot.read(policy, version)
        with torch.inference_mode():
            policy(torch.zeros((1, *env.observation_space.shape), dtype=torch.float32))
        setup["policy_warmup_ms"] = (monotonic() - policy_started) * 1000
        stage = "initial_reset"
        reset_started = monotonic()
        obs, reset_info = reset(seed=args.seed + index)
        ready = monotonic()
        first_frame = reset_info["observation_timestamp"]
        setup.update(first_reset_ms=(ready - reset_started) * 1000,
                     browser_session_startup_ms=env.backend.source.startup_ms,
                     first_navigation_ms=env.backend.source.navigation_ms)
        credited_survival = 0.0
        while step < budget and not stop.is_set():
            stage = "policy"
            policy_started = monotonic()
            version = snapshot.read(policy, version)
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                with torch.inference_mode():
                    action = int(policy(torch.from_numpy(obs[None])).argmax())
            policy_ms = (monotonic() - policy_started) * 1000
            stage = "step"
            try:
                after, reward, dead, truncated, info = env.step(action)
            except TransitionTimingError as error:
                rejected += 1
                consecutive_rejections += 1
                if consecutive_rejections > timing_retries or stop.is_set():
                    raise
                print(f"Actor {index} timing recovery {consecutive_rejections}/{timing_retries}: {error}", flush=True)
                stage = "timing_recovery_reset"
                reset_started = monotonic()
                obs, _ = reset()
                setup["recovery_reset_ms"] = (monotonic() - reset_started) * 1000
                credited_survival = 0.0
                continue
            consecutive_rejections = 0
            finished = monotonic()
            detail = dict(timings={**info["profile"], **setup, "policy_selection_ms": policy_ms},
                          started=started, ready=ready, first_frame=first_frame, queued=finished,
                          active_seconds=info["survival_seconds"] - credited_survival,
                          rejected_step_attempts=rejected, resets=dict(resets))
            credited_survival = info["survival_seconds"]
            setup = {}
            stage = "queue"
            send("transition", (obs, action, reward, after, dead, truncated, version,
                                info["observation_age"] * 1000,
                                (finished - info["action_issued_at"]) * 1000, detail))
            step += 1
            if step < budget and (dead or truncated) and not stop.is_set():
                stage = "episode_reset"
                reset_started = monotonic()
                obs, _ = reset()
                setup["episode_reset_ms"] = (monotonic() - reset_started) * 1000
                credited_survival = 0.0
            else:
                obs = after
    except Exception as error:
        if env is not None and stage.endswith("_reset"):
            source = env.backend.source
            setup.update(failed_reset_ms=(monotonic() - reset_started) * 1000,
                         browser_session_startup_ms=source.startup_ms,
                         first_navigation_ms=source.navigation_ms)
        failure_directory = getattr(args, "failure_directory", None)
        if env is not None and failure_directory is not None:
            env.backend.source.save_failure(failure_directory / f"actor_{index}.{stage}_failure.png")
        send("error", (stage, f"{type(error).__name__}: {error}",
                       dict(setup, failed_policy_selection_ms=policy_ms), rejected, resets))
    finally:
        if shutdown.is_set():
            # The learner no longer needs unread messages from this actor.
            messages.cancel_join_thread()
        if env is not None:
            env.close()


def train_apex(args, config, output):
    from .learning import load_model, save_model

    settings = actor_settings(args.workers, args.headed_workers, args.steps)
    duration = getattr(args, "duration_seconds", None)
    sustained = SustainedWindow(args.workers, duration) if duration is not None else None
    if sustained is not None:
        # Individual actors must remain available until the shared window ends.
        settings = [(headed, epsilon, args.steps) for headed, epsilon, _ in settings]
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
    process_by_actor = {}
    rows = [
        dict(actor=i, headed=headed, epsilon=epsilon, budget=budget, valid_steps=0,
             deaths=0, time_limits=0, policy_version=None, error=None)
        for i, (headed, epsilon, budget) in enumerate(settings)
    ]
    actor_timings = [Timings() for _ in rows]
    learner_timing = Timings()
    system = SystemProfile(sample_gpu=sustained is not None)
    actor_spans = {}
    accepted_at = [deque(maxlen=2048) for _ in rows]
    first_accepted_at = {}
    throughput = deque(maxlen=1200)
    started = monotonic()
    last_progress = [started] * len(rows)
    timeout = 90 + config.get("reset_timeout", 90) + config.get("freeze_timeout_seconds", 60)
    next_measure = started
    next_checkpoint = args.checkpoint_every
    status = "failed"
    run_error = None
    run_phase = "browser_startup"
    browsers = ExitStack()
    endpoints = []
    pool_startup_seconds = None
    actor_process_size = getattr(args, "actors_per_process", 1)
    try:
        system.sample()
        pool_started = monotonic()
        endpoints = browser_endpoints(browsers, args, [spec[0] for spec in settings])
        if any(endpoints):
            pool_startup_seconds = monotonic() - pool_started
        run_phase = "actor_startup"
        jobs = []
        for index, spec in enumerate(settings):
            stop = ctx.Event()
            actor_args = copy(args)
            actor_args.browser_endpoint = endpoints[index]
            actor_args.failure_directory = output
            jobs.append((actor_args, config, index, spec, network, snapshot, messages, stop, shutdown))
            stops.append(stop)
        for group in actor_process_groups(args.workers, args.headed_workers, actor_process_size):
            if len(group) == 1:
                process = ctx.Process(target=run_actor, args=jobs[group[0]])
            else:
                process = ctx.Process(target=run_actor_group, args=([jobs[index] for index in group],))
            process.start()
            processes.append(process)
            process_by_actor.update({index: process for index in group})
        run_phase = "collection"
        while model.num_timesteps < args.steps:
            if sustained is not None and (sustained.ended or any(row["error"] for row in rows)):
                break
            now = monotonic()
            if now >= next_measure:
                system.sample()
                throughput.append((now - started, model.num_timesteps))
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
                for index, process in process_by_actor.items():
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
                row["failure_stage"], row["error"], failure_timings, rejected, row["resets"] = payload
                actor_timings[index].add(failure_timings)
                row["rejected_step_attempts"] = rejected
                print(f"Actor {index} failed in {row['failure_stage']}: {row['error']}", flush=True)
                continue
            obs, action, reward, after, dead, truncated, version, age, latency, *details = payload
            timings = dict(observation_age_ms=age, action_to_observation_ms=latency)
            if details:
                detail = details[0]
                timings.update(detail["timings"], replay_queue_delay_ms=(monotonic() - detail["queued"]) * 1000)
                row["active_gameplay_seconds"] = row.get("active_gameplay_seconds", 0.0) + detail["active_seconds"]
                row["rejected_step_attempts"] = detail["rejected_step_attempts"]
                row["resets"] = detail["resets"]
                actor_spans[index] = (detail["started"], detail["ready"], detail["first_frame"],
                                      detail["queued"])
                accepted_at[index].append(detail["queued"])
                first_accepted_at.setdefault(index, detail["queued"])
            actor_timings[index].add(timings)
            replay_started = monotonic()
            model.replay_buffer.add(obs, after, np.array([action]), np.array([reward]),
                                    np.array([dead or truncated]), [{"TimeLimit.truncated": truncated}])
            learner_timing.add({"replay_insertion_ms": (monotonic() - replay_started) * 1000})
            row["valid_steps"] += 1
            row["deaths"] += int(dead)
            row["time_limits"] += int(truncated)
            row["policy_version"] = version
            model.num_timesteps += 1
            if sustained is not None:
                sustained.add(index, details[0]["queued"] if details else monotonic(), age)
            step = model.num_timesteps
            if step >= max(1, args.learning_starts) and step % 4 == 0:
                update_started = monotonic()
                optimize(model, rng)
                learner_timing.add({"learner_optimization_ms": (monotonic() - update_started) * 1000})
                if model._n_updates % 4 == 0:
                    snapshot.publish(model.q_net)
            if step % 500 == 0:
                model.q_net_target.load_state_dict(model.q_net.state_dict())
            if output is not None and step >= next_checkpoint:
                save_model(model, output / f"dqn_{step}", include_replay=False)
                next_checkpoint += args.checkpoint_every
        if sustained is not None and not sustained.complete:
            raise RuntimeError("Ape-X sustained window incomplete; check the actor results and step cap")
        if (sustained is None and model.num_timesteps != args.steps) or any(row["error"] for row in rows):
            raise RuntimeError("Ape-X run incomplete; check the actor results")
        status = "completed"
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except Exception as error:
        run_error = f"{type(error).__name__}: {error}"
        raise
    finally:
        elapsed = monotonic() - started
        throughput.append((elapsed, model.num_timesteps))
        system.sample()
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
        browsers.close()
        for index, row in enumerate(rows):
            stats = actor_timings[index].summary()
            row["observation_age_ms"] = stats.get("observation_age_ms")
            row["action_to_observation_ms"] = stats.get("action_to_observation_ms")
            row["timings"] = stats
            row.setdefault("rejected_step_attempts", 0)
            if index in actor_spans:
                born, ready, first_frame, last = actor_spans[index]
                active = max(0, row["active_gameplay_seconds"])
                row["startup_seconds"] = ready - born
                row["valid_steps_per_second"] = row["valid_steps"] / (last - born)
                row["post_startup_valid_steps_per_second"] = row["valid_steps"] / (last - ready)
                row["active_gameplay_utilization"] = min(1, active / (last - first_frame))
        system_report = system.summary()
        overlap = None
        if all(accepted_at):
            overlap_start = max(first_accepted_at.values())
            overlap_end = min(times[-1] for times in accepted_at)
            if overlap_end >= overlap_start:
                overlap = dict(seconds=overlap_end - overlap_start,
                               valid_steps_by_actor=[
                                   sum(overlap_start <= recorded <= overlap_end for recorded in times)
                                   for times in accepted_at],
                               counts_are_tail_samples=True,
                               sample_limit_per_actor=2048)
        summary = dict(status=status, algorithm="apex", elapsed_seconds=elapsed,
                       run_error=run_error, run_phase=run_phase,
                       sustained_window=sustained.summary(started + elapsed) if sustained else None,
                       contexts_per_browser=getattr(args, "contexts_per_browser", 1),
                       seeded_browser_storage=getattr(args, "browser_storage_state", None) is not None,
                       actors_per_process=actor_process_size, actor_processes=len(processes),
                       timing_retries=getattr(args, "timing_retries", 0),
                       configured_browser_count=browser_count(endpoints),
                       shared_browser_startup_seconds=pool_startup_seconds,
                       requested_steps=args.steps, valid_steps=model.num_timesteps,
                       valid_steps_per_second=model.num_timesteps / elapsed,
                       optimizer_updates=model._n_updates, policy_version=snapshot.version.value,
                       peak_sampled_tree_rss_mib=system_report["samples"].get(
                           "tree_rss_mib", {}).get("maximum"),
                       throughput_samples=list(throughput),
                       common_actor_window=overlap,
                       system=system_report, learner_timings=learner_timing.summary(), actors=rows)
        if output is not None:
            (output / "training.json").write_text(json.dumps(summary, indent=2) + "\n")
            save_model(model, output / "dqn_final")
        print(json.dumps(summary, indent=2), flush=True)
    return model

"""Independent Playwright evaluation workers with recoverable episode logs."""
from contextlib import ExitStack
from copy import copy
import json
import math
import multiprocessing as mp
from pathlib import Path
from statistics import mean, median
from time import monotonic, process_time

import numpy as np

from .browser_pool import browser_count, browser_endpoints
from .probe import distribution
from .profiling import SystemProfile, Timings


def assignments(episodes, workers, policies):
    if not 1 <= workers <= episodes or not policies or len(policies) > episodes:
        raise ValueError("Episode budget must cover every worker and policy")
    jobs = [[] for _ in range(workers)]
    shared_slots = math.gcd(workers, len(policies))
    cycles_per_rotation = len(policies) // shared_slots
    for episode in range(episodes):
        cycle, slot = divmod(episode, workers)
        # With a common divisor, round-robin alone repeats the same subset on each worker.
        shift = (cycle // cycles_per_rotation) % shared_slots
        jobs[(slot + shift) % workers].append((episode, policies[episode % len(policies)]))
    return jobs


def worker(args, output, worker_id, jobs, stop):
    from .chrome import load_config
    from .env import SubwayEnv
    from .headless import HeadlessBackend

    models = {}
    env = None
    stages = Timings()
    valid_steps = 0
    stage = "startup"
    episode = None
    worker_started = monotonic()
    try:
        for _, policy in jobs:
            if policy.startswith("dqn=") and policy not in models:
                from .learning import load_model

                models[policy] = load_model(Path(policy.removeprefix("dqn=")))
        env = SubwayEnv(HeadlessBackend(load_config(args.config), args.checkpoint, args),
                        action_seconds=args.action_seconds, max_episode_seconds=args.episode_seconds,
                        profile=True)
        initial_metrics = dict(model_startup_ms=(monotonic() - worker_started) * 1000,
                               model_warmup_ms=env.backend.warmup_ms)
        with (output / f"worker_{worker_id}.jsonl").open("x", buffering=1) as log:
            for episode, policy in jobs:
                if stop.is_set():
                    return
                seed = args.seed + episode
                rng = np.random.default_rng(seed)
                started = monotonic()
                cpu_started = process_time()
                stages = Timings()
                stage = "reset"
                obs, _ = env.reset(seed=seed)
                reset_seconds = monotonic() - started
                stages.add(dict(reset_ms=reset_seconds * 1000))
                if initial_metrics:
                    stages.add(dict(initial_metrics,
                                    browser_session_startup_ms=env.backend.source.startup_ms,
                                    first_navigation_ms=env.backend.source.navigation_ms))
                    initial_metrics = {}
                ages, latencies, dispatches = [], [], []
                captures, decodes, inference = [], [], []
                while not stop.is_set():
                    stage = "policy"
                    policy_started = monotonic()
                    if policy == "random":
                        action = int(rng.integers(env.action_space.n))
                    elif policy == "noop":
                        action = 0
                    else:
                        choice, _ = models[policy].predict(obs, deterministic=True)
                        action = int(choice)
                    policy_ms = (monotonic() - policy_started) * 1000
                    stage = "step"
                    obs, _, dead, truncated, info = env.step(action)
                    valid_steps += 1
                    stage = "logging"
                    ages.append(info["observation_age"] * 1000)
                    dispatches.append((info["action_finished_at"] - info["action_issued_at"]) * 1000)
                    latencies.append((monotonic() - info["action_issued_at"]) * 1000)
                    stages.add(dict(info["profile"], policy_selection_ms=policy_ms,
                                    observation_age_ms=ages[-1], action_to_observation_ms=latencies[-1]))
                    if not dead:
                        captures.append(env.backend.source.capture_ms)
                        decodes.append(env.backend.source.decode_ms)
                        inference.append(env.backend.detector.last_timings["inference_ms"])
                    if dead or truncated:
                        row = dict(
                            worker=worker_id, episode=episode, policy=policy, seed=seed, timings=stages.summary(),
                            reset_seconds=reset_seconds, steps=len(ages),
                            survival_seconds=info["survival_seconds"], reward=info["episode_reward"],
                            terminated=dead, truncated=truncated,
                            python_cpu_seconds=process_time() - cpu_started,
                            decisions_per_second=len(ages) / info["episode_wall_seconds"],
                            observation_age_ms=distribution(ages), action_dispatch_ms=distribution(dispatches),
                            action_to_observation_ms=distribution(latencies),
                            capture_ms=distribution(captures), decode_ms=distribution(decodes),
                            obstacle_inference_ms=distribution(inference),
                        )
                        if "video" in info:
                            row["video"] = info["video"]
                        log.write(json.dumps(row, allow_nan=False) + "\n")
                        valid_steps = 0
                        break
    except Exception as error:
        (output / f"worker_{worker_id}.error.txt").write_text(f"{type(error).__name__}: {error}\n")
        if env is not None:
            env.backend.source.save_failure(output / f"worker_{worker_id}.failure.png")
        raise
    finally:
        try:
            if valid_steps or stage in {"startup", "reset", "policy", "step"}:
                path = output / f"worker_{worker_id}.partial.json"
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(dict(worker=worker_id, episode=episode,
                                                valid_steps=valid_steps, last_stage=stage,
                                                timings=stages.summary()), allow_nan=False) + "\n")
                temp.replace(path)
        finally:
            if env is not None:
                env.close()


def collect(output, workers):
    rows = []
    for index in range(workers):
        path = output / f"worker_{index}.jsonl"
        if path.exists():
            # Read only newline-terminated records while workers are writing.
            with path.open() as stream:
                rows.extend(json.loads(line) for line in stream if line.endswith("\n"))
    return sorted(rows, key=lambda row: row["episode"])


def evaluate_headless(args, output):
    from .chrome import load_config

    policies = args.policy or ([f"dqn={args.model}"] if args.model else
                               ["noop" if args.mode == "benchmark" else "random"])
    for policy in policies:
        if policy not in {"noop", "random"} and not (policy.startswith("dqn=") and policy[4:]):
            raise ValueError("Headless policies must be noop, random, or dqn=PATH")
    jobs = assignments(args.episodes, args.workers, policies)
    if not all(math.isfinite(value) and value > 0
               for value in (args.episode_seconds, args.action_seconds)):
        raise ValueError("Episode and action durations must be positive and finite")
    config = load_config(args.config)
    # Include model warmup, browser startup, UI waits and one complete episode.
    worker_timeout = (90 + config.get("reset_timeout", 90) + args.episode_seconds
                      + config.get("freeze_timeout_seconds", 60)
                      + config.get("terminal_grace_seconds", 8))
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    workers = []
    started = monotonic()
    last_status = started
    interrupted = False
    progress = [0] * args.workers
    progress_at = [started] * args.workers
    timed_out = []
    browsers = ExitStack()
    endpoints = []
    system = SystemProfile()
    last_sample = started
    try:
        system.sample()
        endpoints = browser_endpoints(browsers, args, [args.headed] * args.workers)
        for index, batch in enumerate(jobs):
            worker_args = copy(args)
            worker_args.browser_endpoint = endpoints[index]
            process = ctx.Process(target=worker, args=(worker_args, output, index, batch, stop))
            process.start()
            workers.append(process)
        while any(process.is_alive() for process in workers):
            for process in workers:
                process.join(timeout=0.1)
            if monotonic() - last_sample >= 1:
                system.sample()
                last_sample = monotonic()
            if monotonic() - last_status >= 5:
                rows = collect(output, len(workers))
                now = monotonic()
                for index, process in enumerate(workers):
                    completed = sum(row["worker"] == index for row in rows)
                    if completed > progress[index]:
                        progress[index], progress_at[index] = completed, now
                    elif (process.is_alive() and index not in timed_out
                          and now - progress_at[index] > worker_timeout):
                        timed_out.append(index)
                        process.kill()
                print(f"{sum(p.is_alive() for p in workers)} active workers | "
                      f"{len(rows)}/{args.episodes} completed", flush=True)
                last_status = monotonic()
    except KeyboardInterrupt:
        interrupted = True
    finally:
        system.sample()
        try:
            stop.set()
            for process in workers:
                process.join(timeout=7)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=3)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=3)
        finally:
            browsers.close()
        elapsed = monotonic() - started
        rows = collect(output, args.workers)
        partial, unreadable = [], []
        for path in sorted(output.glob("worker_*.partial.json")):
            try:
                partial.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                unreadable.append(path.name)
        valid_steps = sum(row["steps"] for row in rows) + sum(row["valid_steps"] for row in partial)
        failures = {index: process.exitcode for index, process in enumerate(workers)
                    if process.exitcode != 0}
        summary = dict(
            requested_episodes=args.episodes, completed_episodes=len(rows), workers=args.workers,
            missing_episode_ids=sorted(set(range(args.episodes)) - {row["episode"] for row in rows}),
            worker_failures=failures, interrupted=interrupted, elapsed_seconds=elapsed,
            timed_out_workers=timed_out,
            valid_steps=valid_steps, partial_episodes=partial, unreadable_partial_logs=unreadable,
            system=system.summary(),
            aggregate_valid_decisions_per_second=valid_steps / elapsed,
            caveat="Live game layouts and tutorial state are not seeded. Time limits censor survival.",
            policies={},
            settings=dict(
                config=str(args.config), game_url=args.game_url, viewport=args.viewport,
                capture_method=args.capture_method, browser_channel=args.browser_channel,
                headed=args.headed,
                contexts_per_browser=getattr(args, "contexts_per_browser", 1),
                configured_browser_count=browser_count(endpoints),
                checkpoint=str(args.checkpoint), complete_tutorial=args.complete_tutorial,
                action_seconds=args.action_seconds, episode_seconds=args.episode_seconds,
                seed=args.seed,
            ),
        )
        for policy in dict.fromkeys(policies):
            survival = [row["survival_seconds"] for row in rows if row["policy"] == policy]
            if survival:
                summary["policies"][policy] = dict(
                    episodes=len(survival), mean_survival_seconds=mean(survival),
                    median_survival_seconds=median(survival), best_survival_seconds=max(survival),
                )
        (output / "evaluation_episodes.jsonl").write_text(
            "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows))
        (output / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if interrupted:
        raise KeyboardInterrupt
    if failures or len(rows) != args.episodes:
        raise RuntimeError(f"Headless evaluation incomplete; see {output / 'evaluation.json'}")

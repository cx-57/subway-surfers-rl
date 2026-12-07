# Subway Surfers RL — Four Concurrent Headless Actors

## Primary objective

Implement and empirically validate an efficient architecture capable of running **at least four independent headless Subway Surfers game instances simultaneously on my Apple M1 MacBook Air**, collaboratively training one centralized Ape-X policy.

Four functioning actors is the minimum requirement, not an optional future improvement.

Suspend all standalone runtime extraction, Odie investigation, and numerical simulator development. We are working exclusively with the actual browser game.

Do not simply launch four copies of the existing pipeline. That approach has already failed.

## 1. Understand the existing implementation

Before modifying anything, thoroughly inspect:

- `agent/rl/apex.py`
- `agent/rl/headless.py`
- `agent/rl/chrome.py`
- `agent/rl/env.py`
- `agent/rl/observation.py`
- `agent/rl/parallel.py`
- `agent/rl/learning.py`
- `agent/runtime.py`
- `agent/detection.py`
- `scripts/rl.py`
- Existing perception, tracking, and player localization modules.
- All relevant configuration files, tests, documentation, and retained local performance logs.

Understand the complete lifecycle of a training transition, from browser rendering through screenshot capture, perception, policy inference, keyboard execution, reward calculation, and replay insertion.

Do not introduce architectural changes without understanding existing dependencies.

### Previously measured results

| Actors | Accepted transitions | Aggregate transitions/s |
|---|---:|---:|
| 1 | 32/32 | 1.18 |
| 2 | 17/32 | 0.55 |

Previous four-worker evaluation completed only one of four requested episodes. Three workers failed observation freshness checks.

A previous two-worker benchmark recorded approximate median latencies of:

- Screenshot capture: 87 ms.
- JPEG decoding: 13 ms.
- Obstacle inference: 27 ms.

These measurements are incomplete and may not represent sustained performance.

Do not assume YOLO is the primary bottleneck.

## 2. Research before implementation

Investigate established approaches to high-throughput visual reinforcement learning and concurrent browser execution.

Consult relevant implementations and documentation for:

- DeepMind Ape-X.
- EnvPool.
- Sample Factory.
- OpenAI Universe.
- Playwright browser contexts.
- Chromium DevTools Protocol.
- Ultralytics batched inference.
- Apple Core ML inference.
- ONNX Runtime execution providers.
- Apple Silicon GPU and Neural Engine utilization.

Understand which optimizations are applicable to a real-time browser game rather than a conventional step-controlled simulator.

In particular, recognize that increasing throughput at the expense of observation freshness can make the resulting experiences unsuitable for learning.

Do not copy architectures blindly. Explain how each relevant technique applies to our specific environment.

## 3. Establish a comprehensive performance baseline

Run controlled benchmarks with one, two, and four actors using the existing implementation.

Collect separate measurements for:

- Browser startup.
- Gameplay rendering.
- Screenshot capture.
- Screenshot encoding and transfer.
- Image decoding.
- Obstacle inference.
- Player inference.
- Tracking.
- Player localization.
- Lane estimation.
- Observation encoding.
- Policy inference.
- Action execution.
- Replay insertion.
- Learner optimization.
- Episode termination detection.
- Episode resetting.

Measure median, p90, p95, p99, and maximum latency where appropriate.

Additionally measure:

- Aggregate valid transitions per second.
- Valid transitions per second per actor.
- Active gameplay utilization.
- Observation age.
- Dropped or rejected observations.
- CPU utilization.
- GPU utilization where measurable.
- Total memory usage, including Chromium subprocesses.
- Memory pressure and swap.
- Thermal degradation during sustained execution.
- Actor failures.
- Reset failures.
- Learner queue congestion.

Separate initialization overhead from steady-state performance, but report both.

Identify the actual limiting resources before deciding which components to optimize.

## 4. Consolidate Chromium infrastructure

Investigate replacing the current one-browser-per-actor architecture with shared browser infrastructure.

Preferred architecture:

- One headless Chromium browser instance.
- Four isolated browser contexts.
- One independent game page per context.
- Independent storage and session state.
- Independent input routing.
- Independent screenshot capture.
- Independent episode lifecycle.

Compare this against:

- Four separate Chromium browser instances.
- Two browser instances, each hosting two contexts.

Do not assume the single-browser architecture is necessarily fastest.

Measure the alternatives.

Explicitly verify:

- Actions affect only the intended game.
- Resetting one game does not reset another.
- Each game advances independently.
- Background pages continue rendering correctly.
- Chromium does not throttle inactive
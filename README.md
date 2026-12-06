# Implement Headless Subway Surfers Gameplay and Parallel Agent Evaluation

## Primary objective

Extend our existing Subway Surfers AI infrastructure to support completely autonomous gameplay without requiring Chrome to remain visible, focused, or manually controlled.

Additionally, enable multiple independent Subway Surfers instances to run concurrently, allowing multiple agents to be evaluated simultaneously and eventually collect reinforcement learning experience in parallel.

I must be able to use my computer normally while agents play, reset, evaluate, and collect data in the background.

Inspect the entire current repository before implementing anything. Understand all existing perception, imitation learning, reinforcement learning, game lifecycle, observation encoding, and control infrastructure.

Prioritize simplicity, correctness, performance, and integration with existing code.

## 1. Establish feasibility before building the backend

First, identify the exact Subway Surfers website and game build currently used by our project.

Perform a minimal Playwright compatibility experiment using headless Chromium.

Verify that:

- The original game loads successfully.
- WebGL rendering functions correctly.
- Gameplay continues without a visible browser window.
- Browser-specific arrow-key inputs actually move the player.
- Jumping, rolling, and lateral movement function correctly.
- Screenshots contain current gameplay rather than frozen, black, or stale frames.
- Gameplay does not pause when the browser lacks operating-system focus.
- The game can restart after death.
- Other applications remain completely usable during gameplay.

Inspect browser console errors, rendering failures, document visibility, WebGL capabilities, and game initialization behavior.

Determine whether hardware acceleration is available on my Apple Silicon Mac.

Do not assume headless rendering automatically provides GPU acceleration. Identify whether Chromium is using hardware rendering or software rendering.

If headless Chromium fails, investigate legitimate alternative browser configurations and isolated browser processes before considering a different architecture.

Do not implement the entire parallel system until basic headless gameplay has been verified.

## 2. Implement a headless browser backend

Reuse our existing Gymnasium backend interface, including its reset, act, observe, and close methods.

Implement Playwright as an alternative backend without replacing or breaking the existing desktop Chrome backend.

The new backend must handle:

- Browser initialization
- Game navigation
- Gameplay loading
- Browser-specific inputs
- Frame extraction
- Perception processing
- Observation encoding
- Death detection
- Episode termination
- Automatic resets
- Browser cleanup

Preserve our existing observation schema, action space, reward semantics, model compatibility, and perception infrastructure.

Do not create a separate reinforcement learning implementation.

The backend must not depend on:

- PyAutoGUI system-level keyboard inputs
- Operating-system mouse movement
- Desktop screenshots
- Foreground window focus
- Manually switching tabs
- The screen position of an external Chrome window

All game interactions must target the specific browser page belonging to the agent.

Support configurable game URL, viewport dimensions, gameplay crop, browser mode, and lifecycle settings.

Use a consistent viewport that preserves compatibility with our existing YOLO models and gameplay recordings.

Do not silently resize or distort gameplay in a manner that invalidates perception models.

## 3. Optimize frame capture

Investigate and benchmark appropriate capture methods:

- Playwright page screenshots
- Gameplay canvas or element screenshots
- Chromium DevTools Protocol frame capture
- Direct canvas extraction, if genuinely supported by the game

Do not assume direct canvas extraction works with the existing WebGL rendering configuration.

Avoid unnecessary image encoding, decoding, disk writes, and memory copies.

Frames should be passed directly into the existing perception pipeline whenever practical.

Preserve the existing image format, color conventions, crop semantics, and coordinate system.

Measure:

- Capture FPS
- Effective fresh-frame FPS
- Median and p95 capture latency
- Image decoding latency
- YOLO inference latency
- Complete observation latency
- Action-to-observation latency
- Repeated or stale frames
- CPU, GPU, and memory consumption

Distinguish captured frame frequency from actual game rendering frequency.

Do not report repeated screenshots of an unchanged game as increased throughput.

Prefer the simplest capture method that provides sufficient performance.

## 4. Implement reliable browser-specific controls

Reuse the existing five-action space:

- 0: No-op
- 1: Left
- 2: Right
- 3: Jump
- 4: Roll

Send inputs directly to the correct Playwright page.

Investigate whether the game requires canvas focus, keyboard down/up events, specific press durations, or another browser-level input mechanism.

Verify visible player movement rather than assuming a successfully dispatched keyboard event implies successful gameplay control.

Ensure every action is associated with accurate issue and completion timestamps.

Preserve causal action-observation ordering.

Maintain compatibility with both existing DQN and behavioral cloning policies.

No agent should ever type into my active application or interfere with my normal keyboard and mouse usage.

## 5. Fully automate game lifecycle management

Reuse the existing game-over detection and reset infrastructure where appropriate.

Remove any mandatory requirement for human interaction after initial configuration.

Implement a reliable lifecycle for:

- Loading
- Start menu
- Active gameplay
- Death
- Revive screen
- Restart
- Unexpected interruption
- Frozen gameplay
- Browser failure
- Network failure

Prefer reliable DOM-based controls when available. For UI rendered entirely inside the game canvas, reuse visual template detection.

Do not fabricate DOM selectors or assume that every game interface is accessible through HTML elements.

Only confirmed gameplay frames should enter the perception pipeline and training data.

Never treat loading, advertisements, menus, or revive screens as normal gameplay.

Handle unexpected overlays conservatively. Do not click advertisements or indiscriminately interact with unknown elements.

Implement bounded timeouts, limited retries, and explicit failure reporting.

A failed environment must not permanently hang the entire evaluation process.

## 6. Support multiple independent game instances

Implement configurable parallel environments using Playwright browser contexts or separate browser processes.

Initially investigate a shared Chromium browser with one isolated browser context and one page per environment.

Benchmark separate browser processes if shared-browser contexts introduce focus, rendering, timing, or stability problems.

Each environment must maintain independent:

- Game state
- Browser storage and cookies
- Keyboard inputs
- Lifecycle state
- Episode timers
- Player tracking history
- Obstacle tracking history
- Observation encoder history
- Previous-action state
- Reward calculations
- Random policy state
- Evaluation logs

Never share mutable tracking or observation history across game instances.

Ensure an action sent to environment A cannot affect environments B or C.

Ensure resetting one game does not reset another.

Verify isolation experimentally rather than relying exclusively on browser-context documentation.

Investigate background tab throttling, rendering suspension, and document visibility behavior. Use browser configuration changes only when needed and supported by actual measurements.

Do not assume isolated browser contexts automatically eliminate rendering throttling.

## 7. Design efficient shared inference

Running an independent copy of every YOLO model for every browser instance may waste memory and reduce throughput.

Investigate sharing model weights across environments while preserving independent perception state.

Where practical, batch obstacle and player detection across frames from multiple environments.

However:

- Never batch together tracker histories.
- Never incorrectly associate detections with the wrong environment.
- Preserve per-environment chronological ordering.
- Preserve original capture timestamps.
- Avoid unbounded inference queues.
- Do not introduce substantial waiting time merely to increase batch size.
- Avoid unsafe concurrent access to shared model objects.

Account for the fact that Subway Surfers is a real-time game. A browser waiting for inference continues progressing unless its behavior is explicitly verified otherwise.

Use bounded queues or another suitable mechanism to prevent stale observations from accumulating.

Do not sacrifice per-agent reaction time for higher aggregate throughput.

Start with the simplest reliable implementation. Introduce batched inference only if benchmarks indicate a meaningful benefit.

## 8. Implement parallel agent evaluation

Allow the user to specify the number of independent gameplay environments.

Support the following evaluation configurations:

### Configuration A: One policy, multiple environments

Load a single trained policy and evaluate it across several independent Subway Surfers games simultaneously.

For example, evaluate one behavioral cloning model across four game instances, accumulating a larger number of survival trials in less wall-clock time.

### Configuration B: Multiple policies

Evaluate different models concurrently, such as:

- Behavioral cloning model
- DQN model
- Random policy
- No-op policy

Support configurable model paths and policy assignments.

### Configuration C: Multiple independent checkpoints

Evaluate several checkpoints from the same training run to determine which performs best.

Ensure policy assignments, environment IDs, episode IDs, and checkpoint identifiers are recorded unambiguously.

Use a configurable total episode budget. Clearly distinguish total episodes from episodes per environment.

Do not let a failed worker silently reduce the intended evaluation sample.

Compare policies under equivalent gameplay configurations.

Account for the possibility that concurrently running policies experience different latency because of resource contention.

## 9. Prepare for parallel reinforcement learning

Design the environment interface so that multiple game instances can eventually collect experience for a shared RL policy.

Investigate compatibility with the existing Stable-Baselines3 DQN implementation and vectorized environment interfaces.

Do not automatically assume standard synchronous vectorization is ideal for this real-time game.

One slow environment should not force all other agents to wait indefinitely while their games continue progressing.

Evaluate the implications of:

- Synchronous versus asynchronous stepping
- Variable transition durations
- Reset delays
- Experience collection throughput
- Replay buffer integration
- Shared policy updates
- Model serialization
- Apple MPS multiprocessing restrictions
- Stale observations caused by scheduling delays

Do not implement a complicated distributed RL framework before demonstrating a stable parallel evaluation system.

If parallel training can be implemented cleanly using existing abstractions, provide an optional experimental mode. Otherwise, document the necessary next steps.

Parallel evaluation is the primary deliverable. Parallel RL training is secondary.

## 10. Benchmark scalability on my hardware

My current development machine uses Apple Silicon.

Benchmark the following configurations, subject to available system resources:

- One environment
- Two environments
- Four environments
- Eight environments only if four remain stable and resource usage permits

For each configuration, report:

- Effective per-environment FPS
- Aggregate FPS
- Decisions per second per environment
- Aggregate valid decisions per second
- Median and p95 observation age
- Median and p95 action latency
- Frame freshness
- Reset success rate
- Browser crashes
- CPU utilization
- Memory usage
- GPU utilization, when measurable
- Thermal or performance degradation during sustained operation

Do not use aggregate FPS alone to determine the optimal configuration.

Calculate actual scaling efficiency relative to one environment.

Identify the maximum practical environment count that maintains reliable individual-agent responsiveness.

For initial engineering guidance, flag configurations where p95 observation age exceeds the existing freshness limits or where per-agent decision throughput deteriorates substantially.

Do not silently weaken timing validation to make overloaded environments appear functional.

## 11. Validate live gameplay and failure behavior

Perform actual end-to-end gameplay experiments whenever the required website, dependencies, and model weights are available.

At minimum, verify:

1. One headless instance can load and play.
2. Browser-level left, right, jump, and roll produce visible movement.
3. Multiple episodes can terminate and reset automatically.
4. Two environments can play independently.
5. Inputs cannot cross between environments.
6. Resetting one environment does not affect another.
7. Browser failures are handled without corrupting other workers.
8. Interrupting execution closes browser resources cleanly.
9. Existing desktop gameplay remains functional.
10. Existing trained models remain compatible.
11. Gameplay continues when the user works in another application.

Use automated tests for deterministic functionality and real gameplay tests for claims concerning actual game behavior.

If the current behavioral cloning model is unavailable, use no-op and random policies for initial backend verification.

Do not fabricate performance results.

## 12. Integrate into existing terminal commands

Extend our existing scripts rather than creating a collection of unrelated standalone programs.

A proposed interface could resemble:

```bash
python scripts/rl.py check --backend headless

python scripts/rl.py benchmark --backend headless --workers 1

python scripts/rl.py benchmark --backend headless --workers 2

python scripts/rl.py benchmark --backend headless --workers 4

python scripts/rl.py evaluate --backend headless --workers 4 --model PATH --episodes 100
```

These commands are illustrative. Inspect the existing CLI and choose the cleanest compatible implementation.

Support configurable:

- Backend
- Game URL
- Number of workers
- Policy type
- Model path
- Episode count
- Maximum episode duration
- Random seed
- Output directory
- Optional debugging visualization

Default to conservative resource usage.

Normal headless operation should not save every gameplay frame or produce enormous logs. Preserve selected failure samples and configurable diagnostic outputs.

Maintain compatibility with existing desktop commands.

## 13. Reporting and live monitoring

Provide lightweight terminal reporting showing:

- Active environments
- Completed episodes
- Current policy assignments
- Current survival times
- Mean and median survival
- Best survival
- Decisions per second
- Observation latency
- Reset failures
- Worker failures

Avoid excessive terminal spam.

Save machine-readable evaluation summaries and per-episode results.

Ensure results remain recoverable when execution is interrupted.

Do not introduce an unnecessary dashboard or web server.

## 14. Repository constraints

Strictly follow these requirements:

- Work exclusively on main.
- Never create branches.
- Make at most ONE commit.
- Keep Python files under 500 lines.
- Minimize new files and directories.
- Integrate with existing infrastructure wherever reasonable.
- Preserve the existing README content.
- Preserve imitation learning and DQN functionality.
- Do not change the observation schema unnecessarily.
- Do not rewrite perception algorithms.
- Do not introduce unnecessary dependencies.
- Do not commit generated models, browser caches, recordings, or large binary files.
- Preserve existing user changes.
- Run the complete automated test suite.
- Keep implementation simple and maintainable.

## 15. Final deliverables

Provide a technically precise report containing:

1. Whether the actual Subway Surfers build works in headless Chromium.
2. Whether hardware acceleration is available.
3. What was implemented and which files changed.
4. Which capture method was selected and why.
5. Actual single-instance and multi-instance benchmark results.
6. Verified input and environment isolation results.
7. Automatic reset reliability.
8. Recommended number of parallel environments for my hardware.
9. Actual automated and live test results.
10. Known limitations, unresolved failures, and unverified assumptions.
11. Exact installation and execution commands.
12. Any steps requiring my manual interaction.
13. Whether parallel RL training is ready or requires additional work.

The completed system should allow me to launch autonomous Subway Surfers agents, continue using my computer normally, and obtain reliable gameplay evaluations without manually supervising Chrome.

Do not prioritize elaborate architecture over working functionality. First prove one headless game works, then prove two independent games work, then scale based on actual measurements.
## Verified headless gameplay results

The Poki Las Vegas build `90a06ba8-9354-4bb2-9b5e-3b9ca53cbb9b` ran in
headless Chromium on the Apple M1. Full Chromium reported ANGLE Metal hardware
rendering. Playwright's headless shell reported SwiftShader software rendering.
Live screenshots confirmed that the browser's arrow inputs moved the player
left and right, jumped, and rolled. In a two-context test, only the intended
page received the key, and the other game kept rendering when the first
page reloaded.

The headless backend uses the existing Gymnasium environment, YOLO models,
observation encoder, and timing limits. Poki's fullscreen layout provides a
native 1428×822 canvas. A live check completed first-run onboarding, detected two
game overs, and restarted automatically between rounds. The review rerun
credited 3.28 and 6.31 seconds of survival. Earlier onboarding attempts varied
in duration and sometimes timed out.

### Apple M1 benchmark

Each run requested four no-op episodes total with a 2.5-second limit and
cropped CDP JPEG capture. The samples include fresh profiles, startup and
resets. Some overlapped with a tutorial investigation.

| Workers | Episodes completed | Median decisions/s per episode | Aggregate decisions/s including startup and resets | Highest episode p95 observation age |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 4.31 | 0.989 | 222 ms |
| 2 | 4/4 | 3.06 | 0.739 | 321 ms |
| 4 | 1/4 | 3.03 | 0.140 | 180 ms for the surviving worker |

**Use one worker by default on this M1.** Three of four workers failed the
500 ms freshness limit, so the four-worker latency statistic describes one
surviving worker. Eight workers were not tested. The two-worker run also
measured median times of 87 ms for screenshot capture, 13 ms for JPEG decode,
and 27 ms for obstacle inference. These diagnostic runs do not establish
steady-state render FPS or sustained resource and thermal performance.

A separate two-worker run completed four mixed-policy episodes, with both
workers running no-op and random policies. Interrupting another benchmark
after its first episode preserved the completed result and returned exit code
130. The full automated suite ran 312 tests with one skip and no failures.

### Run it

From the repository root with the project virtual environment set up:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m playwright install chromium

.venv/bin/python scripts/rl.py check --backend headless \
  --capture-method cdp-jpeg --episode-seconds 45

.venv/bin/python scripts/rl.py benchmark --backend headless \
  --workers 2 --episodes 4 --episode-seconds 2.5 --capture-method cdp-jpeg

.venv/bin/python scripts/rl.py evaluate --backend headless \
  --workers 1 --episodes 5 --policy random --capture-method cdp-jpeg
```

After installing Chromium, the verified run required no manual browser
interaction. The bundled calibration completes the tutorial by default for
check and evaluation. Short benchmarks skip it by default and should not be
used to compare policy survival. CDP JPEG keeps the native canvas dimensions
and measured lower latency than PNG in these trials. Use `--capture-method
page` for an independent screenshot timeout in single-process runs.

A compatible trained DQN checkpoint is needed for a live learned-policy
comparison. Behavioral cloning policy loading, shared inference, parallel RL
training, and sustained scalability measurements remain open. The
[RL implementation and verification guide](docs/rl.md#headless-gymnasium-backend-and-evaluation)
describes the files, calibration, measurements, and limitations in more detail.

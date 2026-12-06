Implement mixed headed/headless execution for the distributed Ape-X architecture.

The intended configuration is one visible Chromium actor for live monitoring and an arbitrary number of headless Chromium actors running in the background.

Requirements:

- Support configurable total actor count and headed actor count.
- Default to one headed actor and all remaining actors headless.
- Allow zero headed actors for maximum training efficiency.
- The visible actor must actively participate in training and contribute experiences to the same centralized prioritized replay buffer.
- Assign the visible actor the lowest epsilon exploration rate by default so I can observe the current learned policy.
- Synchronize the visible actor's policy parameters exactly as with all other actors.
- Ensure visible gameplay continues while the window is unfocused or covered.
- Do not use desktop screenshots or system-level keyboard controls.
- Investigate consolidating headless actors into shared Chromium browser processes with isolated contexts.
- Share YOLO model weights and inference resources where beneficial while preserving independent tracking histories.
- Keep the visible window independent of background browser failures.
- Avoid unnecessary rendering, screenshot encoding, disk writes, and model duplication.
- Support arbitrary actor counts without hard-coded limits.
- Benchmark 1, 2, 4, 8, 16, and 32 actors progressively, stopping when latency, memory consumption, or reliability becomes unacceptable.
- Measure actual valid experience throughput rather than merely counting running browser instances.
- Preserve existing observation freshness requirements.
- Do not claim successful scaling unless actual gameplay experiments demonstrate it.

The intended interface should resemble:

python scripts/rl.py train --algorithm apex --workers 16 --headed-workers 1 --steps 100000

This command should launch 15 invisible games and one visible game, all collaboratively training one shared DQN model.

Preserve the existing single-agent training and evaluation interfaces. Work exclusively on main, make at most one commit, and minimize unnecessary files and architectural complexity.

Provide actual benchmarks, verification results, exact commands, and limitations.

## Run Ape-X

Install the project requirements and the matching Playwright browser from the
repository root.

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m playwright install chromium
.venv/bin/python scripts/rl.py train --algorithm apex --workers 2 --steps 10000
```

The command starts one visible actor and one headless actor. Set
`--headed-workers 0` to run entirely in the background. Chromium may activate
a visible window when it first opens on macOS. Once open, the actor uses
Playwright's browser input and capture, with Chromium's background and occlusion
throttling disabled. Regular `train` and `evaluate` commands still use their
existing interfaces.

Actors send validated transitions to one learner. The visible actors use
epsilon 0.01 and the headless actors use values between 0.0256 and 0.40
depending on actor count. All actors read the same versioned Q-network. The
learner samples proportional to TD error, applies importance weights, and
updates priorities after each optimizer step. Time limit transitions still
bootstrap. Each actor gets a share of the requested total transition budget.
An actor error leaves the other actors running and marks the final run
incomplete. Reports include accepted transitions, policy versions, episode
ends, observation age, action latency, and peak sampled process-tree RSS.

Ape-X uses cropped CDP JPEG capture by default. It stores observations in
memory, writes model weights at checkpoint intervals, and saves replay with
the final model after stopping the actors. Specify
`--no-save` for a terminal-only run. Saved models work with `evaluate --model`.
Resume from a model with `--model` and optionally restore its Ape-X
`--replay`. The observation age limit remains 500 ms, and slow or otherwise
invalid transitions never enter replay.

### Browser and inference isolation

The earlier two-context experiment demonstrated independently routed inputs and
reloads inside one Chromium browser. That establishes context isolation for
game state. A browser process crash can still take down all its contexts.
Ape-X currently puts each actor in its own process and browser, which also
gives the visible window independent browser lifetime.

The obstacle and player YOLOs use image prediction, while the engine owns
tracking history. A shared predictor could therefore keep actor histories
independent. It would need to serialize mutable predictor and NMS state or
batch requests centrally, and account for queueing and frame transfer against
the same 500 ms age limit. This implementation retains one inference stack
per actor. Shared Chromium and shared inference have no measured throughput
advantage in the Ape-X runner.

### Live M1 benchmarks

The diagnostic runs used Playwright Chromium with CDP JPEG, fresh profiles,
32 total accepted-transition slots, and a five-second episode limit. Throughput
includes startup and resets. RSS sums the sampled learner, actor, and browser
processes, so it can count shared pages more than once. The p95 columns report
the highest actor p95 across valid transitions.

```bash
PLAYWRIGHT_BROWSERS_PATH=/private/tmp/apex-playwright \
  .venv/bin/python -m playwright install chromium --no-shell

# Run with N=1, then 2, 4, 8, 16 and 32 while timing and reliability allow.
N=1
TMPDIR=/private/tmp PLAYWRIGHT_BROWSERS_PATH=/private/tmp/apex-playwright \
  .venv/bin/python scripts/rl.py train --algorithm apex --workers "$N" \
  --headed-workers 0 --steps 32 --learning-starts 4 --episode-seconds 5 \
  --no-complete-tutorial --output "/private/tmp/apex-dec06-bundled-bypass-$N"
```

| Actors | Valid transitions | Elapsed | Valid transitions/s | Observation age p95 | Action to observation p95 | Peak tree RSS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32/32 | 27.13 s | 1.18 | 179 ms | 354 ms | 1,012 MiB |
| 2 | 17/32 | 30.72 s | 0.55 | 294 ms | 444 ms | 1,432 MiB |

The single actor completed eight optimizer updates and used a published policy
revision in gameplay. In the two-actor run, one actor completed all 16 assigned
steps and the other stopped after one when the timing guard rejected a
transition. The learner completed four optimizer updates on the admitted
experience. The two-actor failure ended the scaling ladder before 4, 8, 16,
or 32 actors.

A separate run at one actor with normal tutorial handling reached Poki's
tutorial and timed out after 94.25 s without admitting a transition. An earlier
run using `--browser-channel chrome --no-complete-tutorial` admitted 1/32
transitions in 25.51 s before rejecting a delayed transition. These failed
baselines and the short diagnostic budgets limit what the results say about
long training sessions.

The live runs used headless actors to preserve the user's active window.
The earlier headed Playwright tests verified covered-window rendering and
independent keyboard input on the same backend. The new mixed actor test uses
a local fixture to verify both modes contribute to one replay and learner.
A live mixed run remains unverified.

A final one-actor repeat used the same diagnostic command with
`--checkpoint-every 16 --output /private/tmp/apex-dec06-final-checkpoint`
in place of the original output option. It accepted 32/32 transitions in
38.70 s (0.83/s), including one confirmed death and two time limits. It
completed eight optimizer updates, wrote weights at steps 16 and 32, and
saved replay on exit. The full test suite ran 323 tests with one skip.
`TMPDIR=/private/tmp .venv/bin/python -m unittest discover -s tests`

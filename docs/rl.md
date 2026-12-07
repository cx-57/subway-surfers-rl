# Live reinforcement learning: implementation and verification

The RL subsystem reuses `ScreenSource`, `Detector`, `Engine`, player localization,
and `ObstacleTracker`. It consumes lane and pose evidence when available, but
supports unknown geometry and movement; physical collision timing is not required.
Normal `observe.py` is read-only. Explicit `--validate-controls` is a separate
diagnostic input mode; `scripts/rl.py check/train/evaluate` sends gameplay input.
The diagnostic recommendations never gate or replace DQN's selected action.

## Install and configure (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/rl.py setup
```

Setup is interactive and sends no automated input:

1. Show Chrome and select the complete gameplay crop using two clicks and Enter.
2. Play until the revive screen appears and leave it open for capture. Select
   a fixed label such as its title with two opposite clicks and Enter. Then
   select the corner you normally click to dismiss revive and press Enter.
3. Dismiss revive in Chrome using that corner. Leave the resulting menu open
   for capture, then select its START button position and press Enter.
4. Select a small static start-menu-only label, such as PRESS TO PLAY.
5. Start playing and follow the next countdown. In the gameplay screenshot, select
   a static gameplay-only HUD icon such as PAUSE, excluding changing score digits.

Setup writes ignored, machine-specific `config/rl.local.json` and
`config/rl.local.game_over.png`, plus start/gameplay UI template PNGs.
Keep the Chrome window position, crop, zoom,
theme, and game UI unchanged. Use `--config config/rl.local.other.json` for a new
configuration. macOS uses the same commands with `.venv/bin/python`; screen
recording and accessibility permissions are required.

Before running check, train, or evaluate, leave Chrome on the green PLAY menu
you captured during setup. To also start directly from PRESS TO PLAY, run
`scripts/rl.py calibrate-opening` with the project Python and select the fixed
MyTour logo and the PRESS TO PLAY click position. After a confirmed death, the backend
checks that revive is still visible, clicks the selected corner once, waits
for the calibrated menu, and clicks START. Edit `reset_commands` if
the particular game host needs extra waits/clicks/keys (e.g. dismissal of a menu).
Supported commands:

```json
[
  {"type": "hotkey", "keys": ["ctrl", "r"]},
  {"type": "wait", "seconds": 5.0},
  {"type": "click", "x": 0.5, "y": 0.8},
  {"type": "press", "key": "space"},
  {"type": "wait", "seconds": 0.5}
]
```

Click coordinates are fractions of the gameplay crop, not desktop pixels. On
macOS the reload modifier is `command`. No OCR, website DOM, or host-specific
restart button is assumed. Revive/ad screens are host-specific: configure their
handling or use the final stable death UI as the template.

Reset waits for the calibrated start-menu marker before the first configured
click. It then waits for a persistent gameplay-HUD match with visible motion
before returning the initial episode observation. Animated ads alone cannot pass
this positive UI check. Ad/loading frames do not enter the perception engine,
replay buffer, survival reward, or episode timer. The default reset timeout used by the Chrome backend is 90 seconds when not
specified in its configuration. Ads that require manual dismissal can still cause a timeout; the
agent does not guess ad close buttons or click ad content.

To upgrade an existing configuration without redoing its gameplay crop/death patch:

```powershell
.\.venv\Scripts\python.exe scripts/rl.py calibrate-ui
```

This asks for the initial start menu and an active gameplay screenshot, updates
the first start-click position and UI templates, and extends the reset timeout to
at least 90 seconds. Use the same `--config` argument as your training command.
Older configurations without these UI markers now require this calibration.

## Check, train, evaluate

```powershell
.\.venv\Scripts\python.exe scripts/rl.py check --backend desktop --episode-seconds 60
.\.venv\Scripts\python.exe scripts/rl.py train --backend desktop --steps 10000
.\.venv\Scripts\python.exe scripts/rl.py evaluate --backend desktop --model models/rl/YOUR_TRAIN_RUN/dqn_final.zip --episodes 5
```

Every command prints a countdown. Focus the intended Chrome game tab during it
and leave it visible. The check command plays **two complete no-op episodes**,
checking reset and game-over recognition; a timeout raises an error rather than
claiming detection worked. Watch this check before a longer desktop training
run. Switch away from Chrome or press Ctrl+C to stop desktop controls.
PyAutoGUI's mouse-corner failsafe remains enabled.

`--action-seconds 0.12` sets the minimum action-to-capture delay; inference,
rendering in Chrome, and DQN updates add real time. `--episode-seconds 120` bounds
each episode. At the limit the environment returns `truncated=True`, then reloads
for the next episode. Game over returns `terminated=True`. The terminal patch
must match twice over at least 0.1 seconds. Missing player boxes never mean death.
If the gameplay HUD disappears during an active episode, the backend withholds
new keys and normal perception/replay samples. It waits up to
`terminal_grace_seconds` (default 8 seconds) for positively confirmed game over
or persistent HUD recovery. Unconfirmed HUD loss aborts; it does not invent a
death. Confirmed death uses an empty terminal perception state and the last
HUD-visible sample as a conservative inferred end, excluding the logged wait
from survival credit. A recovered long interruption can still fail the normal
transition timing limit. Freshness-retry captures also require the HUD before
entering perception. Keep the HUD template/crop valid.

With the HUD still visible, after five seconds without visible motion, the watchdog waits for the game-over
marker. The timeout is 60 seconds total from the last visible motion. It sends
no keys while waiting.
If game over is confirmed, the last visible-motion timestamp becomes an inferred
episode end, and earlier provisional reward for the stationary interval is
retracted. It is a visual timing heuristic, not a calibrated death timestamp.
If no death UI appears, the run still stops as frozen. Change
`freeze_timeout_seconds` in the local config if you need a different limit.

Training uses SB3 `DQN("MlpPolicy")`, a 64/64 MLP, 20,000-transition replay buffer,
32-sample batches, learning after 500 transitions, one gradient update per four
steps, and a target-network update every 500 steps. Epsilon decreases from 1.0
to 0.05 over 30% of the requested run. DQN uses CPU; the retained detector selects MPS when available, otherwise CPU.
The player detector initially uses the obstacle detector's selected device. Useful flags include `--learning-starts`,
`--buffer-size`, `--checkpoint-every`, `--checkpoint` (YOLO weights), and `--seed`.

Resume weights, optimizer, counters and replay using:

```powershell
.\.venv\Scripts\python.exe scripts/rl.py train --backend desktop --model models/rl/YOUR_TRAIN_RUN/dqn_final.zip --replay models/rl/YOUR_TRAIN_RUN/dqn_final.replay.pkl --steps 10000
```

Resume starts a new browser episode, not the exact previous game state. Without
`--replay`, replay starts empty; prefer supplying the buffer for continued training.
Exploration decay follows SB3's combined timestep horizon for the resumed run.
Only load trusted local model/replay files (SB3 replay uses pickle).

## Observation and timing contract

RL schema v3 (revision 1) is **244 float32 values**, bounded to [-1, 1]. It is
distinct from the read-only observer's 141-value GameState vector. The
actual DQN uses `agent/rl/observation.py` and `SubwayEnv`.

- **36 global fields:** player presence, normalized box center/bottom/size,
  screen-space player velocity and its mask; one-hot lane, lane validity,
  direct versus provisional lane source, candidate lanes, four movement
  states plus a known-state mask, transition and validity masks, observation
  age, time interval, overflow counts, and five previous-action indicators.
- **Six lane slots:** two per left/center/right lane, each with 26 fields.
- **Two unknown-lane slots:** preserve ambiguous tracks with candidate-lane
  masks. Additional tracks are counted in overflow features rather than
  silently represented as confident occupants of an arbitrary lane.
- **Each obstacle slot:** presence/observed, all seven object classes, confidence,
  normalized screen-space horizontal/vertical position and size, player-relative
  displacement and its validity, bottom-edge approach velocity and validity,
  age since last sighting, association ambiguity, lane source, and candidates.

Per-lane slots are ordered by fresh detections first, descending box bottom,
then track ID. This proximity heuristic is NOT physical distance or a
calibrated time to collision. Existing geometry candidates are preserved.
When no geometry estimate exists, the shared live observer's screen-lane
heuristic supplies a **provisional** hypothesis; uncertain multiple lanes or
ambiguous associations go into unknown slots, never multiple confirmed lanes.
Known movements come from state observations, not previous keyboard actions:
the visual tracker now estimates running, jumping and rolling, but frequently returns UNKNOWN. See [player tracking](player.md).

Velocity inputs come from consecutive compatible player boxes at most one second
apart or from fresh, unambiguous obstacle tracks; stale tracks retain their last
box but not current relative-position or velocity validity. The encoder resets
player history at every episode. Values and intervals are clipped with explicit
presence/validity masks. The full ordered schema (including revision and action
order) is saved with model and run metadata. Replay must retain its original
`.replay.pkl` filename and corresponding `.schema.json` sidecar. Both model and
replay schemas are checked before loading. Earlier unrevisioned v3 checkpoints
are incompatible even though their dimensions match. A future demonstration
recorder must call the same encoder and reset it between sessions; it must not
treat the observer's separate 141-value vector as RL observations.

Actions are `0=no-op, 1=left, 2=right, 3=jump/up, 4=roll/down`. A tap is immediately
released. The selected action goes directly to the game during training and
evaluation. Start a fresh policy and replay buffer for v3 revision 1. Prior
v2 and unrevisioned v3 checkpoints remain preserved but incompatible.

Capture timestamps and action issue/completion times use `time.monotonic()`.
The backend captures a new frame only after the action completes plus the action
delay. There is no pre-action capture queue. Each transition records both action
timestamps, observation timestamp/age, sample interval, reward, and termination
reason. Observations older than 0.5s, source observations stale before a tap, or
transitions over two seconds abort instead of entering replay, except for a
confirmed terminal transition whose logged grace wait is excluded from that limit.
Exception handling
marks the environment as requiring reset and saves the completed replay data.

Reward is elapsed observed survival seconds minus **1.0** on game over. This
accounts for variable step duration; DQN still uses its usual fixed per-transition
discount (0.99), so this is an initial approximation to a real-time control task.
No reward depends on guessed lanes, action success, or uncalibrated TTC.

## Outputs and evaluation limits

Use `scripts/rl.py train --backend desktop --no-save` for an in-memory run with terminal output.
This mode creates no training output directory, logs, or checkpoints. The
trained policy and replay changes are lost when that process exits.

Each run has a new directory under `models/rl/` (or a new `--output` directory):

- `dqn_<step>.zip`, `.replay.pkl`, `.schema.json`: periodic snapshots.
- `dqn_final.*`: final weights/replay/schema, also saved on interrupted learning.
- `progress.csv`: SB3 losses, exploration rate, episode rewards and lengths.
- `episodes.monitor.csv`: per-episode Monitor metrics.
- `transitions.jsonl`: timestamped actions, rewards and timing/lifecycle metrics.
- `training.json`, `config.json`, `observation_schema.json`: run metadata.

Periodic checkpoints become due at the configured interval and save before the
next episode starts. This keeps disk writes out of the live action loop. The
replay files use gzip compression, and the loader also accepts earlier
uncompressed replay files.

Evaluation alternates the order of random and deterministic DQN episodes on the
same instance. It writes individual rows to `evaluation_episodes.jsonl` and means,
standard deviations, truncation counts, and the DQN-minus-random survival
difference to `evaluation.json`. Both policies use identical timing/reward limits.
Random proposals are uniform over all five actions and reach the game directly, as do DQN actions. Python seeds do not seed the
external Chrome game, so these are repeated live trials, not matched seeded game
states. An inaccurate death template can inflate survival for either policy.
Review the check run and truncation counts before interpreting improvements.

`SubwayEnv` depends on a small backend interface (`reset`, `act`, `observe`,
`close`), with no global perception state. Each backend owns its detector/capture,
engine, lifecycle detector and controls. The desktop implementation allows one
active backend per process and binds input to the selected Chrome window on
Windows (Chrome process on macOS). Separate game tabs do not count as isolated
instances. Future browser-isolated backends can implement the same interface and
be supplied to vectorized environments without changing observations or rewards.

## Automated verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```

Tests check Gymnasium/SB3 compatibility, unknown-geometry feature preservation,
terminal recognition, focus and timestamp failures, and actual DQN gradients,
replay, checkpoint round-trip and random comparison against a deterministic
test fixture. These are infrastructure checks, not a game-playing benchmark.

API references: [SB3 custom environment contract](https://stable-baselines3.readthedocs.io/en/master/guide/custom_env.html)
and [DQN](https://stable-baselines3.readthedocs.io/en/master/modules/dqn.html).


## Implementation reference

The canonical feature order and defaults live in `agent/rl/observation.py`
and `agent/rl/learning.py`. The earlier detailed change record, exact feature
table and historical implementation discussion remain in
[Git history](https://github.com/cx-57/subway-surfers-rl/blob/01c0ef7dba0d825621c989e993b7cca4c72a55a1/docs/reinforcement_learning.md).

## Local verification

1. Run `python -m compileall -q agent scripts tests` and
   `python -m unittest discover -v` in the project environment.
2. Evaluate the real detector with `scripts/distance.py` on all validation
   images, not a subset.
3. Replay original frames and verify that the 244-feature vector is finite,
   preserves unknown masks and matches the DQN input.
4. Record a fresh live session; inspect obstacle lanes, player lanes, latency
   and HUD handling. Check actual avoidance rather than assuming commanded
   movement happened.
5. Run `scripts/rl.py check --backend desktop` and a bounded DQN smoke test only after the
   lifecycle check passes. Report missing dependencies or failed steps.

The [full historical acceptance protocol](https://github.com/cx-57/subway-surfers-rl/blob/cd1d105b8d918241d8132f83b651dc52e10471a4/docs/reinforcement_learning.md)
and [November 30 results](https://github.com/cx-57/subway-surfers-rl/blob/cd1d105b8d918241d8132f83b651dc52e10471a4/docs/verification_20261130.md) remain available.
No live DQN success or imitation-learning readiness is established by a static
refactor. Current screen-lane estimates remain provisional; automatic rail
extraction is removed. Never mix older rail-derived replay with current
horizontal features despite matching vector dimensions.

## Headless feasibility probe (December 5, 2026)

The first implementation stage adds `scripts/rl.py probe`. This is a bounded
browser experiment, not a Gymnasium backend or an evaluation/training command.
Existing desktop commands, observations, reward rules and model loading are
unchanged. No branch or commit was created, and the task README was preserved.

Install the browser dependency and its browser separately:

```bash
.venv/bin/python -m pip install playwright==1.65.3
.venv/bin/python -m playwright install chromium
.venv/bin/python scripts/rl.py probe
```

The default URL is the user-confirmed `https://poki.com/en/g/subway-surfers`.
The default browser channel is full Chromium in headless mode. `--browser-channel
shell` compares Playwright's headless shell; `chrome` uses installed Chrome in a
separate automation session. The probe never attaches to your ordinary browser,
uses desktop screenshots, or sends system keyboard/mouse events.

The command saves `probe.json`, initial/final page PNGs, and optionally four
arrow-input PNGs in a new ignored `models/evaluation/headless_probe_*` folder.
An existing output directory is never overwritten. Console errors and failed
requests are bounded; partial reports survive errors and interruption. An overall
timeout bounds the experiment. These diagnostic screenshots are excluded from
perception, replay buffers and training data.

For the inspected build only, the initial PRESS TO PLAY point was at approximately
50% canvas width and 65% canvas height. Explicitly opt into this inspected click
and four arrow taps:

```bash
.venv/bin/python scripts/rl.py probe \
  --canvas-url .gdn.poki.com/ --probe-click 0.5 0.65 --probe-actions \
  --capture-method canvas --probe-seconds 1
```

Click coordinates refer to the actual canvas, not the desktop or outer page.
Reinspect the menu after a build/layout change before reusing them. No automatic
ad dismissal or unknown-element clicks are attempted. `--canvas-url` must select
exactly one iframe containing exactly one canvas before inputs can be delivered.
`--viewport WIDTH HEIGHT` sets CSS pixels at device scale 1; images are decoded
directly to uint8 BGR without resizing. `--capture-method page`, `canvas` and
`cdp` select page PNGs, element PNGs and CDP page PNGs respectively. Each method
uses PNG decoding; none is yet selected for the production backend. No direct
WebGL canvas extraction is implemented or claimed to work.

### Measured evidence and limits

On this Apple M1 MacBook Air, Chromium 159.0.8154.6 loaded the actual Las Vegas
game, build `90a06ba8-9354-4bb2-9b5e-3b9ca53cbb9b`, inside game ID
`5dd312fa-015f-11ea-ad56-9cb6d0d995f7`'s nested Poki iframe. The outer page
returned HTTP 200. The default Playwright shell reported ANGLE SwiftShader
software rendering. Full Chromium reported
`ANGLE (Apple, ANGLE Metal Renderer: Apple M1, Version 15.6.1 (Build 24G90))`.
This establishes that hardware rendering is available in the tested full
headless Chromium configuration; MPS availability alone would not establish it.

A throwaway live experiment visibly showed gameplay, left/right movement,
jumping and a crouched roll after browser-only arrows. The game iframe reported
`document.visibilityState == 'visible'` despite there being no visible browser
window. These are short visual checks, not a controlled input accuracy study or
a sustained test while the user works in another application. Initial shell
console errors included an HTTP 401 and Poki ad-library initialization messages;
the actual game nevertheless loaded.

A separate integrated-command sample captured five 836×470 canvas frames in
1.087 seconds: 4.60 captures/s, median/p95 capture latency 206/233 ms and PNG
decode latency 5.2/13.9 ms. All five pixel hashes differed. The final screenshot
showed a revive offer, so these numbers include a gameplay/death transition and
**are not valid gameplay throughput or a scaling benchmark**. Pixel changes can
come from UI animation; the report deliberately separates screenshot counts and
changed-frame intervals and leaves gameplay verification false. Browser key issue
and completion timestamps are recorded, but screenshot changes alone never mark
an action successful.

The 1428×822 outer viewport produced an embedded 836×470 canvas with surrounding
Poki UI. It is incompatible with simply reusing the existing full-game desktop
crop and template coordinates. Establish a reproducible fullscreen game layout
and verify matching UI calibration before passing headless frames into the
existing perception engine; do not stretch this canvas to fit the old crop.

The automated suite ran 302 tests successfully, with one existing skip, using:

```bash
TMPDIR=/private/tmp .venv/bin/python -m unittest discover -s tests
```

The macOS hardware queries need execution outside this agent's restricted
sandbox. The canonical temporary directory avoids an existing `/var` versus
`/private/var` path-equality failure. Seven new deterministic tests cover pixel
and timestamp preservation, input targeting requirements, invalid options,
measurement summaries, partial failure reports and protection against accidental
gameplay certification. They do not substitute for actual browser experiments.

## Headless Gymnasium backend and evaluation

Use the fullscreen calibration bundled in `config/rl.headless.json`. This
configuration pairs a 1428×886 viewport with the 1428×822 game canvas. The
backend validates the canvas geometry before sending game input. If Poki restores
fullscreen on navigation, it leaves the toggle alone. A different game URL or
layout requires matching UI markers and crop coordinates in `--config`.

```bash
.venv/bin/python scripts/rl.py check --backend headless \
  --complete-tutorial --capture-method cdp-jpeg --episode-seconds 45

.venv/bin/python scripts/rl.py benchmark --backend headless \
  --workers 2 --episodes 4 --episode-seconds 2.5 --capture-method cdp-jpeg

.venv/bin/python scripts/rl.py evaluate --backend headless \
  --workers 2 --episodes 10 --complete-tutorial \
  --policy random --policy dqn=models/rl/YOUR_RUN/dqn_final.zip
```

With the bundled calibration, headless check, evaluate, and train follow
the visible first-run arrow prompts and wait for the completion message before
handing control to the policy. Short benchmarks skip tutorial completion by
default. Use `--complete-tutorial` to include onboarding in a benchmark or
`--no-complete-tutorial` for an explicit diagnostic bypass. Rollouts that
include the introductory tutorial should not be used to rank policy survival.

The worker runner accepts `noop`, `random`, and `dqn=PATH`. Use repeat
`--policy` arguments for multiple checkpoints, or `--model` for one DQN
checkpoint across the workers. `--episodes` is the total episode budget
across all workers and policies. Assignments rotate policies among workers as
the episode budget allows. An evaluation with no model or policy uses
random actions. A benchmark uses no-op by default. The desktop evaluation
retains its existing per-policy episode argument and comparison behavior.

Each worker owns a Chromium process, browser context, perception models and
tracking state. The worker writes each completed episode to a separate JSONL
file as it finishes. The coordinator writes a combined JSONL and JSON summary,
including missing episode IDs and worker errors. A worker failure results in
an incomplete run and a failing exit code. Only selected failure screenshots
are saved. The code can load schema-compatible DQN checkpoints with the
existing loader. The repository has a demonstration recorder and encoder but
does not have a behavioral cloning policy loader to connect here.

Full Chromium uses the GPU renderer described in the feasibility section.
Page PNG is the conservative default. The cropped CDP JPEG option keeps the
native dimensions and reduces capture and decoding overhead, with lossy
compression. Selected latency statistics refer to successfully sampled frames
and action boundaries. They do not measure the browser's render rate. Neither
the 0.5 s observation freshness limit nor the environment's transition timing
limits were relaxed.

The two-context live isolation test recorded ArrowLeft only inside the target
iframe. Both pages produced distinct screenshots across the action interval.
Reloading page A caused no navigation in page B, whose capture continued to
change. The worker runner uses separate processes so a browser failure can
be reported independently of its peers.

The single-worker integration run confirmed two automatic resets and two
244-feature no-op rollouts that ended at a 2.5 s time limit. An earlier death
check lost the HUD when Poki transitioned to its New High Score screen. The
backend then gained a calibrated marker for that screen alongside the revive
marker. The subsequent live `check` completed onboarding and both automatic
round starts, confirming game over twice after 4.90 and 6.59 seconds of
credited survival. The end screen appeared roughly seven seconds after each
collision, and that wait was excluded from survival. An earlier onboarding
attempt timed out. Tutorial completion and terminal UI coverage still need
longer validation across fresh profiles and game builds.

### Short worker comparison on Apple M1

Each CDP JPEG run requested four no-op episodes total with a 2.5 s limit.
These were short diagnostic rollouts in fresh profiles. Some overlapped with
a tutorial investigation, so the timings are directional and do not isolate
steady-state contention.

| Workers | Completed | Elapsed | Median decisions/s per episode | Aggregate valid decisions/s including startup and resets | Observation age, median of episode medians / max episode p95 | Action to observation, median of episode medians / max episode p95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4/4 | 47.52 s | 4.31 | 0.989 | 99 / 222 ms | 222 / 345 ms |
| 2 | 4/4 | 43.33 s | 3.06 | 0.739 | 180 / 321 ms | 308 / 473 ms |
| 4 | 1/4 | 71.18 s | 3.03 | 0.140 | 146 / 180 ms | 278 / 578 ms |

The two-worker aggregate rate was 75% of the one-worker rate, or 37% scaling
efficiency relative to ideal doubling. Three of four workers in the last run
failed the freshness limit, with final observation ages of 530, 840 and 880 ms
after recovery attempts. The four-worker latency row reflects the survivor only.
Two workers can run concurrently, but one is the practical default for reaction
speed on this hardware based on these runs. Eight workers were not tested.

For the two-worker run, the median of per-episode medians was 87 ms for capture,
13 ms for JPEG decode and 27 ms for obstacle model inference. The largest
per-episode p95 values were 144, 38 and 53 ms respectively. The corresponding
PNG two-worker run completed all four episodes but reached 436 ms p95 observation
age and 1,468 ms p95 action-to-observation latency in its slowest episode.
Parallel evaluation has a worker watchdog. The synchronous CDP request used
in single-process check and train has no independent protocol timeout. Use
`--capture-method page` when a per-screenshot timeout is required.
A PNG one-worker run under competing load failed the observation freshness
check. These samples do not isolate encoding cost and do not establish
browser render FPS, sustained GPU or memory utilization, or thermal performance.

A compatible retained DQN checkpoint was unavailable in the local model folders.
The existing automated DQN tests exercise matching schemas, predictions, and
checkpoint loading. A live learned-policy comparison remains unverified.
Parallel experience collection and training are still separate work. The live
game advances through inference and scheduling delays, making synchronous
vectorized stepping a poor default until sustained freshness is measured.

The regression suite ran 312 tests, with one existing skip. This
includes the existing desktop and Gymnasium contracts plus new tests for
browser input routing, crop preservation, action timing, fullscreen reset,
tutorial prompt handling, terminal screen confirmation and total episode allocation.

A review rerun completed four short episodes across two live workers, with both
workers running both no-op and random policies. Interrupting a separate live
benchmark after its first completed episode retained that result, marked the
summary interrupted, and returned exit code 130.

## Visible Playwright windows

Playwright is the default for gameplay commands. Add `--headed` to show one
Chromium window per worker, or use `--backend desktop` explicitly for the
legacy path. Playwright's Chromium defaults keep background timers and occluded
renderers active. Page-local input and capture do not request desktop focus.
macOS can activate a Chromium window when it is first created.

The 1428×822 game canvas fills the calibrated portion of the browser page.
Headed CDP capture detects a uniform native density difference and corrects
the screenshot scale in Chromium. The backend rejects unexpected dimensions
before they reach perception. The diagnostic `probe --headed` reports the raw
capture sizes for its selected method. See the [current README](../README.md#m1-verification)
for the headed/headless comparison and background-input results.

## Grouped headless Chromium for concurrent Ape-X

`--contexts-per-browser` controls the number of headless actors per Chromium
instance for Ape-X training, headless benchmark, and headless evaluation.
The default of 1 retains the original browser per actor. With four headless
actors, 2 starts two shared browsers and 4 starts one. The coordinator owns
loopback Playwright servers. Each actor connects with its own client and
creates a separate context, page, and CDP session. A visible actor in a
mixed Ape-X run keeps its own browser. Closing one client or reloading its
page leaves the other actor contexts open. A shared browser failure affects
all contexts in that browser. See [Playwright's connection and context
behavior](https://playwright.dev/python/docs/api/class-browser).

### How the research applies

| Approach | Application here |
| --- | --- |
| [Ape-X](https://arxiv.org/abs/1803.00933) | Keep independent asynchronous actors, versioned weights, and the current centralized replay buffer. This lets a slow context avoid blocking the other actors. |
| [EnvPool](https://arxiv.org/abs/2206.10558) and [Sample Factory](https://www.samplefactory.dev/07-advanced-topics/batched-non-batched/) | Separate data collection from learning and measure possible batching. A running browser cannot wait at a batching barrier like a simulation. Adding queues can consume the freshness budget before an actor can act. |
| [OpenAI Universe](https://openai.com/index/universe/) | Treat the rendered game as asynchronous and measure end-to-end pixel age. This setup pairs an action with a later observation and keeps the existing 500 ms freshness guard. |
| [Playwright server connections](https://playwright.dev/python/docs/api/class-browsertype#browser-type-connect) and [CDP screenshot capture](https://chromedevtools.github.io/devtools-protocol/tot/Page/#method-captureScreenshot) | Share browser infrastructure and retain a page-local capture and input channel. CDP capture time combines pipeline scheduling, encoding, and transfer; the Python side can separately time Base64 and image decoding. |
| [Ultralytics prediction and batching](https://docs.ultralytics.com/modes/predict/) | Test batched detection only if measured inference warrants it. Measure the wait to fill a batch and validate equivalent detections before consuming those observations. |
| [PyTorch MPS](https://docs.pytorch.org/docs/stable/notes/mps.html), [Apple Core ML](https://developer.apple.com/documentation/coreml/mlcomputeunits), and [ONNX Runtime Core ML EP](https://onnxruntime.ai/docs/execution-providers/CoreML-ExecutionProvider.html) | MPS targets the GPU. Core ML exposes compute unit selection, including the Neural Engine, subject to model and operator support. Compare device traces and end-to-end accuracy before switching providers. This change does not export models or assume Neural Engine execution. |

### Profiling and comparison

The Ape-X `training.json` now includes per-actor accepted transitions, the
stage of any actor failure, rejected step attempts, startup latency, and
credited gameplay time divided by elapsed actor time after the first reset.
The learner reports replay insertion and optimizer timings separately. Actor
profiles include browser startup, first and later resets, capture round
trip, encoded bytes, decoding, obstacle and player inference, tracking,
player localization, lane estimation, observation encoding, action dispatch,
terminal UI matching, and queue delay. Policy selection includes any
weight refresh or exploration sampling. A terminal UI wait includes polling
and is reported independently of the matching calculation. Some fields are
nested, so their durations should not be summed.

Latency summaries give median, p90, p95, p99, and the maximum across all
observed samples. The percentiles use the latest 2,048 samples for each
metric. Evaluation also includes accepted decisions before a recoverable
worker failure. A worker killed before reporting can lose the final partial
episode. Tree RSS includes Chromium and Node subprocesses and can count
shared memory more than once. System available memory and swap are
machine-wide. Process CPU estimates derive from processes seen in
consecutive samples, so short-lived subprocesses may be missed. GPU
utilization and thermal state are not provided by the current sampler.

Use identical build, viewport, actor budget, policy, capture method and
episode settings across runs. The example runs the one, two, and four
actor baselines first, followed by the grouped four actor runs. Supply a
calibrated and authorized game URL and write to a new output directory for
each repeat.

```bash
for layout in 1:1 2:1 4:1 4:2 4:4; do
  workers=${layout%:*}
  group=${layout#*:}
  .venv/bin/python scripts/rl.py train --algorithm apex --headed-workers 0 \
    --workers "$workers" --contexts-per-browser "$group" \
    --steps "$((workers * 100))" --seed 0 --learning-starts 16 \
    --capture-method cdp-jpeg --episode-seconds 45 \
    --game-url "$AUTHORIZED_GAME_URL" --canvas-url "$GAME_IFRAME_MATCH" \
    --config "$CALIBRATED_CONFIG" --output "$NEW_OUTPUT_DIR/$workers-$group"
done
```

Keep failed runs in the comparison. Use the first four simultaneous
successful gameplay actors as the starting point for longer runs and
compare observation age and throughput across time windows before choosing
a topology.

### December 7 local checks on Apple M1

Four local canvas contexts each received only its assigned arrow and
kept separate local storage. All four animated and could be captured.
Reloading and then closing actor 0 left the other three running. This
passed for one, two, and four contexts per browser. The check used a
160×120 test canvas served on loopback.

A separate loopback test drove the full 1428×822 browser capture,
perception models, observation encoder, and Ape-X learner. The page
contains animated rectangles and independent UI markers. An initial
one- and two-actor run accepted 10/10 and 20/20 transitions at 0.71 and
1.46 transitions/s respectively, including startup. With four actors before
policy warmup, four, two, and one browser admitted 0/40, 1/40, and 37/40.
The failed runs reported source observations already stale at action time
or that an action-to-frame interval fell outside the existing timing gate.

Each policy now executes one forward pass before its browser starts real-time
gameplay. The following repeat used ten transitions per actor.

| Chromium instances | Contexts each | Valid transitions | Valid transitions/s including startup | Peak sampled tree RSS | Highest actor p95 observation age |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 40/40 | 3.31 | 2,672 MiB | 210 ms |
| 2 | 2 | 40/40 | 2.50 | 2,256 MiB | 479 ms |
| 1 | 4 | 40/40 | 2.49 | 1,835 MiB | 326 ms |

One shared browser reduced sampled tree RSS in this repeat. Four browser
instances delivered higher short-run throughput. The two-browser fixture
came close to the freshness limit. These are short, non-replicated runs
of an inexpensive local drawing load, and do not establish the fastest
topology for Subway Surfers.

Local experiment commands and raw reports are retained under
`/private/tmp/subway-context-isolation-dec07.py`,
`/private/tmp/subway-grouping-apex-fixture-dec07.py`,
`/private/tmp/subway-grouped-apex-1796647135693241000`, and
`/private/tmp/subway-grouped-apex-1796647365625246000`. For example:

```bash
PYTHONPATH=. PLAYWRIGHT_BROWSERS_PATH=/private/tmp/apex-playwright \
  .venv/bin/python /private/tmp/subway-context-isolation-dec07.py
PLAYWRIGHT_BROWSERS_PATH=/private/tmp/apex-playwright \
  .venv/bin/python /private/tmp/subway-grouping-apex-fixture-dec07.py 4:4 4:2 4:1
```

The supplied URL was the public Poki listing. No new automated gameplay
was run there. The four-actor gameplay requirement still needs a calibrated
test build or permission to automate the public deployment. Benchmark
telemetry and the current Chromium, detection, and replay behavior are ready
for that test. [Poki website terms](https://poki.com/en/c/terms-of-use)

### Sustained local run and process grouping

`--actors-per-process` is an independent Ape-X setting for the number of
headless actors in a Python process. Every actor thread has its own Playwright
client, policy, perception models, trackers, and episode state. The setting
defaults to 1. It groups the Python runtime and library overhead without
sharing mutable model or tracking objects. A Python process failure affects
its actors. [Playwright's per-thread client requirement](https://playwright.dev/python/docs/library#threading)

A longer fixture run requested 112 transitions, 28 per actor, using one
Chromium browser and a four-second episode limit. Four Python processes
accepted 16 transitions and then reported four timing failures. The remaining
slots were unattempted. System swap was already 5,253 MiB at startup and
reached 7,276 MiB during the run. One Python process accepted 85 transitions
and recorded valid transitions from all four actors in a common 6.10-second
window. Two actors completed all 28 steps. The other two hit the
500 ms pre-action guard at 501 and 502 ms. The process tree peaked at
1,560 MiB sampled RSS and the host's swap usage reached 5,864 MiB.
These were consecutive runs with different host load. The change in swap
usage does not isolate the cause of the timing failures.

`--timing-retries` lets a training actor start a new episode after a bounded
number of timing rejections in one run. It defaults to 0, which is useful for
baseline comparisons. Other failures remain fatal for that actor. A rejected
transition never advances its replay budget, and neither freshness nor
transition duration limits change. The common actor window is computed from
each actor's first and last accepted transition. The per-actor counts inside
that window use the latest 2,048 accepted timestamps from each actor.

The two extended runs are in
`/private/tmp/subway-grouped-apex-1796647469366121000` and
`/private/tmp/subway-grouped-apex-1796647687674824000`. Both also
completed two grouped evaluation episodes. The fixture supports longer runs
and process grouping with environment variables.

```bash
PLAYWRIGHT_BROWSERS_PATH=/private/tmp/apex-playwright \
  FIXTURE_ACTORS_PER_PROCESS=4 FIXTURE_TIMING_RETRIES=3 \
  FIXTURE_STEPS_PER_ACTOR=28 FIXTURE_EPISODE_SECONDS=4 \
  .venv/bin/python /private/tmp/subway-grouping-apex-fixture-dec07.py 4:4
```

The final local run used one Python actor process, one Chromium instance,
four contexts, and a retry budget of three. It completed **112/112 fresh
transitions**, 28 per actor, with zero timing retries and two time-limit
resets per actor. The actor overlap was 9.09 seconds, containing 26, 27, 25,
and 27 accepted transitions respectively. The learner performed 28
updates. The rate was 4.72 transitions/s including startup, peak sampled
tree RSS was 1,367 MiB, and the highest actor p95 observation age was
223 ms, with a 267 ms maximum. The two-worker shared-browser evaluation
also completed both episodes and accepted 14 decisions. Reports are under
`/private/tmp/subway-grouped-apex-1796647825660527000`. The unit test
exercises recovery separately by injecting a timing rejection.

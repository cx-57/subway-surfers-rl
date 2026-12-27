# YOLO gameplay controller

This is the original object-detection route, using your already-trained
`models/class/best.pt` and `models/player/best.pt`. The default reactive controller needs no training. The optional DQN
learns actions from live YOLO observations using the existing Ape-X learner.
Both paths use the same browser, detections, HUD checks and input verification.

## Run it

From the repository root on your Mac, using Python 3.10–3.12:

```bash
git pull --ff-only
bash runner/run.sh
```

A dedicated `.venv-yolo` environment installs compatible dependencies, checks
torchvision NMS, loads **both real local checkpoints**, installs Chromium,
and runs unit and browser integration tests. The workflow then measures five
real no-arrow-input rounds and ten real autonomous controller rounds.
It uses the existing calibrated game canvas and isolated persistent browser
profile (~/.subway-surfers-rl/pixel-bc-profile). It never accesses your personal
Chrome profile. Leave the keyboard alone once autonomous trials begin.

On a new profile, the workflow watches for the calibrated tutorial prompts.
It follows only recognized prompts, checks the arrows reached the game, and
waits for results before moving that session to `tutorial/`. A fresh process
measures the no-input baseline. If the game does not save tutorial progress or the prompts change,
complete it manually in the same dedicated profile. Use this fallback and
play normally until you see the results screen:

```bash
bash runner/setup.sh
.venv-yolo/bin/python -m runner --headed --policy observe --seconds 120 --output results/yolo-manual
bash runner/run.sh --policy dqn
```

To check the installation, both models, checkpoint reload and the offline
Chromium control fixture without opening the game:

```bash
bash runner/run.sh --policy dqn --check-only
```

To use an existing compatible Chrome installation instead of downloading
Chromium, append `--executable "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"`.
The checks use the requested device, image size and browser binary.
Use the same executable for manual setup and gameplay.

If Python selection or the accelerator is a problem:

```bash
PYTHON_BIN=python3.12 YOLO_VENV=.venv-yolo312 bash runner/run.sh --device cpu
```

For an independent shorter direct autonomous trial, without the comparison:

```bash
.venv-yolo/bin/python -m runner --headed --policy reactive --episodes 5 --seconds 120 --output results/yolo-direct
```

Use a different output directory for each run. `--imgsz 640` restores the
training-resolution detector if your computer is fast enough; the default
is 640 on MPS/CUDA and 512 on CPU. Both sizes use the same checkpoint.
A smaller size is a speed/accuracy trade-off, not proven better accuracy.

## Train and evaluate the DQN

From the repository root, run:

```bash
bash runner/run.sh --policy dqn --output results/yolo-first
```

The script installs the extra dependencies, checks a real optimizer update
and checkpoint round trip, and runs the local Chromium fixture. It then
measures five no-input rounds, trains for 30 live rounds (900-second budget),
and evaluates the saved model for ten new rounds with exploration disabled.
Use a fresh output directory. Training from scratch is experimental.
Thirty rounds are a starting budget, not evidence of convergence.

```bash
# Evaluate only, with the same no-input baseline.
bash runner/run.sh --policy dqn --model results/yolo-first/train-dqn/dqn.zip

# Continue from the saved weights, optimizer, step count and prioritized replay.
bash runner/run.sh --policy dqn --resume results/yolo-first/train-dqn/dqn.zip --train-episodes 100 --train-seconds 3600
```

Only load trusted SB3 checkpoints and replay files. Keep the matching
`.schema.json` next to the model and the `.replay.pkl` for resume.
An archive of results is not itself a policy. The adapter retains the
existing RL feature order, uses provisional lane estimates, and leaves
unmeasured movement fields unknown. Older policies may see different
feature distributions. Resuming starts a new browser run and RNG stream.

The DQN selects noop, left, right, jump or roll. It uses the existing CPU
64×64 MLP, prioritized replay and Double DQN target. Exploration falls
from 1.0 to 0.05 over 10,000 transitions. Each reward is elapsed observed
seconds minus 1 on terminal. An action needs a later observation within
250 ms of the source frame. Vetoes, stale frames and missing HUDs interrupt
the sequence. If a continuous fade leads to a confirmed end screen within
the configured grace period, the first missing HUD frame marks the end
of gameplay. The 250 ms transition limit still applies at that boundary.
The fade earns no survival reward. A recovery, stale capture, gap over
250 ms or missing confirmation cannot qualify as a confirmed fade.
The learner processes eligible transitions between rounds,
after matching input events and observing a timely terminal. Updates start
at 64 transitions and run every fourth step. Target weights sync every 500.
The detector weights remain fixed. This runner uses one browser.

Inspect `workflow.json` and `train-dqn/summary.json` for the exact stage,
transition count, terminal count and optimizer updates. Failed quality checks,
incomplete training or zero updates prevent checkpoint publication.
A frozen policy must meet the same evaluation gates as the reactive one.
The fixture checks mechanics only. Real DQN survival on this runner has
not been measured.

## How the reactive controller works

1. **Capture:** Chromium's compositor pushes real canvas screenshots with
   timestamp metadata into an overwrite-only latest-frame slot.
2. **Perception:** the trained obstacle YOLO identifies the seven obstacle
   categories; the separate player YOLO localizes the runner in the center
   crop. Neither model is retrained. Inference is warmed before starting.
3. **Track:** associate obstacle boxes across fresh frames; estimate apparent
   approach velocity; normalize geometry and preserve ambiguous lane sets.
   A recently missed object remains a blocking hypothesis for up to 220 ms.
4. **Decide:** avoid an approaching obstacle in the current lane using an
   adjacent clear lane first. Jump over the compatible low barriers or roll
   under an overhead barrier only when lateral alternatives are occupied.
   Trains/ramp trains are treated as blocking conservatively. No unsupported
   collision physics, reward hacks or unconditional key spam.
5. **Verify input:** reject stale observations and changed HUDs; wait to see
   lateral displacement before issuing another lane change. Check that every
   issued gameplay arrow actually reaches the game iframe, and that no
   unexpected manual arrows contaminate autonomous trials.
6. **Evaluate:** count only recognized terminal rounds. The comparison passes
   if the learned perception + deterministic controller beats no-input
   median and reaches at least 10 observed seconds median on the ten requested
   controller rounds. A partial round is reported separately rather than
   counted as a death. This target is not a promised outcome.

Noop and controller use the identical detector/capture pipeline. Any trial
with insufficient fresh data is invalid: at least 8 usable decisions/sec,
90% fresh recognized HUD observations, 90% decisions delivered within 200 ms,
and p95 input completion age at most 250 ms, with all key events accounted for.
The workflow exits 0 only if the gameplay target is met, 1 for infrastructure/
quality failure, and 2 for incomplete or below-target controller behavior.

Results live in a short `results/yolo-*/` directory: `workflow.json`,
per-run `summary.json`, per-frame decisions/boxes/timings, and end screenshots.
Inspect the exact error in the summary if a trial fails. The old model and
calibrated templates stay unchanged. Game updates/skins, camera displacement,
roof travel, detector occlusion and false positives can still affect physical
lane estimates. The controller cannot guarantee perfect survival.

## Reproducible verification

```bash
.venv-yolo/bin/python -m runner.check
PYTHONPATH=. .venv-yolo/bin/python -m unittest discover -s tests -p test_yolo_runner.py -v
PYTHONPATH=. .venv-yolo/bin/python tests/smoke_yolo_runner.py
.venv-yolo/bin/python -m runner.replay /path/to/your-recording.mp4 --device cpu --imgsz 512 --output results/yolo-replay
```

The unit tests include the six existing reviewed lane-development cases,
one-to-one tracking, brief missed detections, action/cooldown decisions, stale
capture, key integrity, and acceptance rules. The Chromium smoke test uses
abstract colors and a stub detector, verifies all four real trusted key
directions, auto-start/restart, a no-input comparison and rejection of slow
capture. It does **not** measure game performance.

Both original models were loaded and replayed on 108 frames from a
saved real-game recording; the player was detected on 106 frames, with
104 provisional lane observations. This is a detection-coverage measurement,
not accuracy. CPU two-model median/p95 inference was approximately 49/95 ms
at 512 pixels in the test environment. No real autonomous game score on the
user's Mac was measured.

### Live transport diagnosis (December 25)

A real game launch initially failed on a persistent 800×600 compositor
surface despite fullscreen CSS dimensions of 1428×886. The headless
browser now explicitly matches its native window to the configured
viewport. Incorrect-size frames invalidate the last observation and are
discarded; persistent mismatch still fails, rather than processing
miscalibrated coordinates. The browser also disables service workers
for reproducible capture and route handling. Each run records
`geometry_drops` and a last calibrated screenshot for failure diagnosis.

With the fix, the actual North Pole map opened and received gameplay
input. A diagnostic run on a separately calibrated 960×554 canvas
(960×618 viewport, local test config) verified all seven of seven
issued gameplay arrows. The CPU/software-rendered environment achieved
5.5 usable decisions/sec and 327 ms p95 action completion age; it did
**not** pass the existing 8 Hz / 250 ms acceptance gates, and no completed
successful autonomous survival trial was established. The experimental
smaller viewport and UI threshold were not made production defaults.
No detector weights were changed.

### Live checks on December 26

On a fresh profile, closing Chromium at the tutorial completion banner
caused the tutorial to repeat. Waiting for the results screen fixed that
in a live restart test. All ten tutorial arrows in that test were verified.
The next launch reached a normal no-input round, and the runner confirmed
the end screen after the HUD disappeared. The pulsing continue prompt
also needed a second comparison on verified high-score screens. The
banner alone never authorizes a key.

On this software-rendered Linux browser, the first no-input round at
384 pixels produced 4.9 usable decisions per second. That fails the 8 Hz
requirement. A successful installation test does not establish that the
machine can run the live game at the required speed. Check `capture_fps`,
`decision_hz`, and `inference_ms` in the trial summary. When capture itself
falls below 8 FPS, reducing detector resolution alone may not be enough.

### Measure the YOLO to DQN handoff

With the DQN dependencies installed, run this from the repository root.
Use a fresh output directory each time.

```bash
.venv-yolo/bin/python -m runner.replay results/clip-01.mp4 --benchmark-dqn --limit 108 --output results/speed
```

Both detectors process the same frame. On an accelerator, the runner reads
the two sets of coordinates, labels and confidence scores together. On CPU
it reads the packed rows directly. The policy uses in-memory features, with
no file access between detection and action selection.

In a live DQN summary, `box_unpack_ms` measures reading and normalizing the
detections. `box_to_dqn_ms` includes that work, the return from the detector
thread, any final HUD check, tracking and feature encoding. `dqn_policy_ms`
measures the remaining policy work until action selection. These overlap
with existing timing fields. Use `action_completion_age_ms` for elapsed
time from the browser frame to a completed arrow press.

The replay benchmark runs synchronously with a fresh DQN and reports
`detectors_through_policy_ms` on accepted frames. Check `stale_skipped` too.
It never trains the model or sends keys. Browser and keyboard latency
require the live test.

### Trace a live decision

Run `bash runner/run.sh --policy dqn` as usual. Each trial records a
`latency` section in its `summary.json`, including failures. Inspect the
baseline first if training never started. For an independent diagnostic
after DQN setup, use a fresh output directory and leave the keyboard alone.

```bash
.venv-yolo/bin/python -m runner --policy train-dqn --headed --episodes 6 --seconds 140 --output results/timing
```

The independent trial starts a new learner. It requires a tutorial-cleared
profile and uses the normal quality checks. A short trial may collect too
few transitions to produce a checkpoint.

* `latency.ms` reports count, median, p95, p99 and maximum per stage.
  `timing.jsonl` holds one record per inference attempt. Join on `seq` with
  `frames.jsonl` for the boxes, proposed action and actual action. Summaries
  and the timing file are written after capture stops.
* `latency.all_capture_ms` includes every consumed observation, even those
  rejected for age before inference. It covers compositor delivery, scheduling
  the frame acknowledgment and checking geometry, JPEG unpacking, decoding,
  cropping, hashing and waiting for the consumer. The browser acknowledgment
  runs in the background. A failed or timed-out reply stops the stream.
  The compositor timestamp excludes any time before the frame was produced.
* Detector time includes worker scheduling, each prediction call, box reads
  and return to the event loop. These are host timings. Accelerator work
  can finish during later calls. The trace adds no GPU synchronization.
* Policy time covers tracking, state construction, encoding, transition
  handling, Q-network inference and selection. Stale or vetoed attempts
  can lack later measurements. Check sample counts and the trial counters.
* `frame_to_keydown` ends at the trusted key listener in the game iframe.
  `frame_to_press_return` ends when Playwright returns. The latter remains
  the quality check. Browser clocks are translated to host time, so small
  signed offsets are possible. Only matched inputs contribute keydown times.
* `keydown_to_next_frame` ends at the first newer compositor timestamp
  consumed by the loop. `keydown_to_next_consumed` includes delivery and
  waiting. These cannot establish when the game displayed the movement.
* `end_round` includes replay inserts, optimizer steps and any target sync.
  An empty training stage means no samples. Totals and components overlap.
  Use measured end-to-end percentiles instead of adding stage percentiles.
* `latency.bytes` gives logical sizes for the compressed viewport, cropped
  BGR image, detector tensors and DQN vector. These exclude protocol
  overhead and do not imply a device copy. Timing samples cover frames
  submitted to the detector. Overwritten frames and other skips are
  accounted for separately in the summary.

### Arrow delivery and simulation checks

During autonomous gameplay the runner sends keydown and keyup in order on
the same Chromium session without waiting for a separate round trip before
issuing the release. It waits for both acknowledgements and never retries
keydown. Menu and tutorial controls still use the original transport.

A unique matching trusted keydown inside the dispatch window establishes
when an arrow reached the game. Only a full press acknowledged within
250 ms of the source frame can use that timestamp. Otherwise the runner
keeps the conservative return time. An ambiguous or missing event still
fails the input checks. Read `effect_timestamp` in the frame log alongside
`frame_to_keydown` and `frame_to_press_return` in the timing file. A key
event alone cannot prove the player completed a move.

Use the following commands from the repository root.

```bash
bash runner/run.sh --policy dqn --check-only
PYTHONPATH=. .venv-yolo/bin/python tests/sim_yolo_dqn.py
```

The first command checks the original detector weights, unit tests and an
offline Chromium fixture. The fixture verifies trusted down/up pairs for
every gameplay arrow, round resets, rejection of stalled capture and a
temporary training and evaluation cycle.

The second command simulates three seeded runs of 6,000 ticks each with
two barrier classes, jump and roll. Correct actions extend the episode.
The test uses the original state encoder, network, rewards, prioritized
replay and target synchronization. It tests a saved network on 200
held-out examples per seed, then checks replay restoration. Output is
fraction correct on this two-cue exercise. No synthetic data goes to
the live checkpoint, and these scores do not measure game survival.

### CPU load and slow menus

The launch scripts default OpenMP workers to passive waiting. The detector
uses one PyTorch CPU thread by default and reapplies the limit when each
predictor starts. This leaves CPU time available to Chromium. The installation
check reports the effective count after warm-up. Compare on your machine with
`YOLO_CPU_THREADS=2 bash runner/run.sh --policy dqn --check-only`.
That setting controls CPU work, including CPU operations when using MPS.

Canvas discovery has a three-minute budget. When a menu geometry lookup
takes time, the runner checks the newest frame again before clicking.
A changed or stale menu blocks the click and increments
`menu_changed_during_lookup`. Gameplay deadlines remain unchanged.

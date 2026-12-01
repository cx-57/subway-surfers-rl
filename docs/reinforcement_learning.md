# Live reinforcement learning: implementation and verification

The RL subsystem reuses `ScreenSource`, `Detector`, `Engine`, player localization,
and `ObstacleTracker`. It consumes lane and pose evidence when available, but
supports unknown geometry and movement; physical collision timing is not required.
Normal `observe_live.py` is read-only. Explicit `--validate-controls` is a separate
diagnostic input mode; `scripts/rl.py check/train/evaluate` sends gameplay input.
The diagnostic recommendations never gate or replace DQN's selected action.

## Install and configure (Windows PowerShell)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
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
.\.venv\Scripts\python.exe scripts/rl.py check --episode-seconds 60
.\.venv\Scripts\python.exe scripts/rl.py train --steps 10000
.\.venv\Scripts\python.exe scripts/rl.py evaluate --model models/rl/YOUR_TRAIN_RUN/dqn_final.zip --episodes 5
```

Every command prints a countdown. Focus the intended Chrome game tab during it
and leave it visible. The check command plays **two complete no-op episodes**,
checking reset and game-over recognition; a timeout raises an error rather than
claiming detection worked. Watch this check before a longer training run. All live
modes are headless so a preview cannot steal keyboard focus. Switch away from
Chrome or press Ctrl+C to stop. PyAutoGUI's mouse-corner failsafe remains enabled.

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
.\.venv\Scripts\python.exe scripts/rl.py train --model models/rl/YOUR_TRAIN_RUN/dqn_final.zip --replay models/rl/YOUR_TRAIN_RUN/dqn_final.replay.pkl --steps 10000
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
automatic visual jump/roll classification currently remains largely UNKNOWN.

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

Use `scripts/rl.py train --no-save` for an in-memory run with terminal output.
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


## Functional change record

This section documents the functional changes made by the three implementation
commits immediately before this documentation update. Historical performance
measurements are not results of these changes.

| Commit | Changes and scope |
| --- | --- |
| [428b36e](https://github.com/cx-57/subway-surfers-rl/commit/428b36eefa440b01caf7ea207505ea501ea1f3ba) | Replaced the actual RL v2 encoder (159 values, eight globally ordered objects) with v3 (244 values, eight lane-organized slots). Added relative geometry, lane and movement validity, candidate masks, player velocity and slot overflow. Added model/replay dimension checks and initial observation tests. |
| [de3e079](https://github.com/cx-57/subway-surfers-rl/commit/de3e0796aad2d58396807ccd7d8b80d2688505f4) | Introduced v3 revision 1; validated boxes and track timestamps; separated stale/ambiguous motion from fresh motion; guarded history across gaps and box-kind changes; accepted NumPy integer action IDs; independently checked model and replay schema metadata and action-space size. Moved observation tests outside the SB3-dependent suite. Fixed timed control dispatch and HUD routing. |
| [5c120bb](https://github.com/cx-57/subway-surfers-rl/commit/5c120bb33c68db799977b9e0ea526016a71d111c) | Centralized obstacle/player checkpoint defaults across detector, observer, Chrome RL backend and evaluation CLI. Replaced missing legacy evaluation defaults with the active seven-class checkpoint and combined dataset; routed both evaluation entry points through one CLI. Updated guides and evaluation CLI tests. |

No changes to the YOLO weight bytes, training hyperparameters, reward formula,
DQN action mapping, or core `SubwayEnv.step()` lifecycle were made in these
three commits. No imitation-learning recorder, behavior-cloning trainer or
imitation-initialized Q-network exists yet. The warning and recorded collision
timing changes in earlier commits `686a723`, `c9375ab` and `f95f009` are
described in [perception validation](perception_validation.md), not attributed
to the v3 encoder. The cleanup did not prove those warnings generalize.

### Actual RL data path

```text
ChromeBackend -> ScreenSource -> Detector (obstacles)
                             -> Engine / PlayerEstimator (player YOLO if present)
                             -> ObstacleTracker / GameState
                             -> SubwayEnv / ObservationEncoder
                             -> SB3 DQN MlpPolicy
                             -> ChromeBackend.act -> ChromeController
```

The backend constructs a new detailed Engine per episode with
`automatic_geometry=False`; it does not use the lightweight LiveEngine as its
RL backend. Both paths share the tracker/player implementation and detection
configuration. The v3 encoder imports the screen-lane helpers from
`agent/live_inference.py`, not the diagnostic action recommendation.
`GameState.to_vector()` remains a separate 141-value diagnostic schema.

Detector defaults are defined in `agent/detection.py`:
`DEFAULT_OBSTACLE_CHECKPOINT` points to
`models/blocking_train_audited/weights/best.pt`;
`DEFAULT_PLAYER_CHECKPOINT` points to `models/player_detector/best.pt`.
The learned player localizer runs on the central 28%-72% horizontal crop,
uses a 384-pixel inference size, 0.15 confidence threshold and one detection
maximum, then maps the box back to full-frame coordinates. Its full-body label
does not establish ground contact. A missing player checkpoint may lead to
different localization behavior; report it rather than silently treating that
run as equivalent. Detector class validation also supports historical class
orders, so an explicitly selected older obstacle checkpoint is not evidence
that all seven current classes are working.

### Exact v3 revision 1 feature layout

The canonical machine-readable definition is
`agent.rl.observation.schema()`, with ordered `FIELDS`,
`version=3`, `revision=1`, `shape=[244]`, `dtype="float32"`,
bounds [-1,1] and the five ordered action names. Indices below are zero-based
and inclusive.

| Global indices | Ordered field names | Definition |
| --- | --- | --- |
| 0-4 | player_present, player_center_x, player_bottom, player_width, player_height | Valid box flag; (x1+x2)/(2W), y2/H, (x2-x1)/W, (y2-y1)/H; zero geometry when box absent/invalid. |
| 5-7 | player_vx, player_vy, player_velocity_known | Difference of consecutive normalized box centers divided by elapsed seconds; signed image-widths/heights per second; mask if valid. |
| 8-13 | player_left, player_center, player_right, player_lane_valid, player_lane_observed, player_lane_provisional | One-hot selected lane; direct PlayerState.lane takes priority; otherwise estimated_lane requires a valid box. Unknown has all lane bits and validity zero. |
| 14-16 | player_candidate_left, player_candidate_center, player_candidate_right | Validated, deduplicated lane candidates; a selected lane supplies a candidate only if none were supplied. |
| 17-21 | player_running, player_jumping, player_rolling, player_on_train, player_movement_known | One-hot upstream movement if in MOVEMENTS; UNKNOWN is all zeros. No action-to-pose conversion. |
| 22-23 | player_transitioning, player_transition_known | Boolean upstream transition flag, or screen-lane diagnostics fallback; unknown is masked. |
| 24-25 | observation_age, dt | Observation processing age and elapsed source time, seconds clipped to [0,1]; dt is zero after reset. |
| 26-30 | unknown_lane_count, unknown_lane_overflow, lane0_overflow, lane1_overflow, lane2_overflow | Counts divided by 10 and clipped to [0,1]; overflow counts tracks beyond available slots, including unknown tracks beyond two. |
| 31-35 | previous_noop, previous_left, previous_right, previous_jump, previous_roll | Previous executed action one-hot; reset defaults to NO_OP. This is action intent/history, not measured motion. |

Slots follow the global block:

| Indices | Slot |
| --- | --- |
| 36-61 | lane0.slot0 |
| 62-87 | lane0.slot1 |
| 88-113 | lane1.slot0 |
| 114-139 | lane1.slot1 |
| 140-165 | lane2.slot0 |
| 166-191 | lane2.slot1 |
| 192-217 | unknown.slot0 |
| 218-243 | unknown.slot1 |

Each slot has the following 26 ordered fields, relative to its start:

| Offset | Field(s) | Definition |
| --- | --- | --- |
| 0-1 | present, observed | Occupied slot, current non-missed detection. Empty slots are all zero. |
| 2-8 | blocking_train, ground_barrier, overhead_barrier, bush, small_obstacle, pillar, ramp_train | Class-ID one-hot in this exact order. Ramp and blocking train differ. |
| 9 | confidence | Detector score clipped to [0,1], not a calibrated probability of collision. |
| 10-11 | relative_x, relative_bottom | (obstacle center x minus player center x)/W; (obstacle bottom minus player bottom)/H. Signed image-space offsets. |
| 12-15 | x_center, bottom, width, height | Normalized obstacle box geometry. |
| 16 | relative_player_known | Valid player box and non-missed obstacle; otherwise both relative offsets are zero. This does not certify the obstacle association or player identity. |
| 17-18 | approach_velocity, velocity_known | Tracker bottom-edge pixel velocity divided by H; masked if absent, nonfinite, missed or association-ambiguous. |
| 19 | time_since_seen | state.timestamp minus track.last_seen, seconds clipped to [0,1]. |
| 20 | association_ambiguous | Tracker association ambiguity flag. |
| 21-22 | lane_observed, lane_provisional | Direct KNOWN single candidate for a fresh, unambiguous track; or nonempty unverified candidate set. Neither flag asserts confirmed physical collision. |
| 23-25 | candidate_left, candidate_center, candidate_right | Multi-hot possible lane occupancy. No candidates means all zero. |

W and H are original capture width and height. All numeric features are finite
float32. Signed geometry/velocity is clipped to [-1,1]; age, size, confidence
and counts to [0,1]. Invalid scalar values fall back to zero, with presence
or validity masks where defined; the encoder does not define a validity bit
for every individual scalar.

### Lane assignment and slot selection

1. Reuse existing valid geometry candidates rather than overwrite them.
2. A single candidate enters its lane slot if association is not ambiguous;
   a KNOWN status counts as observed only when fresh and unambiguous.
3. With no candidates and a fresh track, estimate screen lanes. The provisional
   boundaries converge with box-bottom depth. If player geometry is usable,
   `obstacle_lanes()` can use the existing train/overhead-barrier path
   heuristic; otherwise use `screen_lane_candidates()` alone.
4. Multiple candidates or ambiguous associations enter the unknown bucket
   without duplicating the track across lane slots. A missed track with no
   candidates stays unknown; existing stale candidates may remain provisional.
5. Sort each bucket by non-missed first, then descending box bottom, then
   ascending track ID. Keep two entries, encode overflow and zero-fill empty
   slots. Bottom is a screen-depth heuristic, not physical proximity, and
   slot identity may change as tracks reorder or cross lanes.

The fallback is inherited from the observer's provisional heuristics, including
its camera-offset correction for certain approaching trains and overhead
barriers. It is not a new calibrated geometry model. It may still assign a
wrong lane, especially with a large train, camera shift, occlusion or ramp.
A single provisional candidate is a hypothesis, not ground truth. The actual
DQN does not consume diagnostic recommendations, hazard urgency or fabricated TTC.

### Temporal and invalid-data behavior

The encoder stores one previous player box, timestamp, image shape and box kind.
It computes center velocity only when both boxes are valid, shapes and kinds
agree and 0 < dt <= 1 second. Missing player boxes clear provisional lane
evidence and unconfirmed transition/candidate information. A direct upstream
lane or movement label is not independently revalidated by this encoder.
Invalid boxes are rejected by the player mask; invalid obstacle geometry or
future/nonfinite last_seen causes an explicit ValueError. Obstacle velocity
comes from the tracker history, not finite-differencing unstable slot IDs.
The state is saved into history only after a successful encoding. Reset
clears history. No recurrent network or frame stack was added.

Track boxes at the last sighting remain visible in the encoding when retained
by the tracker, but stale relative position and velocity are invalid. Fresh
ambiguous associations have velocity invalid, while their current box and
relative displacement can still be represented. The encoder requires strictly
increasing timestamps and valid integer action indices; NumPy integers are
accepted, booleans and out-of-range actions rejected.

### Checkpoint and replay compatibility

The model's sidecar must exactly match the JSON-normalized current schema,
including the ordered fields and actions, revision and shape. An optional
replay buffer must have its original `.replay.pkl` name and its own matching
`.schema.json` beside it; missing/invalid/incompatible sidecars raise before
SB3 deserialization. After loading, observation shape and discrete action count
are checked for the model and replay separately. The schema does not prove
that an arbitrary manually renamed or modified pickle has the claimed
provenance; only use trusted artifacts.

A schema revision changed feature semantics without changing dimensions.
Neither a v2 (159-value) nor an original unrevisioned v3 (244-value) checkpoint
or replay can be used with revision 1. Preserve old artifacts and start fresh.
Do not fix an incompatibility by rewriting the old schema manifest.

### Control timing and evaluation changes

The opt-in custom schedule in `agent/control_validation.py` is timed relative
to the first confirmed gameplay HUD frame. For a timed trial, a frame that
arrived on time is insufficient: actual dispatch start must also be no more
than 150 ms after its scheduled offset. A missed deadline stops remaining taps,
without catching up. The post-command sample is scheduled at least 0.6 s
after dispatch completion. The original fixed control check retains its
capture-age-based sampling convention. When a HUD configuration is supplied,
the ordinary control-check path now also uses LiveEngine and its gameplay
visibility flag; without a HUD filter the ordinary check remains a diagnostic,
not validated death recognition. The 150 ms limit concerns dispatch start,
not when the game processes the event.

This validation controller is separate from RL. The RL backend checks focus,
captures after action completion, waits for the configured terminal UI and
handles freezing/truncation as documented above. The 2026-11-30 acceptance run
demonstrated that moving crash frames previously entered ordinary transitions.
The backend now gates active-episode HUD loss before perception and requires
positive terminal evidence or HUD recovery. HUD loss does not itself prove
death; physical impact timing and cutscenes that retain the HUD still need
visual review.

`scripts/distance_map.py` is the canonical distance-filtered AP CLI.
`scripts/evaluate.py` invokes the same CLI when run directly, preserving
the older command. Both default to the active seven-class detector and
`data/combined/dataset.yaml`; explicit paths still work. Historical
frozen-cohort evaluation is available from the pre-cleanup Git revision, not
the current CLI. The active evaluation applies identical proximity geometry
to labels/predictions, uses a 0.001 confidence floor for AP, IoU matching
0.50, NMS IoU 0.70, and separately reports the retained 0.50-confidence
prediction subset. The latter is still AP on filtered predictions, not recall.
The active CLI does not independently verify every manifest hash or full
class-name order of the dataset, so the protocol below requires those checks
before accepting the metric.

## Codex local acceptance protocol (required before imitation learning)

This is a test assignment, not a claim that these tests have run on the Mac.
Work in the existing checkout on main only. Do not create branches, run
unbounded training, change rewards/hyperparameters, retrain YOLO, modify
labels to improve metrics, or add unrelated diagnostic infrastructure.
Preserve local work, original screenshots, checkpoints, replay buffers and
calibration. One commit at most for necessary fixes after testing; no empty
commit for a successful check. Use the actual installed dependencies, not
stubbed perception in place of real inference. Store logs in a new ignored
evaluation folder and report their exact paths. Mark each stage PASS, FAIL,
or BLOCKED, with actual commands, sample counts, output and evidence.
A missing model, recording, permission or dependency is a blocker, not a pass.

### A. Environment, repository and automated regression tests

From the repository root on macOS:

```bash
git status --short
git branch --show-current
git rev-parse HEAD
git pull --ff-only origin main
.venv/bin/python --version
.venv/bin/python -m pip check
.venv/bin/python -m compileall -q agent scripts tests
.venv/bin/python -m unittest discover -v
.venv/bin/python -m unittest tests.test_rl_observation tests.test_rl tests.test_control_validation tests.test_runtime tests.test_live_inference tests.test_perception tests.test_distance_map tests.test_evaluate -v
.venv/bin/python scripts/rl.py --help
.venv/bin/python scripts/observe_live.py --help
.venv/bin/python scripts/replay_gameplay.py --help
.venv/bin/python scripts/distance_map.py --help
.venv/bin/python scripts/evaluate.py --help
```

If local changes prevent a clean pull, preserve them and report the conflict;
do not reset or stash blindly. Install only missing/incompatible dependencies
from the pinned requirements in the project environment. Report Python,
macOS/chip, torch/Ultralytics/SB3/Gymnasium versions and actual device.
Inspect failures and skipped tests, including optional RL dependency skips.
Check every executable script imports; do not invoke destructive dataset
preparation or training as a general import test. Verify both detector defaults
and the two evaluation aliases point to existing intended assets.
Verify all 244 names are unique, shapes and dtype match Gymnasium, and
the actual model receives the same ordered vector as the encoder.

Extend regression coverage only where a real gap is found: all seven
classes, all five action IDs, deterministic slots, overflow, candidate
deduplication, stale and ambiguous tracks, missing or malformed player boxes,
malformed obstacle timestamps, shape/box-kind changes, duplicate timestamps,
post-failure history and reset. Check missing/invalid sidecars, v2 and original
v3 schema rejection, same-shape wrong revision, valid replay round-trip,
actual SB3 gradients, interruption preserving only completed transitions,
focus loss, stale capture, terminal reward correction, delayed death UI and
time-limit truncation. Exercise dispatch-start lateness even if capture was
timely, HUD loss in both control-check modes, and post-dispatch sample timing.

### B. Verify the real object and player detectors, not just imports

1. Check both default weight files are readable, have real checkpoint bytes,
   and record their SHA256 hashes. Load the obstacle checkpoint with the actual
   Ultralytics YOLO/Detector implementation. Verify its exact class order:
   blocking_train, ground_barrier, overhead_barrier, bush, small_obstacle,
   pillar, ramp_train. Load the actual player checkpoint and verify its sole
   class is player. Report device/fallback, exceptions and inference latency.
2. Check combined manifest, dataset names, split lists, image/label pairs,
   class IDs, finite normalized boxes, file hashes and train/validation
   overlap. Expected lists at this revision: 805 train and 367 validation.
   JPEGs are local, not Git-tracked; download or restore required originals
   if available, otherwise record precisely which files are missing. Do not
   recreate images or count missing labels as negative examples.
3. Run the real detector over representative original validation images
   first (including all available classes, near/far objects, partial objects,
   verified empty frames and ramps). Save native-coordinate predictions,
   scores, original images or references and review overlays separately.
   Visually check bounding boxes and class identities; verify that player
   coordinates are correctly translated back from the cropped corridor.
   Record actual positive/negative counts and failed examples, not only FPS.
4. Run the complete matched validation, with the actual default checkpoint:

```bash
.venv/bin/python scripts/distance_map.py models/blocking_train_audited/weights/best.pt data/combined/dataset.yaml
```

Inspect `models/evaluation/distance_map50_*/summary.json`. Compare
distance-filtered mAP50 and per-class AP50 to the historical reported
75.8% on 367 frames only if checkpoint and dataset match. Report number
of frames/objects/predictions and per-class sample sizes. Investigate
material regressions, missing classes, NMS failures and unexpectedly poor
small-obstacle/overhead/ramp results. A successful process exit or high AP
does not by itself establish game-ready detection. Compute fixed-confidence
(0.50), IoU >= 0.50 precision/recall and FP/FN counts on the same data;
add an all-distance comparison if practical, keeping protocols distinct.
Use visually reviewed held-out frames; identify prior inspection/selection
bias and avoid claiming independent unseen testing. For player detection,
report reviewed bounding-box IoU/localization misses/false positives and
presence separately; do not equate box presence with correct pose or lane.

### C. Real-frame RL observation verification

Use original local screenshots, not annotated MP4s as detector input.
Pick at least three representative contiguous recordings, covering lane
changes, blocking/ramp trains, ground and overhead barriers, missing/occluded
players and deaths where available. Record exact files, source frame ranges
and timestamp quality. Use the same weights, player localizer and
`Engine(settings=dict(automatic_geometry=False))` as ChromeBackend.
Create a short local test harness (temporary/ignored output, no keyboard)
with ReplaySource, Detector, LearnedPlayerLocalizer, Engine and
ObservationEncoder; set the learned localizer on the engine as ChromeBackend
does. For each frame process real pixels, encode the returned GameState,
save named feature values and state/box evidence in JSONL. Reset both engine
and encoder at reviewed episode boundaries. Use only true measured actions
if available; otherwise explicitly label previous_action as a test placeholder
(NO_OP), not human demonstrations. Approximate replay timestamps must be
reported as such.

Verify the same-lane and adjacent-lane obstacles occupy correct slots or
appropriately uncertain ones, compare signed relative coordinates manually
with image dimensions, check approach-velocity sign/magnitude against actual
tracked box motion, inspect slot ordering/overflow and masks, and assert
all 244 values are finite float32 within [-1,1]. Review all failures including
tracks lost/reacquired or boxes changing shape. Do not treat the ordinary
observer's 141-value output as proof of the RL encoding.

Create a reviewed sample of at least 30 active frames across multiple
encounters where available (more if practical). Label player lane, obstacle
lane(s), visibility and movement independently of the program's output.
Report confusion matrices, counts, conditional accuracy on assigned lanes,
unknown/ambiguous rate, and coverage. Report known and provisional estimates
separately. If 30 usable samples or a class/pose cannot be established,
state the actual sample size and why; do not fabricate annotations.
Review the previously documented right-path train collision and the earlier
overhead and ground-barrier examples if their original recordings are
available. Record first detection, lane/threat recognition, warning time,
visible impact/pass, dispatch interval and uncertainty separately.
A late warning may still be useless even if detected before impact.
An earlier warning alone does not establish successful avoidance.

For a separate detailed-observer replay smoke test:

```bash
.venv/bin/python scripts/replay_gameplay.py data/raw/session_YOUR_ID --start 1 --limit 80 --headless --video
```

Replace the placeholder with a downloaded recording. Compare overlays and
state logs to original frames; the default replay geometry differs from the
RL path, hence the separate harness above.

### D. Live read-only and timed control verification on the Mac

Use the same game host, Chrome zoom, selected gameplay crop and local RL
configuration; acquire Screen Recording/Accessibility permissions normally.
Ensure the correct Chrome window is focused for any control tests. Do not
send inputs to another app/tab or bypass OS permission checks.

```bash
.venv/bin/python scripts/observe_live.py --duration 60 --headless --gameplay-hud config/rl.local.json
```

Use a matching crop. Play manually for several rounds including all attainable
obstacle types, lane changes, jumps, rolls, a visible crash and menu/revive
screens. Review observation.mp4, states.jsonl and benchmark.json with
`scripts/review_observation.py RUN_FOLDER`. Repeat on a fresh recording
without relying only on previously inspected examples. Confirm actual player
and obstacle boxes, class labels, lane estimates, detection persistence,
observation age, measured FPS, and warning timing. Report median/p95 latency
and any stale observations or MPS fallback. HUD filtering should suppress
recommendations when the gameplay marker is absent; count recommendations
after visible crashes separately from confirmed UI loss. Do not claim the HUD
proves the instant of death. A UI disappearance or bad crop can also suppress
valid gameplay. Compare with the no-HUD read-only observer when necessary.

With user aware of automated input, exercise fixed control validation
and a custom timed trial (see [validation guide](perception_validation.md)):

```bash
.venv/bin/python scripts/observe_live.py --validate-controls --gameplay-hud config/rl.local.json --duration 35
printf '%s\n' '[[0.5,"RIGHT"],[1.4,"JUMP"],[2.3,"ROLL"]]' > /tmp/subway-verification-trial.json
.venv/bin/python scripts/observe_live.py --validate-controls --gameplay-hud config/rl.local.json --control-schedule /tmp/subway-verification-trial.json --duration 35
```

Use an appropriate starting screen and follow the program's countdown.
For the fixed check, confirm expected left/right and up/down key dispatch,
not presumed successful movement. For the timed check, inspect
`controls.jsonl` for start, command, issued_at, dispatch_finished_at, sent,
error and subsequent observation. Test HUD loss, focus loss and delayed
dispatch, verifying remaining taps stop without a burst. Verify actual
movement on video and that sampling is after dispatch. If possible, collect
matched successful/late-collision trials on the same obstacle/lane/speed and
report the supported interval; unmatched trials cannot establish a safe
keypress deadline. No diagnostic recommendation may send a DQN action.

### E. Live RL lifecycle and bounded DQN smoke test

Use existing valid calibration, or run setup/calibrate-ui if necessary.
Before each live command leave Chrome at the calibrated PLAY menu:

```bash
.venv/bin/python scripts/rl.py check --episode-seconds 60
```

Watch both no-op episodes. Require real game-over detection and successful
reset twice, not timeout/truncation masquerading as death. Observe what happens
during the collision animation, revive, ads and next start. Confirm no
post-terminal steps are recorded, no ad/menu transitions are treated as
active gameplay, stale observations abort safely, and switching away stops
input. The current watchdog uses a visual-motion heuristic; if moving
post-crash frames enter normal transitions, document and fix the demonstrated
lifecycle bug rather than assume the observer HUD protects RL.

Only after the prior stages pass, run one tiny fresh integration smoke test
in a new output directory (not a performance-training run):

```bash
.venv/bin/python scripts/rl.py train --steps 64 --learning-starts 8 --buffer-size 128 --checkpoint-every 32 --episode-seconds 30
```

Verify actual transitions, at least one gradient update, saved model/replay/
schema, correct observation and action dimensions, and nonempty finite replay.
Check each action ID mapping against actual key dispatch and the policy-selected
action in logs; use a bounded explicit test harness for actions not encountered
in the 64 steps. Do not inject rule-based choices. Compare issued/finished and
capture timestamps (>= action completion + 0.12 s), observation age <=0.5 s,
normal step duration <=2 s, terminal wait accounting and reward sum versus
observed survival minus death penalty. Check histories clear on reset.
Review live transitions around at least one collision against the recording,
including whether false survival credit was corrected. If live execution is
blocked, complete real SB3 tests with the existing FakeBackend and report
live checks as BLOCKED, not passed.

Load the new trusted checkpoint and its paired replay using
`load_model`, inspect metadata, verify both contain the expected schema
and action space, and run a bounded evaluate command using the actual path:

```bash
.venv/bin/python scripts/rl.py evaluate --model models/rl/YOUR_SMOKE_RUN/dqn_final.zip --episodes 2 --episode-seconds 30
```

This compares two random and two deterministic policy episodes. It verifies
evaluation infrastructure, not learned superiority. Test old/mismatched
sidecars on temporary copies; never alter existing checkpoints. No 5k/10k
training or hyperparameter tuning during acceptance.

### F. Final report and decision

Provide a table for stages A-E, with PASS/FAIL/BLOCKED, evidence/log paths,
exact pass/fail/skip counts, actual hardware/device and elapsed testing
metrics. Include detector class order and checkpoint hashes, per-class AP
and fixed-confidence precision/recall with sample counts, reviewed player
and obstacle lane/pose accuracy plus abstention, real frame/dispatch latency,
post-crash recommendations and lifecycle errors, model/replay checks, and
any corrections made. List unresolved issues in severity order and explain
whether they block demonstration collection, supervised training or later
RL fine-tuning. Separate verified outcomes from proposed fixes and report
any stage unable to run. If fixes are necessary, preserve behavior and
re-run affected tests and the full suite before one commit directly to main.

Acceptance is not "the tests passed" alone: the actual detector must locate
useful obstacles and player on real frames, observations must encode them
correctly or explicitly flag uncertainty, and the live environment must
handle actions/deaths/resets without corrupting training data. A class with
no reviewed evidence is unverified. Poor lane/pose evidence must be reported
and addressed or intentionally masked before relying on it for imitation.
Do not start imitation-learning training until the demonstrated data path
and feature contract are trustworthy. A successful acceptance run permits
building the timestamp-aligned human recorder next; it does not prove the
agent can play competently.

### Validation status at documentation time

Previous assistant work reported 10 isolated observation and 7 control
tests passing in a partial environment, including substitute perception
components, and source/tree integrity checks. That is not a full actual
YOLO/SB3 or Mac/Chrome test; the latest cleanup has no completed GitHub
Actions run establishing the full suite. No live gameplay or detector
accuracy measurements were executed for the three changes described above.
The historical 75.8% AP50, 17.1 FPS, nine selected lane matches and earlier
warning timings are reference measurements in the perception report, not
new acceptance results. All stages requiring the actual Mac remain pending.

### Actual Mac verification, 2026-11-30

The preceding status describes documentation time. The subsequent local run is
reported in [the complete acceptance report](verification_20261130.md), with
PASS/FAIL/BLOCKED outcomes, commands, exact measurements, evidence paths and
remaining limitations. **The overall verdict is not ready for imitation-learning
data collection.** No live policy training or imitation learning was started.

On the M1 Mac, the final full suite ran 234 tests: 231 passed and three historical
footage checks skipped. Actual MPS detector evaluation on 367 original validation
frames measured 75.780% distance mAP50; fixed-confidence nearby precision/recall
were 86.920%/86.373%. Small-obstacle coverage, pillar false positives and ramp
recall remain inadequate. All 480 original-frame RL vectors matched the actual
DQN input tensor, but selected physical obstacle lanes disagreed with provisional
slot assignments and every movement output remained UNKNOWN.

Two live no-op episodes confirmed death/reset behavior. Detailed capture exposed
post-HUD crash frames entering replay; the narrow HUD-loss/freshness-retry fix
above passed failing-first regression tests and live retesting. A warmed timed
trial dispatched all four arrows within the dispatch-start deadline, with
median/p95 active observation age 88/136 ms. Normal/fixed observation suffered
approximately four-second cold inference stalls. Roll outcome and a complete
fixed schedule remain unverified. The protocol's prior-stage gate therefore
blocks the 64-step live training/evaluation stage. A separate 64-step **FakeBackend**
SB3 test performed 14 gradient updates, saved/reloaded 64 finite replay entries
and matching weights, and checked schema incompatibilities; it is not live proof.

Evidence is under `models/evaluation/acceptance_20261130/`. Existing checkpoints,
datasets, calibration and the user's README edit were preserved. The report
also documents interrupted disk-full control captures and authorized cache
cleanup, rather than treating incomplete output as a successful trial.


## Current configuration: horizontal lane estimation restored

The intermediate commit [b7d085d](https://github.com/cx-57/subway-surfers-rl/commit/b7d085d50305fd38e0f3eb60cfab4a9e177289a8) introduced rail projection and optical-flow rail transport, plus shared two-model warm-up and a live pillar score threshold of 0.80. The rail changes have been removed at the user's direction. The normal observer uses its original depth-dependent horizontal screen columns and existing player-relative path correction. ChromeBackend again constructs Engine with no automatic rail geometry; its actual RL encoder uses the same screen-lane helpers for fresh tracks with no reviewed candidates. Explicit scoped calibration remains available to offline replay, but normal live/RL runs do not use it. The legacy automatic_geometry Boolean is accepted in older settings files but cannot enable deleted automatic rail extraction.

No rail lane diagnostics or transported geometry enter the current RL vector. Player screen-lane tracking uses existing reviewed normalized x anchors and stability/transition information; the encoder continues to read screen_lane diagnostics. A single lane hypothesis remains provisional, not a guaranteed physical lane. Missing and ambiguous tracks preserve the existing masks and slot ordering. The observation schema remains v3 revision 1, with the same 244 fields; this restores the earlier horizontal feature-generation method. Do not mix intermediate rail-derived observations/replay with horizontal runs, despite the same schema shape and revision. Use a fresh training run. No YOLO weights, rewards, DQN defaults or lifecycle guards were changed.

Retained from b7d085d: warm_models warms both learned models (discard predictions, never advance template flow or tracker histories); the live observer prints READY and records warmup_ms; ChromeBackend warms before reset. The live pillar threshold is 0.80, all other classes 0.50. Standard AP and uniform-confidence historical evaluation remain distinct from the new live operating point. The threshold's actual precision/recall and cold-start improvements still need local validation. Small obstacle remains in the detector/schema but is deferred for the first 10–30 s objective, not asserted absent.

For local checks run the full unittest suite and repeat the real-frame actual RL encoder harness in the acceptance protocol using horizontal features; compare with the earlier results. The prior selected review (7/10 obstacle matches) is evidence of remaining uncertainty, not proof of perfect horizontal lane accuracy. Do not claim live validation from a source-only change.

# Subway Surfers RL

A vision-based game-playing agent: screen capture → YOLO player/obstacle
detection → temporal tracking → lane-relative observation v3 → DQN → keyboard.
The seven-class obstacle detector distinguishes blocking and ramp trains.
The diagnostic observer is read-only by default; its recommendations never
override DQN actions.

## Setup

Use Python 3.12 from the repository root.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
.venv/bin/python -m unittest discover -v
```

On Windows use `.\.venv\Scripts\python.exe` instead. On macOS grant Screen
Recording permission to the launching terminal/editor. Explicit keyboard-control
modes also require Accessibility permission (and, for the control check,
permission to automate System Events).

## Quick commands

| Task | Command (prefix with `.venv/bin/python`) |
| --- | --- |
| Observe live | `scripts/observe_live.py --duration 60` |
| Headless video | `scripts/observe_live.py --duration 60 --headless` |
| Record original screenshots | `scripts/gameplay.py` |
| Replay screenshots | `scripts/observe_live.py replay data/raw/session_YOUR_ID --start 1 --limit 20` |
| Review observation | `scripts/review.py timeline models/evaluation/engine_live_YOUR_ID` |
| Evaluate obstacle detection | `scripts/distance_map.py` |
| Stress-test detection | `scripts/distance_map.py benchmark` |
| Rebuild combined dataset | `scripts/prepare_data.py combined` |
| Configure RL capture/UI | `scripts/rl.py setup` |
| Check RL lifecycle | `scripts/rl.py check` |
| Train fresh DQN | `scripts/rl.py train --steps 10000` |
| Evaluate trained DQN | `scripts/rl.py evaluate --model PATH --episodes 5` |
| Offline recording report | `scripts/review.py report models/evaluation --replay-encoder --output models/evaluation/offline_NEW` |
| Replay player movement | `scripts/review.py movement models/evaluation/engine_live_YOUR_ID/observation.mp4 --output models/evaluation/player_movement.json` |

### Live observation

Open Subway Surfers in Chrome. Select opposite corners of the gameplay region
and press Enter; return to Chrome during the 15-second countdown. Keep the
observer outside the selected area. Q/Esc, closing the window or Ctrl+C stops
the run. B/P/S toggle boxes, player and status. Use `--no-video` to disable the
default annotated MP4 or `--template-player` to compare the template tracker.
Use `--gameplay-hud config/rl.local.json` with the matching crop to suppress
diagnostic recommendations when the calibrated gameplay HUD is absent.

The normal observer writes a unique folder under `models/evaluation/`
containing `states.jsonl`, `observation_schema.json`, `benchmark.json` and
optionally `observation.mp4` plus its timing sidecar. The observer's 141-value
diagnostic vector is **not** the RL vector. For keyboard checks, timestamp
analysis and timed avoidance trials, see [perception validation](docs/perception_validation.md).

### Reinforcement learning

For saved-log summaries and RL feature regression checks that leave your desktop
free, see [offline evaluation](docs/offline_evaluation.md). These checks send no
input and do not require the game to be open.

Run setup for the current Chrome framing. Leave Chrome on the green PLAY
button on the post-run score screen before running the lifecycle check or
training; return to Chrome during the countdown. See the
[RL guide](docs/reinforcement_learning.md) for calibration, reset behavior,
focus checks and checkpoint commands.

The active RL encoder is **schema v3, revision 1: 244 float32 features**.
It contains player/global state, two obstacle slots per lane and two
uncertain-lane slots. DQN chooses NO_OP, LEFT, RIGHT, JUMP or ROLL directly.
Reward remains survival time minus the death penalty. Earlier v2 and
unrevisioned v3 models/replay buffers are incompatible; start a fresh run.
Keep the model, replay and their schema sidecars together. Validate locally
before a long training run.

## Models and data

Default obstacle weights:
`models/blocking_train_audited/weights/best.pt`.
Default player weights: `models/player_detector/best.pt` when installed.
Use `--checkpoint` to explicitly select another detector.
The active tree retains the two current detectors and the two historical training
seeds still referenced by source code. Retired baseline and six-class run
artifacts are recoverable from [Git history](https://github.com/cx-57/subway-surfers-rl/tree/cd49e7417e34ca0ac3969fcec9e21d2b1c6d090a/models).

The current seven-class dataset is `data/combined/dataset.yaml` (805 training,
367 validation images in the lists). Labels, split lists and manifests are
tracked; original JPEGs are local and must be available before training or
evaluation. See [dataset instructions](data/README.md).

The primary detection metric is distance-filtered mAP50, applying the same
class-specific geometry to truth and predictions. The current live cutoff is
50% confidence; the proximity thresholds are 55% box bottom/6% width for
barriers and 65%/12% for trains. These are screen-space proxies, not physical
distances. The AP calculation sweeps confidence separately from the live
operating point. Historical scores with different classes or labels are not
directly comparable.

## Current perception configuration

The live observer and Chrome RL agent use horizontal, depth-dependent screen-lane
estimates and the original player-relative train/barrier correction. Automatic rail
extraction and optical rail transport are removed. Explicit reviewed calibration
remains available for offline replay. Both YOLO models are warmed before RL reset;
the observer prints READY after warming. Live pillar detections require confidence
0.80; other classes retain 0.50. The original seven-class AP evaluation remains
unchanged. Small obstacles remain in the model and schema but are deferred for
initial readiness. See the RL guide for the current implementation and limits.

Nearby compact trains now retain multiple provisional lane candidates when stable
player-relative alignment contradicts fixed screen columns. This prevents selected
wrong single-lane assignments at the cost of additional ambiguity; it does not
establish physical-lane accuracy. See the [reviewed cases](docs/train_lane_review.md).

## Current evidence and limits

Latest lane/identity review: [live trials](docs/validation/live_lane_identity_distance_2026-12-02.md) and [distance-aware replay](docs/validation/lane_identity_distance_reevaluation_2026-12-02.md). These are availability and selected-case checks, not independent accuracy estimates.

- Seven-class distance-filtered mAP50: 75.8% on 367 validation frames.
- Saved M1 live recording: 1,031 frames at 17.1 FPS.
- Nine visually selected player-lane samples matched; they do not establish
  general lane accuracy.
- Player movement tracking now classifies RUNNING, JUMPING and ROLLING from the
  existing player detector's image crop and short motion history. It reports
  UNKNOWN when the player is obscured or the evidence is weak; it does not
  establish foot contact or train support. The current visual rules target the
  red/white-cap avatar.
- Three saved 450-frame recordings were replayed (1,350 frames). Six selected
  roll frames and three selected jump frames passed regression checks. These
  are development examples, not an independent accuracy set.
- Four bounded live Chrome trials captured 608 frames. A left-lane move was
  visually confirmed; a subsequent jump was visible and classified JUMPING in
  11 frames. A visible roll was classified ROLLING in one trial; a later roll
  behind the policeman was missed and remained UNKNOWN. Six false jump labels
  caused by lane-change hops were removed in replay after the lateral-motion
  fix. The first three trials used the earlier tracker; the last used the fix.
- **Movement accuracy is not yet quantified**: the full recordings have no
  frame-by-frame ground-truth pose labels. Prediction counts and commanded
  actions are not accuracy measures. Live rolling remains intermittent under
  occlusion. The December 2 pre-consolidation suite ran 273 tests (one skipped); the
  reorganized suite still requires a fresh local run.
- Updated diagnostic train and barrier warnings improved on saved observations,
  but latest safe keypress timing and actual autonomous avoidance remain unmeasured.
- No imitation-learning trainer is implemented yet.

See [player tracking](docs/player_tracking.md), the [recorded replay results](docs/validation/player_movement_results.json), and the [live trial results](docs/validation/player_movement_live_results.json) for methods and per-trial counts.

## Project layout

| Path | Purpose |
| --- | --- |
| `agent/` | Capture, detection/tracking, player, pipeline and read-only diagnostics |
| `agent/rl/` | Shared RL observation encoder, environment, Chrome backend and DQN |
| `scripts/` | Eight command modules for recording, observation, review, training and evaluation |
| `data/` | Labels, manifests, split definitions and local screenshots |
| `models/` | Detector weights; local RL and evaluation outputs |
| `config/` | Example calibration and player template assets; local RL configuration |
| `tests/` | Automated regression and integration tests |

Read the [architecture and development rules](docs/game_state_engine.md),
[RL guide](docs/reinforcement_learning.md) and
[perception validation report](docs/perception_validation.md) before modifying
the pipeline. Historical [player tracking](docs/player_tracking.md) and
[proximity evaluation](docs/proximity_results.md) results remain available.

Keep source images, active checkpoints and split provenance intact. Retain
historical checkpoints in Git history. Do not turn
provisional lanes or poses into confirmed measurements or override DQN actions.
Work only on main with one tested commit per change. Superseded recovery files
and development plans remain available in [Git history](https://github.com/cx-57/subway-surfers-rl/tree/53c0266bfaa75c7fd51b48cfcbd30be89b08c889).

The source modules and command entry points were consolidated without intending to change the observation or action contract. Older command names remain available in [the previous Git revision](https://github.com/cx-57/subway-surfers-rl/tree/530d66cddd2a92cd6cbcf8bea88d3d6e6fdb91c7).

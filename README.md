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
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
```

On Windows use `.\.venv\Scripts\python.exe` instead. On macOS grant Screen
Recording permission to the launching terminal/editor. Explicit keyboard-control
modes also require Accessibility permission (and, for the control check,
permission to automate System Events).

## Quick commands

| Task | Command (prefix with `.venv/bin/python`) |
| --- | --- |
| Observe live | `scripts/observe.py --duration 60` |
| Headless video | `scripts/observe.py --duration 60 --headless` |
| Record original screenshots | `scripts/gameplay.py` |
| Replay screenshots | `scripts/observe.py replay data/raw/session_YOUR_ID --start 1 --limit 20` |
| Review observation | `scripts/review.py timeline models/evaluation/engine_live_YOUR_ID` |
| Evaluate obstacle detection | `scripts/distance.py` |
| Stress-test detection | `scripts/distance.py benchmark` |
| Rebuild combined dataset | `scripts/prepare.py combined` |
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
the run. B/L/P/S toggle boxes, lane labels, player and status. Use `--no-video` to disable the
default annotated MP4 or `--template-player` to compare the template tracker.
Use `--gameplay-hud config/rl.local.json` with the matching crop to suppress
diagnostic recommendations when the calibrated gameplay HUD is absent.

The normal observer writes a unique folder under `models/evaluation/`
containing `states.jsonl`, `observation_schema.json`, `benchmark.json` and
optionally `observation.mp4` plus its timing sidecar. The observer's 141-value
diagnostic vector is **not** the RL vector. For keyboard checks, timestamp
analysis and timed avoidance trials, see [perception validation](docs/validation.md).

### Reinforcement learning

For saved-log summaries and RL feature regression checks that leave your desktop
free, see [offline evaluation](docs/offline.md). These checks send no
input and do not require the game to be open.

Run setup for the current Chrome framing. Leave Chrome on the green PLAY
button on the post-run score screen before running the lifecycle check or
training; return to Chrome during the countdown. See the
[RL guide](docs/rl.md) for calibration, reset behavior,
focus checks and checkpoint commands.

The active RL encoder is **schema v3, revision 1: 244 float32 features**.
It contains player/global state, two obstacle slots per lane and two
uncertain-lane slots. DQN chooses NO_OP, LEFT, RIGHT, JUMP or ROLL directly.
Reward remains survival time minus the death penalty. Earlier v2 and
unrevisioned v3 models/replay buffers are incompatible; start a fresh run.
Keep the model, replay and their schema sidecars together. Validate locally
before a long training run.

## Models and data

| Folder | Purpose |
| --- | --- |
| `models/class/best.pt` | Active obstacle detector |
| `models/player/` | Active player detector |
| `models/class/seed.pt` | Seven-class training seed |
| `models/evaluation/` | Evaluation outputs and reviewed annotations |

Active checkpoints are named `best.pt`. The retired three-class checkpoint remains in [Git history](https://github.com/cx-57/subway-surfers-rl/blob/2ec48964cb9c0a4210e63ebf64e807f69abea320/models/class/3class.pt). The seven-class dataset
(`data/combined/dataset.yaml`) contains 805 training and 367 validation frames.
JPEGs remain local; Git tracks labels, fixed splits and provenance. See
[dataset instructions](data/README.md). Train the detector with
`scripts/train.py`; it starts from the seven-class seed and writes a new run.

## Perception and evidence

The four core inputs are obstacle class, obstacle lane, proximity and player
lane. Movement estimates remain optional evidence. Both detectors warm before
live inference. The live cutoff is 0.50 (pillar 0.80); nearby box bottom/width
thresholds are 0.55/0.06 for barriers and 0.65/0.12 for trains. Lanes and
proximity are screen-space estimates, not physical distances or collision times.

- Historical nearby mAP50: 75.78%; precision 86.92%, recall 86.37% on 367 frames
  at the uniform 0.50 cutoff.
- Player lane: nine selected cases matched; general accuracy is unmeasured.
- Obstacle lane: six selected train cases retain the correct candidate; ambiguity
  remains. A short track-history guard preserves conflicting nearby train candidates;
  its physical-lane accuracy is unmeasured. See [lane review](docs/lanes.md).
- Player pose: partial coverage, no independent accuracy; see [player tracking](docs/player.md).
- No imitation-learning trainer or validated live DQN performance yet.

The [validation summary](docs/validation.md) links measured results
and historical evidence. Run local regression tests after any refactor.

## Project layout

| Path | Purpose |
| --- | --- |
| `agent/` | Capture, detection/tracking, player, pipeline and read-only diagnostics |
| `agent/rl/` | Shared RL observation encoder, environment, Chrome backend and DQN |
| `scripts/` | Eight command modules for recording, observation, review, training and evaluation |
| `data/` | Labels, manifests, split definitions and local screenshots |
| `models/` | Detector weights; local RL and evaluation outputs |
| `config/` | Player template assets and machine-specific RL configuration |
| `tests/` | Automated regression and integration tests |

Read the [architecture and development rules](docs/engine.md),
[RL guide](docs/rl.md) and
[perception validation report](docs/validation.md) before modifying
the pipeline. Historical [player tracking](docs/player.md) and
[historical proximity evaluation](https://github.com/cx-57/subway-surfers-rl/blob/cd1d105b8d918241d8132f83b651dc52e10471a4/docs/proximity_results.md) results remain available.

Keep source images, active checkpoints and split provenance intact. Retain
historical checkpoints in Git history. Do not turn
provisional lanes or poses into confirmed measurements or override DQN actions.
Work only on main with one tested commit per change. Superseded recovery files
and development plans remain available in [Git history](https://github.com/cx-57/subway-surfers-rl/tree/53c0266bfaa75c7fd51b48cfcbd30be89b08c889).

The source modules and command entry points were consolidated without intending to change the observation or action contract. Older command names remain available in [the previous Git revision](https://github.com/cx-57/subway-surfers-rl/tree/530d66cddd2a92cd6cbcf8bea88d3d6e6fdb91c7).

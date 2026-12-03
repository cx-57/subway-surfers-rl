# Architecture and development rules

## Active components

- `capture.py`, `sources.py`: timestamped BGR frames, live latest-frame
  capture and offline replay.
- `detection.py`, `perception.py`: shared detector defaults, class mapping,
  proximity thresholds, retained YOLO instance and incomplete-NMS checks.
- `tracking.py`, `player.py`, `player_vision.py`, `player_movement.py`: bounded
  obstacle tracks, player localization, provisional lanes and movement estimates.
- `geometry.py`: explicit scoped, reviewed calibration for offline replay;
  no automatic rail extraction or optical rail transport.
- `pipeline.py`: detailed perception engine, used by replay and RL; automatic
  rail reconstruction has been removed from all engines. It also owns
  state logging. `live_inference.py` is the lightweight live observer with
  provisional screen-lane estimation. The RL encoder reuses its lane heuristic
  when detailed geometry is unavailable.
- `hazard.py`, `rule_policy.py`: diagnostic suggestions only.
- `runtime.py`, `visualization.py`, `video.py`: observer CLI, rendering and
  timing logs. `control_validation.py` is an explicit, bounded diagnostic
  keyboard mode.
- `rl/chrome.py`, `rl/lifecycle.py`, `rl/env.py`: focused browser controls,
  calibrated UI recognition, capture boundaries and Gymnasium transitions.
- `rl/observation.py`: 244-value RL v3 revision 1; this is the only feature
  encoder intended for DQN and future human demonstrations.
- `rl/learning.py`: training, evaluation and strict checkpoint/replay schema
  compatibility. Action selection remains independent.

The two perception paths exist for different purposes; they are not
interchangeable with the same accuracy guarantees. The observer's
`GameState.to_vector()` is a 141-value diagnostic log, separate from the
RL representation. See the [RL guide](reinforcement_learning.md) for the
versioned contract.

## Evidence and calibration

Screen-space lane estimates, pixel approach velocity and proximity are
provisional; they are not calibrated collision timing. Train footprints and reliable ground contact remain unverified.
Running, jumping and rolling estimates exist but lack independent accuracy
measurements. A requested key does not prove a movement occurred.
The [validation report](perception_validation.md) records the actual evidence.

The detailed replay engine supports scoped manual calibration, optional
calibration and explicit reviewed player observations:

```bash
.venv/bin/python scripts/calibrate_lanes.py PATH_TO_ORIGINAL.jpg --output config/measured.json
.venv/bin/python scripts/replay_gameplay.py data/raw/session_YOUR_ID --calibration config/measured.json --headless --video
```

Calibration rows must be measured in the original image. Do not extrapolate
hidden lanes or reuse calibration outside its source scope. Example configs
are under `config/`. For regular live observation no manual calibration is
required. Use the matching gameplay HUD crop for menu filtering.

## Development requirements

- Preserve source-image bytes, reviewed labels, annotation corrections and
  fixed splits; do not promote visually ambiguous frames to negatives.
- Keep unique model checkpoints and evaluation provenance. Use the matching
  class order and dataset revision when comparing historical metrics.
- Prefer simple shared functions over duplicated inference or control logic.
- Preserve UNKNOWN and explicit validity masks; never manufacture collision
  deadlines or movement observations from keyboard intent.
- Keep automated controls opt-in and focused on Chrome; DQN alone selects
  gameplay actions during training/evaluation.
- Preserve current observation schema compatibility or explicitly revision it
  when semantics change. Reset temporal history at episode boundaries.
- Run the regression suite locally and report limitations of real-game
  validation. No large live training run is required to validate a refactor.

## Historical material

The superseded implementation task, initial engine report, previous code audit,
and frozen-cohort evaluation implementation are preserved in Git at
[`de3e079`](https://github.com/cx-57/subway-surfers-rl/tree/de3e0796aad2d58396807ccd7d8b80d2688505f4). The current guide replaces those planning
and audit documents; measured results remain in the separate validation and
proximity reports.

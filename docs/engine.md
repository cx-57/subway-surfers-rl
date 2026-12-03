# Architecture and development rules

## Active components

| Module | Purpose |
| --- | --- |
| `capture.py` | Timestamped capture, replay, video preview and UI matching |
| `detection.py` | YOLO inference, proximity thresholds, warmup and obstacle identity |
| `player.py`, `player_vision.py` | Player lane/movement and visual localization |
| `pipeline.py` | Live and calibrated replay/RL engines and logging |
| `lanes.py` | Shared provisional screen-lane heuristics; experimental history guard disabled by default |
| `diagnostics.py` | Scoped manual calibration, hazard estimates and read-only action suggestions |
| `state.py` | State contracts and diagnostic log vector |
| `runtime.py`, `visualization.py` | Observer, rendering and timings |
| `controls.py` | Focused Chrome input and opt-in keyboard diagnostics |
| `offline.py` | Saved-log statistics and deterministic encoder checks |
| `rl/chrome.py`, `rl/env.py` | Browser lifecycle and Gymnasium transitions |
| `rl/observation.py` | 244-feature RL encoder (v3 revision 1) |
| `rl/learning.py` | DQN training, evaluation and checkpoint compatibility |

The two perception paths exist for different purposes; they are not
interchangeable with the same accuracy guarantees. The observer's
`GameState.to_vector()` is a 141-value diagnostic log, separate from the
RL representation. See the [RL guide](rl.md) for the
versioned contract.

## Evidence and calibration

Screen-space lane estimates, pixel approach velocity and proximity are
provisional; they are not calibrated collision timing. Train footprints and reliable ground contact remain unverified.
Running, jumping and rolling estimates exist but lack independent accuracy
measurements. A requested key does not prove a movement occurred.
The [validation report](validation.md) records the actual evidence.

The detailed replay engine supports scoped manual calibration, optional
calibration and explicit reviewed player observations:

```bash
.venv/bin/python scripts/calibrate.py PATH_TO_ORIGINAL.jpg --output config/measured.json
.venv/bin/python scripts/observe.py replay data/raw/session_YOUR_ID --calibration config/measured.json --headless --video
```

Calibration rows must be measured in the original image. Do not extrapolate
hidden lanes or reuse calibration outside its source scope. The calibration tool writes the JSON. Historical example configurations are
available in [Git history](https://github.com/cx-57/subway-surfers-rl/tree/cd1d105b8d918241d8132f83b651dc52e10471a4/config).
Regular live observation does not need calibration. Use the matching gameplay HUD crop for menu filtering.

## Development requirements

- Preserve source-image bytes, reviewed labels, annotation corrections and
  fixed splits; do not promote visually ambiguous frames to negatives.
- Keep active and referenced seed checkpoints and evaluation provenance; retired
  runs remain in Git history. Use the matching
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

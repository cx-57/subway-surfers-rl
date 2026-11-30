# Subway Surfers vision

Read-only gameplay observation: YOLO obstacle detection, distance filtering,
tracking, player localization, provisional lane estimates, overlays and video.
Normal observation does not press keys or train an RL agent. An explicit
control-validation mode can send a bounded sequence of test arrow taps.

The standing requirements are in the [implementation task](docs/live_state_engine_task.md).
See the [engine report](docs/game_state_engine.md),
[player tracking results](docs/player_tracking.md),
[distance-filter evaluation](docs/proximity_results.md), and
[code audit](docs/code_audit.md) when resuming work.

## Observe live

Open Subway Surfers in Chrome, then run:

On Windows (PowerShell), use the project environment:

```powershell
.\.venv\Scripts\python.exe scripts/observe_live.py
```

On macOS/Linux:

```bash
.venv/bin/python scripts/observe_live.py
```

The observer automatically loads `models/player_detector/best.pt` when present.
Use `--template-player` to compare with the original tracker.

Click two opposite corners of the gameplay area and press **Enter**. Return to
Chrome during the **15-second countdown**. Keep gameplay visible and move the
observer window outside the selected area so it does not capture itself.

The live view needs no lane calibration. It shows current detections, the player,
and one screen-based action recommendation: jump for ground barriers/bushes/small
obstacles, roll for overhead barriers, change lanes for blocking trains/pillars,
and continue onto ramps. Lane positions are estimates; suggestions do not press
keys or claim a measured collision deadline. The 50% confidence and distance
filters still apply to recommendations. A confidently tracked ground barrier
moving toward the runner in the same lane can show a prepare-to-jump warning
before it enters the nearby zone. Distant detections remain visible, while
missing tracks and calibration diagnostics are omitted from the live overlay.

The terminal prints **CAPTURING**, **OBSERVING**, and **VIDEO ON** with the output
path. A normal run lasts about 30 seconds. Q/Esc, closing the observer, or Ctrl+C
stops it. B/P/S toggle boxes, player, and status.

Video saves by default. Each new `models/evaluation/engine_live_<run ID>/` contains:

- `observation.mp4` and `observation.json`: annotated 15 FPS review copy and timing metadata.
- `states.jsonl`: detections, tracks, player/lane estimates and fixed 141-value v3 observations.
- `observation_schema.json` and `benchmark.json`: field ordering and measured performance.

Video has no audio, is capped at 960px width without stretching, and holds frames
across capture gaps. Encoding adds work. Use `--no-video` to disable recording,
`--duration 60` to run longer, or `--start-delay 20` to change the post-selection delay.
To record without the preview window's display overhead:

```bash
.venv/bin/python scripts/observe_live.py --headless
```

## Check lane estimates and keyboard controls

Start a run in Chrome in the **center lane**, then use:

```bash
.venv/bin/python scripts/observe_live.py --validate-controls
```

Select the area as usual and return to the game during the countdown. Keep
Chrome focused and do not steer manually. This mode saves video without opening
a preview window. Relative to the first observed frame, it taps left at 5s,
right at 8s, right at 11s, left at 14s, up at 17s and down at 20s. Switch to
another app to prevent subsequent taps; the next focus check aborts the sequence.
It never activates Chrome or follows policy recommendations.

macOS needs Accessibility permission for the launching Terminal/VS Code and may
request Automation access to System Events. A failed permission/focus check stops
the test; missed deadlines are not replayed in a burst.

The usual output folder also contains `controls.jsonl`: command results and
later player/lane observations, aligned with video timestamps. Expected lanes
assume a center start and successful moves; **they are not ground truth or lane
accuracy**. Review the video for movement, collisions, respawns and candidate
lanes. Commands do not overwrite the estimator or turn UNKNOWN into confirmed
lanes. This prepares a validation recording; actual keyboard delivery and lane
correctness must be checked on that recording before autonomous gameplay.

## Record or replay screenshots

For screenshots for labeling/testing, open `scripts/gameplay.py` in VS Code and
press **F5 → Record gameplay**, or run:

```bash
.venv/bin/python scripts/gameplay.py
```

Bring Chrome forward during the first countdown. Select two corners, press Enter,
then return to Chrome during the 10-second countdown. R redoes selection; Esc
cancels. Recording stops after 120 seconds; Ctrl+C stops early. Every run creates a
new `"data/raw/session_YOUR_ID"/` with original JPEGs and metadata. Target FPS is 10;
metadata reports actual rate, dimensions and completion status. Recorder settings
are at the top of `scripts/gameplay.py`; it has no CLI options.

Replay existing footage without Chrome:

```bash
.venv/bin/python scripts/replay_gameplay.py "data/raw/session_YOUR_ID" --start 1 --limit 20
```

Replay uses the detailed geometry engine for offline review. `--headless` suppresses display, `--video` enables
video (opt-in for replay), and `--preview-every 5` saves separate overlay PNGs.
Existing recordings have approximate source timestamps derived from measured FPS;
exact timestamp files can be supplied. Run scripts with `--help` for other options.

## Models, proximity and limits

- `models/baseline/weights/best.pt`: original detector.
- `models/barriers_640/weights/best.pt`: retained three-class checkpoint for comparison.
- `models/training/weights/best.pt`: retained six-class checkpoint.
- `models/blocking_train_audited/weights/best.pt`: default seven-class detector, including ramp trains.
- `models/evaluation/`: saved test results and observation runs.

The distance filter is code, not another trained model. Shared settings live in
`agent/detection.py`: confidence **50%**, plus both box-position and width rules:

| Object | Box bottom, fraction of image height | Minimum fraction of image width |
| --- | --- | --- |
| Ground/overhead barrier | 55% down from top | 6% |
| Train | 65% down from top | 12% |

The live view shows confident detections with distant boxes muted. The shared
proximity filter selects which obstacles can lead to an action. These thresholds
approximate screen distance. Player YOLO provides the green full-body box when
its checkpoint is installed. Screen-column estimates use the framing in
`config/player_templates.json`. Logs store the provisional lane separately from a
confirmed lane, in the 141-value v3 observation schema.

The observer defaults to the seven-class detector above. Use `--checkpoint` to
test a different detector. For annotation rules and dataset counts, see the
[data README](data/README.md).

Report distance-filtered mAP50 as the primary detection metric. Run
`.venv/bin/python scripts/distance_map.py CHECKPOINT DATASET_YAML` to apply
the same class-specific proximity geometry as live observation to labels and
predictions. AP sweeps confidence; the report also includes predictions retained
at the live 50% confidence cutoff. Keep all-distance scores explicitly labeled.
Historical reports use different labels and must be compared with matching data.
The optional `scripts/train.py` keeps one conservative training configuration and
creates a separate numbered `models/training/` run; no training is needed to observe.

## Setup and checks

Use Python 3.12, select `.venv/bin/python` in VS Code, and install requirements:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -v
```

On this Mac `.venv` already links to a local environment under
`~/Library/Application Support/subway-surfers-rl/venv`, outside Desktop syncing.
For capture permission, enable Terminal or VS Code in **System Settings → Privacy
& Security → Screen & System Audio Recording**. If project reads hang, choose
**Keep Downloaded** in Finder. Runtime benchmarks detect actual hardware and
versions; current measurements do not assume a future Mac's performance.

## Data and development rules

- Preserve source-image bytes, dimensions and aspect ratios. Keep overlays/crops separate.
- `data/training/` holds the curated originals, labels and explicit 607/322 train/validation lists. `data/raw/` is for new recordings. See `data/README.md` for the cleanup record and folder layout.
- Older raw recordings may be stored in iCloud without a local download on this Mac. Download the individual clip you need for replay or relabeling. The curated training inputs are under the dataset folders.
- Label only recognizable visible extents; preserve correct labels, record corrections/provenance, and exclude ambiguous frames. Predictions are review candidates, not ground truth.
- The original recording retains its chronological train ≤780 / validation ≥850 split and gap. New clips have fixed recording-level assignments in the manifest. Never train on validation data or treat previously inspected clips as an untouched independent test.
- Use real screenshots. Compare one training change at a time with matched seeds/budgets; avoid significant rotation, perspective warp and vertical flips. Never paste objects permanently into datasets.
- Empty-label negatives need visual confirmation. Paused, obscured or ambiguous frames are not verified negatives.
- Preserve earlier checkpoints and compare partial/small-object recall, false positives and latency alongside AP. Never claim gains from relabeling alone or training accuracy.
- Keep resource use bounded and code simple. Preserve UNKNOWN rather than inventing lanes, confidence or seconds. Observation stays read-only; automated controls and training use the separate explicit RL commands.
- Prefer ordinary loops, descriptive names and one statement per line. Avoid comprehensions and anonymous functions in production code. Comment important timing, geometry, file-writing and control behavior. Keep necessary NumPy/OpenCV operations instead of reimplementing image processing.

## Reinforcement learning

RL reads gameplay through the obstacle and player detectors. DQN chooses
wait, left, right, jump, or roll, and the game receives that action directly.
RL observation schema v3 (revision 1) uses 244 float32 features: player pose and provisional
lane masks, two obstacle slots per lane, and two slots for unknown or ambiguous
lanes. It keeps all seven classes and short-term screen-space motion estimates.
These are not verified collision distances or reliable jump/roll classifications.
DQN chooses every action directly and still learns from survival and a death penalty.
Older v2 and unrevisioned v3 checkpoints and replay buffers are incompatible;
start a fresh run. Keep the checkpoint and replay schema sidecars together.

On macOS, install the RL dependencies and run setup once for each game framing:

```bash
.venv/bin/python -m pip install -r requirements-rl.txt
.venv/bin/python scripts/rl.py setup
```

Leave Chrome on the **green PLAY button on the post-run score screen**. Use the
five-second countdown to return to Chrome. Run the reset check, then return to
the green PLAY screen before starting training:

```bash
.venv/bin/python scripts/rl.py check
.venv/bin/python scripts/rl.py train --steps 10000
```

Training creates a timestamped folder under `models/rl/`. Each step is one
decision, including waiting. The transition log records executed actions, obstacle counts, and timing. Use the saved `dqn_final.zip`
with `scripts/rl.py evaluate --model PATH --episodes 5`. See the
[RL guide](docs/reinforcement_learning.md) for opening-screen setup, platform
commands, and evaluation details.

## Perception validation results

- **Detection** reached **75.8% distance-filtered mAP50** across seven classes
  on 367 validation frames.
- **Live capture** processed **1,031 frames at 17.1 FPS** in a 60-second Poki
  session on the M1.
- **Lane and pose review** found **9 of 9** lane matches on visually selected
  frames. All eight pose-labeled frames reported `UNKNOWN`, and none of the
  nine frames had a verified foot-contact point.
- **Warning timing** improved on the saved encounters. The blocking-train
  warning now appears about **0.4 seconds before the recorded crash**. The
  right-lane overhead barrier now produces a roll warning. The center-lane
  ground-barrier warning appears **375 ms earlier**, before the runner's
  successful jump. That jump began about **0.5 seconds before the barrier
  passed**. The latest safe keypress was not measured.

See the [perception validation report](docs/perception_validation.md) for the
recordings, frame timestamps, and evaluation limits.

### Reproduce the review

Validate player ground contact/animation and lane estimates through manual lane
changes, then obstacle footprints and collision/action timing on a fresh recording.

Record a round with `.venv/bin/python scripts/observe_live.py --duration 60`.
Play manually and include deliberate lane changes, jumps, and rolls. Then run:

```bash
.venv/bin/python scripts/review_observation.py "models/evaluation/engine_live_YOUR_ID"
```

Open `review_timeline.csv` beside `observation.mp4`. The generated
`review_encounters.csv` lists the first detection, nearby event, and movement
warning per track, with blank fields for events that did not occur. Check the estimated player
lane, the first detection and first nearby event for each obstacle, and when
the suggested action changes. Lane indices 0, 1, and 2 mean left, center, and
right. Times are relative to the first logged frame. For each encounter, use
the video to identify the actual lane and the last moment a move could work.
The CSV records the observer's estimates and frame age. Establish a successful
dodge time from a visible successful dodge. A crash can establish impact time.

Use `--reviewed-frames PATH.csv` with the review command to compare hand-marked
video times against captured lane, pose, and foot-contact evidence. Example
marks are under `docs/validation/`. The optional control check records both
ends of the key-dispatch interval on the capture clock so it can be aligned to
the video.

Use `--reviewed-encounters PATH.csv` to join visually reviewed passes and
crashes to the recorded warning timeline. The resulting
`review_outcome_comparison.csv` reports lead-time ranges from the marked
intervals. In the saved examples, visible jump onset led the pass by
**0.467–0.667 seconds**, and the original train warning frame came
**0.411–0.611 seconds after impact**. These ranges describe the recorded
outcomes and do not establish a deadline for the latest successful keypress.

When the capture uses the same crop as RL setup, add
`--gameplay-hud config/rl.local.json` to restrict live recommendations to
frames with the configured gameplay HUD. Use the matching crop for this option
so the HUD can be found at its configured position.

The separate RL subsystem above can train on screen-space features while that
perception validation continues; it does not depend on confirmed lane estimates.

### Record a timed avoidance trial

In the live Poki trial, the observer sent **all four scheduled taps**
and the video confirmed the right and left lane changes. Dispatch started
**109–142 ms after the scheduled offsets**. The ramp and pursuer made the
jump and roll outcomes ambiguous. The matched comparison returned
`unmatched`, so the latest safe keypress remains unmeasured.

With Chrome focused and the capture area matched to the RL setup, use the
same schedule in separate runs and vary one tap's offset at a time.
The offsets are seconds from the first confirmed gameplay HUD frame.
Wait for `TIMED TRIAL READY` before starting the round.

```bash
printf '%s\n' '[[0.5,"RIGHT"],[1.4,"JUMP"],[2.3,"ROLL"]]' > /tmp/subway-trial.json
.venv/bin/python scripts/observe_live.py --validate-controls --gameplay-hud config/rl.local.json --control-schedule /tmp/subway-trial.json --duration 35
```

The schedule accepts 1–12 taps at least 0.75 seconds apart. A trial stops
sending keys if the HUD disappears, Chrome loses focus, or the capture
misses a tap by more than 150 ms, including processing time before dispatch.
Review the video for actual movement and
obstacle clearance. The dispatch start and end times in `controls.jsonl`
bound when the key was sent. Compare trials with the same obstacle, lane,
and approach speed before interpreting a difference as a timing limit.

Compare reviewed trials with:

```bash
.venv/bin/python scripts/review_avoidance_trials.py docs/validation/avoidance_trials.csv
```

Use one row per reviewed attempt. Reuse the scenario name only when the
obstacle layout, lane, and approach speed are comparable. Mark the time
interval where the obstacle crosses the same visible reference in each
video. Use `passed` for a visible successful avoidance, `late_collision`
for a verified collision caused by the same action arriving too late, and
`ambiguous` when the action or its effect is obscured. The example contains
an ambiguous ramp approach from the live trial.

The comparison matches each row to its actual dispatch log and reports
delay relative to the marked reference. It requires a pass and a later
failure from separate recordings with nonoverlapping timing intervals.
The resulting range applies to that matched setup. Overlapping, unmatched,
or contradictory evidence leaves the timing range blank.

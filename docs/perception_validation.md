# Perception validation

## Mac acceptance follow-up, 2026-11-30

**November 30 acceptance did not pass.** The
[complete acceptance report](https://github.com/cx-57/subway-surfers-rl/blob/cd1d105b8d918241d8132f83b651dc52e10471a4/docs/verification_20261130.md) records all stage outcomes
and exact local evidence paths. The historical sections below remain historical;
they are not new acceptance measurements.

Actual default-checkpoint MPS inference on all 367 current validation originals
measured distance mAP50 **75.780%**. At confidence ≥.50 and matching IoU ≥.50,
nearby precision was **86.920%**, recall **86.373%** (412 TP, 62 FP, 65 FN).
Per-class AP50: blocking train 95.088%, ground barrier 91.363%, overhead barrier
90.250%, bush 91.250%, small obstacle 3.827%, pillar 87.102%, ramp train 71.580%.
The only nearby small obstacle was missed at the live cutoff; pillar precision
was 40.678% and ramp recall 68.750%. These are previously inspected/same-session
validation data, not evidence of unseen generalization.

The asset audit checked all 1,172 image/label pairs against the manifest and
found no missing files or hash discrepancies, with 805 train / 367 validation
and no cross-split image hash overlap. Models and labels were not changed.
Per-frame predictions, fixed-confidence errors, partial-object proxies, reviewed
overlays and checkpoint hashes are under
`models/evaluation/acceptance_20261130/`. Synchronized warmed median/p95 inference
was 13.374/14.004 ms for obstacles and 9.184/9.485 ms for the player. Normal/fixed
live observation nevertheless suffered roughly four-second cold-start stalls.

The real RL-path replay processed 480 originals from three contiguous clips;
all 244-value vectors matched the DQN tensor and passed geometry/mask checks.
Selected physical rail paths still disagreed with single provisional obstacle
lanes. Player movement was UNKNOWN in all 480 frames. Seven selected hand-marked
visible-body boxes gave median approximate IoU .5622 and 4/7 IoU ≥.50; this was
an overlay-inspected diagnostic sample, not independent player accuracy.

Recomputing the earlier right-path train case from saved states still produced
an ungated RIGHT warning at 32.111 s, after the reviewed 31.5–31.7 s crash.
The earlier LEFT warning at 31.315 s did not establish successful avoidance.
Fresh warmed HUD-gated control footage sent all four arrows; all 500 gated
frames had zero movement recommendations. Right/left lane changes and jump
were visible, while the pursuer obscured the roll. No matched latest-safe-input
interval was established. The fixed trial stopped on HUD loss before its first
scheduled tap, so the whole sequence is unverified.

Detailed live RL recording also demonstrated a separate defect: moving crash
frames entered normal transitions after HUD loss. The backend now waits without
normal perception/replay or new keys until confirmed death/HUD recovery, excludes
the wait from credited survival, and rejects HUDless freshness retries. This
fix leaves the reward formula, YOLO models and DQN settings unchanged. See the
acceptance report for failing-first tests and before/after frame evidence.

## Later evidence

- [December 2 live lanes and identity](validation/live_lane_identity_distance_2026-12-02.md)
- [Distance-aware replay](validation/lane_identity_distance_reevaluation_2026-12-02.md)
- [Player movement](player_tracking.md)
- [Selected train-lane corrections](train_lane_review.md)

Earlier live recordings, proximity lead times and reviewed avoidance examples
remain in the [complete historical report](https://github.com/cx-57/subway-surfers-rl/blob/cd1d105b8d918241d8132f83b651dc52e10471a4/docs/perception_validation.md).
The older three-class proximity report is [here](https://github.com/cx-57/subway-surfers-rl/blob/cd1d105b8d918241d8132f83b651dc52e10471a4/docs/proximity_results.md).
Their metrics do not establish current physical-lane accuracy.

## Diagnostic review commands

### Reproduce the review

Validate player ground contact/animation and lane estimates through manual lane
changes, then obstacle footprints and collision/action timing on a fresh recording.

Record a round with `.venv/bin/python scripts/observe_live.py --duration 60`.
Play manually and include deliberate lane changes, jumps, and rolls. Then run:

```bash
.venv/bin/python scripts/review.py timeline "models/evaluation/engine_live_YOUR_ID"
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

The RL subsystem can consume provisional screen-space features while validation continues; see the [RL guide](reinforcement_learning.md).

### Record a timed avoidance trial

In the live Poki trial, the observer sent **all four scheduled taps**
and the video confirmed the right and left lane changes. Dispatch started
**109–142 ms after the scheduled offsets**. The ramp and pursuer made the
jump and roll outcomes ambiguous. The matched comparison returned
`unmatched`, so the latest safe keypress remains unmeasured.

With Chrome focused and the capture area matched to the RL setup, use the
same schedule in separate runs and vary one tap's offset at a time.
The offsets are seconds from the first confirmed gameplay HUD frame.
Wait for `READY` before starting the round.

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
.venv/bin/python scripts/review.py avoidance docs/validation/avoidance_trials.csv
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

### Fixed keyboard-control check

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


## Current implementation note

The automatic rail-projection and optical rail-transport experiment in b7d085d was removed before a new real-game validation. Current live and RL lane estimates again use the original horizontal/depth-dependent screen heuristic; prior rail-based results above are historical only. Explicit reviewed offline calibration remains. Both-model warm-up and the 0.80 live pillar threshold are retained, as is the RL HUD-loss lifecycle fix. No new gameplay performance or accuracy result is claimed. Small obstacles are deferred in initial acceptance, while all seven classes remain supported.

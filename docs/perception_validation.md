# Perception validation

## Mac acceptance follow-up, 2026-11-30

**Not ready for imitation-learning data collection.** The
[complete acceptance report](verification_20261130.md) records all stage outcomes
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

## Saved live recording

I reviewed the 30-second recording in
`models/evaluation/engine_live_1795972680264700000/` against its
`review_timeline.csv` and `states.jsonl`. The observer logged 482 frames at
16.0 processed FPS on the M1. Median observation age was 98 ms and median
display age was 121 ms. The opening three seconds of the exported video repeat
the first frame across a capture gap.

The player had a bounding box in 478 of 482 logged frames. The screen-lane
estimate was left on 107 frames, center on 203, right on 126, and unavailable
on 46. Those counts measure estimator output. The video spot checks showed
the player on the right at 5 s and 15 s, on the left at 19 s, and over the
center track at 23 s, consistent with the logged screen estimates. The estimate
was unavailable around 9 s and 13 s despite a visible player. The center box
followed the player over a train around 25–29 s, but all 482 pose fields were
`UNKNOWN`. Ground contact and jump/roll classification remain open.

### Time from first detection to the nearby filter

| Class | Tracks that became nearby | Already nearby at first detection | Median lead |
| --- | ---: | ---: | ---: |
| Blocking train | 27 | 6 | 0.654 s |
| Ground barrier | 6 | 2 | 0.752 s |
| Overhead barrier | 1 | 1 | 0.000 s |
| Pillar | 30 | 22 | 0.000 s |
| Ramp train | 10 | 9 | 0.000 s |

These are track counts and screen-space filter timings. Reacquisition can
create IDs for the same physical obstacle, and the clip starts mid-run. The
numbers cannot establish recall or time available to dodge. For example,
blocking-train track 8 was first detected at 3.665 s and reached the filter at
5.686 s, while the sole nearby overhead-barrier track first appeared at 22.524 s
and immediately passed the filter. Actual footprint and last safe input time
were unavailable for these encounters.

## Current replay and RL checks

- Re-ran distance-filtered evaluation on 367 labeled validation frames.
  The checkpoint scored 75.8% mAP50, with 72.5% using the live 50% confidence
  cutoff. Blocking trains scored 95.1% AP50 and ramp trains 71.6%.
  Small obstacles scored 3.8% AP50 on one nearby labeled instance.
  Per-class results are in
  `models/evaluation/distance_map50_1796007008419212000/summary.json`.
- Replayed 80 original screenshots with the current seven-class detector on MPS.
  The run completed at 3.06 processed FPS including source reads, startup, state
  estimation and video writing. The replay found usable rail geometry in 38
  frames and localized the player in 77. The geometry-based engine confirmed
  zero player lanes and returned `UNKNOWN` for all 80 recommendations. The
  output is in
  `models/evaluation/readme_replay_check/`, alongside its video and review CSV.
- Ran `.venv/bin/python -m unittest discover`. Of 206 tests, 203 passed and
  3 were skipped.
- Loaded `models/rl/train_1796003273894388000/dqn_final.zip` with its replay
  buffer and verified 5,000 model timesteps and 5,000 stored transitions.
  The last 500 steps included 256 rolls across 36 completed episodes with
  median survival of 2.85 s. When the final checkpoint scored those same 500
  stored observations without exploration, it chose 172 rolls, 168 waits,
  111 jumps, 35 right moves and 14 left moves. This measures action choice on
  stored inputs. It cannot measure how long those choices would survive live.

## Reproduction

```bash
.venv/bin/python scripts/replay_gameplay.py data/raw/session_1795889006289432000 --limit 80 --headless --video
.venv/bin/python scripts/observe_live.py --duration 60
.venv/bin/python scripts/review_observation.py models/evaluation/engine_live_YOUR_ID
.venv/bin/python scripts/distance_map.py models/blocking_train_audited/weights/best.pt data/combined/dataset.yaml
```

## Fresh Poki recording

After Poki recovered, a 60-second headless observer run captured two short
rounds and their menus. The run processed 1,031 frames at 17.1 FPS. The video
and timestamped review CSV are in `models/evaluation/readme_poki_live/`.
The arrow keys were sent manually for this capture.

| Video time | Visual review | Observer output |
| --- | --- | --- |
| 26.68–27.40 s | The runner moves from center to right and briefly jumps. The pursuer partly hides the runner's feet. | The estimate changes to right at 26.974 s, goes unknown at 27.243 s, and returns to right at 27.400 s. Pose stays `UNKNOWN`. |
| 28.63–29.10 s | The runner approaches and climbs the ramp in the right-hand path. The ramp surface supports the runner above the ground. | Ramp track 17 becomes nearby at 28.625 s with center as its lane candidate. The observer continues to estimate the player in the right lane. |
| 30.29–31.70 s | The train with the yellow windshield approaches in the runner's right-hand path. By about 31.7 s, forward motion has stopped and the crash animation is visible. | Blocking-train track 24 first appears at 30.294 s and becomes nearby at 31.315 s, both with center as its lane candidate. The recommendation remains `NO_OP` at 31.315 s. |
| 32.11 s | The crash has already occurred. | The observer first recommends `RIGHT` for track 24 at 32.111 s, after briefly assigning the player to center. |

In this encounter the train was detected roughly 1.4 seconds before the
visible crash, but the lane assignment prevented a timely warning. The
recommendation came roughly 0.4 seconds after the visible crash. This
recording measures an observed failure; it cannot determine the latest
successful input because no successful last-moment dodge occurred on that
encounter. The roll input was sent, but the pursuer blocked a clear view of
the runner during that part of the sequence. Roll classification and
reliable ground contact remain unverified. The menus also produced player
and obstacle boxes, so menu frames were excluded from the visual checks above.

### Train lane correction

The live observer now checks a compact, approaching blocking train against
the runner's position when fixed screen columns disagree. It requires a
stable full-body observation, close alignment with the center of the box,
and a visible gap ahead of the runner. The track and the recommendation
use the same provisional lane estimate.

Recomputing the recommendations over all 1,031 saved frames changed four
consecutive frames. Track 24 now triggers a left recommendation starting
at 31.315 s, about 0.4 seconds before the visible crash. This reused the
recorded detections and player states. A successful dodge and its timing
still need to be measured in gameplay.

## Follow-up with jumps and a second obstacle layout

The follow-up video in `models/evaluation/readme_poki_followup/` processed
762 frames, including an ad and the score screen. Review the gameplay
separately from those frames.

| Video time | Visual observation | Logged result |
| --- | --- | --- |
| 25.70–26.08 s | Runner follows the right-hand path beside a ramp. The guard obscures the feet in several frames. | Right screen estimate. Ground contact unavailable. |
| 26.46–26.84 s | Runner is visibly airborne and then descends on the right. | Player box visible in the sampled frames, pose `UNKNOWN`. |
| 28.47–28.62 s | The tall striped barrier is in the runner's right-hand path. | Track 26 reported center/right ambiguity and withheld a warning. |
| 28.68–29.00 s | The runner shifts toward the middle and hits the train. | Lane becomes uncertain, briefly returns center, and the player is then lost. |

Track 26 was first detected at 25.961 s and became nearby at 28.465 s.
The observer now uses the runner's alignment to resolve an ambiguous nearby
overhead-barrier box when the obstacle is compact and approaching. Recomputing
both captures preserved the four corrected train frames and changed four
follow-up frames from `UNKNOWN` to `ROLL`, starting at 28.465 s while the
runner was still on the right. The actual crash followed a move into the
middle train, so this does not establish a successful roll or its deadline.

The unfiltered follow-up also logged a false roll warning during the opening
animation at 23.041 s. The optional `--gameplay-hud` gate reuses the matching
RL setup icon to suppress recommendations outside active gameplay. Tests
exercise both suppression and recovery with the HUD present. On a separate
live smoke check, all 59 frames without the configured HUD were suppressed.
The follow-up recording predates this option.

The review command now produces `review_encounters.csv` alongside the
timeline. First detection, first nearby and first warning are separate
timestamps. The footage verifies examples of lane movement, airborne motion
and obstacle footprints. Automatic roll classification, reliable ground
contact, and a measured latest successful avoidance input remain open.

## Successful ground-barrier jump

I checked individual 15 FPS video frames in
`engine_live_1795972680264700000/observation.mp4`. The runner is upright
in the center lane at 7.733 s, visibly rising by 7.800 s, above the center
barrier at 8.133 s, and still running after the obstacle leaves the view
around 8.400 s. Track 17 was first detected at 7.303 s, entered the nearby
zone at 8.003 s, and previously triggered its first jump warning at 8.108 s.
The video shows that the old warning came after the successful jump began.

The observer now gives an advance prepare-to-jump warning for a confidently
tracked ground barrier with a unique same-lane estimate and sustained
screen-space approach. This preserves the recorded nearby filter and AP
protocol. Recomputing all three saved clips moved the warning for track 17
to 7.733 s, 375 ms earlier than before, with no additional advance jump
warnings in either of the two newer clips.

This establishes a successful visible maneuver and a takeoff interval of
7.733–7.800 s at the video sampling resolution. The keypress timestamp was
not logged. The footage establishes that this maneuver worked at that time;
determining how much later it could have worked requires a comparable attempt
with later input. The box trajectory also supports visual jump review while
the automatic pose and foot-contact fields remain unknown.

## Visually confirmed roll

In `engine_live_1795828433554420000/observation.mp4`, the runner tucks
and visibly rotates between approximately 5.18 and 5.44 s, then returns
upright by 5.58 s. The two state samples logged from 5.17 to 5.47 s both
localized the runner and estimated the left lane. Both returned
`UNKNOWN` for pose. This establishes a concrete roll example and an
automatic classification miss. The runner is close to the track during
the roll, but the outline of the character does not establish a reliable
foot-contact point. The frame montage is saved as `review_roll_frames.jpg`
beside the source video.

## Frame-level validation and successful avoidance timing

The reviewed frame lists under `docs/validation/` cover track running,
the center-lane jump, a center-to-left move around a pillar, and a visible
roll. The `--reviewed-frames` review option pairs timestamps with captured
states within 100 ms and exports the values side by side. Across these nine
selected frames, all nine screen-lane estimates matched the visual lanes.
All eight frames with a labeled pose reported `UNKNOWN`. All nine lacked a
verified footpoint. The samples were selected for visual readability and
cannot estimate overall lane accuracy.

In the successful jump, the runner was airborne by 7.800 s and the center
barrier was passing out of the bottom of the frame around 8.333 s. The observed
takeoff therefore led the visible pass by approximately half a second. The
updated advance warning was recorded at 7.733 s in the rerun of the logs.
These observations measure one successful maneuver. A maximum allowable
keypress delay cannot be recovered from a recording that contains no later
attempt on the same encounter.

The control-validation command now brackets key dispatch with
`issued_at` and `dispatch_finished_at`, on the same monotonic clock as
capture. Subtract the first captured timestamp from both values to align
the interval to video. Declare success from the recorded obstacle pass,
since dispatch completion alone cannot establish that the game accepted
the key.

### Live verification of the timed trial

The run in `models/evaluation/readme_timed_poki_verified/` used the
calibrated full-size crop. After warming up the models, the first confirmed
gameplay HUD frame started the schedule. All four arrows were sent.

| Tap | Scheduled after HUD | Dispatch interval in video | Observed result |
| --- | ---: | ---: | --- |
| Right | 0.500 s | 9.656–10.020 s | Runner moved from center to right. |
| Jump | 1.400 s | 10.566–10.745 s | Runner rose while climbing a ramp. |
| Roll | 2.300 s | 11.472–11.685 s | The pursuer partially obscured the runner. |
| Left | 3.200 s | 12.339–12.544 s | Runner moved from right toward center. |

Dispatch began 109–142 ms after the scheduled offsets. Earlier
attempts exposed cold-start delays and a malformed macOS focus check.
Warm-up and the corrected Chrome focus check passed in the full-size
retake. A smaller capture failed to match the saved pause icon and sent
no keys. The live retake verifies control delivery and lane movement.
It provides no pair of matched success and failure trials that could
bound the latest successful input against the same obstacle.

To reproduce the measured outcome comparisons from the original recordings:

```bash
.venv/bin/python scripts/review_observation.py models/evaluation/engine_live_1795972680264700000 --reviewed-encounters docs/validation/ground_barrier_pass.csv
.venv/bin/python scripts/review_observation.py models/evaluation/readme_poki_live --reviewed-encounters docs/validation/blocking_train_crash.csv
```

The report calculates the minimum lead from the earliest event and latest
motion time, and the maximum lead from the latest event and earliest motion
time. Warning lead uses the warning's captured frame time and reports its
processing age separately. Negative warning lead places that frame after
the reviewed event. The original jump warning frame was 0.159–0.292 s before
the reviewed pass and later than visible jump onset. The original train
warning frame lagged the reviewed crash by 0.411–0.611 s.

## Diagnostic review commands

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

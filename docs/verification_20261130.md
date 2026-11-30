# Mac acceptance verification — 2026-11-30

**Verdict: Not ready for imitation-learning data collection.** Actual inference,
encoding and SB3 integration run, but useful obstacle recall, lane hypotheses,
player extent and cold-start timing are not reliable enough to accept the whole
pipeline. One demonstrated RL lifecycle bug was corrected. No imitation learning,
YOLO retraining, reward change or production DQN hyperparameter change was made.

All evidence paths below are relative to the repository. `E` means
`models/evaluation/acceptance_20261130/`, an ignored local evidence directory.
Its scripts are disposable verification harnesses, not new production interfaces.
Full individual unittest names and outcomes are in the linked logs.

## Environment and scope

- Existing checkout on `main`; fast-forward pulled `5c120bb` to
  `d94897f8002059e10608c52deffbcc8f1ef9edab`. The user's local README task was preserved.
- Apple M1, 8 CPU cores, 8 GiB RAM; macOS 15.6.1 arm64; Python 3.12.3.
- Actual installed torch 2.15.0, torchvision 0.29.2, Ultralytics 8.4.216,
  Gymnasium 1.4.0, SB3 2.9.2, NumPy 2.5.5, OpenCV 4.10.0.84,
  MSS 10.2.0, PyAutoGUI 0.9.54. YOLO used MPS without recorded fallback;
  the small DQN used CPU. See `E/environment.json` and run benchmarks.
- Existing `config/rl.local.json`, crop `(5,6,1428,822)`, existing UI templates,
  Chrome's Poki Subway Surfers tab. The user brought Chrome forward when requested.
  No calibration, model bytes, source dataset or preexisting recording was changed.

## Acceptance matrix

| Stage / test | Result | Measured outcome and evidence |
| --- | --- | --- |
| A — repository / dependencies | PASS | Main fast-forwarded; `pip check`: no broken requirements. `E/a_00.log`–`a_03.log`, `pip_check.log`, `environment.json`. |
| A — compile / full suite before fix | PASS with skips | `compileall -q agent scripts tests` exited 0. `unittest discover -v`: 229 run, 226 pass, 3 skip, no failures, 3.468 s. `E/compile.log`, `unittest_full.log`. |
| A — focused suite | PASS | Documented eight-module command: 87 run, 87 pass, 2.175 s. `E/a_04.log`. |
| A — five executable help entry points | PASS | `rl.py`, `observe_live.py`, `replay_gameplay.py`, `distance_map.py`, `evaluate.py` each exited 0. `E/a_05.log`–`a_09.log`. |
| A — all script imports | PASS | 13 modules imported without invoking main functions. `E/imports.json`. An initial harness lacked the repo on sys.path; its errors in `stage_a_driver.log` were harness errors, corrected with `PYTHONPATH=.`. |
| A — final full suite / compile / whitespace | PASS with skips | 234 run, 231 pass, 3 skip, no failures, 2.588 s on the final release check after the five new lifecycle tests. `E/unittest_release.log`. Compile and `git diff --check` exited 0. |
| B — real checkpoints / class order | PASS | Both real checkpoints loaded; exact seven-class and player-only orders validated. Byte counts, SHA256, MPS and warmed latency below; `E/detector_metadata.json`. |
| B — complete asset audit | PASS | 805 train, 367 validation, 1,172 image/label pairs and manifest records; no missing images, missing labels, hash discrepancies, invalid parsed boxes, duplicate split paths or cross-split image hashes found. Nine empty-label frames (four validation). `E/dataset_audit.json`. |
| B — matched distance AP | PASS measurement; FAIL readiness | Real 367-frame inference: 75.7800216% mAP50; 477 nearby truth objects. Low small-obstacle AP and ramp recall remain. `E/distance_map.log`, `matched_ap_summary.json`, `detector_predictions.json`. |
| B — fixed confidence / partial objects | FAIL readiness | Nearby TP 412 / FP 62 / FN 65; precision 86.920%, recall 86.373%. Image-edge subset 307/366 found. Table below. `E/fixed_confidence.json`. |
| B — visual object review | FAIL readiness | Reviewed separate overlays for all seven classes and an empty-label frame; observed misses and scenery/ramp false positives. `E/detection_review_*.jpg`, `review_image_references.json`. |
| B — player localization | FAIL readiness | Seven selected reviewed body boxes: 7/7 present, 4/7 IoU ≥ .50, median approximate visible-body IoU .5622. Not independent accuracy; sample and extent conventions below. `E/player_localization_review.json`. |
| B — temporal persistence | FAIL readiness | Repeated detections exist, but small obstacles had two one-frame track sightings and no persistent track in the three selected clips. No pillar track in these clips. `E/detection_persistence.json`. |
| C — real RL path / DQN tensor | PASS contract | 480 original frames through actual detector, learned player localizer, Engine with `automatic_geometry=False`, and ObservationEncoder. All 244 unique names, dtype float32, finite values and bounds passed; all 480 vectors exactly matched Q-network input tensors. `E/real_observations.jsonl`, `real_observation_summary.json`, `rl_schema.json`. |
| C — feature groups / history | PASS contract | 475 player boxes, five missing players; checked 1,524 represented obstacle slots, 1,115 relative offsets, 1,024 velocity values, 394 stale masks, six represented ambiguous associations and 380 ordered slot pairs. Three independent engine/encoder resets had zero initial dt/velocity mask. `E/feature_audit.json`; malformed-input/history/action cases in unittest logs. |
| C — physical lanes / movement | FAIL readiness | 30 original frames reviewed; coarse player-lane sample has 24 agreements among 26 assigned estimates, one abstention and three manually ambiguous frames. Physical-lane annotations require careful adjudication under camera shifts. Selected obstacle-path review: 7/10 matched detections agreed with manually reviewed rail paths; all estimates provisional. All 480 movement labels UNKNOWN. Details below. |
| C — separate detailed replay | PASS execution | Documented 80-original-frame headless/video replay completed; this geometry path differs from RL. `E/detailed_replay.log`, `detailed_replay/benchmark.json`, `states.jsonl`, `observation.mp4`. |
| C/D — earlier train / overhead / ground cases | FAIL ungated warning behavior | Recomputed warnings from retained states and visually reviewed annotated videos; still one post-crash RIGHT recommendation at 32.111 s without HUD gating. Earlier detection/warning/pass times below. `E/historical_review.json`, `historical_*.jpg`. |
| D — 60 s read-only capture | FAIL cold-start usability | 1,028 processed frames in 60.131 s, 17.096 FPS; 1,027 HUD-gated frames, zero movement suggestions while gated. Only one active processed sample; it was 4.197 s old after cold inference. Aggregate FPS largely measured waiting/menu/ad processing. `E/live_readonly/`, `live_readonly.log`, `live_metrics.json`. |
| D — warmed timed trial | PASS dispatch; limited visual result | Four arrows sent. Dispatch starts 96–128 ms late, within 150 ms. 59 active samples; median/p95 active age 88.079/136.045 ms. Right/left changes and jump visible; roll obscured by pursuer. `E/timed_controls_retake/controls.jsonl`, video, `timed_movement_review.jpg`, `live_metrics.json`. |
| D — fixed control schedule | PASS HUD stop; BLOCKED full sequence | `fixed_controls_final` began in gameplay but stopped on HUD loss at +4.081 s, before first scheduled tap at +5 s. Zero scheduled keys; six-tap movement sequence unverified. Cold inference dominated this short episode. `controls.jsonl`, video and benchmark in that directory. |
| D — dispatch lateness / post-dispatch sampling | PASS contract | Timed trial all starts ≤150 ms late; subsequent jump/roll observations ≥.6 s after dispatch completion. Deliberately late dispatch, both-mode HUD loss and sample timing have unit coverage. No physical latest-safe-input bound was measured. |
| E — two real no-op deaths and reset | PASS UI lifecycle | Before fix: 20/17 steps, 4.266/3.483 s credited. After initial fix: 7/9 steps, 1.481/1.690 s credited, with confirmed death and actual reset; no timeout/truncation. Terminal wait .918/.990 s, blank terminal perception. `E/rl_check.log`, `rl_check_fixed.log`, episode monitor CSVs. |
| E — moving crash frames | FAIL before fix; corrected | Detailed original capture found five nonterminal HUDless samples, including first revive match, entering ordinary transitions, plus the terminal sample. Fix gates them before perception/replay, preserves positive death recognition, and excludes their survival credit. Before/after evidence below. |
| E — Gym / SB3 / gradients / model / replay | PASS fixture | 64 actual SB3 steps on FakeBackend, 14 gradient updates, 64 finite transitions, shape 244, five actions; saved and reloaded paired model/replay/schema, weights equal. Four fixture evaluation episodes (two random/two DQN), zero truncations. `E/offline_smoke/verification.json`, saved artifacts and `evaluation/`. This is not live gameplay or a performance result. |
| E — incompatible schemas / interruption / rewards | PASS regression | Eleven additional actual-loader checks rejected missing/invalid schemas, v2, original v3, wrong revision/order, and independently wrong model/replay dimensions/action counts on temporary trusted copies (`E/schema_checks.json`). Unit cases cover interruption, delayed-death correction, stale/focus failure and truncation in `E/unittest_final.log`. |
| E — 64-step live training and paired live evaluation | BLOCKED acceptance gate | Protocol E permits training only after prior stages pass. B/C readiness failed and D has incomplete roll/fixed-sequence evidence; no live training or live policy comparison was started. Fixture results are explicitly separate. |
| D — actual foreground-change probe | BLOCKED live; PASS unit | ChromeController armed without input, but the automation did not produce an observable foreground app change in 15 s. No real focus-loss claim; `E/focus_probe.json`. Unit focus-loss rejection passes. |
| F — report / decision | PASS reporting; acceptance FAIL | This report and updates to both guides record observed outcomes, fixes and remaining blockers. |

The skipped tests specifically require absent
`data/raw/session_1795524944131662000/frame_000500.jpg` and historical originals
used by the player-vision/track-geometry checks. Available newer originals were
used for the separate 480-frame check, not substituted to turn those skips into passes.

## Detector results

Obstacle checkpoint, 26,569,891 bytes:
`8296ffb87e054f5017396eba0ad8945f3cc1e612f755128f31b3fa1ac04a7841`.
Player checkpoint, 5,465,818 bytes:
`7bad53377a87c8d2114fb9415569b1acecd1de5a1ab36bd1e4ad5fa87b9fb45e`.
The paths are the documented defaults. Class IDs 0–6 are blocking_train,
ground_barrier, overhead_barrier, bush, small_obstacle, pillar, ramp_train;
player detector class 0 is player.

AP uses confidence floor .001, matching IoU .50, NMS IoU .70 and the existing
class-specific proximity geometry applied identically to truth and predictions.
Fixed-confidence results use score ≥.50 and same-class IoU ≥.50 matching.

| Class | Nearby truth | AP50 % | TP | FP | FN | Precision % | Recall % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Blocking train | 362 | 95.0883 | 315 | 10 | 47 | 96.9231 | 87.0166 |
| Ground barrier | 29 | 91.3626 | 26 | 2 | 3 | 92.8571 | 89.6552 |
| Overhead barrier | 21 | 90.2500 | 19 | 6 | 2 | 76.0000 | 90.4762 |
| Bush | 6 | 91.2500 | 6 | 2 | 0 | 75.0000 | 100.0000 |
| Small obstacle | 1 | 3.8269 | 0 | 0 | 1 | undefined | 0.0000 |
| Pillar | 26 | 87.1021 | 24 | 35 | 2 | 40.6780 | 92.3077 |
| Ramp train | 32 | 71.5802 | 22 | 7 | 10 | 75.8621 | 68.7500 |
| Total / macro AP | 477 | 75.7800 | 412 | 62 | 65 | 86.9198 | 86.3732 |

AP of the retained ≥.50-score subset is 72.4807%; that statistic is **not recall**.
The AP confidence sweep contained 3,604 nearby predictions; the fixed cutoff
retained 474. All-distance comparison: 1,317 labels, 931 TP, 154 FP, 386 FN,
precision 85.8065%, recall 70.6910%. All-distance image-edge objects: 336/396
matched. Small-at-640 size-proxy objects: 135/393 matched. These are geometric
subgroups, not exhaustive occlusion or distance annotations. Full per-class
all-distance results are in `E/fixed_confidence.json`.

All four validation empty-label images were inferred. One nearby false positive
occurred on `session_1795833504870170000_frame_000817.jpg`; empty-label provenance
must not be confused with independent background review in this run. I personally
reviewed the empty-frame overlay for `session_1795570682988894000_frame_000961.jpg`.

The reference historical summary has the same checkpoint hash and numerical AP
results. This run verifies current manifest/image/label hashes; the historical
AP summary does not contain full image/label fingerprints, so a separate claim
of historical byte-for-byte dataset identity cannot be established from that
summary alone. No independent unseen generalization claim is made. Current
validation includes previously inspected/same-session material.

Synchronized, 25 warmed measurements on one retained validation image: obstacle
median/p95 13.374/14.004 ms; player median/p95 9.184/9.485 ms. These exclude screen
capture and do not describe startup latency. MPS synchronization surrounded the
measurements; no CPU fallback recorded.

Player boxes were compared with seven approximate hand-marked visible-body
extents, including limbs. Those annotations followed overlay inspection and are
selected diagnostics, not blind held-out truth: 7/7 presence, median IoU .5622,
4/7 IoU ≥.50. Extent mismatch is visible on arms/feet and under occlusion. There
were no annotated absent-player cases in that seven-frame sample, so player
false-positive rate is unmeasured. All seven crop-to-full-image coordinate
translations matched direct corridor predictions. Presence does not establish
correct lane, pose or ground contact.

## Real-frame observations and reviewed lanes

Original input ranges: frames 000001–000160 inclusive in each of
`data/raw/session_1795832063139588000`, `session_1795833504870170000`, and
`session_1795889006289432000`. Replay timestamps are approximate, derived from
actual_fps metadata; these are not exact keypress or collision clocks.
Previous action is a labeled NO_OP test placeholder, never a claimed human
label. Engine and encoder restarted at each clip; no invented episode boundary
or action history was inserted into the source recording.

`E/real_frame_observations.py` retains named features, state and original-file
references. The Q-network pre-hook verified actual tensor equality on 480
inferences. Global and represented slot audits are in `E/audit_features.py` and
`feature_audit.json`; every ordered feature name is in `rl_schema.json`.
There were 441 player-lane assignments, all provisional, zero direct lanes,
zero known movement states, 127 frames with overflow, 591 retained stale-track
occurrences and 11 ambiguous associations in the underlying states. Encoding
represents only the available eight slots; slot-mask checks therefore have
smaller counts. No pillar was detected in these three short clips; seven-class
real-frame slot coverage was incomplete and synthetic class tests are separate.

Thirty unannotated original-frame images (every 16th frame, ten per clip) were
reviewed before comparing encoded lanes. Coarse manual player-lane confusion
rows left/center/right, columns left/center/right/unknown:

```text
4  0  0  0
1 11  1  1
0  0  9  0
```

This gives 24/26 agreement conditional on assignment, coverage 26/27, one
program abstention and three manual ambiguous frames. All 29 assigned estimates
across the full 30-frame sample are provisional. The two disagreements occur
in the rolling/camera-offset sequence in session 1795889006289432000 (frames
81 and 113); full-size inspection shows that physical-path annotation itself
needs adjudication. Do not treat 92.3% as a calibrated population accuracy or
those two coarse labels as independently proven physical-lane errors. The
manual labels and comparisons are retained unmodified in
`E/manual_frame_labels.json` and `reviewed_lane_results.json`. All 30 automatic
movement outputs were UNKNOWN despite visible jumps/rolls/running/train travel.

A separate selected obstacle review used 12 visible rail-path objects with
approximate manual boxes for correspondence, not AP scoring. Ten fresh
same-class detections overlapped the reviewed boxes at IoU ≥.30; seven had
matching single-lane hypotheses and three disagreed. Rows L/C/R, columns
L/C/R/ambiguous, among matched objects:

```text
3 0 0 0
1 1 0 0
0 2 3 0
```

In `session_1795833504870170000/frame_000001.jpg`, the visible right-path ground
barrier occupies `lane1.slot0`, and the adjacent center train occupies
`lane0.slot1`. The flags are provisional, but a single-lane slot can still be
wrong. The selected roof-bush example also maps to center instead of the
reviewed right path. Two manually selected targets had no fresh matched
same-class box. See original images, `E/reviewed_obstacles.json` and
`obstacle_review.py`; this small selected sample is not overall lane accuracy.
No speculative geometry patch or label change was used to improve the numbers.

Detection persistence is measured per track ID, not per physical obstacle.
Of 44 blocking-train track IDs, 39 had at least two fresh sightings; ground
barrier 17/31, overhead 2/4, bush 1/9, small obstacle 0/2, ramp 18/23. IDs can
fragment/reacquire; these fractions cannot establish recall. Across 1,024 valid
represented velocity values, 928 were positive approach velocities. No calibrated
TTC or latest safe action time is inferred from screen-bottom motion.

## Warning timing and live control evidence

Recomputed current recommendations on **saved states**, with annotated videos
used only for visual review:

| Encounter | First detection | First nearby | Current warning frame | Reviewed outcome |
| --- | ---: | ---: | ---: | --- |
| Right-path blocking train, track 24 | 30.293819 s | 31.315218 s | LEFT 31.315218 s, 85.727 ms processing age | Crash 31.5–31.7 s; ungated RIGHT still appears at 32.111475 s. |
| Center ground barrier, track 17 | 7.302508 s | 8.002632 s | JUMP 7.732552 s, 105.180 ms age | Visible jump begins 7.733–7.800 s; pass 8.267–8.400 s. |
| Overhead barrier, track 26 | 25.961173 s | 28.465404 s | ROLL 28.465404 s, 82.234 ms age | Subsequent lane move into train; successful roll not established. |

Original screenshots for those particular live captures were unavailable, so
this is not fresh inference on annotated MP4s. The train warning's captured
frame leads reviewed impact by .185–.385 s, with .086 s processing age still to
account for. No dispatch was logged for that warning and no successful late
avoidance was measured. A numerically earlier warning does not prove usefulness.

The fresh 60-second read-only run includes ad/loading, opening animation, a
short run, crash, revive and score screens. Cold inference consumed 4.144 s on
its only active processed frame, making observation age 4.197 s. The recommendation
was suppressed as stale. The similar cold fixed trial saw a 3.953 s sample age.
This is a real usability failure, even though warm inference is fast and the
freshness gates prevent those old samples being trusted.

The warmed retake had 559 total frames, 59 active frames and 57 active player
boxes; all 500 HUD-gated frames had zero movement recommendations. Active
median/p95 capture was 30.520/39.305 ms, state processing 32.147/43.728 ms,
observation age 88.079/136.045 ms (maximum 196.463 ms). Waiting/menu frames
must not be used to advertise gameplay inference FPS. Detailed per-frame
values are in `E/live_metrics.json`; stale retained detector timing fields on
HUD-gated frames make whole-run benchmark medians unsuitable as inference latency.

| Tap | Video issue–completion | Dispatch duration | Dispatch-start lateness |
| --- | --- | ---: | ---: |
| RIGHT | 6.935773–7.358084 s | 422.311 ms | 128.329 ms |
| JUMP | 7.803480–7.985932 s | 182.452 ms | 96.036 ms |
| ROLL | 8.705733–8.880144 s | 174.412 ms | 98.289 ms |
| LEFT | 9.618725–9.797870 s | 179.145 ms | 111.282 ms |

The dispatch-start deadline passed, but dispatch completion adds substantial
time. The video shows center-to-right motion, airborne motion and a return
toward center, followed by collision with a center train. The pursuer hides a
clear ground-roll result. The run is not a matched pass/late-collision pair;
no safe delay bound follows. Jump and roll observation samples follow dispatch
completion by at least .6 s; a single pending slot means not every tap necessarily
gets a separate observation before the next command or HUD loss.

The final fixed run stops at HUD loss +4.081 s, before LEFT at +5 s; it verifies
suppression, not the full six-key schedule. Earlier attempts that never reached
active HUD or ran out of disk are retained as incomplete attempts, not passes.

## Demonstrated lifecycle fix

`E/lifecycle_detail/originals/` and `review.jpg` show actual crash motion and the
revive offer. Before the fix, samples 21–25 entered normal transitions with
positive rewards .200053, .224960, .199019, .185225 and .216376 seconds despite
HUD scores .60–.65. Sample 26 then terminated. The original credited survival
was 3.455570 s. Missing player boxes alone did not cause death; the defect was
trusting moving non-gameplay pixels until the terminal template confirmed.

The correction in `agent/rl/chrome.py`:

1. Checks gameplay/terminal UI before processing each normal capture.
2. On HUD loss, sends no new keys and waits up to the existing configured
   terminal grace (default 8 s) for confirmed death or persistent HUD recovery.
3. With confirmed death, emits an empty terminal perception state, sets the
   inferred end to the last HUD-visible gameplay sample, and records the
   terminal wait separately. HUD loss alone never invents a death.
4. Rejects freshness-retry replacement frames with missing HUD/death evidence
   before they enter perception. Timeout values must be positive and finite.

Five regression tests were observed failing before their respective fixes.
The existing freshness retry fixture was updated to contain actual HUD pixels.
The final full suite passed. Read-only code review identified the retry and
nonfinite-timeout gaps; both were fixed, and re-review reported no remaining
material findings. `E/lifecycle_red.log`, `retry_red.log`, `unittest_final.log`.

The initial fixed two-episode check credited 1.480790 and 1.690258 s, rewards
.480790 and .690258, with terminal waits .917549 and .990469 s. Both deaths
were positively recognized and reset, not truncated. Separate rounds have
different layouts: these are not matched survival improvements. The inferred
last-HUD timestamp is a conservative UI boundary, not a physical impact clock.

After the final retry guard, another recorded no-op round returned two transitions,
zero nonterminal HUDless samples, an empty terminal obstacle/player observation,
and exactly -.802242167 total reward = .197757833 credited seconds minus 1.
Terminal wait was .904257292 s and observation age 58.876 ms. See
`E/lifecycle_detail_fixed/verification.json`, original frames and `review.jpg`.
The short credited interval starts at the returned reset observation, not at
the opening animation; startup retries can consume gameplay before reset returns.

## SB3 scope and remaining blockers

The fixture smoke used only the protocol's bounded integration settings
(64 steps, learning starts 8, buffer 128, checkpoint interval 32). All five
IDs reached FakeBackend directly: counts NO_OP 4, LEFT 2, RIGHT 1, JUMP 2,
ROLL 55. Actual SB3 performed 14 gradient updates and reloaded identical
weights plus 64 finite replay entries. Two random and two deterministic
fixture episodes each had .6 s survival, reward -.4, zero truncation; this
cannot demonstrate superiority or live behavior. Production defaults and
reward formula are unchanged. Harness-only JSON serialization mistakes were
corrected by reloading the already-created trusted checkpoint; training was
not repeated to change its result.

The live 64-step run and paired live evaluation remain BLOCKED by the protocol's
prior-stage acceptance gate, rather than silently using synthetic evidence as a
substitute. In severity order:

1. **Data quality / supervision blocker:** single provisional obstacle lanes
   disagree with visible rail paths, including a right-path barrier assigned
   center. Preserve masks, but do not treat these hypotheses as trusted targets.
2. **Perception blocker:** tiny small-obstacle support and zero fixed-confidence
   nearby recall, many pillar false positives, weak ramp recall and fragmented
   small/bush tracks. Improve coverage and detector reliability before declaring
   the complete seven-class pipeline accepted; no retraining was authorized here.
3. **Timing blocker:** cold observer inference can consume most of a short round.
   Explicit timed warm-up works, but normal/fixed observation is not cold-start
   reliable. A separate warm-up/lifecycle design needs verification on active
   pixels before broader collection.
4. **Pose/localization limitation:** UNKNOWN movement is explicitly masked;
   player presence is high in selected originals but exact body extent and
   physical lane under camera motion need independent reviewed ground truth.
5. **Control limitation:** roll motion, full fixed schedule, matched avoidance
   deadlines and live DQN gradient/action/save/load/evaluation remain unverified.
   Mac focus protection is at the Chrome-process level, not a browser-tab lock.

These findings block accepting automatic labels/supervised training and later
RL fine-tuning. They do not prohibit building an independently reviewed,
timestamp-aligned human recorder later, but that recorder must not assume the
current lane/pose estimates are ground truth. Acceptance has not passed.

## Disk incident and evidence retention

Two control captures failed with actual ENOSPC errors before final output could
be written; their logs/videos may be incomplete. The user authorized freeing
space. Only regenerable Chrome HTTP/code caches, Spotify cache and macOS Help
cache were removed; `E/cache_cleanup.json` records exact paths. Available space
rose from roughly 124 MiB to 1.1 GiB. The six-GB cafeteria-runtime cache contained
other project datasets/checkpoints and was deliberately preserved.

Within this run's new `fresh_originals`, 427 redundant menu/ad captures were
removed to recover temporary space. Eighty-five captures remain, including
contiguous frames 200–275 spanning gameplay/crash/revive and spaced menu/ad
samples; original timestamps and explicit retention manifest remain. No
preexisting screenshot/recording was deleted. The final retakes wrote successfully.

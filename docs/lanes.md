# Train lane disagreement review — 2026-12-01

## December 3 validation status

Integration note: upstream main subsequently consolidated lane estimation into
`agent/lanes.py` and added a temporal guard disabled by default. The perspective
change was migrated to that shared module; the combined suite passed 285 tests
with one skipped. Earlier statements about an absent guard refer to the
pre-integration checkout used for the recorded live comparisons.

### Perspective correction and fresh Chrome comparison

An additional frozen-parameter Chrome run was subsequently reviewed in
`models/evaluation/chrome_check_1796313558011149000/`: two blocking-train
encounters, three gameplay frames each (15/20/25), with menus and revive frames
excluded. Original geometry uniquely matched 5/6; corrected geometry matched
6/6. Candidate recall was 6/6 for both; the two nearby observations were correct
for both. Labels and paired results are retained in that folder's existing
evaluation output. No thresholds were changed after reviewing this run. This
is encouraging evidence on another run, but two encounters in the same Chrome
framing cannot rule out overfitting to camera framing or establish all-class
generalization. Earlier attempts containing ads or only the score screen were
excluded entirely.

The fixed 0.50 image center mislocated distant middle-rail vehicles as left and
outer-rail vehicles as middle. A candidate correction shifts the distant center
to 0.46 and linearly tapers the shift to zero at bottom fraction 0.65. This is
based on the reviewed capture framing, not an automatically recovered rail map;
other camera framing remains a generalization risk. Nearby train geometry and
the observation schema are unchanged. A regression for distant center/right
positions failed before the change; the full suite then passed 275 tests with
one skipped.

Fresh Chrome captures are in
`models/evaluation/chrome_check_1796313367117369000/`. Two runs supplied 16
visually classified matched observations across blocking trains, ramps and an
overhead barrier; a third run was excluded from scoring because physical lanes
were ambiguous. Frames 15/20/25 were reviewed with object IDs but without lane
prediction text. Both methods were then evaluated on identical captured boxes,
player states and histories, without further tuning:

| Metric | Previous geometry | Corrected geometry |
| --- | ---: | ---: |
| Unique correct / reviewed observations | 7/16 (43.8%) | 12/16 (75.0%) |
| Candidate recall | 13/16 (81.3%) | 15/16 (93.8%) |
| Incorrect singletons / reviewed observations | 3/16 | 1/16 |
| Nearby unique correct | 6/7 | 6/7 |

The remaining nearby error is a ramp under camera/player displacement, present
in both methods. Ads, menus and opening animations were excluded by visual
review. Raw labels and paired predictions are in that capture's
`lane_review.json`. Repeated frames are correlated; this small sample does not
establish the README acceptance targets, all-class accuracy or generalization.

Fresh Chrome review: nine original gameplay screenshots (frames 15, 20 and 25
in each of three runs) yielded 22 matched blocking-train observations spanning
eight run/object IDs. Physical lanes were visually assigned from the tracks and
vehicle positions with predicted lane text hidden. Current estimates uniquely
matched in 13/22 (59.1%), retained the correct candidate in 19/22 (86.4%),
returned singletons in 16/22 (72.7%), and returned incorrect singletons in 3/22
(13.6%). The six observations passing the actual class-specific nearby gate
were all uniquely correct (6/6). This tiny correlated subset cannot establish
95% nearby accuracy or accuracy for other classes. Repeated views of the same
object are observations, not independent encounters. Raw reviewed labels,
image hashes and predictions are retained in
`models/evaluation/chrome_check_1796312724212975000/lane_review.json`.
The earlier statement below about unsuccessful fresh capture refers to the
preceding attempts; these later Chrome captures supplied usable gameplay.

The complete baseline regression suite ran 274 tests successfully, with one
skipped. The six retained reviewed train fixtures were evaluated with both
methods on identical boxes and player states:

| Metric (six selected development cases) | Screen columns | Current player-relative method |
| --- | ---: | ---: |
| Unique correct lane / all reviewed cases | 3/6 | 2/6 |
| Candidate recall | 3/6 | 6/6 |
| Singleton coverage | 6/6 | 2/6 |
| Incorrect singleton / all reviewed cases | 3/6 | 0/6 |
| Ambiguous outputs | 0/6 | 4/6 |

A repeated in-process microbenchmark (100 calls per case and method) measured
median calls of approximately 0.0006 ms for columns and 0.0018 ms for the current
method. This excludes detection, capture, tracking and encoding and does not
measure live FPS. Only one fixture passes the class-specific nearby gate, so
these cases cannot establish nearby acceptance or generalization.

There is no experimental obstacle temporal lane guard in this checkout. No
method C result or default flag can therefore be verified. Live lane assignment
and the RL fallback both call `agent.pipeline.obstacle_lanes`; the RL encoder
preserves explicit geometry candidates before applying that fallback. This is
shared implementation, not a claim that every pipeline produces identical
states under different calibration or tracking histories.

Available evidence includes 59 videos and 71 state logs. Existing annotation
files primarily label classes and boxes, rather than per-object physical lanes
and persistent identities. The required 300 reviewed observations across 100
distinct encounters have not been completed. Fresh capture attempts in this
session did not produce usable gameplay, so no new holdout result is claimed.
Class, distance, player-lane, recording, identity and overflow breakdowns remain
unmeasured on independently reviewed truth. No algorithm change is justified by
this small development comparison; all README acceptance targets remain open.

The shared train-lane heuristic now preserves a second provisional candidate when
the relative positions of a compact nearby train and a stable full-body player
disagree with fixed screen columns. The result is an ambiguous track in the RL
encoder's existing unknown-lane slots, with candidate masks. It does not turn a
screen estimate into a verified lane or change DQN's chosen action.

## Reproduced problem and bounded change

In original `data/training/images/frame_001013.jpg`, the train occupies the middle
track while the runner follows the right track. Its detected box center falls in
the fixed left screen column. Before this change, DQN received a left-lane train
with a provisional flag but no center candidate.

The new cross-check applies only to fresh, unambiguous blocking-train tracks;
stable full-body player localization; unclipped train boxes at most 28% of image
width; a train bottom at least 45% down the image; and a positive player-to-train
bottom gap between 2.5% and 25% of image height. Train width provides only a rough
screen-space separation cue. Alignment within half a train width supplies a
same-lane hypothesis; separation of 0.75–1.25 widths supplies an adjacent-lane
hypothesis. If that hypothesis conflicts with columns, their union is retained.
These are heuristic bounds, not measured physical lane widths or collision times.

The earlier narrow, approaching-train alignment correction remains. Both the
existing correction and the new cross-check now reject a player's explicit screen
transition flag. Barriers, ramps, reviewed RL geometry, observation fields and
action selection are unchanged. Since feature meanings/order are unchanged, the
RL schema revision remains the same; the feature changes here are intentional.

## Reviewed examples and tradeoff

Original pixels were visually reviewed, without treating detector output as lane
ground truth. The fixture preserves source hashes and actual detected boxes in
`tests/fixtures/train_lane_cases.json`. Review is AI-assisted and selected; this is
not an independent accuracy sample. All paths below are under
`data/training/images/`.

| Image | Reviewed train lane | Before | After |
| --- | --- | --- | --- |
| `frame_001013.jpg` | Center | Left | Left / center |
| `frame_000885.jpg` | Left | Left | Left |
| `session_1795570682988894000_frame_000604.jpg` | Right | Right | Center / right |
| `session_1795570682988894000_frame_000608.jpg` | Center | Right | Center / right |
| `session_1795570682988894000_frame_001161.jpg` | Right | Right | Right |
| `session_1795666372799776000_frame_000621.jpg` | Center | Left | Left / center |

Three reviewed wrong singletons become ambiguous candidates containing the
reviewed lane. Two correct negative controls remain singletons. One correct
singleton becomes ambiguous: the wider candidate set sacrifices specificity.
The change does **not** uniquely resolve the three wrong lanes. A scene-aware
lane estimator would still be needed to do that reliably.

An offline screen of 243 available validation images with confident, non-bottom-
clipped blocking-train detections found six changed train hypotheses under the
final rule: frames 001012–001014, the two 000604/000608 images above, and the 000621
image above. This is a change count, not an accuracy measurement; the adjacent
001012/001014 frames were not independently labeled. Obstacles came from retained
`models/evaluation/robustness_1796095494146791900/original.json` predictions at
confidence >= 0.50. Player localization was rerun on actual original pixels with
`models/player/best.pt`. A distinct preceding original within 12 frame
IDs supplied player stability, using synthetic 0.2-second review intervals.
No obstacle approach velocity or live timing was inferred from those intervals.
The disposable screen outputs are in
`models/evaluation/train_lanes_20261201/`; the tracked fixtures are the portable
regression evidence. The final rule was narrowed after reviewing the initial
screen, so these clips must not be presented as a blind holdout evaluation.

## Verification and remaining limits

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_pipeline tests.test_state -v
```

Tests exercise actual RL unknown-slot routing, candidate masks, reviewed-geometry
precedence, mirrored layouts, diagnostic abstention, and rejection of unstable,
missing, upper-body, stale, ambiguous, oversized and clipped inputs. Fixture tests
need no screenshots, GPU, browser or keyboard access. No new gameplay survival
result is claimed. Full lane accuracy and the effect of increased ambiguity on a
trained policy remain unmeasured.


## Follow-up: shared estimates and temporal disagreement

Both uncalibrated perception engines now store the same provisional lane estimate
on each observed track. The live recommendation, log and RL encoder consume that
estimate rather than independently recomputing it. Valid scoped calibration takes
precedence in the calibrated engine. The 244-feature schema and action mapping
are unchanged.

The following history guard is experimental and **disabled by default** in
both engines. For compact, unclipped, nearby blocking trains, two preceding
identical singleton estimates within 0.35 s can challenge a contradictory current
estimate. Both
candidates are retained for that frame, rather than locking an obstacle to an
unverified lane. The next frame uses raw evidence, not the broadened output.
History is bounded to two observations and discarded on misses, ambiguous
association, unstable player position, player lane/viewport changes, stale
frames, repeated/backward timestamps, HUD loss or a new engine. Other obstacle
classes retain their existing single-frame estimates. This is a conservative
flicker guard, not a physical rail detector. It can only retain or widen a
candidate set; it cannot improve exact singleton accuracy. Its effect on
candidate recall, ambiguity, unknown-slot overflow and live latency must be
measured on independent footage before enabling it for DQN. The default
estimator retains the original single-frame lane heuristics; no checkpoint or
replay schema change is required for the disabled experiment.

## Independent lane review

Record gameplay as usual; nearby overlay labels now show the track ID and
provisional lane letters (L/C/R, question mark means estimated). Toggle labels
with L. Review the original screenshots or align video frames with the saved
timing sidecar; do not use predicted labels as ground truth. Use a new recording
that was not used to tune the heuristic.

```bash
.venv/bin/python scripts/observe.py --duration 60
.venv/bin/python scripts/review.py lanes models/evaluation/engine_live_ID/states.jsonl --template lane_marks.csv
```

The template is bound to the completed log by its SHA-256. Keep the
`log_sha256` column unchanged; regenerate older templates lacking this field.
Fill the CSV's `lane` column with 0 (left), 1 (center), or 2 (right) only when
the physical obstacle lane can be independently established. Leave obscured or
ambiguous examples blank. Review examples across all classes and distance
bands, especially nearby approaches and camera motion. Then run:

```bash
.venv/bin/python scripts/review.py lanes models/evaluation/engine_live_ID/states.jsonl --marks lane_marks.csv
```

The report separates correct singletons divided by all reviewed instances,
singleton coverage, accuracy conditional on a singleton, and candidate recall.
It also reports each class and nearby/distant band. Blank marks are excluded and
counted. This measures lane assignment **conditional on a detected object**;
missed objects and incorrectly associated track IDs require separate review.
Repeated observations of an obstacle are correlated, so frame counts are not
independent encounters. No new live accuracy is claimed by this change.

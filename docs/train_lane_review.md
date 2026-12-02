# Train lane disagreement review — 2026-12-01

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
`models/player_detector/best.pt`. A distinct preceding original within 12 frame
IDs supplied player stability, using synthetic 0.2-second review intervals.
No obstacle approach velocity or live timing was inferred from those intervals.
The disposable screen outputs are in
`models/evaluation/train_lanes_20261201/`; the tracked fixtures are the portable
regression evidence. The final rule was narrowed after reviewing the initial
screen, so these clips must not be presented as a blind holdout evaluation.

## Verification and remaining limits

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_train_lane_disagreement tests.test_live_inference tests.test_horizontal_lanes tests.test_rl_observation -v
```

Tests exercise actual RL unknown-slot routing, candidate masks, reviewed-geometry
precedence, mirrored layouts, diagnostic abstention, and rejection of unstable,
missing, upper-body, stale, ambiguous, oversized and clipped inputs. Fixture tests
need no screenshots, GPU, browser or keyboard access. No new gameplay survival
result is claimed. Full lane accuracy and the effect of increased ambiguity on a
trained policy remain unmeasured.

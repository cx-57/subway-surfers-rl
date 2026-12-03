# Obstacle Lane Detection — Comprehensive Validation

Conduct a meticulous evaluation of obstacle lane detection in `subway-surfers-rl`. Prioritize empirical accuracy, generalization, computational efficiency, and consistency with the original vision-based RL architecture.

## 1. Development rules

- Work exclusively on `main`. Never create branches. Make at most one commit.
- Keep the repository clean, organized, and minimal. Do not create unnecessary files, folders, scripts, reports, or duplicate implementations.
- Reuse existing modules, tests, documentation, and evaluation infrastructure wherever possible. Consolidate related functionality without making files clunky or exceeding 500 lines.
- Preserve original screenshots, annotations, checkpoints, and meaningful evaluation evidence.
- Do not modify DQN, the reward function, action space, detector weights, or 244-feature observation schema.
- Do not introduce speculative heuristics or reintroduce automatic rail reconstruction.

## 2. Establish the baseline

Read the README, relevant documentation, existing validation results, and lane-estimation code. Run the complete regression suite.

Verify that live observation and RL produce consistent lane estimates and that the experimental temporal guard is disabled by default.

Inspect available gameplay recordings, original screenshots, and state logs before requesting new footage.

## 3. Evaluate obstacle lane accuracy

Open Subway Surfers in Chrome. Select opposite corners of the gameplay region
and press Enter; return to Chrome during the 15-second countdown. Keep the
observer outside the selected area. Q/Esc, closing the window or Ctrl+C stops
the run. B/L/P/S toggle boxes, lane labels, player and status. Use `--no-video` to disable the
default annotated MP4 or `--template-player` to compare the template tracker.
Use `--gameplay-hud config/rl.local.json` with the matching crop to suppress
diagnostic recommendations when the calibrated gameplay HUD is absent.

Visually determine physical obstacle lanes from original footage, independently of predicted labels.

Target at least 300 reviewed observations across 100 distinct obstacle encounters and several recordings, if sufficient footage exists.

Evaluate all seven obstacle classes, prioritizing blocking trains, ramp trains, and barriers. Include:

- All three obstacle and player lanes
- Different obstacle distances and gameplay speeds
- Camera movement and player lane changes
- Jumping, rolling, occlusion, and clipped boxes
- Multiple simultaneous obstacles
- Consecutive observations of persistent obstacle IDs

Do not fabricate ground truth or count nearly identical frames as independent encounters. Leave genuinely ambiguous examples unclassified.

## 4. Compare methods

Evaluate these methods against identical reviewed evidence:

A. Original screen-column estimation.
B. Current player-relative lane estimation.
C. Experimental temporal lane guard.

Measure unique-lane accuracy, candidate recall, singleton coverage, incorrect singleton rate, ambiguity, temporal consistency, unknown-slot overflow, and inference latency.

Separate results by obstacle class, proximity, player lane, and recording. Report detection misses and identity errors separately.

Suggested initial acceptance targets:

- Historical nearby mAP50: 75.78%; precision 86.92%, recall 86.37% on 367 frames
  at the uniform 0.50 cutoff.
- Player lane: nine selected cases matched; general accuracy is unmeasured.
- Obstacle lane: six selected train cases retain the correct candidate; ambiguity
  remains. The experimental track-history guard is disabled by default until
  independent review demonstrates a benefit. See [lane review](docs/lanes.md).
- Player pose: partial coverage, no independent accuracy; see [player tracking](docs/player.md).
- No imitation-learning trainer or validated live DQN performance yet.

- Nearby unique-lane accuracy: ≥95%
- Nearby candidate recall: ≥98%
- Nearby singleton coverage: ≥95%
- Incorrect singleton rate: ≤2%
- Additional estimation latency: ≤2 ms
- All regression tests passing

Do not confuse candidate recall with actual lane accuracy.

## 5. Prevent overfitting

Separate development footage from independent evaluation footage. Do not tune thresholds against the holdout set.

Identify systematic failure mechanisms rather than introducing exceptions for individual screenshots. Prefer simple, geometrically justified improvements.

Only modify the algorithm if evidence demonstrates a meaningful improvement without significant regressions, additional ambiguity, or reduced FPS. Otherwise, retain the baseline.

## 6. Deliverables

Provide a concise but comprehensive report covering:

- Regression results and recording provenance
- Accuracy metrics and method comparisons
- Major failure mechanisms, with representative visual examples
- Computational performance
- Generalization risks and remaining limitations
- Recommended next steps

Update existing documentation rather than creating redundant reports. Keep raw evaluation outputs under the existing ignored evaluation directory. Remove disposable artifacts only when they are demonstrably unnecessary.

If additional live gameplay is required, stop and give me precise commands, scenarios, and recording durations.

Be extremely meticulous. Do not prioritize apparent progress over correctness. The objective is reliable, actionable obstacle-lane information for DQN while keeping the entire repository simple, maintainable, and clean.

## December 3 implementation and measured results

The original geometry assumed that the middle rail projects onto the horizontal
image center at every distance. Visually reviewed Chrome frames showed distant
middle-rail trains left of that position, causing incorrect left assignments;
right-rail trains could also be assigned center. The shared screen estimator now
uses a distant center of 0.46 image width, tapering linearly to 0.50 at box-bottom
fraction 0.65. This preserves the previous center at nearby train depths.
Both live observation and the RL fallback use the shared estimator. Explicit
reviewed geometry retains precedence in RL. DQN, reward, detector weights,
action space, and the 244-feature schema were not changed. The upstream experimental temporal guard remains disabled by default.
The live evaluation below predates that upstream integration.

### Live evaluation

All results below use original screenshots captured from live Chrome gameplay
and AI-assisted visual physical-lane review. Object IDs were shown for matching;
predicted lane text was hidden during review. Repeated frames from an encounter
are correlated observations, not independent encounters. Ads, score screens,
opening animations and revive screens were excluded from scoring.

| Evidence | Exact single-lane matches | Candidate recall | Nearby exact matches |
| --- | --- | --- | --- |
| Initial sample, previous geometry: 22 blocking-train observations, 8 encounters | 13/22 (59.1%) | 19/22 (86.4%) | 6/6 |
| Fresh comparison, previous geometry: 16 observations | 7/16 (43.8%) | 13/16 (81.3%) | 6/7 |
| Same fresh observations, corrected geometry | 12/16 (75.0%) | 15/16 (93.8%) | 6/7 |
| Additional frozen-parameter run, previous geometry: 6 observations, 2 encounters | 5/6 (83.3%) | 6/6 | 2/2 |
| Same additional run, corrected geometry | 6/6 (100%) | 6/6 | 2/2 |

The 16-observation comparison includes blocking trains, ramps and an overhead
barrier from two runs; a third run was excluded because its physical lanes were
ambiguous. Incorrect singleton assignments fell from 3/16 to 1/16. One nearby
ramp remained incorrect under both methods during camera/player displacement.
No parameters were adjusted after the additional run. These samples do not
establish 95% nearby accuracy, all-class accuracy, or freedom from overfitting;
camera framing is a particular remaining risk.

Distance uses the actual class-specific box-bottom/width gate: 0.65/0.12 for
trains and ramps, and 0.55/0.06 for other obstacle classes, plus confidence
filtering. These are screen-space proximity measures, not meters or calibrated
collision times. Candidate recall means that a candidate set contains the
reviewed lane; only a correct singleton counts as an exact lane match.

### Verification, provenance and remaining work

- Full regression suite after integrating upstream lane-module changes: **285 tests run, successful, one skipped**. A new
  perspective regression failed before the change and passed afterward.
- Existing six selected development train fixtures: screen columns uniquely
  matched 3/6 with candidate recall 3/6; the preceding player-relative method
  uniquely matched 2/6 with recall 6/6. These are development evidence, not
  independent accuracy estimates.
- Prior microbenchmark: median screen-column call approximately 0.0006 ms and
  player-relative call 0.0018 ms. These measurements precede this geometry
  change, exclude model inference, and do not establish current live FPS.
- Live predictions and raw screenshots remain in ignored evaluation folders:
  `models/evaluation/chrome_check_1796312724212975000/` (initial sample),
  `chrome_check_1796313367117369000/` (fresh comparison), and
  `chrome_check_1796313558011149000/` (additional run), with reviewed labels in
  each folder's `lane_review.json`. Raw captures are local, not uploaded here.
- The requested 300 reviewed observations across 100 distinct encounters,
  seven-class breakdowns, speed/framing coverage, identity-error labeling,
  overflow analysis and independent latency acceptance remain incomplete.

See [the lane report](docs/lanes.md) for the detailed comparison. The next
validation should freeze this geometry and review more encounters across
different camera framing, player lanes, obstacle classes and distances before
further tuning or claiming the README acceptance targets are met.

# Obstacle Proximity — Validation and Improvement

Conduct a meticulous evaluation of obstacle proximity estimation in `subway-surfers-rl`. Determine whether obstacles are recognized early enough for the agent to react successfully without excessively premature warnings.

## 1. Development rules

- Work exclusively on `main`. Never create branches. Make at most one commit.
- Keep the repository clean, minimal, and organized. Do NOT create unnecessary files, folders, scripts, helper modules, or redundant reports.
- Reuse and consolidate existing implementations wherever possible. Keep Python files under 500 lines.
- Preserve existing models, datasets, annotations, and meaningful evaluation evidence.
- Do not modify obstacle classification, obstacle lane detection, player lane detection, DQN, reward functions, or the observation schema.
- Keep the README intact. Do not paste these instructions into repository documentation.

## 2. Establish the baseline

Read the relevant implementation and previous validation reports. Run the complete regression suite.

Evaluate the existing proximity thresholds:

- Trains and ramps: box bottom ≥65% of image height and width ≥12% of image width.
- Other obstacles: box bottom ≥55% and width ≥6%.

Verify appropriate handling of missed, stale, and ambiguously associated obstacles.

Inspect existing gameplay recordings, screenshots, state logs, and avoidance trials before requesting additional footage.

## 3. Measure proximity performance

Evaluate all seven obstacle classes, prioritizing trains, ramps, and barriers. Include varying gameplay speeds, camera displacement, lane changes, occlusion, and simultaneous obstacles.

Measure:

- Proximity precision and recall against independently reviewed evidence
- Premature, late, and missed proximity classifications
- Time between nearby-threshold crossing and collision or required intervention
- Available reaction time after capture, inference, and keyboard latency
- Successful avoidance in controlled trials
- Temporal consistency across continuing obstacle IDs
- Median and p95 computational latency

Separate proximity errors from classification, lane estimation, tracking, and control errors.

Target 100 distinct obstacle encounters if sufficient footage exists. Do not inflate sample sizes using correlated frames or confuse screen-space proximity with physical distance.

## 4. Improve only where justified

Identify systematic failure mechanisms. If necessary, investigate simple improvements using bounding-box geometry, approach velocity, and existing tracking history.

Avoid hardcoded exceptions, speculative heuristics, unnecessary complexity, and overfitting to individual recordings.

Separate development and independent evaluation footage. Freeze parameters before independent testing. Retain the baseline if changes do not produce meaningful improvements.

DQN must remain responsible for action selection.

## 5. Deliverables

Report baseline accuracy, per-class results, reaction lead times, failure mechanisms, before-and-after comparisons, runtime performance, regression results, and remaining limitations.

Update existing documentation rather than creating new reports. Store necessary raw evaluation outputs in the existing ignored evaluation directory. Do not clutter the repository with temporary scripts or redundant artifacts.

Determine whether proximity is sufficiently reliable for initial DQN training. If additional live gameplay is necessary, stop and provide precise testing instructions.

Be meticulous but do not overengineer. We need a sufficiently reliable, generalizable proximity estimator, not a perfect handcrafted avoidance system.

## Implementation and live findings — December 3, 2026

The existing offline review command now supports proximity labels without
capturing the screen, loading models or controlling Chrome:

```bash
.venv/bin/python scripts/review.py proximity models/evaluation/YOUR_RECORDING/states.jsonl --template models/evaluation/proximity_marks.csv
.venv/bin/python scripts/review.py proximity models/evaluation/YOUR_RECORDING/states.jsonl --marks models/evaluation/proximity_marks.csv
```

The CSV binds independently reviewed labels to a recording hash. Blank labels
are unscored; an entirely blank review is rejected. Reports include per-class
precision/recall, confusion counts, distinct track encounters and transitions
between reviewed nearby/distant observations. Missed, stale, invalid and
association-ambiguous observations are excluded from accuracy and counted
separately. Missing observation age is rejected rather than treated as fresh.
Track IDs can fragment, so encounter counts still need identity review.

Reviewed event timestamps and measured keyboard latency optionally support
threshold-to-event lead and reaction-budget distributions. Reaction budget
subtracts observation age and keyboard latency once each. Invalid or conflicting
timing inputs are rejected; unavailable timing is left unmeasured. Sparse review
provides the first reviewed nearby sample, not an exact threshold-crossing time.
Use the existing avoidance review command for controlled avoidance outcomes.

### Three short live Chrome runs

Original gameplay frames and states were reviewed from these local captures:

- `models/evaluation/chrome_check_1796314806520366000/run1`
- `models/evaluation/chrome_check_1796314841055285000/run3`
- `models/evaluation/chrome_check_1796314841055285000/run4`

Ads, score screens and revive frames were excluded. Recomputing the existing
class-specific proximity gate on **34 pre-terminal gameplay states** (10, 15
and 9 respectively) found **zero disagreements** with logged nearby IDs. This
is implementation agreement, not independently labeled precision or recall.
Visual review showed distant trains/ramps initially outside the nearby set and
approaching objects entering it as their boxes grew. In the first run two ramp
tracks entered at capture-relative 2.551 s and 3.013 s; in the third a train
entered at 2.926 s. These offsets do not start at gameplay onset.

Sampled observation ages were approximately **58–61 ms**. Keyboard latency,
last-safe-intervention times and avoidance success were not established, so
these runs do not establish available reaction budgets or readiness for DQN
training. A center barrier remained below the 0.55 bottom cutoff near the end
of the third run (bottom about 0.51, width about 0.089), consistent with its
distant flag. Its main ID persisted; the footage does not prove a missed nearby
barrier or barrier-caused crash. The runner moved left beside a train before
the revive screen; collision attribution remains unresolved.

The baseline thresholds, models, lanes, DQN and observation schema are unchanged.
General proximity accuracy, premature/late intervention rates, all-seven-class
coverage and computational latency percentiles remain unmeasured. No proximity
improvement is claimed from these short runs. Details and annotation guidance
are in [offline evaluation](docs/offline.md).

Verification: **289 tests run successfully, one skipped**, including synthetic
CSV-to-report round-trip, recording-hash validation, reaction-budget arithmetic,
blank-review rejection and invalid-latency rejection. Raw captures remain local
in the ignored evaluation directory and are not included in Git.

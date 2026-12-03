# Offline evaluation and feature regression checks

`scripts/review.py report` reads existing `states.jsonl` and
`evaluation_episodes.jsonl` files. Folder inputs are searched recursively and
overlapping inputs are deduplicated. It performs no capture, detector inference,
browser operations, keyboard input, training, or checkpoint/replay-pickle loading.
You can use your computer normally while it runs.

```powershell
.\.venv\Scripts\python.exe scripts/review.py report models/evaluation --replay-encoder --output models/evaluation/offline_NEW
```

The new output folder contains `report.md` and `report.json`. Existing reports
and source logs are never overwritten. The JSON includes source SHA256 hashes,
observation age/interval distributions, stale counts (default threshold 0.5 s),
player/lane/movement availability, and diagnostic recommendation counts. Use
`--max-age SECONDS` to change the reporting threshold. It does not alter the
live agent's freshness limit. Empty recordings are explicitly marked `empty`;
malformed rows, nonfinite/negative timing and nonincreasing timestamps fail checks
with a file and line number. The command returns 1 for failed checks, 2 for invalid
arguments, and 0 otherwise, including when some sources are empty.

If evaluation episode logs are supplied, each policy gets survival mean, median,
5th/95th percentiles, reward statistics, truncation count and a reproducible
1,000-resample percentile bootstrap interval for mean survival. An interval is
unavailable with fewer than two episodes. Policies and runs remain separate;
the report does not infer missing baselines or policy performance from observation
logs, empty monitor CSVs or diagnostic suggestions. Truncated episodes are censored,
and the reported statistics describe recorded durations. Browser seeds do not
establish identical game layouts or independent samples.

## Check a code change against saved features

Choose a nonempty recording or a folder containing only the nonempty recordings
you want to freeze. First create a baseline, then rerun after changing code:

```powershell
.\.venv\Scripts\python.exe scripts/review.py report models/evaluation/YOUR_RECORDING --replay-encoder --output models/evaluation/features_before
.\.venv\Scripts\python.exe scripts/review.py report models/evaluation/YOUR_RECORDING --replay-encoder --baseline models/evaluation/features_before/report.json --output models/evaluation/features_after
```

Replay reconstructs saved player/track states and calls the actual current RL
encoder in timestamp order, resetting history at every recording boundary. It
checks float32 output, bounds, and initial history masks, then hashes the ordered
vectors in little-endian float32 format. Exact comparison requires the same source
paths, source bytes and encoder schema. Missing/empty recordings, changed sources,
schema changes and changed feature hashes all fail comparison explicitly. An
intentional feature change requires review and a new baseline; a hash difference
does not say whether a change is better or worse.

The saved diagnostic vector is **not** used as the RL vector. Historical detections
are not recomputed, so this checks the encoder and saved-log integrity, not current
detector accuracy or live policy survival. The logs do not contain executed policy
actions or reliable episode boundaries. Each file is treated as one continuous
sequence with `previous_action=NO_OP` as an unknown-action placeholder; the replay
must not be treated as RL training data. Recommendations are counted separately
and never substituted for actual actions. Availability counts can include menus
and cannot establish lane or movement accuracy without reviewed gameplay labels.

## Proximity review (implemented; evaluation not yet run)

### December 3 short live review

Three Chrome gameplay captures were inspected: `chrome_check_1796314806520366000/run1`,
`chrome_check_1796314841055285000/run3`, and that folder's `run4` under
`models/evaluation/`. Ads, menus and revive frames were excluded. An audit of
34 pre-terminal gameplay states (10/15/9 respectively) found zero disagreements
between logged nearby IDs and recomputation of the existing class-specific
confidence/bottom/width gate. This measures implementation agreement, not
independently labeled proximity precision or recall.

Visual review showed distant trains and ramps initially outside the nearby set,
with approaching ramps/trains entering as their boxes grew. In the first run,
two ramp tracks entered at capture-relative 2.551 s and 3.013 s. In the third,
a train entered at 2.926 s. These offsets start at capture, not gameplay onset.
Sampled observation ages were approximately 58–61 ms; no measured keyboard
latency or last-safe-intervention labels were collected, so reaction budgets
and successful-avoidance accuracy remain unmeasured.

The third run's center barrier stayed below the 0.55 bottom cutoff (about
0.51 with width 0.089 near the end), so its distant flag follows the configured
gate. Earlier detections included multiple IDs, but the main barrier ID did
persist; this is not evidence of a missing nearby detection or a barrier-caused
crash. The runner moved left beside a train before the revive screen. Collision
cause and last-safe timing were not independently resolved. A screen-space
nearby label for a train in another lane is not itself a premature warning.

These three short runs support basic gate operation. They do not establish
reaction sufficiency, independent proximity accuracy, all-seven-class coverage,
or readiness for initial DQN training. No proximity thresholds were changed.

Use the existing review command on a completed standard `states.jsonl` recording:

```bash
.venv/bin/python scripts/review.py proximity models/evaluation/YOUR_RECORDING/states.jsonl --template models/evaluation/proximity_marks.csv
.venv/bin/python scripts/review.py proximity models/evaluation/YOUR_RECORDING/states.jsonl --marks models/evaluation/proximity_marks.csv
```

The template leaves `nearby` blank for independent visual review. Enter `1` for
reviewed nearby and `0` for reviewed distant; leave uncertain or non-gameplay rows
blank. Review original footage before consulting predictions. The CSV hash binds
labels to the exact recording. Templates never overwrite an existing file.

The scorer reports per-class precision/recall, false positives/negatives, distinct
track encounters, and flips between reviewed eligible observations. Missed,
association-ambiguous, stale and unknown-gate observations are reported separately
and excluded from accuracy. Encounter counts are track IDs within one recording;
identity fragmentation can inflate them and must be independently audited.

Optional `event_timestamp` is a reviewed collision or required-intervention time
on the log's absolute timestamp clock. Keep it consistent within an encounter.
Optional `keyboard_latency_seconds` must be independently measured, nonnegative,
and consistent for that encounter. Reaction budget subtracts observation age
(which already includes capture/inference) and keyboard latency from event lead.
Negative budgets remain visible. Lead and budget distributions include median
and p95; a nearby crossing is the first eligible *reviewed* nearby observation,
so sparse review cannot establish its exact time. No latency is invented when
measurements are absent. Supply one completed recording per invocation.

This evaluates logged detected instances, not detector recall. False positives
and negatives alone do not establish premature or late intervention. Use existing
`review.py avoidance` for controlled avoidance outcomes. Physical-distance truth,
detection misses, identity errors, lane errors, speed/scenario coverage, timing
annotation and computational latency measurements still require separate review.
The implementation does not decide whether proximity is ready for DQN training;
that requires running the independent evaluation. Baseline proximity thresholds,
classifiers, lanes, action selection and observation schema are unchanged.

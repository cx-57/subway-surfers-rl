# Offline evaluation and feature regression checks

`scripts/offline_report.py` reads existing `states.jsonl` and
`evaluation_episodes.jsonl` files. Folder inputs are searched recursively and
overlapping inputs are deduplicated. It performs no capture, detector inference,
browser operations, keyboard input, training, or checkpoint/replay-pickle loading.
You can use your computer normally while it runs.

```powershell
.\.venv\Scripts\python.exe scripts/offline_report.py models/evaluation --replay-encoder --output models/evaluation/offline_NEW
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
.\.venv\Scripts\python.exe scripts/offline_report.py models/evaluation/YOUR_RECORDING --replay-encoder --output models/evaluation/features_before
.\.venv\Scripts\python.exe scripts/offline_report.py models/evaluation/YOUR_RECORDING --replay-encoder --baseline models/evaluation/features_before/report.json --output models/evaluation/features_after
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

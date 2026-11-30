# Perception validation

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

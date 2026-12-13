# Subway Surfers DQN at 10,000 transitions

[Current project status and open concerns](status.md)

The final DQN averaged **5.02 seconds** of survival over 20 live gameplay
episodes, compared with **2.31 seconds** for no-op and **1.51 seconds** for
random, each over 20 episodes. The improvement met the learning milestone
with DQN alone.

The ten-minute stability test used one visible and one headless actor. Each
contributed 827 valid transitions, for 2.76 transitions per second combined.
All 223 reset attempts succeeded and the timing safeguards rejected zero
transitions. The longer run switched to two headless actors after the visible
actor stalled during a reset. The learner resumed from its saved model and
replay at 5,312 cumulative transitions and finished at 10,000.

## Evaluation

The first evaluation ran eight episodes for each checkpoint and baseline.
The confirmation ran another 12 episodes for each baseline and the final
checkpoint. The episode files preserve individual survival times and timing
metrics. Four invalid attempts were rerun.

- [Checkpoint results](eval.json) and [96 episode records](eval.jsonl)
- [Confirmation results](confirm.json) and [36 episode records](confirm.jsonl)

## Training and gameplay files

- [Training reports and run logs](logs.zip) contain the stability
  runs, training segments, evaluation worker logs, configuration, and failure
  screenshots. Local home and checkout paths in the text logs were shortened.
- [Checkpoints and replay](models.zip) contains all ten
  checkpoints with their observation schemas, the two resume snapshots, and
  the final replay with 10,000 valid transitions. Checkpoint filenames use
  cumulative transition counts. Model counters are relative to the segment
  after a resume.
- [Gameplay reel](gameplay.mp4) and [clip provenance](clips.json)
  show live gameplay from the 1,000-, 7,000-, and 10,000-transition checkpoints.

## Checkpoints from 11,000 to 30,000

Each checkpoint played eight live episodes. The 18,000-step checkpoint
had the highest mean survival at 7.61 seconds. Among the 21,000–30,000
checkpoints, the best was 25,000 at 7.25 seconds. The final checkpoint
averaged 4.25 seconds.

- [Checkpoint table](steps.csv) and [160 episode records](steps.jsonl)
- [All 20 checkpoints, final replay, and training logs](train.zip)

## Checkpoints from 31,000 to 40,000

The block averaged 5.63 seconds across 80 live episodes. The 38,000-step
checkpoint had the highest mean at 8.09 seconds. The 40,000-step checkpoint
averaged 4.68 seconds.

- [Checkpoint table](run.csv) and [80 episode records](run.jsonl)
- [Ten checkpoints, final replay, and training logs](run.zip)

## Checkpoints from 41,000 to 50,000

Three headless actors added 10,000 valid transitions in **36 min 44 s**
at **4.54 transitions/s**, measured across both segments and the restart.
The run recorded eight timing rejections and 735 successful resets in 736
attempts. The 80 evaluation episodes averaged **4.88 s**. The highest mean
was **6.92 s at 42k**, while the highest median was **6.24 s at 48k**.
The 50k checkpoint averaged **4.08 s** with a **3.57 s** median.

- [Checkpoint table](50k.csv) and [80 episode records](50k.jsonl)
- [Ten checkpoints, final replay, and training logs](50k.zip)
- [27.11 s training run](clip-03.mp4), [23.52 s at 48k](clip-08.mp4),
  and [20.96 s at 50k](clip-09.mp4). All ten newly published clips are
  listed with their sources and durations in the [video manifest](videos.json).

## Survival averages by 10,000 steps

Each block includes 80 live episodes across ten checkpoints. The running
mean includes all checkpoints through the listed step.

| Steps | Block mean survival | Running mean survival |
| ---: | ---: | ---: |
| 10,000 | 2.84 s | 2.84 s |
| 20,000 | 4.86 s | 3.85 s |
| 30,000 | 4.98 s | 4.23 s |
| 40,000 | 5.63 s | 4.58 s |
| 50,000 | 4.88 s | 4.64 s |

## Three Chromium browsers

In two three-minute comparisons, three muted headless browsers collected
6.08 and 4.12 valid transitions per second. Two browsers collected 3.09 and
3.26, for gains of 96.9% and 26.5%. The first comparison was separated by a
pause. The second ran back-to-back in reverse order.

Three more 45-second trials measured 4.64, 5.64, and 5.13 transitions per
second, averaging 5.14. All three actors contributed in every trial, with
zero timing rejections. [Benchmark data](speed.csv)

## Blocking-train dodges

The player lane matched all 30 visually reviewed encounters. Train lanes
matched 16 of 30. The camera correction matched all 30 development labels
and improved the separate check from 6 of 12 to 11 of 12. The correction
was tested on compact blocking trains during the experiment.
[Lane audit](lanes.csv) · [Separate lane check](lane-test.csv)

Among the ten same-lane threats, the clear adjacent direction agreed with
the review six times before correction and five times after. This proxy
marks a lane as occupied when a detected obstacle reaches within 8% of the
image height of the target train's bottom, or closer to the runner.
An unoccupied result reflects detector coverage.

The retired clone experiment replaced the 50k DQN's action with a
human-trained left, right, or no-op decision near a blocking train. The
clone trained on 292 examples from five recordings and averaged 71% recall
across the three actions on a sixth recording with 70 examples.
[Training counts](clone.json)

| Policy | Trains cleared | Median survival | Jump or roll |
| --- | ---: | ---: | ---: |
| 18k DQN | 3/8 | 3.74 s | 79% |
| 50k DQN | 4/13 | 2.63 s | 92% |
| 50k DQN with clone | 5/10 | 1.29 s | 65% |

The live test used 18 attempts per policy. Timing checks rejected two
episodes each for 18k and 50k. The train score uses the first clearly
trackable ground-level train in the runner's path per eligible episode.
A train counted as cleared when play continued beyond its front. Episodes
without a clear encounter were left out of the train score. Layouts varied,
and the visual review was unblinded. The clone had the highest observed
clearance rate and the lowest median survival. In six of its eight
sub-second runs, it swiped toward a detected train. The sample is too
small to establish a reliable clearance advantage.

- [Reviewed encounters](encounters.csv) and [live comparison](dodge.csv)
- Collect directly from a DQN checkpoint with `scripts/dodge.py MODEL OUTPUT`.
- Rebuild the comparison with
  `scripts/dodge_report.py runs/dodge results/encounters.csv results/dodge.csv`.

## Live DQN retest

Five DQN checkpoints and two baselines each completed 24 live episodes. Both
headless browsers ran every policy once per block in randomized order. The
game chose the layouts. DQN actions came directly from each checkpoint.
One timing rejection was discarded and the same policy was replayed.

| Policy | Mean survival | Median survival | Jump or roll | Trains cleared |
| --- | ---: | ---: | ---: | ---: |
| 10k | 5.71 s | 4.85 s | 95% | 2/2 |
| 18k | 4.43 s | 3.28 s | 91% | 4/7 |
| 38k | 5.54 s | 4.22 s | 76% | 3/5 |
| 48k | 4.68 s | 3.33 s | 93% | 4/5 |
| 50k | 5.46 s | 5.41 s | 90% | 2/4 |
| No-op | 2.55 s | 1.56 s | 0% | 0/8 |
| Random | 1.15 s | 0.94 s | 44% | 0/5 |

Eight episodes per policy were selected for visual review independent of
survival. Review sheets hid policy names. The audit counted at most one
clearly trackable ground-level train in the runner's lane per episode. A clear
required visible gameplay beyond the train's front. The 56 reviewed episodes
yielded 36 eligible encounters. Lane estimates and actions are recorded next
to the visual outcomes. Routes and detector coverage affect which episodes
produce an eligible encounter.

50k had the highest median, while 10k had the highest mean. The five medians
varied across checkpoints, and the clearance counts are too small to rank
their train avoidance. The first lateral action recorded before the closest
visible frame was a right swipe in all 15 clears. These encounters show
successful dodges and leave left-versus-right adaptation unproven. The
25.43-second and 26.52-second clips came from 10k and 18k, respectively.

- [Comparison table](compare.csv) and [all 168 episodes](compare.jsonl)
- [Train labels and action choices](trains.csv) and [review frames](review.zip)
- [10k clip](clip-11.mp4) and [18k clip](clip-12.mp4)

# Subway Surfers DQN at 10,000 transitions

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

## Survival averages by 10,000 steps

Each block includes 80 live episodes across ten checkpoints. The running
mean includes all checkpoints through the listed step.

| Steps | Block mean survival | Running mean survival |
| ---: | ---: | ---: |
| 10,000 | 2.84 s | 2.84 s |
| 20,000 | 4.86 s | 3.85 s |
| 30,000 | 4.98 s | 4.23 s |
| 40,000 | 5.63 s | 4.58 s |

## Three Chromium browsers

In two three-minute comparisons, three muted headless browsers collected
6.08 and 4.12 valid transitions per second. Two browsers collected 3.09 and
3.26, for gains of 96.9% and 26.5%. The first comparison was separated by a
pause. The second ran back-to-back in reverse order.

Three more 45-second trials measured 4.64, 5.64, and 5.13 transitions per
second, averaging 5.14. All three actors contributed in every trial, with
zero timing rejections. [Benchmark data](speed.csv)

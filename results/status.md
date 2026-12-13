# Project status — December 12, 2026

## DQN training

- Training reached 50,000 accepted live-game transitions. The final model,
  replay, and checkpoints for 41k through 50k are available together.
  [Checkpoint table](50k.csv) · [Episode records](50k.jsonl) · [Run archive](50k.zip)
- Ape-X lets the DQN learn from survival time and crashes while exploring
  all five actions. The experimental imitation model, dodge override, and
  lane-based action filter were removed. Four short live episodes exercised
  the restored DQN-only evaluation path.
- The DQN beat no-op and random at 10k. Subsequent blocks improved through
  40k before the 41k–50k block slipped from 5.63 s to 4.88 s mean survival.
  A new 168-episode retest gave 50k the highest median at 5.41 s and 10k the
  highest mean at 5.71 s. Median survival varied across the five checkpoints.
  [Training results](README.md) · [Complete retest](compare.csv)

## Obstacle recognition and action quality

- The lane audit found 30/30 correct player lanes and 16/30 correct train
  lanes. An experimental camera adjustment recovered 11 of 12 train lanes
  in a separate check, up from 6 of 12. In the ten reviewed same-lane
  threats, available adjacent-lane estimates agreed five times after the
  adjustment. Wrong or uncertain lane estimates make the DQN's inputs less
  informative. [Lane audit](lanes.csv) · [Separate lane check](lane-test.csv)
- In the reviewed blocking-train encounters, 18k passed 3/8 and 50k passed
  4/13. Jump or roll accounted for 79% and 92% of actions, respectively.
  The retired clone passed 5/10, yet swiped into a lane with a detected
  train in six of its eight sub-second runs. The evidence shows a specific
  failure in the override and leaves the DQN's learned avoidance uncertain.
  [Encounter labels](encounters.csv) · [Policy comparison](dodge.csv)
- The new audit verified 36 distinct ground-level train encounters in 56
  presampled episodes. 50k cleared 2/4, 18k cleared 4/7, and the two baselines
  cleared 0/13 combined. 50k still jumped or rolled on 90% of decisions.
  The samples support some successful DQN dodges and leave the learning
  trend uncertain. [Train audit and action choices](trains.csv)

## Chromium and throughput

- The earlier launch failure came from a missing Playwright Chromium
  revision in the expected cache. The current installation launched four
  independent headless Chromium instances. All four contributed to the
  same replay from live gameplay. [Chromium launch notes](../docs/apex-sustained.md)
- The three-browser benchmarks varied from 4.12 to 6.08 transitions/s
  in three-minute tests, versus 3.09 to 3.26 with two browsers. These were
  sequential trials. Host load and the time spent waiting for a new round
  can shift their measured rates. [Raw comparison](speed.csv)

### Four headless agents

Each layout used four live game sessions, CDP JPEG capture, and a 30-second
window starting once every actor had contributed. The learner ran in its
own process in every layout.

| Chromiums | Python actor processes | Valid transitions/s | Timing rejections | Resets | Peak tree RSS |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1 | 3.77 | 0 | 23/23 | 3,234 MiB |
| 4 | 4 | 5.17 | 0 | 26/26 | 3,572 MiB |
| 2 | 2 | 3.23 | 0 | 21/21 | 3,729 MiB |
| 1 | 1 | 4.53 | 0 | 19/19 | 3,319 MiB |

The fastest layout in these sequential trials used four separate browsers
and four Python actor processes. Throughput includes time spent resetting
after crashes. Reset counts, timing rejections, and peak memory cover the
whole trial. A 30-second window can favor layouts that happened to spend
less time waiting for a new round.

### 30-minute attempt

The four-browser, four-process run stopped after **8 min 40 s** of shared
gameplay. The central replay accepted 2,430 transitions, including 2,416 in
the shared window at **4.64 transitions/s**. All four actors contributed
in each elapsed minute. The learner performed 604 optimizer updates.
[Trial reports, failure screenshots, checkpoints and replay](four.zip)

| Actor | Valid transitions/s | Observation age median / p95 | Action-to-observation p95 | Timing rejections | Resets |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.10 | 133 / 270 ms | 1,122 ms | 3 | 77/78 |
| 1 | 1.26 | 130 / 283 ms | 1,157 ms | 2 | 77/78 |
| 2 | 1.22 | 138 / 295 ms | 1,132 ms | 1 | 73/73 |
| 3 | 1.07 | 129 / 247 ms | 1,140 ms | 4 | 80/80 |

Latency and reset counts cover the whole attempt. The last reported reset
counts were 307 successes in 309 attempts. Process-tree CPU was 298% median
and 566% peak, with 100% representing one core. Machine-wide GPU utilization
was 54% median and 64% peak. Process-tree RSS was 2,293 MiB median and
4,036 MiB peak, and the host had 1,200 MiB of RAM available at the median.
RSS can count shared pages more than once. Host swap rose from 2,322 MiB
at startup to a peak of 5,120 MiB.

The worst accepted observation age rose from 324 ms in minute one to
493 ms in minute eight, close to the 500 ms guard. Throughput varied from
2.38 to 5.60 transitions/s in full minutes and held at about 5.4 in minutes
six through eight. The reliability problem appeared in the latency tail.
Actor 3 exhausted its three-retry budget when its fourth rejected step
lost the gameplay HUD during a freshness retry. Its failure screenshot
shows a collision animation. The rejected step stayed out of replay and
the coordinator ended the run. Capture p95 was 104–121 ms across actors,
while replay queue p95 was 11–14 ms. The run establishes where collection
failed. It does not isolate the host resource responsible for the latency
spike or verify 30-minute stability.

## Gameplay

The saved clips are muted recordings from training, checkpoint
evaluation, and the retired clone experiment. Training clips include
exploratory actions. Each clip's source is recorded in the manifest.
[Video manifest](videos.json) · [10k progression reel](gameplay.mp4)

## Timing and reset diagnosis

Three separate headless browsers are the training setup. The four-browser
figures above and below came from separate scaling tests.

1. **Crash during a freshness retry.** The first capture could show gameplay
   while the retry showed a crash. The retry now uses the same game-over
   confirmation as the first capture. Five such deaths were confirmed
   during the later four-browser attempt.
2. **High-score screen before the first observation.** One actor died while
   reset was waiting for the gameplay HUD. Its saved screenshot showed
   “New High Score” and a bright “Press Space to continue” prompt. Reset
   now recognizes confirmed game over during startup and matches the
   continue text across brightness changes before pressing Space.
3. **Late observations under load.** The later four-browser run reached
   9 min 02 s at 5.26 valid transitions/s. It ended when actor 3 produced
   a 2.276 s transition, past the 2.0 s limit, and exhausted its retry
   budget. The three-browser check also logged a 536 ms pre-action
   observation, past the 500 ms limit. These rejected transitions stay out
   of replay. Capture, inference, or host scheduling can contribute to
   the delay. The logs identify the failed timing checks, while the
   underlying cause of each latency spike remains uncertain.

The fixes apply to capture and reset. The DQN still selects actions from
its learned policy and standard exploration during training.
[Reset screenshot and scaling measurements](scale.zip)

The first three-browser follow-up collected 6,594 valid transitions and
stopped after 22 min 45 s of shared play. Actor 2 reached four timing
rejections over the course of the run. Ape-X now limits consecutive
rejections and still counts the run total. A valid transition clears the
streak. The 500 ms freshness and 2.0 s transition limits still apply.

In the train review, all 13 clears with an immediate right swipe already
had a left-lane detection reaching the bottom of the frame. The other two
clears swiped later. This sample offers little evidence about what the
DQN does when only the left lane is open.

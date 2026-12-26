# Subway Surfers RL

## Original YOLO with Double DQN

From the repository root on Python 3.10–3.12, run:

```bash
bash runner/run.sh --policy dqn
```

This checks both original detectors, measures a no-input baseline, trains
the existing prioritized Double DQN learner on live observations, then
reloads and evaluates the policy without exploration. On a fresh profile the runner
tries to finish the tutorial before collecting any rounds. See the [YOLO guide](runner/README.md)
for checkpoint reuse, timing requirements and limitations.

## Reactive YOLO controller

Use the two existing trained obstacle/player YOLO checkpoints with a fresh
visual avoidance controller and real-game no-input comparison:

```bash
git pull --ff-only
bash runner/run.sh
```

See the [YOLO guide](runner/README.md) for the pipeline, tutorial setup,
acceptance criteria, test evidence and limitations. This path requires no new
training. The other experiments below remain available.

## Preserved paper-based pipeline (December 22)

The separate experiment is [pixel behavioural cloning](pixel_bc/README.md), based on the IEEE CoG 2020 end-to-end behavioural cloning architecture. It learns five actions directly from screenshots and human inputs, independently of YOLO, lane heuristics and the legacy DQN. See the guide for recording, training, live evaluation and verification limitations.

The following sections document the preserved legacy RL experiments.

Train a DQN on live Subway Surfers gameplay using the Ape-X learner and
Playwright browser actors. See the [RL guide](docs/rl.md) for setup,
training, and evaluation commands.

Playwright training and evaluation save muted videos of episodes longer than
20 seconds in `results/`. Timed throughput measurements skip recording.
Pass `--no-video` to disable it for other runs.

## DQN results at 10,000 transitions

The final checkpoint averaged **5.02 seconds** of survival in live gameplay.
Each policy below played 20 evaluation episodes.

| Policy | Mean survival |
| --- | ---: |
| Final DQN | 5.02 s |
| No-op | 2.31 s |
| Random | 1.51 s |

The ten-minute mixed-browser test collected **2.76 valid transitions per
second** across one visible and one headless actor. All 223 reset attempts
succeeded. During the longer training run, the visible actor stalled at a
reset, so training resumed from the saved replay at 5,312 transitions and
finished with two headless actors.

[Read the full findings and download the data](results/README.md).
The results include the training logs, all 132 completed evaluation episodes,
ten checkpoints, the final replay buffer, and a gameplay reel.

The [checkpoint table](results/steps.csv) covers the continuation from 11,000
through 30,000 steps. The best mean survival was **7.61 seconds at 18,000 steps**.

See the [latest findings](results/README.md#checkpoints-from-41000-to-50000)
for survival through 50,000 steps and the saved gameplay. The
[168-episode retest](results/README.md#live-dqn-retest) compares five
checkpoints with random and no-op and includes a visual train audit.
The [three-browser test](results/status.md#three-browser-result) sustained
5.11 valid transitions per second for 30 minutes.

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

- [Checkpoint results](evaluation-summary.json) and [96 episode records](evaluation-episodes.jsonl)
- [Confirmation results](confirmation-summary.json) and [36 episode records](confirmation-episodes.jsonl)

## Training and gameplay files

- [Training reports and run logs](training-and-run-logs.zip) contain the stability
  runs, training segments, evaluation worker logs, configuration, and failure
  screenshots. Local home and checkout paths in the text logs were shortened.
- [Checkpoints and replay](dqn-checkpoints-and-replay.zip) contains all ten
  checkpoints with their observation schemas, the two resume snapshots, and
  the final replay with 10,000 valid transitions. Checkpoint filenames use
  cumulative transition counts. Model counters are relative to the segment
  after a resume.
- [Gameplay reel](subway-surfers-ai-reel.mp4) and [clip provenance](gameplay-provenance.json)
  show live gameplay from the 1,000-, 7,000-, and 10,000-transition checkpoints.

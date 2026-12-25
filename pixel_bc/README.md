# Paper-based pixel behavioural cloning

New pipeline, independent of the old object detection, lane estimation, Ape-X and
DQN. Only browser pixels and human arrow-key demonstrations go into the policy.

## Published architecture

[Kanervisto, Pussinen and Hautamäki, *Benchmarking End-to-End Behavioural Cloning on
Video Games*, IEEE CoG 2020](https://arxiv.org/abs/2004.00981), sections III-B and IV-C.
The paper uses a Nature-DQN convolutional backbone as an action classifier:
32 filters (8×8, stride 4), 64 (4×4, stride 2), 64 (3×3, stride 1), FC 512;
ReLU after hidden layers. Filter sizes are from
[Mnih et al., Nature 2015](https://doi.org/10.1038/nature14236).
Here the single 84×84 RGB observation yields five logits (no-op, left, right,
jump, roll). Training uses Adam (lr .001, weight decay 1e-5), cross-entropy,
and up to 30 epochs. The recorder associates an input with the image about
100 ms earlier, following the BC paper's recommendation. Sampling from the
softmax is the default at test time.

The separate [subwAI](https://github.com/nikp06/subwAI) project (MIT, 2021) reports
regular one-minute-plus runs of Subway Surfers using a different pixel CNN and
human demonstrations. It motivates the same approach here, not a reproduced
benchmark. That project uses horizontal mirroring; we use it for training with
left/right swapped. We choose whole-recording validation splits to prevent
near-identical adjacent frames leaking into validation. No handwritten obstacle
or lane policy is used. Optional `--balance` is an explicit departure from the
paper to address sparse action examples.

## One-command complete workflow

From the project root:

```bash
git pull --ff-only
bash pixel_bc/run.sh
```

The launcher installs an isolated environment, runs regression tests and the
Chromium fixture, opens the live game for a 90-second **active gameplay** preflight
(finish the tutorial yourself if needed, start a round and play using at least
two different arrow keys), inspects existing demonstrations,
and records additional five-minute sessions **only until** there are at least
three valid independent sessions with sufficient action coverage. At most six
new recordings are attempted. During each recording, play normally using the
four arrow keys; manually start and restart. The expert input requirement is
fundamental to behavioral cloning, not an installation step. The workflow's
preflight requires at least five observed gameplay seconds, at least 12
distinct fresh gameplay frames/sec during active spans (including capture
stalls in the denominator), 90% fresh recognized gameplay frames, and trusted
events for two distinct arrow directions. Animated menus alone cannot pass.
The setup-only probe below remains a transport diagnostic. Every later recording
is independently checked: at least two-thirds of the configured sampling rate
(10 usable FPS at the default 15 Hz), at least 90% recognized fresh frames
during active spans, and at least 70% aligned active arrow-key events. A
quality-rejected recording stays on disk for diagnosis, is excluded from
training, and consumes one attempt. The workflow retries within its attempt
budget; unrelated infrastructure failures still stop immediately.

It then trains the published CNN using the existing optional class-balanced
loss, reloads the best validation-loss checkpoint, and autonomously evaluates
up to ten episodes within 300 seconds. All existing expert demonstrations and
checkpoints are preserved. Find the status, failure stage, coverage, model path,
verified input counts and observed survival in
`results/bc-workflow-*/workflow.json`.

The default explicit acceptance criterion is ten completed episodes with a
median of at least ten observed gameplay seconds and verified delivered model
actions. This is an engineering target, not a paper benchmark or guarantee.
A long unfinished episode is reported as a lower bound, not a completed run.
Exit codes: 0 target met, 1 infrastructure/data/training failure, 2 evaluation
target not met or incomplete. Configure the budgets with
`bash pixel_bc/run.sh --help`. For example, use
`bash pixel_bc/run.sh --max-new-sessions 0` to reuse adequate existing recordings
and fail rather than collect new ones. For a longer evaluation, set
`--eval-seconds 600 --episodes 10`.

The setup-only and individual commands below remain available for diagnosis.

## Run on the Mac

From the project root, use a separate environment (Python 3.10–3.12
recommended). The setup script installs dependencies and Chromium, runs the
unit and complete browser integration tests, then opens the real game for a
live timing preflight. It stops immediately at a failed step.

```bash
bash pixel_bc/setup.sh
```

The final probe is read-only by the agent; you can manually click/start the
game in the dedicated window. Inspect the printed `summary.json`. It requires
at least 8 distinct fresh frames/sec, 90% fresh observations, and recognizable
game UI. A successful probe is a transport test, not a learned-policy result.
The dedicated profile lives outside the repository at
`~/.subway-surfers-rl/pixel-bc-profile`; the initial tutorial only needs to be
completed once if the game persists its state. Use `--ephemeral` for a clean
session or `--profile /path/to/dedicated-profile` for a different one. Never
point it at a normal personal browser profile.

For first-run tutorial practice, use the same profile and a longer headed probe:

```bash
.venv-bc/bin/python -m pixel_bc probe --headed --seconds 180 --output results/bc-tutorial
```

Play through the tutorial yourself before recording genuine demonstrations.
Do not use the tutorial as the expert dataset.

1. Record high-quality normal human gameplay (arrow keys). Start/restart a round
   manually in the dedicated visible window. Record several independent sessions,
   ideally ten minutes
   each; the training command demands all five classes and separate recordings.
   Do not record a poor policy as an expert. Inspect each session.json
   and summary.json; a recording with no aligned action labels fails and is
   skipped by the trainer. Both train and held-out data must cover every action.

```bash
.venv-bc/bin/python -m pixel_bc record --seconds 600 --output data/bc/01
.venv-bc/bin/python -m pixel_bc record --seconds 600 --output data/bc/02
.venv-bc/bin/python -m pixel_bc record --seconds 600 --output data/bc/03
```

2. Train offline (the paper uses a small CNN; the game is not running during
   training). A checkpoint is selected by held-out cross-entropy. Check the
   confusion matrix, action-macro recall, no-op baseline and chosen epoch,
   not just overall accuracy. A high no-op accuracy can be a useless policy.

```bash
.venv-bc/bin/python -m pixel_bc.train --data data/bc --output results/bc-train
# If no-op domination is observed, repeat with --balance and a NEW output path.
```

3. Evaluate on the live game. The first run can be headed/manual-start for menu
   inspection; the learned CNN still controls gameplay. The browser crop and HUD
   templates are the prior calibrated 1428×822 game canvas, not a recreated game.

```bash
.venv-bc/bin/python -m pixel_bc play --model results/bc-train/policy.pt \
  --episodes 20 --seconds 300 --headed --manual-start --output results/bc-eval
```

If the existing known menus match, omit `--headed --manual-start` for automatic
startup/restart. An unrecognized screen receives no gameplay arrows. Browser
capture uses Chromium's compositor screencast, acknowledged independently of
model inference, with a single latest-frame slot. Age is measured against the
browser's frame timestamp, not arrival time; frames more than 250 ms old are
rejected. Recordings use the same clock and reject gaps during action alignment. Keyboard taps are page-local; no
system-wide input. Gameplay evaluation uses the actual trusted key callback in the game
iframe to verify that policy inputs arrived during their dispatch windows.
A 250 ms observation-age gate is retained and late input dispatches are measured.
Use only an authorized game URL. Headed mode is mandatory for
recording, not necessarily for evaluation. The old implementation remains
available as a separate historical baseline.

`--executable /path/to/Chrome` selects a real local Chromium binary if the
Playwright install is unavailable. `--config` and `--viewport` can point to an
existing verified calibration; canvas geometry must match exactly.
Inference defaults to CPU so the small CNN does not contend with WebGL for
the GPU on Apple Silicon. Training still chooses the available accelerator
automatically; either command accepts an explicit `--device cpu` or `--device mps`.

## Verification and limits

Re-run the integration tests independently:

```bash
.venv-bc/bin/python -m unittest discover -s tests -p test_pixel_bc.py -v
PYTHONPATH=. .venv-bc/bin/python tests/smoke_pixel_bc_browser.py
PYTHONPATH=. .venv-bc/bin/python tests/smoke_pixel_bc_pipeline.py --full-resolution
PYTHONPATH=. .venv-bc/bin/python tests/smoke_pixel_bc_learning.py
PYTHONPATH=. .venv-bc/bin/python tests/smoke_pixel_bc_workflow.py --reject-first
.venv-bc/bin/python -m pixel_bc probe --headed --seconds 20 --output results/bc-mac-probe
```

The complete fixture test exercises the production Browser.open, compositor
stream, recorder, dataset save, training, checkpoint reload, sampled policy
inference, acknowledgement of received keys, persistent profile across two
recordings, and automatic restart via terminal/continue/play markers. A low
FPS fixture is also required to fail preflight, and a later recording stall
must be rejected even when it contains some valid action labels. The separate
workflow fixture exercises the real subprocess CLI and quality retry; the
learning fixture validates actual CNN learning on an unseen synthetic cue
session, intentionally not a game or an expert benchmark. The fixture is an abstract
color animation, not a recreation of Subway Surfers. It blocks every external
network request, uses fabricated test inputs, and destroys its test checkpoints.

During the repeat workspace audit (synthetic integration unless stated):

- All 27 unit and workflow tests passed, including timing, gap and conflict
  rejection, episode end/reset handling, malformed data checks, unique
  key-delivery correlation, input timeout, recording quality, bounded retries,
  and train/save/reload.
- The 1428×822 production-pipeline Chromium fixture passed at 58.96 distinct
  active-gameplay FPS, recorded two sessions at approximately 15 usable FPS
  with all eight taps aligned per session, trained and reloaded an actual
  checkpoint, completed two evaluation cycles, and verified five action
  deliveries. Median inference was 7.28 ms. The deliberately stalled
  recording was rejected at 5.37 usable FPS with only two of eight taps
  aligned; animated menu-only and low-FPS preflight tests failed as expected.
- The workflow subprocess test rejected its first recording, retained two
  healthy replacements, trained/reloaded a checkpoint, and completed two
  synthetic evaluation episodes with eleven verified arrow deliveries.
  The direct 1428×822 transport test received all four arrow keys; median
  frame age was 26.87 ms (p95 50.88 ms), median dispatch time 13.83 ms.
- A separate visual-cue experiment trained on five synthetic sessions and
  evaluated an entirely unseen 600-frame session, achieving 100% accuracy
  and recall of every action versus a 90% always-noop baseline. This checks
  learning and checkpoint loading on a simple task, not gameplay ability.
- A production-sized synthetic dataset with three 4,500-frame sessions
  (13,500 total observations) completed its one-epoch CPU training test and
  produced a valid checkpoint.
- All 323 frames of a real archived gameplay clip were classified: 322
  recognized gameplay frames and one game-over frame. This checks the prior
  HUD calibration, not live capture or gameplay skill.
- The official Chrome headless shell previously loaded the actual Poki game at
  1428×822. Synchronous screenshot capture delivered 38 menu frames in 15
  seconds, 370.59 ms median and 510.16 ms p95. No fresh frame passed the
  timing gate. The streaming replacement passed local tests, but the external
  browser test was blocked by the execution environment. No successful live
  game streaming or autonomous gameplay benchmark has been measured here.
- No learned expert checkpoint is shipped. The repo contains no verified
  paired human gameplay and action dataset. Human demonstrations and a live
  evaluation are required; copying a published architecture does not guarantee
  skill on an unseen game.
- Completed episode durations count only contiguous fresh HUD-positive intervals.
  Unknown screens and capture gaps are excluded; returning to start without
  detecting a terminal is explicitly listed as interrupted. The requested
  completed-episode target and whether it was met appear in each play summary.

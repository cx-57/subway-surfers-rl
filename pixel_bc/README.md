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
The setup-only probe below remains a transport diagnostic.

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
PYTHONPATH=. .venv-bc/bin/python tests/smoke_pixel_bc_pipeline.py
.venv-bc/bin/python -m pixel_bc probe --headed --seconds 20 --output results/bc-mac-probe
```

The complete fixture test exercises the production Browser.open, compositor
stream, recorder, dataset save, training, checkpoint reload, sampled policy
inference, acknowledgement of received keys, persistent profile across two
recordings, and automatic restart via terminal/continue/play markers. A low
FPS fixture is also required to fail preflight. The fixture is an abstract
color animation, not a recreation of Subway Surfers. It blocks every external
network request, uses fabricated test inputs, and destroys its test checkpoints.

During the workspace audit:

- All 24 unit and workflow tests passed, including no timing drift, gap and conflict
  rejection, episode end/reset handling, malformed data checks, unique
  key-delivery correlation, and train/save/reload.
- A production-pipeline Chromium fixture run recorded two complete sessions
  at the 15 Hz target, trained/reloaded a model and completed two evaluation
  cycles with twelve verified action deliveries and automatic restarts. Median
  fixture inference was 6.55 ms. A 2.4 FPS test stream correctly failed preflight.
  The active-gameplay fixture passed at 56.98 fresh FPS with both synthetic
  trusted key directions received; an animated menu-only fixture correctly
  failed the stricter gameplay preflight.
- The prior local 1428×822 Chromium iframe stream test delivered 30 frames at
  43.22 ms median and 83.84 ms p95 age; all four arrow taps were observed.
- The real archived gameplay clip was sampled every ten frames. All 32 sampled
  frames matched the existing gameplay HUD. This tests calibration, not skill.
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

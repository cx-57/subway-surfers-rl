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

## Run on the Mac

From the project root (existing virtual environment):

```bash
.venv/bin/python -m pip install -r pixel_bc/requirements.txt
.venv/bin/python -m playwright install chromium
```

1. Record high-quality normal human gameplay (arrow keys). Start/restart a round
   manually in the dedicated visible window; complete the first-run tutorial
   manually if shown. Record several independent sessions, ideally ten minutes
   each; the training command demands all five classes and separate recordings.
   Do not record a poor policy as an expert. Inspect each session.json
   and summary.json; a recording with no aligned action labels fails and is
   skipped by the trainer. Both train and held-out data must cover every action.

```bash
.venv/bin/python -m pixel_bc record --seconds 600 --output data/bc/01
.venv/bin/python -m pixel_bc record --seconds 600 --output data/bc/02
.venv/bin/python -m pixel_bc record --seconds 600 --output data/bc/03
```

2. Train offline (the paper uses a small CNN; the game is not running during
   training). A checkpoint is selected by held-out cross-entropy. Check the
   confusion matrix and per-class recall, not just overall accuracy.

```bash
.venv/bin/python -m pixel_bc.train --data data/bc --output results/bc-train
# If no-op domination is observed, repeat with --balance and a NEW output path.
```

3. Evaluate on the live game. The first run can be headed/manual-start for menu
   inspection; the learned CNN still controls gameplay. The browser crop and HUD
   templates are the prior calibrated 1428×822 game canvas, not a recreated game.

```bash
.venv/bin/python -m pixel_bc play --model results/bc-train/policy.pt \
  --episodes 20 --seconds 300 --headed --manual-start --output results/bc-eval
```

If the existing known menus match, omit `--headed --manual-start` for automatic
startup/restart. An unrecognized screen receives no gameplay arrows. Browser
capture uses Chromium's compositor screencast, acknowledged independently of
model inference, with a single latest-frame slot. Age is measured against the
browser's frame timestamp, not arrival time; frames more than 250 ms old are
rejected. Recordings use the same clock and reject gaps during action alignment. Keyboard taps are page-local; no
system-wide input. Use only an authorized game URL. Headed mode is mandatory for
recording, not necessarily for evaluation. The old implementation remains
available as a separate historical baseline.

`--executable /path/to/Chrome` selects a real local Chromium binary if the
Playwright install is unavailable. `--config` and `--viewport` can point to an
existing verified calibration; canvas geometry must match exactly.

## Verification and limits

Run the live capture probe on the target Mac before investing time in recording.
A probe that receives no fresh frames exits nonzero, even if the game loaded.

```bash
.venv/bin/python -m unittest discover -s tests -p test_pixel_bc.py -v
PYTHONPATH=. .venv/bin/python tests/smoke_pixel_bc_browser.py
.venv/bin/python -m pixel_bc probe --seconds 20 --output results/bc-mac-probe
.venv/bin/python -m pixel_bc.benchmark results/clip-01.mp4 --device cpu
```

- Nine unit/integration tests passed, including synthetic fixture data save,
  training, checkpoint reload and inference, gap rejection and latest-frame
  overwrite behavior. These are not gameplay benchmark results.
- The local Chrome headless-shell transport integration test used a synthetic
  color animation at 1428×822 inside a nested iframe, with network requests
  blocked. 30 frames had 43.22 ms median age and 83.84 ms p95; all four
  page-local arrow taps were logged through the trusted key binding (14.67 ms
  median dispatch). This establishes transport on a local fixture only.
- 60 actual prerecorded frames from `results/clip-01.mp4` (annotated, resampled
  archive, not fresh gameplay) processed in 7.24 ms median CPU / 16.15 ms p95 in
  this workspace with untrained weights. 1,684,645 parameters. This measures
  computation only, not live capture latency or gameplay skill.
- The official Chrome headless shell successfully loaded the actual Poki game
  and calibrated its 1428×822 canvas. The previous synchronous screenshot
  implementation delivered 38 real menu frames in 15 seconds; median request
  latency was 370.59 ms, p95 510.16 ms, all too old for the safety gate.
  The revised compositor transport has not passed a live game probe: a subsequent
  external browser test was blocked by the execution environment. Run the
  target-machine probe above and check fresh-frame counts and frame age. No
  expert recording or autonomous survival result was obtained here.
- No learned checkpoint is shipped; there is no verified collection of human
  pixel/action pairs accessible in the repository. A user must collect them.
  The paper's results on some modern games were weak; successful transfer to
  Subway Surfers is a hypothesis, not a guarantee.
- When scoring survival, inspect `summary.json` and endpoint screenshots; the
  time reported is observed HUD-positive gameplay, not time spent on menus.

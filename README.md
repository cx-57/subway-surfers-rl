Extend the existing Playwright backend to support both headed and headless Chromium gameplay.

Requirements:

- Add a `--headed` CLI flag.
- Launch visible, independent Chromium windows when headed mode is enabled.
- Preserve browser-specific screenshot capture and keyboard controls.
- Agents must continue playing when their windows are unfocused or covered by another application.
- Never use desktop screenshots or system-level keyboard inputs.
- Support both single-agent and parallel-agent evaluation.
- Preserve automatic tutorial completion, death detection, and episode resets.
- Prevent unnecessary window focus stealing.
- Verify background rendering and independent controls experimentally.
- Benchmark headed versus headless performance on my M1 MacBook.
- Keep headless mode as the default.
- Reuse the existing backend rather than creating a separate implementation.

Work exclusively on main. Make one commit. Minimize code changes and run all existing tests.

Provide exact terminal commands and report actual verification results.
## Run headed or headless

Install the dependencies and Playwright Chromium from the repository root:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m playwright install chromium
```

Headless Playwright is the default for gameplay. Add `--headed` to open one
Chromium window per worker. Each worker has its own browser process and context.
Chromium may activate its window when it opens. Gameplay and resets keep using
the worker's own page for capture and input.

```bash
# Headless evaluation
.venv/bin/python scripts/rl.py evaluate --episodes 4 --policy random

# Visible evaluation with one or two independent windows
.venv/bin/python scripts/rl.py evaluate --headed --episodes 4 --policy random
.venv/bin/python scripts/rl.py evaluate --headed --workers 2 --episodes 4 --policy random

# Tutorial, gameplay, death and restart check in a visible window
.venv/bin/python scripts/rl.py check --headed --capture-method cdp-jpeg --episode-seconds 45
```

The episode count is shared across all workers. `--backend headless` remains
an explicit selector for Playwright and also accepts `--headed`. Use
`--backend desktop` to select the legacy screen-based backend explicitly.
The Chromium headless shell has no headed mode.

## M1 verification

On Chromium 159.0.8154.6, two visible Poki windows rendered while a temporary
foreground app covered nearly the entire display. Window A recorded only
ArrowLeft and window B recorded only ArrowRight. Browser captures showed
gameplay advancing in both windows. The foreground app stayed in front
through the start clicks, captures, and key presses. The test used a
temporary cover window, which closed when the test ended. Poki expanded the
canvas within the page and the Chromium windows stayed in normal window mode.

The visible browser uses the same canvas calibration, tutorial logic, and
reset handling as headless mode. On this Retina display, raw headed CDP
capture initially returned 2856×1644 pixels for the 1428×822 canvas.
The backend detected the uniform density difference and requested 1428×822
from Chromium without changing the game canvas or its coordinates.

Sequential CDP JPEG benchmarks requested four no-op episodes total per
configuration with a 2.5-second time limit. Each run includes browser
startup and resets. Every episode reached the time limit.

| Mode | Workers | Completed | Elapsed | Median decisions/s per episode | Aggregate decisions/s | Highest episode p95 observation age |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Headless | 1 | 4/4 | 32.66 s | 3.97 | 1.255 | 209 ms |
| Headed | 1 | 4/4 | 32.58 s | 4.07 | 1.320 | 179 ms |
| Headless | 2 | 4/4 | 22.00 s | 3.77 | 1.818 | 281 ms |
| Headed | 2 | 4/4 | 22.60 s | 3.28 | 1.549 | 478 ms |

These short runs are diagnostic. The two-window headed run approached the
500 ms freshness limit, so start with one worker when using the visible mode.
The headed runs verified startup and automatic time-limit resets. A complete
headed tutorial and death-to-restart cycle was not separately verified.
The default headless check completed the tutorial, detected two game overs,
and restarted between rounds.

```bash
.venv/bin/python scripts/rl.py benchmark --workers 1 --episodes 4 --episode-seconds 2.5 --capture-method cdp-jpeg
.venv/bin/python scripts/rl.py benchmark --headed --workers 1 --episodes 4 --episode-seconds 2.5 --capture-method cdp-jpeg
```

Use `--workers 2` for the corresponding two-worker tests. The full automated
suite ran 314 tests with one skip and no failures.

## Faster death-to-restart cycle

The Playwright backend now recognizes the calibrated **Save me!** dialog as
game over. It dismisses the revive offer and selects **Play** on the results
screen within the same browser page, with navigation as a fallback if the
expected menu does not appear. The new episode still begins with a confirmed,
moving gameplay HUD.

A headless Poki audit on December 6, 2026 verified three consecutive cycles.
The earlier implementation took about 10.5 seconds from the last accepted
gameplay frame to the next round's first accepted frame. The two ordinary
restarts took **3.23 and 3.44 seconds** on the same measurement, including
**2.35 and 2.39 seconds** after game-over confirmation to return the initial
observation. The first cycle took **7.68 seconds** because Poki displayed its
high-score animation before enabling Continue. Cold startup and tutorial
completion are separate from these restart timings.

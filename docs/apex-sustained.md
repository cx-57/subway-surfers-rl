# Four-actor Ape-X startup and sustained run

## Chromium startup fix on December 7, 2026

The failed run at
`models/rl/train_1796653899750193000/training.json` stopped before any
actor process or browser came online. A direct launch reproduced the cause.
Playwright 1.65.3 expected Chromium revision 1255 in the normal macOS cache.
That cache was absent. Earlier tests used a separate temporary cache.

Installed the matching Chrome for Testing 159.0.8154.6 with:

```bash
.venv/bin/python -m playwright install chromium --no-shell
```

With no browser-cache override, four headless blank pages opened
simultaneously in each layout: four browsers with one context each, two
browsers with two contexts each, and one browser with four contexts.
Closing one actor client left the other three contexts connected. These
checks establish startup and cleanup. Headless startup measurements do not
rank the layouts during gameplay.

Shared browser startup failures now preserve the launcher error and
installation command. The coordinator records the error and the phase in
`training.json`, including failures before actors are spawned.
[Playwright browser cache behavior](https://playwright.dev/python/docs/browsers#managing-browser-binaries)

## Sustained measurement

Use a calibrated build that you have permission to automate. Run each
candidate layout with matched capture settings and warmup, keeping failed
reports. The following command starts with the one-browser, one-Python-process
layout. It uses four independent Chromium contexts and four actors.

```bash
.venv/bin/python scripts/rl.py train --algorithm apex --workers 4 \
  --headed-workers 0 --contexts-per-browser 4 --actors-per-process 4 \
  --duration-seconds 1800 --steps 100000 --timing-retries 3 \
  --capture-method cdp-jpeg --learning-starts 16 --seed 0 \
  --game-url "$AUTHORIZED_GAME_URL" --canvas-url "$GAME_IFRAME_MATCH" \
  --config "$CALIBRATED_CONFIG" --output "$NEW_OUTPUT_DIR"
```

For shorter layout comparisons, use the same `--duration-seconds` and
`--steps` in every run and vary `--contexts-per-browser` and
`--actors-per-process` independently among 1, 2, and 4. Give each run a new
output directory.

The timed window starts at the latest first accepted transition timestamp
across the actors. Each minute must admit at least one valid transition
from each actor. Each actor must also contribute at or after the deadline
to confirm it stayed active for the full window. The aggregate step cap
or an unrecovered actor error before that point makes the run incomplete.
The measurement uses actor timestamps, so a slow replay queue cannot extend
the reported gameplay window by delivering old transitions late.

The sustained report gives per-actor and aggregate admitted transitions per
second. Compare counts and maximum observation age per minute to see
whether performance declined. Actor summaries include latency percentiles,
timing rejections, and reset attempts and successes recorded through the
last actor report. System summaries include sampled process-tree CPU and
RSS, machine-wide available RAM and swap, and the Apple Silicon GPU's
machine-wide utilization counter when available. GPU samples are taken
every five seconds and include other applications. Observation age,
transition limits, and replay admission checks are unchanged.

No fresh actual-game session was run for these changes. The public Poki
URL supplied earlier is subject to terms restricting automated access.
A test deployment or separate permission is still needed for the gameplay
layout comparison and 30-minute run.
[Poki Terms of Use](https://poki.com/en/c/terms-of-use)

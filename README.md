# Locate and Analyze the Actual Subway Surfers Gameplay Implementation

## Objective

Locate the JavaScript implementation of the official Poki Subway Surfers game, investigate its internal architecture, and determine whether its gameplay systems can execute independently of rendering and Chromium.

We have already demonstrated that public Odie components can execute in Node.js with independent simulation clocks. Do not repeat that experiment.

The missing component is the actual Subway Surfers gameplay implementation.

## 1. Recover existing evidence

Inspect the entire repository, including ignored local diagnostic files.

Our previous browser investigation identified:

- Poki game ID: `5dd312fa-015f-11ea-ad56-9cb6d0d995f7`
- Inspected build ID: `90a06ba8-9354-4bb2-9b5e-3b9ca53cbb9b`
- Game version: Las Vegas
- Hosting domain: `gdn.poki.com`
- Framework: Goodboy Digital's Odie
- Existing browser investigation: `agent/rl/probe.py`
- Diagnostic reports: `models/evaluation/headless_probe_*/probe.json`

The existing probe records JavaScript entry points using:

```javascript
scripts: [...document.scripts]
    .map(s => s.src)
    .filter(Boolean)
```

Locate every retained probe.json file and extract the game iframe URLs and JavaScript entry points.

Determine whether the previous build is still available. If not, inspect the currently served official build.

Do not assume that previously recorded build identifiers remain current.

## 2. Locate the complete delivered implementation

Launch the official Poki game using our existing Playwright infrastructure.

Using permitted browser debugging and network inspection, identify:

- Nested iframe hierarchy.
- Main game document.
- JavaScript entry bundles.
- Dynamically imported modules.
- JavaScript chunks.
- WebAssembly modules, if any.
- Workers and service workers.
- Gameplay configuration files.
- Level and obstacle definitions.
- Asset manifests.
- Publicly available source maps.
- Engine initialization code.

Use Chromium DevTools Protocol and Playwright network instrumentation where appropriate.

Distinguish Poki platform infrastructure, advertisements, analytics, Odie engine code, graphics dependencies, and actual Subway Surfers gameplay code.

Produce a concrete inventory of the resources involved in executing gameplay.

The investigation must identify actual resource URLs and module boundaries wherever accessible, not merely cite public descriptions of Odie.

Respect licensing, access restrictions, and applicable terms. Do not bypass authentication, encryption, or technical access controls.

## 3. Determine how the implementation is packaged

For each relevant script, establish whether it is:

- Ordinary JavaScript.
- Bundled JavaScript.
- Minified JavaScript.
- Obfuscated JavaScript.
- WebAssembly.
- A combination of these formats.

Identify the bundler or module system where possible.

For accessible JavaScript, investigate available source maps, pretty-printing, syntax trees, module graphs, runtime call stacks, and browser performance traces.

Use established JavaScript analysis tools where beneficial, including Babel parser, Acorn, esbuild, and Chromium DevTools.

Do not blindly search for a handful of guessed variable names and conclude that the implementation is inaccessible.

Minified identifiers do not necessarily prevent architectural analysis.

## 4. Locate gameplay systems through runtime behavior

Investigate what executes when the player performs each supported action:

- Left.
- Right.
- Jump.
- Roll.
- No-op.

Use permitted debugger instrumentation, event observation, and call-stack analysis to trace the relationship between input events and gameplay updates.

Investigate the systems responsible for:

- Player position.
- Lane switching.
- Vertical motion.
- Jump physics.
- Rolling.
- Forward progression.
- Acceleration.
- Obstacle generation.
- Obstacle placement.
- Moving trains.
- Collision detection.
- Stumbling.
- Recovery.
- Power-ups.
- Death.
- Episode initialization.
- Resetting.

Identify actual modules, callbacks, classes, functions, and state objects wherever possible.

For every finding, record the supporting evidence and distinguish verified behavior from inference.

## 5. Identify the game loop

This is a critical objective.

Determine:

- Which callback advances gameplay.
- How simulation time is calculated.
- Whether Odie Scene.update() controls gameplay.
- Whether rendering and simulation have separate update paths.
- Whether requestAnimationFrame drives simulation.
- Whether gameplay depends on browser timers.
- Whether gameplay updates depend on graphical animation.
- Whether simulation uses a fixed or variable timestep.
- Whether mutable state belongs to individual scenes or global singletons.
- Whether random-number generation can be seeded independently.

Determine whether the game has an execution structure conceptually equivalent to:

```javascript
game.applyAction(action);
game.update(deltaTime);
game.observe();
```

Do not assume this API already exists.

We are investigating whether equivalent functionality can be established through permitted interfaces.

## 6. Identify rendering dependencies

Build a dependency map separating:

### Essential gameplay systems

- Physics.
- Collision detection.
- Procedural generation.
- Movement.
- Timing.
- Gameplay state.
- Episode lifecycle.

### Potentially removable systems

- WebGL rendering.
- Texture loading.
- Shaders.
- Lighting.
- Audio.
- Cosmetic animations.
- Graphical menus.
- Other presentation systems.

Investigate whether any apparently graphical components supply essential information such as hitboxes, skeletal transforms, collision geometry, animation timing, or obstacle spawn markers.

Do not remove dependencies merely because their names suggest they are graphical.

## 7. Investigate three execution strategies

### Preferred: standalone original gameplay runtime

Determine whether authorized gameplay modules can execute in Node.js using the already verified public Odie runtime.

Investigate the minimum dependencies required for initialization and execution.

The goal is to run actual Subway Surfers gameplay without Chromium, rendering, screenshots, or YOLO.

### Intermediate: lightweight compatible runtime

If the game requires browser-specific interfaces, investigate whether a lightweight compatible runtime could provide the necessary functionality without a complete graphical browser.

Identify concrete missing APIs and dependencies.

Do not build extensive compatibility layers until their feasibility has been established.

### Fallback: controlled Chromium execution

If standalone execution is not currently possible, investigate whether permitted runtime controls can:

- Freeze gameplay.
- Advance gameplay in controlled increments.
- Reduce rendering.
- Separate gameplay updates from drawing.
- Expose numerical observations.
- Run independent instances at different simulation speeds.

This is a fallback investigation, not permission to abandon Version C prematurely.

## 8. Demonstrate actual gameplay

If a permitted execution strategy succeeds, build the smallest possible proof of concept.

It should demonstrate:

- Initialization.
- Forward movement.
- Lane switching.
- Jumping.
- Rolling.
- Obstacle movement.
- Collision detection.
- Death.
- Resetting.
- Controlled simulation time.

Use our existing standalone runtime contract where applicable:

```javascript
createRuntime({ render: false })
reset(seed)
step(action, simulation_duration)
observe()
get_simulation_time()
close()
```

The success criterion is actual Subway Surfers gameplay execution.

A generic counter, synthetic obstacle fixture, or independently invented approximation does not satisfy this requirement.

## 9. Direct numerical observations

Investigate whether permitted game-state access can provide the information required by our existing policy:

- Player lane.
- Player position.
- Vertical displacement.
- Vertical velocity.
- Jumping and rolling state.
- Forward speed.
- Obstacle positions.
- Obstacle classes.
- Moving obstacle velocities.
- Collision-relevant geometry.
- Episode termination.

Determine how these could be translated into our existing 244-dimensional observation representation.

Do not prematurely rewrite the observation encoder.

Do not expose privileged future information to a policy intended for deployment through computer vision.

## 10. Research depth and persistence

Do not terminate the investigation after:

- Discovering that the game is proprietary.
- Failing to find an official GitHub repository.
- Encountering minified JavaScript.
- Finding a large bundle.
- Discovering missing source maps.
- Encountering an initial dependency error.
- Finding that Odie alone does not contain the gameplay implementation.

Investigate alternative legitimate approaches before reaching a conclusion.

Use actual runtime evidence rather than speculation.

However, respect licensing and technical access restrictions. If obtaining or independently executing the gameplay implementation requires developer authorization, identify that specific blocker and the exact access required.

Do not fabricate discoveries or circumvent restrictions.

## 11. Avoid wasting development time

Do not create additional generic:

- Benchmarking frameworks.
- Counter simulations.
- Runtime contract checkers.
- Synthetic scaling tests.
- Speculative interfaces.
- Unnecessary abstractions.

We already have these.

Spend the majority of the investigation locating and understanding actual gameplay code.

Do not benchmark dozens of environments until at least one actual gameplay environment works.

## 12. Repository constraints

- Work exclusively on main.
- Never create branches.
- Make at most one commit.
- Keep source files under 500 lines.
- Preserve existing perception, Chromium, DQN, and Ape-X functionality.
- Minimize dependencies and new files.
- Do not commit downloaded proprietary game bundles or assets.
- Keep permitted local research artifacts outside tracked source files.
- Do not overwrite previous experimental evidence.
- Do not start building a custom simulator without approval.

## 13. Required final report

Provide concrete findings for each of the following:

1. Actual game iframe URL.
2. JavaScript entry-point URLs.
3. Identified gameplay bundles.
4. Packaging and module format.
5. Available source maps.
6. Identified gameplay systems.
7. Game-loop architecture.
8. Rendering dependency architecture.
9. Game-state access feasibility.
10. Standalone execution feasibility.
11. Actual gameplay functionality demonstrated.
12. Exact experiments performed.
13. Exact remaining blockers.
14. Reproduction commands.
15. Recommended next step.

Include a concise evidence table classifying each finding as verified, inferred, unverified, or blocked.

Do not report that the implementation is standalone merely because Odie runs outside Chromium.

The ultimate objective is to execute the actual Subway Surfers gameplay systems efficiently enough to support large-scale Ape-X training.

Find the implementation first. Understand its architecture second. Attempt standalone execution third. Optimize only after genuine gameplay works.

## Investigation results — December 7, 2026

The retained browser evidence identifies the official Las Vegas build's
JavaScript entry point. The bundle is a concrete lead for an authorized
debug session. The available evidence does not establish a callable
gameplay module or a renderer-free execution path.

### Delivered resource inventory

The repository, including ignored diagnostics, contained one `probe.json`,
at `models/evaluation/headless_probe_initial/probe.json`. The December 5
probe recorded three frames in Chromium 159.0.8154.6. The HTTP 200 in the
report belongs to the outer page. The nested frame URL and rendered canvas
establish that the game document loaded in that historical run.

| Layer | Recorded URL or resource | Finding |
| --- | --- | --- |
| Poki page | [Official game page](https://poki.com/en/g/subway-surfers) | 68 externally sourced script tags. This page supplies the portal UI. Its script list includes Poki client assets and third-party analytics or advertising tags. |
| Poki wrapper | `https://games.poki.com/5dd312fa-015f-11ea-ad56-9cb6d0d995f7` | The wrapper snapshot showed zero external script tags and no canvas. This snapshot does not rule out inline or previously executed scripts. |
| Game document | `https://5dd312fa-015f-11ea-ad56-9cb6d0d995f7.gdn.poki.com/90a06ba8-9354-4bb2-9b5e-3b9ca53cbb9b/index.html` | One 836×470 canvas and three external script tags. |
| Platform SDK | `https://game-cdn.poki.com/scripts/v2/poki-sdk.js` | Documented integration script for lifecycle notifications, ads, and platform services. [Poki HTML5 SDK](https://developers.poki.com/guide/sdk-html5) |
| Platform bridge | `https://game-cdn.poki.com/scripts/75dbdbca9714645db340de3ded756416151db286/poki-sdk-hoist-75dbdbca9714645db340de3ded756416151db286.js` | Recorded on the game's document. Its filename suggests a platform bridge. |
| Game entry | `https://5dd312fa-015f-11ea-ad56-9cb6d0d995f7.gdn.poki.com/90a06ba8-9354-4bb2-9b5e-3b9ca53cbb9b/assets/index-B6SYJY94.js` | The only externally sourced game-origin script tag in the recorded game document. The filename is consistent with a generated entry bundle. |

The official listing still advertises the game. That listing and searches for
the exact historical build ID and entry filename did not establish today's
deployment ID or the old entry's current availability. The retained report
contains no response bodies, script types, successful request graph, parsed
script events, or source-map references. Its empty failed-request list cannot
answer which assets loaded. [Official game page](https://poki.com/en/g/subway-surfers)

### Evidence for actual gameplay and its boundaries

- **Player actions and forward progression.** The separate retained
  `/private/tmp/subway-controls.log` identifies the same build. I inspected
  its four corresponding canvas images in `/private/tmp/subway-spike/`.
  They show left and right shifts, an airborne avatar after Up, and the
  crouched avatar after Down. The four score displays read 13, 17, 20, and
  25. These are observed results following input, with other game updates
  happening between samples. They give no callback names or motion curves.
- **No-op, death, and reset.** The retained
  `models/rl/death_restart_audit_1796573588646842000/` artifacts record
  three no-op runs that reached a confirmed game-over UI, followed by three
  successful restarts. The runs recorded 11, 8, and 19 steps at death.
  The last playable frame to the next active observation took 7.68,
  3.44, and 3.23 seconds. Each reset returned a 244-element perception
  observation. These are wall-clock measurements from the browser backend.
- **Independent browser sessions.** The earlier two-context test recorded
  ArrowLeft only in the intended context. Both contexts produced changed
  frames, and reloading the first left the second rendering independently.
  The covered-window test also reported each input only in its intended
  window. This demonstrates input and navigation isolation at the browser
  boundary. [Historical headless validation](docs/rl.md#headless-gymnasium-backend-and-evaluation) ·
  [Historical headed-window results](https://github.com/cx-57/subway-surfers-rl/blob/8814c4e/README.md#m1-verification)
- **Rendering boundary.** The retained probe reported ANGLE Metal and a
  canvas. The port developer documents Odie, WebGL, and PixiJS. No existing
  artifact ties collisions, terrain markers, animation timing, spawn
  definitions, or transforms to a renderer or asset loader. The SDK's
  documented start and stop methods notify the platform and do not expose
  a gameplay scheduler or numerical game-state interface.
  [Goodboy Digital case study](https://www.goodboydigital.com/case-study/subway-surfers) ·
  [Poki SDK events](https://developers.poki.com/guide/sdk-overview)

| Question | Evidence status | Result |
| --- | --- | --- |
| Game iframe and entry URLs | Verified for the retained run | One versioned game document and one game-origin entry script, plus two platform scripts. |
| Packaging | Inferred | The hashed name suggests generated packaging. Minification, obfuscation, ESM versus classic script, and the bundler are unknown. |
| Additional chunks, workers, WASM, configuration, manifests, maps | Unverified | The saved DOM snapshot cannot identify these. No HAR or parsed-script record for this build was found in the retained diagnostics. |
| Gameplay systems | Verified at the browser boundary | Input, forward progression, jump, roll, death, and restart. Exact functions, physics, collisions, obstacle generation, power-ups and recovery internals remain unknown. |
| Game loop, timestep and RNG | Unverified | Gameplay advances within the browser between inputs. The evidence does not identify its scheduler, timing source, rendering hooks, or seed ownership. |
| Rendering dependencies | Verified at the browser boundary | The historical game draws through WebGL. Dependency direction between rendering, gameplay, and authored metadata is unverified. |
| Numerical state | Blocked for direct access | Existing numbers come from the screen-based perception path. No supported export of world state was identified. |
| Standalone or lightweight runtime | Blocked | A game module and its initialization dependencies are required. Current evidence is insufficient to implement a compatibility layer. |
| Controlled Chromium stepping | Unverified | Background rendering and input isolation were demonstrated. Freeze, one-step advance, renderer suppression, and independent speeds were not. Chromium virtual time is available as a scheduler control, but that alone does not show how this game's physics or animation clock responds. [Chromium Emulation protocol](https://chromedevtools.github.io/devtools-protocol/tot/Emulation/#method-setVirtualTimePolicy) |

### Reproduce the local evidence audit

Run from the repository root. The commands read retained diagnostics and do
not access the game. The files under `models/` are ignored local artifacts.

```bash
rg --files --hidden --no-ignore -g probe.json -g '!.git/**' -g '!.venv/**'
rg -l --hidden --no-ignore '90a06ba8-9354-4bb2-9b5e-3b9ca53cbb9b|index-B6SYJY94\.js' \
  -g '!.git/**' -g '!.venv/**' -g '*.json' -g '*.log' -g '*.md' .

.venv/bin/python - <<'PY'
import json
from pathlib import Path
from urllib.parse import urlsplit

probe = Path("models/evaluation/headless_probe_initial/probe.json")
report = json.loads(probe.read_text())
for frame in report["frames"]:
    canvases = [(item["width"], item["height"]) for item in frame["canvases"]]
    print(frame["url"], len(frame["scripts"]), canvases)
    if urlsplit(frame["url"]).hostname.endswith(".gdn.poki.com"):
        print(*frame["scripts"], sep="\n")

audit = Path("models/rl/death_restart_audit_1796573588646842000")
print((audit / "summary.json").read_text().strip())
for line in (audit / "events.jsonl").read_text().splitlines():
    row = json.loads(line)
    if row["event"] == "reset":
        print(row["episode"], row["observation_size"], row["last_playable_to_next_observation"])
    elif row["event"] == "confirmed_death":
        print(row["episode"], row["action"], row["episode_steps"], row["termination_reason"])
PY
```

### Required access and next experiment

Poki's terms restrict automated site access and reverse engineering of
delivered software. SYBO's terms also restrict technical extraction and
automation. These constraints apply to the requested fresh production
instrumentation in the absence of separate authorization. Reviewing
existing diagnostics and the documented developer interface established the
entry point and visible behavior without a new sweep of the production game.
[Poki Terms of Use](https://poki.com/en/c/terms-of-use) ·
[SYBO Terms of Service](https://sybogames.com/terms-of-service/)

Request a pinned debug build or a documented local runtime from SYBO and
Goodboy Digital, with permission to automate it, profile it, and run it
outside Poki. Request its dependency manifest, symbols or source maps, an
explicit tick and reset interface, and a read-only state export. If the
authorized build still needs a browser, begin with one instance and trace
initialization and a fixed five-action sequence. Compare rendered and
renderer-free state traces, then check two seeded instances only after
one works. For experiments on Poki infrastructure, ask Poki for a test
deployment and automation permission.
[SYBO partnerships](https://sybogames.com/contact/) ·
[Poki developer support](https://developers.poki.com/guide/sdk-html5)

For the 244-value adapter, the minimum useful export is timestamped
player and obstacle state, camera projection, visible bounds and occlusion,
and terminal status. Use screen-projected boxes with the existing field order,
masks, and track rules. World speeds and physical hitboxes can help validate
fidelity. The policy should receive the observable projections and masks,
with invisible obstacles and future spawn state excluded. The original
encoder describes this distinction. [Observation schema](docs/rl.md#observation-and-timing-contract)

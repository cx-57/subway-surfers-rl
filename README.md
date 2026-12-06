# Investigate a Standalone Subway Surfers Simulation Runtime

## Objective

Investigate whether we can execute the original Subway Surfers gameplay systems independently of Chromium, rendering, screenshots, and computer vision.

The ultimate objective is to create an emulator-like reinforcement learning environment comparable in functionality to the Arcade Learning Environment used by DeepMind's Ape-X DQN.

We want dozens or potentially hundreds of independent environments collaboratively training one centralized Ape-X policy.

Do not build another graphical renderer.

## Phase 1 — Feasibility investigation

Research the original Unity implementation and Goodboy Digital's HTML5/Odie port for Poki.

Determine:

- Whether an authorized source distribution or development build is available.
- The actual architecture of the web gameplay runtime.
- Which gameplay systems depend on rendering.
- Whether physics and collision detection are independent of graphics.
- Whether procedural generation depends on graphical assets.
- Whether gameplay can execute under Node.js or another lightweight runtime.
- Whether multiple independent game-state instances can coexist in one process.
- Whether seeded randomness and deterministic stepping are possible.

Distinguish verified findings from assumptions.

Respect software licensing and access restrictions. Do not commit proprietary game code or assets.

## Phase 2 — Gameplay dependency inventory

Identify the minimum components required to reproduce original gameplay:

- Player movement and acceleration.
- Lane switching.
- Jumping and rolling.
- Collision detection and hitboxes.
- Obstacle spawning.
- Moving trains.
- Procedural track generation.
- Difficulty and speed progression.
- Stumbling and recovery.
- Gameplay-affecting power-ups.
- Episode termination.
- Camera projection mathematics.

Identify dependencies that can be removed or replaced without altering gameplay semantics.

Exclude textures, audio, graphical menus, cosmetic systems, advertisements and rendering operations from the proposed standalone simulation.

## Phase 3 — Minimal proof of concept

If authorized gameplay logic is available and separable, create a minimal logic-only runtime.

The desired interface is:

- reset(seed)
- step(action, simulation_duration)
- observe()
- get_simulation_time()
- close()

The simulation must not advance autonomously.

Support all five existing actions: no-op, left, right, jump and roll.

Use simulated time instead of wall-clock time for physics, rewards and episode duration.

Do not integrate into the production Ape-X pipeline until the minimal proof of concept works.

If the original gameplay logic is inaccessible or inseparable, report the blocker rather than pretending that an approximation is the original game.

## Phase 4 — Verify gameplay fidelity

Compare the standalone runtime against the actual browser game.

Measure and compare:

- Lane-switch durations.
- Jump duration and trajectory.
- Rolling duration.
- Collision boundaries.
- Obstacle approach speeds.
- Speed acceleration.
- Train movement.
- Obstacle spawn distributions.
- Obstacle sequence constraints.
- Recovery behavior.
- Death conditions.

Where exact paired comparisons are impossible, use controlled experiments and statistical comparisons.

Do not proceed to large-scale training until meaningful gameplay fidelity is established.

## Phase 5 — Observation compatibility

Preserve compatibility with the existing 244-dimensional observation representation.

Create an adapter that converts internal game-state information into the same features available through our computer vision pipeline.

Avoid exposing privileged information unavailable to the live policy.

Investigate realistic observation noise, missed detections, occlusion, tracking errors and latency distributions using existing recordings.

Preserve the current live perception pipeline for deployment.

## Phase 6 — Scalability

Investigate running multiple independent environments within a single runtime process.

Compare:

- Sequential simulation.
- Batched simulation.
- Thread-based parallelism.
- Multiprocessing.
- Vectorized simulation where appropriate.

Benchmark 1, 2, 4, 8, 16, 32, 64, 128 and 256 environments.

Measure:

- Valid transitions per second.
- Simulated seconds per wall-clock second.
- Memory per environment.
- CPU utilization.
- Scaling efficiency.
- Reset overhead.
- Determinism.
- Learner utilization.

Stop scaling when resource saturation occurs.

## Phase 7 — Ape-X integration

Once simulation fidelity is validated, integrate the standalone runtime with the existing Ape-X implementation.

Reuse centralized prioritized replay, Double DQN, heterogeneous exploration and shared policy synchronization.

Improve local experience buffering and batched transmission where necessary.

Allow one optional visible Chromium instance to evaluate the latest policy on the actual game.

Keep live evaluation experiences separate initially so simulator training performance and real-game performance can be evaluated independently.

## Repository constraints

- Work exclusively on main.
- Make at most one commit.
- Keep Python files under 500 lines.
- Minimize unnecessary files and dependencies.
- Preserve existing functionality.
- Do not remove the current Chromium backend.
- Do not fabricate feasibility, fidelity or performance results.

Begin with feasibility research and a minimal proof of concept, not an extensive speculative implementation.

Provide actual findings, demonstrated capabilities, blockers, benchmark results, reproduction commands and a clear recommendation on whether the standalone runtime is technically viable.

## Feasibility results — December 6, 2026

**Recommendation:** Keep the Chromium backend for live gameplay. The public
Odie core can run custom update systems in Node with separate clocks, so an
authorized logic-only build is technically plausible. No authorized Subway
Surfers logic build, source distribution, or simulation API was found. The
game-specific proof of concept is blocked until an authorized build is available.

### Release and architecture evidence

- **Unity.** Unity documents the original mobile game. The Knights of U
  separately documents its work on the earlier Unity WebGL build for Poki
  from 2019 to 2021. [Unity case study](https://legacy-activation-v2.unity3d.com/resources/subway-surfers) ·
  [The Knights of U case study](https://theknightsofu.com/projects/poki-subway-surfers/)
- **Odie.** Goodboy Digital reports a bespoke HTML5 port that moved the Unity
  assets and gameplay systems to Odie. It lists WebGL and PixiJS in the web
  stack. The repository's retained December 5 probe saw the Poki page host a
  wrapper iframe, which hosted the Las Vegas build
  `90a06ba8-9354-4bb2-9b5e-3b9ca53cbb9b` with one 836×470 canvas and a
  JavaScript entry script. Chromium reported ANGLE Metal on the Apple M1.
  This establishes the browser boundary and the renderer used in that run.
  The game build's update graph and initialization dependencies remain unknown.
  [Goodboy Digital case study](https://www.goodboydigital.com/case-study/subway-surfers) ·
  [Retained probe summary](docs/rl.md#measured-evidence-and-limits)
- **Availability.** The verified SYBO GitHub organization listed three public
  repositories, all unrelated to Subway Surfers. Poki describes its official
  browser distribution partnership and SYBO lists the official mobile storefronts.
  The public ISC-licensed Odie package offers engine components. Its license
  does not establish permission for the separate game implementation.
  [SYBO GitHub](https://github.com/SYBOGames) ·
  [Poki announcement](https://poki.com/blog/subway-surfers-match-and-blast-live-on-poki) ·
  [SYBO Help Center](https://sybo.helpshift.com/hc/en/5-subway-surfers/faq/202-what-is-subway-surfers/) ·
  [Public Odie package](https://www.npmjs.com/package/@goodboydigital/odie) ·
  [SYBO terms](https://sybogames.com/terms-of-service/)

### Node proof of concept on the public engine

Directly requiring `@goodboydigital/odie@12.3.2` on Node 18.16.0 failed with
`Unexpected token 'export'`. Bundling just the public `Scene` and `Component`
imports made the probe runnable. A scene with its normal clock stayed idle
until explicitly stepped. That step read elapsed wall time (31.37 ms in the
initial run after a requested 25 ms wait). With a separate injected clock per
scene, five interleaved updates left scene A at three ticks and 35 simulated
milliseconds and scene B at two ticks and 20 simulated milliseconds. Replaying
the same schedule gave identical traces. The render hook was never called.
The probe exercises generic counters, so it establishes neither gameplay
isolation nor seeded game determinism.

Run from the repository root. Dependencies and the bundle stay in a temporary
directory.

```bash
trial_dir=$(mktemp -d)
cp scripts/probe_odie_core.mjs "$trial_dir/"
npm install --prefix "$trial_dir" --ignore-scripts --no-audit --no-fund \
  --no-package-lock @goodboydigital/odie@12.3.2 esbuild@0.25.12
(
  cd "$trial_dir" &&
  node_modules/.bin/esbuild probe_odie_core.mjs --bundle --platform=node \
    --format=cjs --outfile=probe.cjs &&
  node probe.cjs
)
```

### Gameplay dependency inventory

The middle column describes evidence from gameplay recordings or public
documentation. The last column names data an authorized build would need
to expose before any dependency can be removed safely.

| System | Evidence available | Dependency to establish |
| --- | --- | --- |
| Movement, acceleration and difficulty | The browser shows lane motion and approaching obstacles. Screen-space motion mixes world motion with perspective. | Input buffering, transition curves, forward speed, timers and progression rules. |
| Jumping and rolling | Existing reviewed clips show both actions. Occlusion makes pose and exact action boundaries uncertain. | Vertical trajectory, support surfaces, roll duration and any animation state used by collisions. |
| Collision, stumbling, recovery and death | One reviewed crash records a visible impact. The browser backend confirms death via the HUD or revive screen. | Collision shapes, contact ordering, action-specific hitboxes, recovery rules and the terminal state independently of UI. |
| Obstacle spawning, moving trains and procedural track | The tracker retains identities across some approaches. Its boxes do not establish whether a train is moving in world coordinates or which generator produced it. | Generation tables and constraints, train motion, RNG ownership, and whether collision or spawn markers live in model assets. |
| Power-ups | No controlled power-up traces were used for this audit. | Effect parameters, duration, eligibility and ordering against collisions. |
| Camera projection | The encoder consumes screen-space boxes and motion. Built-in geometry remains provisional. | Camera transforms, viewport projection, actor bounds and occlusion that affect what vision could observe. |

Textures, sound, UI, cosmetics, and ads are candidates to omit. Retain any
metadata their assets supply to collision, animation, camera or spawn systems
until renderer-off state traces match. The public core experiment does not
answer whether the game currently attaches those systems to render callbacks,
requires graphical assets at initialization, or uses global clocks or random
sources.

### Fidelity, observations and scale gates

The [browser recordings](docs/validation/live.md) provide baseline observations:
84/84 reviewed gameplay frames had a detected player box, 77/84 had a
provisional lane, and eight of 70 nearby obstacle observations had multiple
lane candidates. The [movement investigation](docs/player.md) documents
occluded or unknown roll states and false jump estimates. The
[timing review](docs/validation.md) reports visible jump onset 0.467–0.667 s
before one pass. That is an observed event interval. True trajectory,
collision boundaries, acceleration, spawn distributions, and recovery are
still unmeasured against a simulator.

If a licensed build becomes available, first run a fixed action trace with
rendering on and off, then replay it with the same seed after reset. Interleave
two instances in a single process and compare each state trace with its
isolated trace. Resolve divergence before fitting noisy observations or
benchmarking. Project into the existing camera viewport, then measure misses,
occlusions, tracking errors, and latency against recordings before running
the existing [244-value encoder](docs/rl.md#observation-and-timing-contract).
Internal world distances, invisible obstacles, and future spawn state stay
out of the policy inputs.

The prior M1 browser Ape-X benchmark accepted 32/32 transitions at 1.18/s
with one actor and 17/32 at 0.55/s with two. The second run hit the transition
timing guard. Those results cover the existing Chromium path. Standalone
gameplay throughput, memory, scaling and learner utilization are unmeasured
because no game runtime loaded outside the browser. No simulator adapter or
Ape-X changes were made.

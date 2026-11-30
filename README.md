# TASK: Resolve Remaining Perception and Timing Issues

Read the latest acceptance report in `docs/reinforcement_learning.md` and `docs/perception_validation.md`. The RL infrastructure and observation v3 contract have passed their tests. Focus on the remaining demonstrated failures, not redesigning working components.

## 1. Fix cold-start latency

Cold inference consumed approximately 4.2 seconds, versus 88 ms median observation age when warmed.

- Warm both YOLO models before active gameplay begins.
- Ensure warm-up frames never enter tracking history, RL observations or replay.
- Apply this consistently across live observation, control validation and RL.
- Verify multiple cold launches on actual gameplay.

## 2. Improve obstacle lane mapping

This is the primary perception problem. Only 7/10 selected matched obstacles received correct lane hypotheses.

- Investigate camera displacement, perspective, obstacle footprints and player-relative geometry.
- Revisit the right-path ground barrier incorrectly assigned to the center lane and the adjacent train incorrectly assigned left.
- Reuse existing geometry and tracking components wherever possible.
- Preserve uncertainty rather than forcing single-lane assignments.
- Validate against at least 100 independently reviewed obstacle instances across multiple recordings, reporting accuracy AND assignment coverage.
- Do not overfit individual recorded failures.

## 3. Improve relevant object detection

Prioritize early-game obstacles.

- **Pillars:** Investigate the 35 false positives versus 24 true positives.
- **Ramp trains:** Investigate the 68.75% recall.
- **Bushes:** Investigate fragmented tracking.
- **Blocking trains and barriers:** Preserve existing detection performance.
- **Small obstacles:** Defer this class for now. Keep its existing model class and observation fields, but exclude it from initial readiness requirements.

Investigate inference thresholds, tracking, annotation quality and representative failures before proposing retraining. Do not retrain YOLO without approval.

## 4. Finish live validation

- Verify actual left/right/jump/roll movement.
- Check threat recognition, inference latency and action timing.
- Confirm the recently corrected HUD-loss lifecycle behavior remains reliable.
- Verify that crash, revive, advertisement and menu frames cannot contaminate normal RL transitions.
- Reassess player localization under camera movement and occlusion. Unknown movement states are acceptable when properly masked.

## 5. Verify and report

Run the full regression suite, real-frame inference, actual RL observation encoding and fresh live gameplay checks. Compare before/after results using identical evaluation protocols.

Once the perception and lifecycle checks pass, complete the previously blocked 64-step live DQN smoke test.

Update both documentation files with measured results, remaining failures and an evidence-based imitation-learning readiness verdict.

## Constraints

- Main branch only. Exactly one commit if changes are necessary.
- Keep the codebase simple; reuse existing modules.
- Preserve the 244-feature schema, rewards, YOLO checkpoints and production DQN hyperparameters.
- No rule-based action overrides.
- No substantial RL training or imitation learning yet.
- No fabricated metrics or claims based solely on synthetic tests.

**Immediate objective: reliable perception and execution during the first 10–30 seconds of gameplay, not perfect performance across the entire game.**
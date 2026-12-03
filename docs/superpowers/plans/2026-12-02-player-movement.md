# Player Movement Tracking Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Track visible movement, including rolls, through the existing player pipeline.
**Architecture:** A separate visual/temporal movement estimator consumes current pixels and player observations. PlayerEstimator integrates its result without converting pose into verified ground-contact or lane claims.
**Tech Stack:** Python 3.12, OpenCV, NumPy, unittest, existing YOLO player checkpoint.
**Spec:** docs/superpowers/specs/2026-12-02-player-movement-design.md

## Global Constraints

Keep existing model weights, labels, observation dimensions, and keyboard behavior. No new dependencies. Preserve staged archive files. Pose must not establish ground contact.

## Review Focus

- Airborne tucks versus rolls: appearance and temporal evidence must distinguish them.
- Missing frames, backwards time and viewport changes: reset temporal state.
- Upright running and obstacles: no spurious roll from box shape alone.
- Roll completion: do not retain rolling after upright recovery.
- Both upper-body templates and full-body detections: scope evidence and reject unsupported input.

### Task 1: Visual movement estimator

**Files:** agent/player_movement.py; tests/test_player_movement.py; config/player_movement.json and reference assets only if visual inspection justifies them.
**Interface:** PlayerMovementTracker.update(image, timestamp, observation) returns a movement string plus diagnostics; reset() clears history.

- [x] Inspect documented roll and jump pixels and existing detector outputs; select only justified appearance features.
- [x] Add failing behavior tests for roll recognition, upright negatives, jump transitions, ambiguous observations and resets. Run unittest and confirm failures.
- [x] Implement the smallest visual/temporal classifier supported by the evidence.
- [x] Run focused tests and actual-recording evaluation; report per-frame classifications and error cases.

### Task 2: Shared pipeline integration

**Files:** agent/player.py; tests/test_player.py; agent/player_vision.py only where detection validation is necessary.
**Interface:** PlayerEstimator.update retains existing API; PlayerState.movement and localization.movement contain classifier output and diagnostics.

- [x] Add failing tests for movement propagation, missing/reviewed/disabled resets, lane transitions and unchanged ground-contact semantics.
- [x] Integrate classifier in the shared player estimator used by Chrome RL and replay.
- [x] Verify focused tests and the entire unittest suite.

### Task 3: Replay validation and documentation

**Files:** docs/player_tracking.md; docs/validation/player_movement_results.json; tests as required by observed regressions.

- [x] Evaluate rolling and jumping positives plus upright negatives on reviewed recordings without keyboard control.
- [x] Review complete diff, run full tests and git diff --check, and record precise limits of validation.

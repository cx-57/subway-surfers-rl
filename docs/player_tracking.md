# Player movement tracking

The shared player estimator now reports visual `RUNNING`, `JUMPING`, and
`ROLLING` estimates when current full-body pixels and recent motion support them.
The default learned player detector is used by both the observer/replay runtime
and Chrome RL. The upper-body template fallback keeps movement `UNKNOWN`.

`agent/player_movement.py` combines red/white-cap appearance, connected cap/body
orientation, and normalized vertical motion. A red patch alone cannot establish
a roll: coin effects and upright views of the cap are regression negatives.
The detector score must be at least 0.20 for a pose estimate, while localization
can still use its existing 0.15 operating point. These scores and appearance
thresholds are engineering bounds, not calibrated accuracy probabilities.

Jump tracking requires an observed rise from a recent upright baseline. Baseline
updates use vertical speed, so a smooth ascent is not absorbed as running at high
frame rates. A stationary elevated actor does not establish jumping or train
support. Returning upright clears rolling immediately. Missing/invalid detections,
non-increasing timestamps, viewport changes, gaps over 0.35 seconds, and implausible
lateral/size discontinuities discard history. A visible cap can bridge partial
clothing occlusion for at most 0.25 seconds; that fallback cannot establish a new
running baseline. Jump evidence expires after 1.6 seconds.

Pose estimates never establish ground contact, a verified lane, `ON_TRAIN`, or a
confidence probability. Diagnostics are recorded under
`player.localization.movement`, including appearance, reason, vertical velocity,
and baseline position. Existing numerical observation dimensions are unchanged.
The current implementation is scoped to the existing detector's red/white-cap
avatar and recordings. Different avatars, lighting, scene changes, occlusion, and
missed detections can remain `UNKNOWN`; universal or live-game perfection is not
established.

## Live test — December 2, 2026

Four bounded trials captured 608 live frames. The final trial confirmed a
center-to-left lane change and detected a visually confirmed jump in 11 frames.
A preceding trial identified two clear rolling frames. The opening policeman
frequently obscured the actor, and another roll remained UNKNOWN throughout;
live rolling availability is therefore intermittent, not a complete pass.

The live test also exposed sidestep hops being called JUMPING. A lateral-motion
guard now rejects small rises during recent lane changes while preserving an
established jump or a substantially larger ascent. All six false jump samples
from the inspected live trial are rejected in retained-box replay. Live crops,
input times, failures, and recordings are documented in
`docs/validation/player_movement_live_results.json`. The suite runs 273 tests
with one skipped. No poses are labeled solely from dispatched input commands.

## Validation and reproduction

The regression suite includes original-pixel body crops from the documented roll
and jump, independently inspected upright/coin negatives, a weak roadside-object
false match, frame-rate consistency, detection discontinuities, and occlusion
expiry. Fixture provenance and source-video SHA256 hashes are in
`tests/fixtures/player_movement/manifest.json`. These are development regression
examples, not an independent accuracy dataset; the source videos contain old
rendered overlays. Video frame times may differ from capture-log sample times,
particularly near takeoff, so onset boundaries are not treated as exact labels.

Replay the actual retained detector and new estimator without controlling Chrome:

```bash
.venv/bin/python scripts/evaluate_player_movement.py \
  models/evaluation/engine_live_1795828433554420000/observation.mp4 \
  models/evaluation/engine_live_1795972680264700000/observation.mp4 \
  models/evaluation/engine_live_1795801083516647000/observation.mp4 \
  --output models/evaluation/player_movement_20261202/full_replay_final.json
```

Measured results are in `docs/validation/player_movement_results.json`.
No detector weights, source images, existing annotations, or keyboard controls
were changed. Full-body pose tracking can be disabled with
`PlayerEstimator({"movement_tracking": {"enabled": False}})`.

## Lane tracking

The player lane estimate is a provisional horizontal screen position. Manual
reviewed calibration remains available for offline replay. Automatic rail
extraction and optical rail transport are removed; current runtime code does not
include `agent/track_geometry.py`. A body box is not proof of ground contact.

For selected-case lane review and live availability, see
[the latest validation report](validation/live_lane_identity_distance_2026-12-02.md).
The superseded rail-based tracking report remains in
[Git history](https://github.com/cx-57/subway-surfers-rl/blob/01c0ef7dba0d825621c989e993b7cca4c72a55a1/docs/player_tracking.md).

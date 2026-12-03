"""Shared sequential engine for replay and live frames; logging is streaming."""

from collections import deque
from copy import deepcopy
import json
import math
from pathlib import Path
from time import monotonic, perf_counter

from .diagnostics import Geometry, HazardEstimator, ShadowPolicy
from .detection import CONFIDENCE, Detector, ObstacleTracker, nearby_indexes
from .player import PlayerEstimator
from .state import (
    Detection, GameState, LaneEstimate, Recommendation,
    OBSERVATION_FIELDS, OBSERVATION_SCHEMA_VERSION,
)


class Engine:
    def __init__(self, detector=None, calibration=None, settings=None):
        self.detector = detector if detector is not None else Detector()
        self.calibration = calibration or {}
        settings = settings or {}
        for name in ("distance_filter", "automatic_geometry", "visual_player"):
            if not isinstance(settings.get(name, True), bool):
                raise ValueError(f"{name} must be true or false")
        self.distance_filter = settings.get("distance_filter", True)
        self.geometry = Geometry(calibration)
        self.configured_geometry = self.geometry
        # Legacy automatic_geometry bool is accepted for old config files; no automatic rail extraction remains.
        self.player = PlayerEstimator(calibration, visual=settings.get("visual_player", True))
        self.tracker = ObstacleTracker(**settings.get("tracking", {}))
        self.max_age = float(settings.get("max_observation_age", 0.5))
        if not math.isfinite(self.max_age) or self.max_age <= 0:
            raise ValueError("Maximum observation age must be positive and finite")
        for component in ("hazards", "policy"):
            limit = settings.get(component, {}).get("max_observation_age", self.max_age)
            if limit != self.max_age:
                raise ValueError("Configure shared max_observation_age at the top level")
        self.hazards = HazardEstimator(
            dict(settings.get("hazards", {}), max_observation_age=self.max_age)
        )
        self.policy = ShadowPolicy(
            dict(settings.get("policy", {}), max_observation_age=self.max_age)
        )
        self.recent = deque(maxlen=16)

    def process(self, frame):
        """Detect obstacles, estimate lanes/player, assess hazards, then save a snapshot."""
        start = perf_counter()
        if (
            not math.isfinite(frame.captured_at)
            or not math.isfinite(frame.capture_ms)
            or frame.capture_ms < 0
        ):
            raise ValueError(
                "Capture clock and duration must be finite; duration cannot be negative"
            )
        detections = self.detector.detect(frame.image, frame.timestamp)
        shape = frame.image.shape[:2]
        frame_id = str(frame.frame_id)
        geometry_start = perf_counter()
        self.geometry = self.configured_geometry
        valid, reason = self.geometry.validate_frame(shape, frame_id)
        geometry_ms = (perf_counter() - geometry_start) * 1000
        tracks = self.tracker.update(detections, frame.timestamp, shape)
        for track in tracks:
            track.lane = self.geometry.assign(
                Detection(track.class_id, track.confidence, track.bbox, track.last_seen),
                shape,
                frame_id,
            )
        player_start = perf_counter()
        player = self.player.update(frame.image, frame.timestamp, frame_id, shape, self.geometry)
        player_ms = (perf_counter() - player_start) * 1000
        # captured_at is read/capture completion; include capture time in frame age.
        age = max(0.0, monotonic() - frame.captured_at + frame.capture_ms / 1000)
        # Keep distant tracks visible for lookahead, but limit current hazards.
        active = tracks
        nearby_ids = None
        if self.distance_filter:
            # Retain missed tracks for uncertainty/history, not current nearby counts.
            observed = [track for track in tracks if not track.missed]
            predictions = [dict(class_id=track.class_id, confidence=track.confidence, xyxy=track.bbox)
                           for track in observed]
            active = [observed[index] for index in nearby_indexes(predictions, shape)]
            nearby_ids = [track.id for track in active]
        hazards = self.hazards.estimate(active, player, shape, age, valid)
        visibility = self.calibration.get("lane_visibility", {}).get(
            Path(frame_id).name, [None, None, None]
        )
        if not valid or not isinstance(visibility, list) or len(visibility) != 3:
            visibility = [None, None, None]
        # Preserve explicit visibility only; all other values remain unknown.
        visibility = [value if isinstance(value, bool) else None for value in visibility]
        state = GameState(
            frame.timestamp,
            shape,
            player=player,
            tracks=tracks,
            hazards=hazards,
            calibration_valid=valid,
            calibration_reason=reason,
            observation_age=age,
            timestamp_quality=frame.timestamp_quality,
            valid=valid and age <= self.max_age and player.lane in (0, 1, 2),
            lane_visibility=visibility,
            max_observation_age=self.max_age,
            nearby_track_ids=nearby_ids,
            recent_recommendations=list(self.recent),
        )
        # An action must be feasible for every simultaneous threat.
        actions = None
        for hazard in hazards:
            if hazard.status == "THREAT":
                if actions is None:
                    actions = set(hazard.feasible_actions)
                else:
                    actions.intersection_update(hazard.feasible_actions)
        state.available_actions = sorted(actions or [])
        state.recommendation = self.policy.recommend(state)
        if state.recommendation.action == "NO_OP":
            state.available_actions.append("NO_OP")
        self.recent.append(state.recommendation.action)
        state.timings = dict(self.detector.last_timings)
        state.timings.update(
            capture_ms=frame.capture_ms,
            state_ms=(perf_counter() - start) * 1000,
            geometry_ms=geometry_ms,
            player_ms=player_ms,
            observation_age_ms=age * 1000,
        )
        # Return an owned snapshot: tracker mutates its internal records next frame.
        return deepcopy(state)


class StateLog:
    """JSONL rows are written incrementally; existing results are never overwritten."""

    def __init__(self, path):
        self.path = Path(path)
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("x")
        return self

    def write(self, state, frame_id):
        self.stream.write(
            json.dumps(
                dict(
                    schema_version=OBSERVATION_SCHEMA_VERSION,
                    frame_id=str(frame_id),
                    state=state.to_dict(),
                    observation=state.to_vector().tolist(),
                ),
                allow_nan=False,
            )
            + "\n"
        )

    def __exit__(self, *args):
        self.stream.close()


def write_schema(path):
    Path(path).write_text(
        json.dumps(
            dict(version=OBSERVATION_SCHEMA_VERSION, fields=OBSERVATION_FIELDS, shape=[len(OBSERVATION_FIELDS)]), indent=2
        )
        + "\n"
    )


# Live screen-lane estimates and read-only observer.
def screen_lane_candidates(box, shape):
    """Approximate which screen lanes could contain the obstacle."""
    height, width = shape
    center = (box[0] + box[2]) / (2 * width)
    # Columns converge toward the middle of the image near the horizon.
    spread = 0.20 * max(0.20, min(1.25, (box[3] / height - 0.20) / 0.65))
    if abs(center - (0.5 - spread / 2)) < 0.012:
        return (0, 1)
    if abs(center - (0.5 + spread / 2)) < 0.012:
        return (1, 2)
    if center < 0.5 - spread / 2:
        return (0,)
    if center > 0.5 + spread / 2:
        return (2,)
    return (1,)


def train_lane_disagreement(track, shape, player, candidates):
    """Keep a second hypothesis when nearby train/player alignment contradicts columns.

    A compact train's width is only a rough screen-space separation cue. It cannot
    establish a physical lane, so this broadens candidates rather than replacing
    one unverified singleton with another. Long/clipped trains and moving players
    cannot supply this cross-check.
    """
    lane = player.lane if player.lane is not None else player.estimated_lane
    screen = player.localization.get("screen_lane", {})
    if (track.class_id != 0 or track.missed or track.association_ambiguous
            or lane not in (0, 1, 2) or player.bbox is None
            or player.bbox_kind != "fullbody" or player.transitioning is True
            or screen.get("transitioning") is True or screen.get("stable") is False
            or (player.lane is None and screen.get("stable") is not True)):
        return candidates
    height, width = shape
    left, _, right, bottom = track.bbox
    train_width = right - left
    gap = player.bbox[3] - bottom
    if not (0 < left < right < width - 2 and train_width <= .28 * width
            and .45 * height <= bottom < height - 2
            and .025 * height <= gap <= .25 * height):
        return candidates
    offset = (left + right - player.bbox[0] - player.bbox[2]) / 2
    if abs(offset) <= .5 * train_width:
        relative_lane = lane
    elif .75 * train_width <= abs(offset) <= 1.25 * train_width:
        relative_lane = lane + (1 if offset > 0 else -1)
    else:
        return candidates
    if relative_lane not in (0, 1, 2):
        return candidates
    return tuple(sorted(set(candidates) | {relative_lane}))


def obstacle_lanes(track, shape, player):
    candidates = screen_lane_candidates(track.bbox, shape)
    fallback = train_lane_disagreement(track, shape, player, candidates)
    lane = player.lane if player.lane is not None else player.estimated_lane
    screen = player.localization.get("screen_lane", {})
    train = track.class_id == 0 and lane not in candidates
    overhead = track.class_id == 2 and len(candidates) == 2 and lane in candidates
    if (
        lane not in (0, 1, 2) or not (train or overhead)
        or player.bbox_kind != "fullbody" or player.bbox is None
        or player.transitioning is True or screen.get("transitioning") is True
        or screen.get("stable") is False
        or track.association_ambiguous or track.velocity_y is None
    ):
        return fallback
    height, width = shape
    left, _, right, bottom = track.bbox
    player_x = (player.bbox[0] + player.bbox[2]) / 2
    obstacle_x = (left + right) / 2
    obstacle_width = right - left
    gap = player.bbox[3] - bottom
    # For a tall barrier, its base can be farther above the runner's box.
    max_gap = 0.25 if overhead else 0.12
    if (
        track.velocity_y > 0.12 * height and obstacle_width <= 0.22 * width
        and abs(player_x - obstacle_x) <= 0.25 * obstacle_width
        and 0.025 * height <= gap <= max_gap * height and bottom < height - 2
    ):
        return (lane,)
    return fallback


def approaching_ground_barrier(track, player, shape):
    """Estimate screen-space closure for an early, read-only jump warning."""
    if (track.class_id != 1 or player.bbox_kind != "fullbody"
            or track.association_ambiguous or track.velocity_y is None):
        return False
    height, width = shape
    left, _, right, bottom = track.bbox
    gap = player.bbox[3] - bottom
    return (
        track.confidence >= 0.8 and right - left >= 0.06 * width
        and track.velocity_y >= 0.16 * height and 0 < gap <= 0.35 * height
        and gap <= 1.75 * track.velocity_y
    )


def recommend(state):
    """Suggest an action, without pressing keys or inventing collision times."""
    player = state.player
    lane = player.lane if player.lane is not None else player.estimated_lane
    screen = player.localization.get("screen_lane", {})
    if (
        not math.isfinite(state.observation_age)
        or not 0 <= state.observation_age <= state.max_observation_age
        or player.bbox is None
        or lane not in (0, 1, 2)
        or player.transitioning is True
        or screen.get("transitioning") is True
        or screen.get("stable") is False
    ):
        return Recommendation(reason="Waiting for a fresh, stable player position")
    nearby = set(state.nearby_track_ids or [])
    obstacles = []
    threats = []
    for track in state.tracks:
        if track.missed or track.confidence < CONFIDENCE:
            continue
        # Ignore small obstacles clearly below the runner's feet in screen space.
        if (track.class_id in (1, 2, 3, 4) and player.bbox_kind == "fullbody"
                and track.bbox[3] > player.bbox[3] + 0.08 * state.image_shape[0]):
            continue
        candidates = obstacle_lanes(track, state.image_shape, player)
        if track.id not in nearby and (
            candidates != (lane,) or not approaching_ground_barrier(track, player, state.image_shape)
        ):
            continue
        obstacles.append((track, candidates))
        if len(candidates) > 1 and lane in candidates:
            return Recommendation(reason="Obstacle between screen lanes; position uncertain")
        if lane in candidates:
            threats.append(track)
    if not threats:
        return Recommendation("NO_OP", "No nearby obstacle in your estimated lane")
    # Largest screen-space bottom wins; ties retain the first threat.
    threat = max(threats, key=lambda track: track.bbox[3])
    action = "NO_OP"
    if threat.class_id in (1, 3, 4):
        # Ground barriers, lane bushes, and small obstacles always use jump.
        action, reason = "JUMP", "Jump over the ground obstacle"
        if threat.id not in nearby:
            reason = "Prepare to jump over the approaching ground barrier"
    elif threat.class_id == 2:
        action, reason = "ROLL", "Roll under the overhead barrier"
    elif threat.class_id == 6:
        reason = "Continue onto the ramp"
    elif threat.class_id in (0, 5):
        height, width = state.image_shape
        left, top, right, bottom = threat.bbox
        player_x = (player.bbox[0] + player.bbox[2]) / 2
        # A train extending below the screen may be underneath the player.
        if (threat.class_id == 0 and bottom >= height - 2
                and left <= player_x <= right and player.bbox[1] <= top):
            return Recommendation(reason="Train may be under the player", track_id=threat.id)
        # Oversized pillar boxes can include scenery across several lanes.
        if threat.class_id == 5 and right - left > width * 0.35:
            return Recommendation(reason="Pillar lane uncertain", track_id=threat.id)
        for direction, target in (("LEFT", lane - 1), ("RIGHT", lane + 1)):
            if target not in (0, 1, 2):
                continue
            # A ramp can be entered, but an ambiguous ramp or barrier blocks the lane.
            blocked = any(target in candidates and (other.class_id != 6 or len(candidates) > 1)
                          for other, candidates in obstacles)
            if not blocked:
                action = direction
                break
        if action == "NO_OP":
            return Recommendation(reason="No clear adjacent lane observed")
        reason = "Avoid the blocking train or pillar"
    else:
        return Recommendation(reason="Unsupported obstacle class")
    return Recommendation(
        action, reason + " (screen estimate)", threat.id,
        confidence=threat.confidence, actionable=False,
    )


class LiveEngine:
    """Keep the existing models/tracker; omit calibration and rail reconstruction."""

    def __init__(self, detector, max_age=0.5, gameplay_hud=None):
        self.detector = detector
        self.max_age = max_age
        self.geometry = None
        self.gameplay_hud = gameplay_hud
        self.gameplay_visible = False
        self.player = PlayerEstimator(visual=True)
        self.tracker = ObstacleTracker()

    def process(self, frame):
        started = perf_counter()
        shape = frame.image.shape[:2]
        if self.gameplay_hud is not None:
            playing, _ = self.gameplay_hud.update(frame.image, frame.timestamp)
            self.gameplay_visible = playing
            if not playing:
                self.tracker.update([], frame.timestamp, shape)
                if self.player.lane_tracker is not None:
                    self.player.lane_tracker.reset()
                return GameState(
                    frame.timestamp, shape, valid=False,
                    observation_age=max(0.0, monotonic() - frame.captured_at + frame.capture_ms / 1000),
                    max_observation_age=self.max_age, timestamp_quality=frame.timestamp_quality,
                    recommendation=Recommendation(reason="Waiting for the gameplay HUD"),
                    timings=dict(capture_ms=frame.capture_ms, state_ms=(perf_counter() - started) * 1000),
                )
        detections = self.detector.detect(frame.image, frame.timestamp)
        tracks = self.tracker.update(detections, frame.timestamp, shape)
        player = self.player.update(frame.image, frame.timestamp, str(frame.frame_id), shape)
        # Expired observations stay internal to association, never on the overlay.
        observed = []
        for track in tracks:
            if not track.missed:
                candidates = obstacle_lanes(track, shape, player)
                track.lane = LaneEstimate(candidates, "ESTIMATED", "Screen position estimate")
                observed.append(track)
        predictions = [dict(class_id=track.class_id, confidence=track.confidence, xyxy=track.bbox)
                       for track in observed]
        nearby = [observed[index].id for index in nearby_indexes(predictions, shape)]
        age = max(0.0, monotonic() - frame.captured_at + frame.capture_ms / 1000)
        state = GameState(
            frame.timestamp, shape, player=player, tracks=observed,
            nearby_track_ids=nearby, observation_age=age,
            max_observation_age=self.max_age, timestamp_quality=frame.timestamp_quality,
            valid=age <= self.max_age and player.bbox is not None,
        )
        state.recommendation = recommend(state)
        if state.recommendation.action != "UNKNOWN":
            state.available_actions = [state.recommendation.action]
        state.timings = dict(self.detector.last_timings)
        state.timings.update(capture_ms=frame.capture_ms, state_ms=(perf_counter() - started) * 1000)
        return deepcopy(state)

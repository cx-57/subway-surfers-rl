"""Versioned, lane-relative RL features from YOLO state (no policy actions)."""

import math
import numpy as np
from agent.detection import SPLIT_TRAIN_CLASS_NAMES
from agent.live_inference import obstacle_lanes, screen_lane_candidates
from agent.state import ACTIONS, MOVEMENTS

VERSION = 3
LANES = 3
SLOTS_PER_LANE = 2
UNKNOWN_SLOTS = 2
MAX_OBSTACLES = LANES * SLOTS_PER_LANE + UNKNOWN_SLOTS
SCHEMA_REVISION = 1
MAX_VELOCITY_GAP = 1.0
GLOBAL_FIELDS = (
    "player_present", "player_center_x", "player_bottom", "player_width", "player_height",
    "player_vx", "player_vy", "player_velocity_known",
    "player_left", "player_center", "player_right", "player_lane_valid",
    "player_lane_observed", "player_lane_provisional",
    "player_candidate_left", "player_candidate_center", "player_candidate_right",
    "player_running", "player_jumping", "player_rolling", "player_on_train",
    "player_movement_known", "player_transitioning", "player_transition_known",
    "observation_age", "dt", "unknown_lane_count", "unknown_lane_overflow",
    "lane0_overflow", "lane1_overflow", "lane2_overflow",
    "previous_noop", "previous_left", "previous_right", "previous_jump", "previous_roll",
)
SLOT_FIELDS = (
    "present", "observed",
) + SPLIT_TRAIN_CLASS_NAMES + (
    "confidence", "relative_x", "relative_bottom", "x_center", "bottom",
    "width", "height", "relative_player_known", "approach_velocity",
    "velocity_known", "time_since_seen", "association_ambiguous",
    "lane_observed", "lane_provisional",
    "candidate_left", "candidate_center", "candidate_right",
)
FIELDS = list(GLOBAL_FIELDS)
for lane in range(LANES):
    for slot in range(SLOTS_PER_LANE):
        for field in SLOT_FIELDS:
            FIELDS.append(f"lane{lane}.slot{slot}.{field}")
for slot in range(UNKNOWN_SLOTS):
    for field in SLOT_FIELDS:
        FIELDS.append(f"unknown.slot{slot}.{field}")
FIELDS = tuple(FIELDS)


def finite(value, low=-1.0, high=1.0):
    if value is None or not isinstance(value, (int, float, np.number)) or not math.isfinite(value):
        return 0.0
    return float(max(low, min(high, value)))


def valid_lane(lane):
    return type(lane) is int and lane in (0, 1, 2)


def valid_box(box, shape):
    if box is None or len(box) != 4:
        return None
    if not all(math.isfinite(value) for value in box):
        return None
    x1, y1, x2, y2 = box
    height, width = shape
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    return tuple(box)


def lane_candidates(values):
    candidates = []
    for value in values:
        if valid_lane(value) and value not in candidates:
            candidates.append(value)
    return tuple(sorted(candidates))


def candidates_for(track, state, player_box):
    """Preserve measured candidates; never infer current lanes from stale boxes."""
    estimate = track.lane
    candidates = lane_candidates(estimate.candidates)
    if candidates:
        return candidates, (estimate.status == "KNOWN" and len(candidates) == 1
                            and not track.missed and not track.association_ambiguous)
    if track.missed:
        return (), False
    if player_box is None or track.association_ambiguous:
        return screen_lane_candidates(track.bbox, state.image_shape), False
    return obstacle_lanes(track, state.image_shape, state.player), False


def slot_order(item):
    return obstacle_order(item[0])


def obstacle_order(track):
    # Freshest observations first, then largest bottom coordinate (closest on screen).
    return track.missed, -track.bbox[3], track.id


def slot_values(track, candidates, observed_lane, state, player_box):
    height, width = state.image_shape
    x1, y1, x2, y2 = track.bbox
    center_x = (x1 + x2) / (2 * width)
    bottom = y2 / height
    player_known = player_box is not None and not track.missed
    relative_x = 0.0
    relative_bottom = 0.0
    if player_known:
        relative_x = center_x - (player_box[0] + player_box[2]) / (2 * width)
        relative_bottom = (y2 - player_box[3]) / height
    velocity_known = (not track.missed and not track.association_ambiguous
                      and track.velocity_y is not None and math.isfinite(track.velocity_y))
    values = [1.0, float(not track.missed)]
    for class_id in range(len(SPLIT_TRAIN_CLASS_NAMES)):
        values.append(float(track.class_id == class_id))
    values.extend((
        finite(track.confidence, 0), finite(relative_x), finite(relative_bottom),
        finite(center_x, 0), finite(bottom, 0), finite((x2 - x1) / width, 0),
        finite((y2 - y1) / height, 0), float(player_known),
        finite(track.velocity_y / height) if velocity_known else 0.0,
        float(velocity_known), finite(state.timestamp - track.last_seen, 0),
        float(track.association_ambiguous), float(observed_lane),
        float(bool(candidates) and not observed_lane),
    ))
    for lane in range(LANES):
        values.append(float(lane in candidates))
    return values


class ObservationEncoder:
    """One encoder for DQN and subsequent timestamp-aligned human demonstrations."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.previous = None

    def encode(self, state, previous_action=0):
        height, width = state.image_shape
        if height <= 0 or width <= 0 or not math.isfinite(state.timestamp):
            raise ValueError("Invalid observation shape/timestamp")
        if (not isinstance(previous_action, (int, np.integer))
                or isinstance(previous_action, (bool, np.bool_))
                or previous_action not in range(len(ACTIONS))):
            raise ValueError("Previous action must be 0 through 4")
        player = state.player
        box = valid_box(player.bbox, state.image_shape)
        dt = 0.0
        vx = vy = 0.0
        velocity_known = False
        if self.previous is not None:
            old_time, old_box, old_shape, old_kind = self.previous
            dt = state.timestamp - old_time
            if dt <= 0:
                raise ValueError("RL observation timestamps must strictly increase")
            if (box is not None and old_box is not None and old_shape == state.image_shape
                    and old_kind == player.bbox_kind and dt <= MAX_VELOCITY_GAP):
                vx = ((box[0] + box[2]) - (old_box[0] + old_box[2])) / (2 * width * dt)
                vy = ((box[1] + box[3]) - (old_box[1] + old_box[3])) / (2 * height * dt)
                velocity_known = True
        observed_lane = valid_lane(player.lane)
        provisional_lane = (box is not None and valid_lane(player.estimated_lane)
                            and not observed_lane)
        lane = player.lane if observed_lane else player.estimated_lane if provisional_lane else None
        screen = player.localization.get("screen_lane", {})
        transition = player.transitioning
        if transition is None:
            transition = screen.get("transitioning")
        candidate_lanes = lane_candidates(player.lane_candidates)
        if box is None and not observed_lane:
            candidate_lanes = ()
            transition = None
        if lane is not None and not candidate_lanes:
            candidate_lanes = (lane,)
        values = [float(box is not None)]
        if box is not None:
            x1, y1, x2, y2 = box
            values.extend((finite((x1 + x2) / (2 * width), 0), finite(y2 / height, 0),
                           finite((x2 - x1) / width, 0), finite((y2 - y1) / height, 0)))
        else:
            values.extend((0.0, 0.0, 0.0, 0.0))
        values.extend((finite(vx), finite(vy), float(velocity_known)))
        for index in range(LANES):
            values.append(float(lane == index))
        values.extend((float(lane is not None), float(observed_lane), float(provisional_lane)))
        for index in range(LANES):
            values.append(float(index in candidate_lanes))
        for movement in MOVEMENTS:
            values.append(float(player.movement == movement))
        values.extend((float(player.movement in MOVEMENTS), float(transition is True),
                       float(type(transition) is bool), finite(state.observation_age, 0),
                       finite(dt, 0)))
        lanes = [[], [], []]
        unknown = []
        for track in state.tracks:
            if valid_box(track.bbox, state.image_shape) is None:
                raise ValueError("Invalid obstacle bounding box; observation not encoded")
            if not math.isfinite(track.last_seen) or track.last_seen > state.timestamp:
                raise ValueError("Invalid obstacle timestamp; observation not encoded")
            candidates, known = candidates_for(track, state, box)
            if len(candidates) == 1 and not track.association_ambiguous:
                lanes[candidates[0]].append((track, candidates, known))
            else:
                unknown.append((track, candidates, False))
        values.extend((finite(len(unknown) / 10, 0),
                       finite(max(0, len(unknown) - UNKNOWN_SLOTS) / 10, 0)))
        for lane_tracks in lanes:
            values.append(finite(max(0, len(lane_tracks) - SLOTS_PER_LANE) / 10, 0))
        for action in range(len(ACTIONS)):
            values.append(float(previous_action == action))
        for lane_tracks in lanes + [unknown]:
            lane_tracks.sort(key=slot_order)
            limit = UNKNOWN_SLOTS if lane_tracks is unknown else SLOTS_PER_LANE
            for index in range(limit):
                if index < len(lane_tracks):
                    track, candidates, known = lane_tracks[index]
                    values.extend(slot_values(track, candidates, known, state, box))
                else:
                    values.extend([0.0] * len(SLOT_FIELDS))
        vector = np.asarray(values, dtype=np.float32)
        if vector.shape != (len(FIELDS),) or not np.isfinite(vector).all():
            raise ValueError("RL observation encoder/schema mismatch or nonfinite values")
        self.previous = (state.timestamp, box, state.image_shape, player.bbox_kind)
        return vector


def schema():
    return dict(version=VERSION, revision=SCHEMA_REVISION, fields=FIELDS,
                shape=[len(FIELDS)], dtype="float32", actions=ACTIONS,
                bounds=[-1, 1], lanes=LANES, slots_per_lane=SLOTS_PER_LANE,
                unknown_slots=UNKNOWN_SLOTS, max_obstacles=MAX_OBSTACLES,
                velocity_units="image widths/heights per second, clipped to [-1, 1]",
                ordering="left, center, right, unknown; fresh first, descending bottom, track ID",
                lane_estimates="unverified screen candidates stay provisional",
                temporal="consecutive compatible player boxes at most one second apart; fresh unambiguous obstacle velocity")

"""Shared provisional obstacle lanes; experimental temporal disagreement guard."""

from .state import LaneEstimate


def screen_lane_candidates(box, shape):
    """Approximate which screen lanes could contain the obstacle."""
    height, width = shape
    center = (box[0] + box[2]) / (2 * width)
    # Reviewed perspective offset tapers to zero at the train proximity cutoff.
    lane_center = 0.5 - 0.04 * max(0.0, min(1.0, (0.65 - box[3] / height) / 0.33))
    # Columns converge toward the middle of the image near the horizon.
    spread = 0.20 * max(0.20, min(1.25, (box[3] / height - 0.20) / 0.65))
    if abs(center - (lane_center - spread / 2)) < 0.012:
        return (0, 1)
    if abs(center - (lane_center + spread / 2)) < 0.012:
        return (1, 2)
    if center < lane_center - spread / 2:
        return (0,)
    if center > lane_center + spread / 2:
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


class LaneEstimator:
    """Keep raw evidence separate from the provisional output for each frame."""

    def __init__(self, temporal=False):
        # Do not change production observations until the experimental guard
        # improves independently reviewed gameplay, not just synthetic cases.
        self.temporal = temporal
        self.reset()

    def reset(self):
        self.key = None
        self.history = {}
        self.last_timestamp = None

    @staticmethod
    def stable_key(player, shape):
        lane = player.lane if player.lane is not None else player.estimated_lane
        screen = player.localization.get("screen_lane", {})
        if (type(lane) is not int or lane not in (0, 1, 2)
                or player.bbox is None or player.bbox_kind != "fullbody"
                or player.transitioning is True or screen.get("stable") is not True
                or screen.get("transitioning") is True
                or player.movement in ("JUMPING", "ROLLING", "ON_TRAIN")):
            return None
        return tuple(shape), lane

    def apply(self, tracks, shape, player, timestamp, nearby_ids, fresh=True):
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            self.reset()
        self.last_timestamp = timestamp
        key = self.stable_key(player, shape) if self.temporal and fresh else None
        previous = self.history if key is not None and key == self.key else {}
        current = {}
        nearby = set(nearby_ids)
        height, width = shape
        for track in tracks:
            if track.missed:
                continue
            raw = (screen_lane_candidates(track.bbox, shape) if track.association_ambiguous
                   else obstacle_lanes(track, shape, player))
            candidates = raw
            reason = "Screen position estimate"
            left, _, right, bottom = track.bbox
            # Only compact, visible, nearby blocking trains provide temporal evidence.
            if (key is not None and track.id in nearby and track.class_id == 0
                    and not track.association_ambiguous
                    and 0 < left < right < width - 2 and right - left <= .28 * width
                    and 0 < bottom < height - 2):
                samples = tuple((t, c) for t, c in previous.get(track.id, ())
                                if 0 < timestamp - t <= .35)
                # Two preceding singleton observations can challenge a one-frame flip.
                # Never use the broadened output as evidence in the next frame.
                if (len(samples) == 2 and len(samples[0][1]) == 1
                        and samples[0][1] == samples[1][1]
                        and not set(samples[1][1]).issubset(raw)):
                    candidates = tuple(sorted(set(raw) | set(samples[1][1])))
                    reason = "Screen estimate; recent train lane disagreement"
                current[track.id] = (samples + ((timestamp, raw),))[-2:]
            track.lane = LaneEstimate(candidates, "ESTIMATED", reason)
        self.key, self.history = key, current

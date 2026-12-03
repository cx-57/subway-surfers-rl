"""Reviewed lane calibration and read-only hazard/action diagnostics."""

from collections import deque
import math
from pathlib import Path
import re

from .detection import TRAIN_CLASS_IDS
from .state import Detection, LaneEstimate, Hazard, Recommendation


def _finite(values):
    return all(math.isfinite(value) for value in values)


class Geometry:
    def __init__(self, config=None):
        self.config = config or {}
        self.rows = []
        self.valid = False
        self.reason = "No measured lane calibration"
        try:
            rows = self.config.get("lane_rows", [])
            if not self.config.get("provenance") or len(rows) < 2:
                return
            if not (
                self.config.get("valid_frames")
                or self.config.get("frame_range")
                or self.config.get("source_session")
            ):
                self.reason = "Calibration requires explicit frame/session scope"
                return
            frames = self.config.get("valid_frames")
            if frames is not None:
                if not isinstance(frames, list):
                    raise ValueError("invalid frame scope")
                for frame in frames:
                    if not isinstance(frame, str) or not frame:
                        raise ValueError("invalid frame scope")
            frame_range = self.config.get("frame_range")
            if frame_range is not None:
                if not isinstance(frame_range, list) or len(frame_range) != 2:
                    raise ValueError("invalid frame range")
                for number in frame_range:
                    if not isinstance(number, int) or isinstance(number, bool) or number < 0:
                        raise ValueError("invalid frame range")
                if frame_range[0] > frame_range[1]:
                    raise ValueError("invalid frame range")
            session = self.config.get("source_session")
            if session is not None and (not isinstance(session, str) or not session):
                raise ValueError("invalid session scope")
            margin = float(self.config.get("boundary_margin", 0.015))
            if not math.isfinite(margin) or not 0 <= margin <= 0.1:
                raise ValueError("invalid lane boundary margin")
            previous = -1.0
            for row in rows:
                y, left, center, right = map(float, row)
                for value in (y, left, center, right):
                    if not math.isfinite(value) or not 0 <= value <= 1:
                        raise ValueError("unordered or out-of-range rows")
                if not (previous < y and left < center < right):
                    raise ValueError("unordered or out-of-range rows")
                previous = y
                self.rows.append([y, left, center, right])
            ratio = self.config.get("aspect_ratio")
            if ratio is not None and (not math.isfinite(float(ratio)) or float(ratio) <= 0):
                raise ValueError("invalid aspect ratio")
            self.valid = True
            source = (
                "Automatic visual rail-pattern estimate; scene-specific heuristic"
                if self.config.get("automatic")
                else "Measured calibration"
            )
            self.reason = (
                "Provisional calibration candidates" if self.config.get("provisional") else source
            ) + "; usable only inside recorded scope and depth"
        except (ValueError, TypeError):
            self.rows = []
            self.reason = "Invalid lane calibration"

    def lane_centers(self, y_norm):
        if (
            not self.valid
            or not isinstance(y_norm, (int, float))
            or not math.isfinite(y_norm)
            or not self.rows[0][0] <= y_norm <= self.rows[-1][0]
        ):
            return None
        for a, b in zip(self.rows, self.rows[1:]):
            if a[0] <= y_norm <= b[0]:
                weight = (y_norm - a[0]) / (b[0] - a[0])
                # Interpolate the three measured lane centers at this depth.
                return [a[index] + weight * (b[index] - a[index]) for index in (1, 2, 3)]
        return None

    @staticmethod
    def _lane_boundaries(centers):
        left, center, right = centers
        return [
            left - (center - left) / 2,
            (left + center) / 2,
            (center + right) / 2,
            right + (right - center) / 2,
        ]

    def _scope_reason(self, image_shape, frame_id):
        if not self.valid:
            return self.reason
        try:
            h, w = image_shape[:2]
            if not _finite((h, w)) or min(h, w) <= 0:
                return "Invalid image shape"
            ratio = self.config.get("aspect_ratio")
            if ratio and abs(w / h - float(ratio)) > 0.01 * float(ratio):
                return "Image aspect ratio differs from calibration"
            name = Path(frame_id).name
            exact_source = self.config.get("source_frame")
            if exact_source and Path(frame_id).resolve() != Path(exact_source).resolve():
                return "Frame differs from calibrated source image"
            frames = self.config.get("valid_frames")
            if frames and name not in frames:
                return "Frame outside calibration scope"
            session = self.config.get("source_session")
            if session and session not in Path(frame_id).parts:
                return "Session outside calibration scope; pass session/frame filename"
            frame_range = self.config.get("frame_range")
            if frame_range:
                match = re.search(r"(\d+)(?=\.[^.]+$)", name)
                if not match or not int(frame_range[0]) <= int(match.group()) <= int(
                    frame_range[1]
                ):
                    return "Frame outside calibration range"
        except (TypeError, ValueError, IndexError):
            return "Invalid image shape or calibration scope"
        return None

    def validate_frame(self, image_shape, frame_id=""):
        """Check current crop and frame scope, rather than config validity alone."""
        reason = self._scope_reason(image_shape, frame_id)
        return reason is None, reason or self.reason

    def map_player(
        self, bbox, image_shape, frame_id="", movement="UNKNOWN", footpoint_trustworthy=True
    ):
        """Map observed ground feet, never project elevated/unknown feet to ground.

        RUNNING must come from independent visual state evidence. A head/template
        box is not a full-body footpoint: callers must pass trustworthy=False.
        No position or lane is propagated across frames by this method.
        """
        valid, reason = self.validate_frame(image_shape, frame_id)
        if not valid:
            return LaneEstimate(reason=reason)
        if movement != "RUNNING" or not footpoint_trustworthy:
            return LaneEstimate(
                reason="Ground footpoint unavailable: elevated, unsupported, or unknown player pose"
            )
        try:
            x1, y1, x2, y2 = map(float, bbox)
            h, w = image_shape[:2]
            if not _finite((x1, y1, x2, y2)) or not (0 < x1 < x2 < w and 0 <= y1 < y2 < h):
                return LaneEstimate(reason="Invalid or clipped full-body player box")
        except (ValueError, TypeError):
            return LaneEstimate(reason="Missing or invalid full-body player box")
        result = self.assign(
            Detection(-1, 0.0, (x1, y1, x2, y2), 0.0),
            image_shape,
            frame_id,
            footprint=((x1 + x2) / (2 * w), y2 / h),
        )
        if result.status == "KNOWN":
            result.reason = (
                "Automatic observed rails and running ground footpoint; heuristic estimate"
                if self.config.get("automatic")
                else "Calibrated lanes and observed running ground footpoint"
            )
        return result

    def player_candidates(self, bbox, image_shape, frame_id=""):
        """Project an upper-body x span across observed lower track depths.

        This is an image-column hypothesis, not evidence of ground contact or
        elevation. Even one candidate is UNKNOWN, never a known player lane.
        The box bottom is only a lower limit for projection, not invented feet.
        """
        valid, reason = self.validate_frame(image_shape, frame_id)
        if not valid:
            return LaneEstimate(reason=reason)
        try:
            x1, y1, x2, y2 = map(float, bbox)
            h, w = image_shape[:2]
            if not _finite((x1, y1, x2, y2)) or not (0 <= x1 < x2 <= w and 0 <= y1 < y2 < h):
                return LaneEstimate(
                    reason="Invalid or clipped upper-body box; foot contact unknown"
                )
        except (ValueError, TypeError):
            return LaneEstimate(reason="Missing upper-body box; foot contact unknown")
        lower = max(self.rows[0][0], y2 / h)
        upper = self.rows[-1][0]
        if lower > upper:
            return LaneEstimate(
                reason="No supported ground depth below upper-body box; foot contact unknown"
            )
        depths = [lower]
        for row in self.rows:
            if lower < row[0] <= upper:
                depths.append(row[0])
        boundaries = []
        for y in depths:
            boundaries.append(self._lane_boundaries(self.lane_centers(y)))
        margin = float(self.config.get("boundary_margin", 0.015))
        candidates = []
        # Compare the player's image column with each supported lane region.
        columns = list(zip(*boundaries))
        for lane in range(3):
            left_edge = min(columns[lane]) - margin
            right_edge = max(columns[lane + 1]) + margin
            if x2 / w >= left_edge and x1 / w <= right_edge:
                candidates.append(lane)
        candidates = tuple(candidates)
        reason = "upper-body image-column projection only; foot contact unknown"
        if not candidates:
            reason += "; no intersection with supported ground lane regions"
        return LaneEstimate(candidates, "AMBIGUOUS" if len(candidates) > 1 else "UNKNOWN", reason)

    def assign(self, detection, image_shape, frame_id="", footprint=None):
        reason = self._scope_reason(image_shape, frame_id)
        if reason:
            return LaneEstimate(reason=reason)
        h, w = image_shape[:2]
        try:
            x1, y1, x2, y2 = map(float, detection.bbox)
        except (ValueError, TypeError):
            return LaneEstimate(reason="Invalid detection box")
        if not _finite((x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
            return LaneEstimate(reason="Invalid detection box")
        measured = footprint is not None
        if footprint is None:
            for item in self.config.get("footprints", {}).get(Path(frame_id).name, []):
                if item.get("provenance") and tuple(item.get("bbox", [])) == tuple(detection.bbox):
                    footprint = item.get("point")
                    measured = footprint is not None
                    break
        if footprint is None:
            if detection.class_id in TRAIN_CLASS_IDS:
                return LaneEstimate(
                    reason="Train rectangle does not establish visible track footprint"
                )
            # A new obstacle's box bottom gives only a provisional lane candidate.
            # It is not verified ground contact or blocking geometry.
            if detection.class_id not in (1, 2, 3, 4, 5):
                return LaneEstimate(reason="Unsupported object class")
            if x1 <= 0 or x2 >= w or y2 >= h:
                return LaneEstimate(reason="Clipped barrier needs reviewed visible footprint")
            footprint = ((x1 + x2) / (2 * w), y2 / h)
        try:
            x, y = map(float, footprint)
        except (TypeError, ValueError):
            return LaneEstimate(reason="Invalid measured footprint")
        if not (math.isfinite(x) and math.isfinite(y) and 0 <= x <= 1 and 0 <= y <= 1):
            return LaneEstimate(reason="Footprint outside image")
        centers = self.lane_centers(y)
        if centers is None:
            return LaneEstimate(reason="Footprint outside calibrated depth", footprint=(x, y))
        # Reject points beyond extrapolated outer track extents.
        boundaries = self._lane_boundaries(centers)
        if not boundaries[0] <= x <= boundaries[3]:
            return LaneEstimate(
                reason="Footprint outside calibrated lanes", depth=y, footprint=(x, y)
            )
        tolerance = float(self.config.get("boundary_margin", 0.015))
        for index, boundary in enumerate(boundaries[1:3]):
            if abs(x - boundary) <= tolerance:
                return LaneEstimate(
                    (index, index + 1), "AMBIGUOUS", "Footprint near lane boundary", y, (x, y)
                )
        lane = 0 if x < boundaries[1] else 1 if x < boundaries[2] else 2
        provisional = bool(self.config.get("provisional"))
        reason = (
            "provisional calibration; lane candidate only"
            if provisional
            else (
                "Reviewed visible footprint"
                if measured
                else "provisional obstacle bottom-center candidate; visible footprint unverified"
            )
        )
        return LaneEstimate(
            (lane,), "KNOWN" if measured and not provisional else "UNKNOWN", reason, y, (x, y)
        )


# Relative urgency only; no calibrated collision deadline.
class HazardEstimator:
    def __init__(self, config=None):
        self.config = config or {}
        self.max_age = float(self.config.get("max_observation_age", 0.5))
        if not math.isfinite(self.max_age) or self.max_age <= 0:
            raise ValueError("max_observation_age must be finite and positive")

    def estimate(self, tracks, player, image_shape, observation_age, geometry_valid):
        result = []
        for track in tracks:
            hazard = Hazard(track.id)
            result.append(hazard)
            if (
                not geometry_valid
                or not math.isfinite(observation_age)
                or observation_age < 0
                or observation_age > self.max_age
            ):
                hazard.reason = "Invalid calibration or stale observation"
                continue
            if (
                player.lane not in (0, 1, 2)
                or player.movement != "RUNNING"
                or player.transitioning is True
            ):
                hazard.reason = "Unknown, transitioning, or unsupported vertical player state"
                continue
            if (
                track.missed
                or track.association_ambiguous
                or track.lane.status != "KNOWN"
                or len(track.lane.candidates) != 1
            ):
                hazard.reason = "Missing track or uncertain footprint/association"
                continue
            if player.lane not in track.lane.candidates:
                hazard.status = "CLEAR"
                hazard.reason = "Known footprint in another lane"
                continue
            hazard.status = "THREAT"
            depth = track.lane.depth
            # Require consistent, finite approach velocities before assigning urgency.
            deltas = [(bb[3] - ba[3]) / (tb - ta)
                      for (ta, ba), (tb, bb) in zip(track.history, track.history[1:])
                      if tb > ta]
            positive = any(speed > 0 for speed in deltas)
            nonpositive = any(speed <= 0 for speed in deltas)
            all_approaching = bool(deltas) and all(math.isfinite(speed) and speed > 0 for speed in deltas)
            unstable = positive and nonpositive
            if unstable:
                hazard.reason = "Path conflict; unstable apparent motion; relative urgency only"
            elif (
                track.velocity_y is not None
                and math.isfinite(track.velocity_y)
                and track.velocity_y > 0
                and all_approaching
            ):
                if depth is not None and math.isfinite(depth):
                    if depth >= 0.75:
                        hazard.urgency = "HIGH"
                    elif depth >= 0.5:
                        hazard.urgency = "MEDIUM"
                    else:
                        hazard.urgency = "LOW"
                hazard.reason = "Approaching path conflict; relative image urgency only; collision boundary uncalibrated"
            else:
                hazard.reason = (
                    "Path conflict; insufficient approach history; collision timing unknown"
                )
            # No action can be certified against a deadline when TTC is unknown.
        return result


# Diagnostic recommendations never dispatch keys or override a learned policy.
class ShadowPolicy:
    def __init__(self, config=None):
        self.config = config or {}
        self.max_age = float(self.config.get("max_observation_age", 0.5))
        for key, default in (
            ("max_observation_age", 0.5),
            ("provisional_action_window", 1.0),
            ("provisional_movement_cooldown", 0.0),
        ):
            value = float(self.config.get(key, default))
            if (
                not math.isfinite(value)
                or value < 0
                or (value == 0 and key != "provisional_movement_cooldown")
            ):
                raise ValueError(key + " must be finite and positive (cooldown may be zero)")
        self.action_window = float(self.config.get("provisional_action_window", 1.0))
        self.cooldown = float(self.config.get("provisional_movement_cooldown", 0.0))
        self.durations = dict(self.config.get("provisional_action_durations", {}))
        for action, duration in self.durations.items():
            if (
                action not in ("JUMP", "ROLL", "LEFT", "RIGHT")
                or not isinstance(duration, (int, float))
                or not math.isfinite(duration)
                or duration <= 0
            ):
                raise ValueError(
                    "Action durations must use supported actions and finite positive seconds"
                )
        self.seen = deque(maxlen=max(1, int(self.config.get("history_size", 128))))

    def recommend(self, state):
        if not state.calibration_valid:
            return Recommendation(reason="Lane geometry unavailable")
        if state.player.lane is None:
            return Recommendation(reason="Player position or confirmed ground lane unavailable")
        if (
            not state.valid
            or not math.isfinite(state.observation_age)
            or not 0 <= state.observation_age <= self.max_age
        ):
            return Recommendation(reason="Invalid or stale game state")
        player = state.player
        if (
            player.lane not in (0, 1, 2)
            or player.movement != "RUNNING"
            or player.transitioning is not False
        ):
            return Recommendation(reason="Player lane, running state, or transition status unknown")
        if (
            player.timestamp is None
            or not math.isfinite(player.timestamp)
            or not 0 <= state.timestamp - player.timestamp <= self.max_age
        ):
            return Recommendation(reason="Player observation unavailable or stale")
        for track in state.tracks:
            if (
                track.missed
                or track.association_ambiguous
                or track.lane.status != "KNOWN"
                or len(track.lane.candidates) != 1
            ):
                return Recommendation(reason="Uncertain obstacle occupancy")
        threats = []
        for hazard in state.hazards:
            if hazard.status == "UNKNOWN":
                return Recommendation(reason="Unresolved obstacle hazard")
            if hazard.status == "THREAT":
                threats.append(hazard)
        if not threats:
            return Recommendation("NO_OP", "No observed path threat", actionable=False)
        threat = threats[0]
        for hazard in threats:
            if hazard.ttc is None or not math.isfinite(hazard.ttc) or hazard.ttc <= 0:
                return Recommendation(
                    reason="Collision deadline unavailable; relative urgency cannot schedule an action"
                )
            if hazard.ttc < threat.ttc:
                threat = hazard
        for action in ("JUMP", "ROLL", "LEFT", "RIGHT"):
            duration = self.durations.get(action)
            if duration is None:
                continue
            if action not in state.available_actions:
                continue
            fits_all = True
            for hazard in threats:
                deadline_ok = (
                    duration + self.cooldown + state.observation_age
                    < hazard.ttc
                    <= self.action_window
                )
                if action not in hazard.feasible_actions or not deadline_ok:
                    fits_all = False
                    break
            if not fits_all:
                continue
            if action in ("LEFT", "RIGHT"):
                target = player.lane + (-1 if action == "LEFT" else 1)
                if target not in (0, 1, 2):
                    continue
                visibility = getattr(state, "lane_visibility", [None, None, None])
                if len(visibility) != 3 or visibility[target] is not True:
                    continue
                occupied = False
                for track in state.tracks:
                    if target in track.lane.candidates:
                        occupied = True
                        break
                if occupied:
                    continue
            # Simultaneous class conflicts are reflected by the intersection of
            # feasible actions above; never choose based only on the first box.
            track_ids = []
            repeated = False
            for hazard in threats:
                track_ids.append(hazard.track_id)
                if hazard.track_id in self.seen:
                    repeated = True
            key = tuple(sorted(track_ids))
            if not repeated:
                self.seen.extend(key)
            return Recommendation(
                action,
                "Provisional action duration fits supplied deadlines; shadow suggestion only",
                threat.track_id,
                threat.ttc,
                None,
                not repeated,
                repeated,
            )
        return Recommendation(
            reason="No action meets timing, simultaneous threats, and known target-lane constraints"
        )

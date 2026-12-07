"""Visual character tracking plus scoped reviewed observations; uncertainty is explicit."""

import math
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np

from .state import PlayerState


class PlayerLaneTracker:
    """Provisional screen-lane tracking from Codex's existing upper-body boxes.

    The character's horizontal location is compared with reviewed scene-specific
    columns. Consecutive matching observations stabilize a provisional lane.
    No pose, feet, ground contact, or safe action is inferred.
    """

    def __init__(self, config):
        if not isinstance(config, dict) or not config.get("provenance"):
            raise ValueError("Player lane reference requires provenance")
        centers = config.get("centers")
        if (
            not isinstance(centers, list)
            or len(centers) != 3
            or any(
                not isinstance(x, (float, int)) or isinstance(x, bool)
                or not math.isfinite(x) or not 0 <= x <= 1
                for x in centers
            )
            or not 0.035 <= centers[1] - centers[0]
            or not 0.035 <= centers[2] - centers[1]
        ):
            raise ValueError("Player lane centers must be three ordered screen columns")
        self.centers = tuple(centers)
        boundaries = config.get("boundaries")
        if boundaries is None:
            boundaries = [
                (centers[0] + centers[1]) / 2,
                (centers[1] + centers[2]) / 2,
            ]
        if (
            not isinstance(boundaries, (list, tuple))
            or len(boundaries) != 2
            or any(
                not isinstance(value, (float, int)) or isinstance(value, bool)
                or not math.isfinite(value)
                for value in boundaries
            )
            or not centers[0] < boundaries[0] < centers[1]
            or not centers[1] < boundaries[1] < centers[2]
        ):
            raise ValueError("Lane boundaries must separate reviewed screen positions")
        self.boundaries = tuple(boundaries)
        self.aspect_ratio = float(config.get("aspect_ratio", 0))
        self.aspect_tolerance = float(config.get("aspect_tolerance", 0.08))
        self.max_error = float(config.get("max_error", 0.035))
        self.margin = float(config.get("boundary_margin", 0.012))
        self.max_gap = float(config.get("max_gap_seconds", 0.35))
        self.stable_frames = config.get("stable_frames", 2)
        if (
            not all(
                math.isfinite(value) for value in
                (self.aspect_ratio, self.aspect_tolerance, self.max_error,
                 self.margin, self.max_gap)
            )
            or self.aspect_ratio <= 0
            or not 0 < self.aspect_tolerance <= 0.15
            or not 0 < self.max_error <= 0.08
            or not 0 < self.margin <= 0.05
            or not 0 < self.max_gap <= 1
            or type(self.stable_frames) is not int
            or not 2 <= self.stable_frames <= 8
        ):
            raise ValueError("Invalid provisional player lane tracking settings")
        self.reset()

    def reset(self):
        self.last_timestamp = None
        self.last_lane = None
        self.streak = 0

    def estimate(self, bbox, timestamp, shape, geometry_candidates=()):
        """Return a lane hypothesis; never turn it into a confirmed ground lane."""
        result = dict(
            lane=None, candidates=(), stable=False, transitioning=None,
            provisional=True, reason="Screen lane unavailable",
        )
        try:
            h, w = shape[:2]
            x1, y1, x2, y2 = map(float, bbox)
            valid = (
                isinstance(timestamp, (int, float))
                and math.isfinite(timestamp)
                and h > 0 and w > 0
                and all(math.isfinite(v) for v in (x1, y1, x2, y2))
                and 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h
                and abs(w / h - self.aspect_ratio) / self.aspect_ratio
                <= self.aspect_tolerance
            )
        except (TypeError, ValueError, IndexError, ZeroDivisionError):
            valid = False
        if not valid:
            self.reset()
            result["reason"] = "Player box or viewport outside lane reference"
            return result
        if self.last_timestamp is not None:
            if timestamp <= self.last_timestamp or timestamp - self.last_timestamp > self.max_gap:
                self.reset()
        self.last_timestamp = timestamp
        x = (x1 + x2) / (2 * w)
        # Only the nearest anchor's distance is used, not its rank or lane.
        error = min(abs(x - center) for center in self.centers)
        left_boundary, right_boundary = self.boundaries
        result["normalized_x"] = x
        result["boundaries"] = self.boundaries
        result["anchor_error"] = error
        if error > self.max_error:
            self.last_lane, self.streak = None, 0
            result["reason"] = "Player outside reviewed screen positions"
            result["transitioning"] = True
            return result
        # Deadbands prevent a mid-swipe box being called a stable lane.
        if abs(x - left_boundary) <= self.margin:
            self.last_lane, self.streak = None, 0
            result["candidates"] = (0, 1)
            result["reason"] = "Player crossing left/center screen boundary"
            result["transitioning"] = True
            return result
        if abs(x - right_boundary) <= self.margin:
            self.last_lane, self.streak = None, 0
            result["candidates"] = (1, 2)
            result["reason"] = "Player crossing center/right screen boundary"
            result["transitioning"] = True
            return result
        lane = 0 if x < left_boundary else 1 if x < right_boundary else 2
        result["candidates"] = (lane,)
        # Report the current screen-position candidate immediately. It remains
        # provisional until the required consecutive observations stabilize.
        # Missing/transitioning frames still return lane=None.
        result["lane"] = lane
        if geometry_candidates:
            result["geometry_agrees"] = lane in geometry_candidates
        if self.last_lane == lane:
            self.streak += 1
        else:
            self.last_lane = lane
            self.streak = 1
        if self.streak < self.stable_frames:
            result["reason"] = "Provisional screen lane; waiting for stability"
            result["transitioning"] = True
            return result
        result["lane"] = lane
        result["stable"] = True
        result["transitioning"] = False
        result["reason"] = "Provisional screen-column lane, NOT verified ground contact"
        return result


class PlayerEstimator:
    def __init__(self, config=None, localizer=None, visual=True):
        self.config = config or {}
        self.localizer = localizer
        self.visual = visual
        self.last_diagnostics = {}
        self.localizer_error = None
        self.lane_tracker = None
        self.lane_settings = self.config.get("lane_tracking")
        self.last_rail_lane = None
        self.last_rail_time = None
        self.movement_tracker = PlayerMovementTracker(self.config.get("movement_tracking"))

    def update(self, image, timestamp, frame_id="", image_shape=None, geometry=None):
        self.last_localize_ms = self.last_inference_ms = self.last_pose_ms = None
        self.last_lane_ms = None
        previous_lane, previous_time = self.last_rail_lane, self.last_rail_time
        self.last_rail_lane = self.last_rail_time = None
        self.last_diagnostics = {}
        reviewed = self._reviewed(timestamp, frame_id)
        if reviewed is not None:
            self.movement_tracker.reset()
            if self.lane_tracker is not None:
                self.lane_tracker.reset()
            return reviewed
        unknown = PlayerState(timestamp=timestamp)
        if image is None or not self.visual:
            self.movement_tracker.reset()
            if self.lane_tracker is not None:
                self.lane_tracker.reset()
            return unknown
        if self.localizer is None:
            if self.localizer_error is not None:
                unknown.lane_reason = self.localizer_error
                if self.lane_tracker is not None:
                    self.lane_tracker.reset()
                return unknown
            try:
                from .player_vision import PlayerLocalizer

                self.localizer = PlayerLocalizer(self.config.get("player_templates"))
            except (ValueError, OSError) as error:
                self.localizer_error = f"Player templates unavailable: {error}"
                unknown.lane_reason = self.localizer_error
                return unknown
        if self.lane_tracker is None:
            settings = self.lane_settings
            if settings is None:
                settings = getattr(self.localizer, "config", {}).get("lane_tracking")
            if settings is not None:
                self.lane_tracker = PlayerLaneTracker(settings)
        started = perf_counter()
        observation = self.localizer.locate(image, timestamp)
        self.last_localize_ms = (perf_counter() - started) * 1000
        self.last_inference_ms = getattr(self.localizer, "last_inference_ms", None)
        self.last_diagnostics = dict(self.localizer.last_diagnostics)
        if observation is None:
            self.movement_tracker.reset()
            unknown.lane_reason = self.last_diagnostics.get("reason", "Character match unavailable")
            if self.lane_tracker is not None:
                self.lane_tracker.reset()
            return unknown
        unknown.bbox = tuple(observation["bbox"])
        unknown.bbox_kind = observation.get("bbox_kind", "upperbody")
        unknown.match_score = observation.get("score")
        unknown.source = observation.get("source", "visual character observation")
        for key in (
            "score_margin",
            "flow_features",
            "flow_fb_error",
            "identity_age",
            "footpoint_valid",
            "provenance",
            "template_source",
        ):
            unknown.localization[key] = observation.get(key)
        started = perf_counter()
        movement = self.movement_tracker.update(image, timestamp, observation)
        self.last_pose_ms = (perf_counter() - started) * 1000
        unknown.movement = movement["movement"]
        unknown.localization["movement"] = movement
        lane_started = perf_counter()
        if geometry is not None:
            estimate = geometry.player_candidates(
                unknown.bbox, image_shape or image.shape[:2], frame_id
            )
            unknown.lane_candidates = estimate.candidates
            unknown.lane_reason = estimate.reason
        else:
            unknown.lane_reason = (
                "Visual upperbody located; no verified ground contact or lane geometry"
            )
        if unknown.lane_candidates:
            # A fixed screen column cannot resolve visibly ambiguous rails.
            if self.lane_tracker is not None:
                self.lane_tracker.reset()
            if len(unknown.lane_candidates) == 1 and math.isfinite(timestamp):
                lane = unknown.lane_candidates[0]
                self.last_rail_lane, self.last_rail_time = lane, timestamp
                if previous_lane == lane and 0 < timestamp - previous_time <= 0.35:
                    unknown.estimated_lane = lane
                    unknown.lane_reason = "Estimated from consecutive rail observations"
            self.last_lane_ms = (perf_counter() - lane_started) * 1000
            return unknown
        if self.lane_tracker is not None:
            estimated = self.lane_tracker.estimate(
                unknown.bbox, timestamp, image_shape or image.shape[:2],
                unknown.lane_candidates,
            )
            unknown.localization["screen_lane"] = estimated
            # Screen coordinates are primary for player lane; rail candidates
            # remain only a diagnostic cross-check, not a requirement.
            unknown.lane_candidates = estimated["candidates"]
            unknown.lane_reason = estimated["reason"]
            # Expose the provisional observation even on the first valid
            # frame. The separate stable flag is retained in localization.
            if estimated["lane"] in (0, 1, 2):
                unknown.estimated_lane = estimated["lane"]
        # Visible pose never establishes foot contact or a verified ground lane.
        self.last_lane_ms = (perf_counter() - lane_started) * 1000
        return unknown

    def _reviewed(self, timestamp, frame_id):
        source = self.config.get("source_frame")
        if source and Path(frame_id).resolve() != Path(source).resolve():
            return None
        observation = self.config.get("player_observations", {}).get(frame_id)
        # Basenames are accepted only when no session scope is requested.
        if observation is None and not self.config.get("source_session"):
            observation = self.config.get("player_observations", {}).get(Path(frame_id).name)
        session = self.config.get("source_session")
        if session and session not in Path(frame_id).parts:
            return None
        if not isinstance(observation, dict) or not observation.get("provenance"):
            return None
        lane = observation.get("lane")
        movement = observation.get("movement", "UNKNOWN")
        if (
            lane not in (0, 1, 2)
            or isinstance(lane, bool)
            or movement not in ("UNKNOWN", "RUNNING", "JUMPING", "ROLLING", "ON_TRAIN")
        ):
            return None
        confidence = observation.get("confidence")
        if confidence is not None and (
            not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            return None
        transition = observation.get("transitioning")
        if transition is not None and not isinstance(transition, bool):
            return None
        return PlayerState(
            lane,
            movement,
            confidence,
            "provisional reviewed frame observation",
            timestamp,
            transition,
        )


# Avatar-specific movement heuristics: no inferred ground contact or train support.
class PlayerMovementTracker:
    def __init__(self, config=None):
        config = {} if config is None else config
        if not isinstance(config, dict):
            raise ValueError('Movement tracking settings must be an object')
        self.enabled = config.get('enabled', True)
        if not isinstance(self.enabled, bool):
            raise ValueError('Movement tracking enabled must be boolean')
        self.max_gap = config.get('max_gap_seconds', 0.35)
        self.jump_ttl = config.get('jump_ttl_seconds', 1.6)
        for name, value in [('max_gap_seconds', self.max_gap), ('jump_ttl_seconds', self.jump_ttl)]:
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(name + ' must be finite and positive')
        self.reset()

    def reset(self):
        self.last_time = self.last_shape = self.last_foot = self.last_center = None
        self.last_upright = False
        self.standing_streak = 0
        self.baseline = self.baseline_time = self.jump_started = self.roll_seen = None
        self.body_seen = None
        self.last_dimensions = None
        self.last_lateral_time = None

    def _unknown(self, reason):
        self.reset()
        return dict(movement='UNKNOWN', support='unknown', reason=reason,
                    method='visual cap orientation and temporal box motion')

    @staticmethod
    def _appearance(crop):
        # Ignore the sides of the detection and inspect cap/body orientation.
        hsv = cv2.cvtColor(cv2.resize(crop, (48, 80), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2HSV)
        hue, saturation, value = cv2.split(hsv)
        red = ((hue < 10) | (hue > 170)) & (saturation > 110) & (value > 90)
        white = (saturation < 65) & (value > 140)
        blue = (hue >= 80) & (hue <= 130) & (saturation > 40) & (value > 35)

        def components(mask):
            mask = mask.astype(np.uint8)
            mask[:, :7] = mask[:, 41:] = 0
            count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
            indexes = sorted(range(1, count), key=lambda i: stats[i, cv2.CC_STAT_AREA], reverse=True)
            return [centers[i] / (48, 80) for i in indexes if stats[i, cv2.CC_STAT_AREA] >= 0.015 * 48 * 80]

        heads, bodies = components(white), components(blue)
        # An upright cap lies above the backpack/legs. During a somersault
        # those components rotate to the same level or above the cap.
        rotated = bool(heads and any(
            -0.25 <= body[1] - heads[0][1] <= 0.1
            or body[1] < heads[0][1] - 0.15 and abs(body[0] - heads[0][0]) <= 0.2
            for body in bodies
        ))
        gold = (hue >= 15) & (hue <= 40) & (saturation > 90) & (value > 120)
        coin_cover = bool(heads and heads[0][1] > 0.6 and gold[:40, 7:41].mean() > 0.45)
        return dict(
            central_red=float(red[8:64, 7:41].mean()),
            top_white=float(white[2:28, 7:41].mean()),
            white=float(white[:, 7:41].mean()),
            body_blue=float(blue[16:72, 7:41].mean()),
            rotated=rotated, body_component=bool(bodies), coin_cover=coin_cover,
        )

    def update(self, image, timestamp, observation):
        if not self.enabled:
            return self._unknown('Movement tracking disabled')
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3
                or not isinstance(timestamp, (int, float)) or isinstance(timestamp, bool)
                or not math.isfinite(timestamp) or not isinstance(observation, dict)):
            return self._unknown('Missing or invalid image, clock, or player observation')
        if observation.get('bbox_kind') != 'fullbody':
            return self._unknown('Movement requires a current full-body observation')
        try:
            x1, y1, x2, y2 = map(float, observation['bbox'])
            h, w = image.shape[:2]
            score = observation.get('score')
            if (not all(math.isfinite(v) for v in (x1, y1, x2, y2))
                    or not 0 <= x1 < x2 <= w or not 0 <= y1 < y2 < h - 1
                    or min(x2 - x1, y2 - y1) < 8
                    or not 0.018 <= (x2 - x1) / w <= 0.18
                    or not isinstance(score, (int, float)) or isinstance(score, bool)
                    or not math.isfinite(score) or not 0.2 <= score <= 1):
                return self._unknown('Clipped, invalid, or weak player box')
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            return self._unknown('Invalid player box')
        foot, center = y2 / h, (x1 + x2) / (2 * w)
        dimensions = ((x2 - x1) / w, (y2 - y1) / h)
        if self.last_time is not None and (
                timestamp <= self.last_time or timestamp - self.last_time > self.max_gap
                or image.shape != self.last_shape
                or abs(center - self.last_center) > 0.02 + max(0, timestamp - self.last_time) * 1.2
                or any(not 0.4 <= current / previous <= 2.5
                       for current, previous in zip(dimensions, self.last_dimensions))):
            self.reset()
        dt = timestamp - self.last_time if self.last_time is not None else None
        displacement = foot - self.last_foot if self.last_foot is not None else None
        velocity = displacement / dt if dt else None
        lateral_speed = (center - self.last_center) / dt if dt else None
        if lateral_speed is not None and abs(lateral_speed) > 0.15:
            self.last_lateral_time = timestamp
        recent_lane_change = (self.last_lateral_time is not None
                              and timestamp - self.last_lateral_time <= 0.25)
        crop = image[int(y1):int(math.ceil(y2)), int(x1):int(math.ceil(x2))]
        appearance = self._appearance(crop)
        red, white, blue = (appearance[k] for k in ('central_red', 'top_white', 'body_blue'))
        recent_body = self.body_seen is not None and 0 <= timestamp - self.body_seen <= 0.25
        upright_identity = white >= 0.25 and blue >= 0.04 and red < 0.08
        # Coin/power-up animations may cover the backpack with saturated red.
        # Keep an already observed jump briefly when the upright cap is visible.
        upright = upright_identity or (
            recent_body and white >= 0.25 and self.jump_started is not None
        )
        # Both roll entry and continuation reject upright caps and coin occlusion.
        roll_pose = white < 0.22 and not appearance['coin_cover']
        strong_roll = (roll_pose and red >= 0.075 and appearance['white'] >= 0.04
                       and appearance['rotated'])
        continued_roll = (roll_pose and red >= 0.025
                          and self.roll_seen is not None and 0 <= timestamp - self.roll_seen <= 0.25
                          and (appearance['rotated'] or recent_body and (
                              not appearance['body_component'] or red >= 0.15)))
        if upright_identity or blue >= 0.04 and (strong_roll or continued_roll):
            self.body_seen = timestamp
        result = dict(movement='UNKNOWN', support='unknown', appearance=appearance,
                      vertical_velocity=velocity, lateral_velocity=lateral_speed,
                      method='visual cap orientation and temporal box motion',
                      reason='Appearance or temporal evidence insufficient')
        if strong_roll or continued_roll:
            # Weak continuation alone must not refresh the roll evidence window.
            if strong_roll or (red >= 0.15 and blue >= 0.04):
                self.roll_seen = timestamp
            self.standing_streak = 0
            self.jump_started = None
            result.update(movement='ROLLING', reason='Rotated red/white cap with visible player body')
        elif upright:
            self.roll_seen = None
            stable = velocity is not None and abs(velocity) <= 0.25
            self.standing_streak = self.standing_streak + 1 if stable and self.last_upright and upright_identity else 1
            recent_baseline = (self.baseline is not None and timestamp - self.baseline_time <= 2.0)
            risen = recent_baseline and foot < self.baseline - 0.055
            # Sidesteps briefly lift/lean the body. They are not sufficient
            # evidence of a jump unless the ascent is substantially larger.
            jump_rise = risen and (not recent_lane_change or self.baseline - foot >= 0.15)
            if jump_rise and velocity is not None and velocity < -0.15 and self.jump_started is None:
                self.jump_started = timestamp
            if (risen and self.jump_started is not None
                    and timestamp - self.jump_started <= self.jump_ttl):
                result.update(movement='JUMPING', reason='Observed rise from recent upright baseline')
            elif upright_identity and 0.72 <= foot <= 0.92 and stable and self.standing_streak >= 2:
                self.baseline, self.baseline_time = foot, timestamp
                self.jump_started = None
                result.update(movement='RUNNING', reason='Upright running appearance with stable low body position')
            elif self.jump_started is not None and timestamp - self.jump_started > self.jump_ttl:
                self.jump_started = None
        else:
            result = self._unknown('Player appearance unsupported or occluded')
            result['appearance'] = appearance
            return result
        self.last_time, self.last_shape = timestamp, image.shape
        self.last_foot, self.last_center, self.last_upright = foot, center, upright_identity
        self.last_dimensions = dimensions
        result['baseline_foot_y'] = self.baseline
        return result

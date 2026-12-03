"""Scoped visual pose and short-term motion for the red/white-cap player.

Appearance rules describe the avatar supported by the existing detector. They
are heuristics, not calibrated probabilities, and never establish ground contact.
An upright actor at an elevated position is not enough to identify a jump.
"""
import math

import cv2
import numpy as np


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

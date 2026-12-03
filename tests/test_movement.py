"""Player movement and temporal continuity regression tests."""

import unittest
from agent.player import PlayerEstimator, PlayerMovementTracker
import cv2
import numpy as np
from pathlib import Path


def actor(pose='upright', bottom=220, scale=1):
    image = np.full((260 * scale, 400 * scale, 3), (55, 20, 55), np.uint8)
    crop = np.full((120, 60, 3), (55, 20, 55), np.uint8)
    if pose == 'upright':
        cv2.rectangle(crop, (15, 3), (44, 33), (225, 235, 240), -1)
        cv2.rectangle(crop, (10, 36), (49, 78), (160, 95, 40), -1)
        cv2.rectangle(crop, (13, 81), (25, 115), (150, 90, 40), -1)
        cv2.rectangle(crop, (34, 81), (46, 115), (150, 90, 40), -1)
        cv2.rectangle(crop, (8, 111), (25, 118), (25, 25, 210), -1)
    elif pose == 'rolling':
        cv2.rectangle(crop, (5, 27), (22, 80), (160, 95, 40), -1)
        cv2.ellipse(crop, (35, 64), (23, 27), 0, 0, 360, (225, 235, 240), -1)
        cv2.ellipse(crop, (35, 58), (17, 18), 0, 0, 360, (25, 25, 210), -1)
    elif pose == 'red_scenery':
        crop[:] = (25, 25, 210)
    elif pose != 'occluded':
        raise ValueError(pose)
    crop = cv2.resize(crop, (60 * scale, 120 * scale))
    x1, y1 = 170 * scale, (bottom - 120) * scale
    image[y1:y1 + crop.shape[0], x1:x1 + crop.shape[1]] = crop
    return image, dict(bbox=(x1, y1, x1 + 60 * scale, y1 + 120 * scale),
                       bbox_kind='fullbody', score=0.9, source='player YOLO')


class PlayerMovementTests(unittest.TestCase):
    def update(self, tracker, timestamp, pose='upright', bottom=220, scale=1):
        image, observation = actor(pose, bottom, scale)
        return tracker.update(image, timestamp, observation)

    def test_visible_rotated_cap_identifies_roll_without_flat_box(self):
        tracker = PlayerMovementTracker()
        result = self.update(tracker, 1, 'rolling')
        self.assertEqual(result['movement'], 'ROLLING')
        self.assertEqual(result['support'], 'unknown')

    def test_upright_recovery_does_not_keep_previous_roll(self):
        tracker = PlayerMovementTracker()
        self.update(tracker, 1, 'rolling')
        self.assertNotEqual(self.update(tracker, 1.1)['movement'], 'ROLLING')
        self.assertEqual(self.update(tracker, 1.2)['movement'], 'RUNNING')

    def test_jump_requires_observed_rise_from_recent_running_baseline(self):
        tracker = PlayerMovementTracker()
        self.update(tracker, 1)
        self.assertEqual(self.update(tracker, 1.1)['movement'], 'RUNNING')
        self.assertEqual(self.update(tracker, 1.2, bottom=175)['movement'], 'JUMPING')
        self.assertEqual(self.update(tracker, 1.3, bottom=140)['movement'], 'JUMPING')
        self.assertEqual(self.update(tracker, 1.4, bottom=175)['movement'], 'JUMPING')
        self.update(tracker, 1.5)
        self.assertEqual(self.update(tracker, 1.6)['movement'], 'RUNNING')

    def test_stationary_elevated_actor_does_not_certify_jump_or_train(self):
        tracker = PlayerMovementTracker()
        for t in [1, 1.1, 1.2]:
            self.assertEqual(self.update(tracker, t, bottom=150)['movement'], 'UNKNOWN')

    def test_red_background_and_occlusion_are_not_rolling(self):
        tracker = PlayerMovementTracker()
        for pose in ['red_scenery', 'occluded']:
            self.assertEqual(self.update(tracker, 1, pose)['movement'], 'UNKNOWN')
        self.update(tracker, 2, 'rolling')
        self.assertEqual(self.update(tracker, 2.1, 'occluded')['movement'], 'UNKNOWN')

    def test_missing_frame_resets_jump_history(self):
        tracker = PlayerMovementTracker()
        self.update(tracker, 1)
        self.update(tracker, 1.1)
        self.assertEqual(tracker.update(None, 1.2, None)['movement'], 'UNKNOWN')
        self.assertEqual(self.update(tracker, 1.3, bottom=150)['movement'], 'UNKNOWN')

    def test_gap_backwards_time_and_viewport_change_reset_history(self):
        for timestamp, scale in [(2, 1), (0.9, 1), (1.2, 2)]:
            tracker = PlayerMovementTracker()
            self.update(tracker, 1)
            self.update(tracker, 1.1)
            self.assertEqual(self.update(tracker, timestamp, bottom=150, scale=scale)['movement'], 'UNKNOWN')

    def test_upperbody_and_untrusted_coordinates_remain_unknown(self):
        image, observation = actor('rolling')
        tracker = PlayerMovementTracker()
        for changes in [dict(bbox_kind='upperbody'), dict(bbox=(-1, 100, 230, 220)),
                        dict(bbox=(170, 100, float('nan'), 220)), dict(score=0.01)]:
            self.assertEqual(tracker.update(image, 1, dict(observation, **changes))['movement'], 'UNKNOWN')

    def test_invalid_clock_and_pixels_do_not_retain_roll(self):
        image, observation = actor('rolling')
        tracker = PlayerMovementTracker()
        self.update(tracker, 1, 'rolling')
        for timestamp in [float('nan'), float('inf'), True]:
            self.assertEqual(tracker.update(image, timestamp, observation)['movement'], 'UNKNOWN')
        self.assertEqual(tracker.update(image.astype(float), 2, observation)['movement'], 'UNKNOWN')

    def test_scale_does_not_change_visible_roll(self):
        for scale in [1, 2]:
            self.assertEqual(self.update(PlayerMovementTracker(), 1, 'rolling', scale=scale)['movement'], 'ROLLING')

    def test_disable_and_invalid_settings(self):
        self.assertEqual(self.update(PlayerMovementTracker({'enabled': False}), 1, 'rolling')['movement'], 'UNKNOWN')
        for config in [{'max_gap_seconds': 0}, {'jump_ttl_seconds': float('nan')}, {'enabled': 'yes'}]:
            with self.assertRaises(ValueError):
                PlayerMovementTracker(config)


class PlayerMovementIntegrationTests(unittest.TestCase):
    def test_player_estimator_reports_visible_roll_without_ground_claim(self):
        from agent.player import PlayerEstimator
        image, observation = actor('rolling')

        class Localizer:
            last_diagnostics = {}
            def locate(self, image, timestamp):
                return observation

        state = PlayerEstimator(localizer=Localizer()).update(image, 1)
        self.assertEqual(state.movement, 'ROLLING')
        self.assertIsNone(state.lane)
        self.assertIsNone(state.confidence)
        self.assertEqual(state.localization['movement']['support'], 'unknown')

    def test_missing_and_reviewed_frames_clear_shared_movement_history(self):
        from agent.player import PlayerEstimator
        image, observation = actor()

        class Localizer:
            last_diagnostics = {}
            current = observation
            def locate(self, image, timestamp):
                return self.current

        localizer = Localizer()
        estimator = PlayerEstimator(localizer=localizer)
        estimator.update(image, 1)
        self.assertEqual(estimator.update(image, 1.1).movement, 'RUNNING')
        estimator.update(None, 1.2)
        elevated, localizer.current = actor(bottom=150)
        self.assertEqual(estimator.update(elevated, 1.3).movement, 'UNKNOWN')
        localizer.current = observation
        estimator.update(image, 2)
        estimator.update(image, 2.1)
        localizer.current = None
        self.assertEqual(estimator.update(image, 2.2).movement, 'UNKNOWN')
        elevated, localizer.current = actor(bottom=150)
        self.assertEqual(estimator.update(elevated, 2.3).movement, 'UNKNOWN')
        localizer.current = observation
        estimator.update(image, 3)
        estimator.update(image, 3.1)
        estimator.config['player_observations'] = {'review': {'lane': 1, 'movement': 'RUNNING', 'provenance': 'test review'}}
        self.assertEqual(estimator.update(image, 3.2, 'review').movement, 'RUNNING')
        elevated, localizer.current = actor(bottom=150)
        self.assertEqual(estimator.update(elevated, 3.3).movement, 'UNKNOWN')


class RecordedPlayerMovementTests(unittest.TestCase):
    def test_reviewed_roll_and_jump_sequences_including_partial_occlusion(self):
        import json
        import math
        from pathlib import Path
        folder = Path(__file__).parent / 'fixtures/player_movement'
        manifest = json.loads((folder / 'manifest.json').read_text())
        for clip in manifest['clips']:
            tracker = PlayerMovementTracker()
            for frame in clip['frames']:
                image = np.zeros(frame['shape'], np.uint8)
                x1, y1, x2, y2 = frame['bbox']
                image[int(y1):math.ceil(y2), int(x1):math.ceil(x2)] = cv2.imread(str(folder / frame['image']))
                result = tracker.update(image, frame['timestamp'], dict(
                    bbox=frame['bbox'], bbox_kind='fullbody', score=frame['score']))
                with self.subTest(clip=clip['source_video'], timestamp=frame['timestamp']):
                    if 'expected' in frame:
                        self.assertEqual(result['movement'], frame['expected'])
                    if 'not_expected' in frame:
                        self.assertNotEqual(result['movement'], frame['not_expected'])


class PartialOcclusionTests(unittest.TestCase):
    def test_visible_cap_preserves_verified_jump_only_briefly(self):
        tracker = PlayerMovementTracker()
        for t in [1, 1.1]:
            image, observation = actor()
            tracker.update(image, t, observation)
        image, observation = actor(bottom=175)
        self.assertEqual(tracker.update(image, 1.2, observation)['movement'], 'JUMPING')
        image, observation = actor(bottom=150)
        x1, y1, x2, y2 = observation['bbox']
        image[y1 + 35:y2, x1:x2] = (0, 210, 240)  # Coin effect hides clothing, cap remains visible.
        self.assertEqual(tracker.update(image, 1.3, observation)['movement'], 'JUMPING')
        tracker.update(image, 1.4, observation)
        self.assertEqual(tracker.update(image, 1.5, observation)['movement'], 'UNKNOWN')

    def test_visible_rotated_cap_retains_roll_when_clothing_is_hidden(self):
        tracker = PlayerMovementTracker()
        image, observation = actor('rolling')
        tracker.update(image, 1, observation)
        # Remove blue clothing, preserving the visibly rotated red/white cap.
        image[127:180, 175:193] = (55, 20, 55)
        self.assertEqual(tracker.update(image, 1.1, observation)['movement'], 'ROLLING')


class TemporalContinuityTests(unittest.TestCase):
    def test_continuous_ascent_is_jump_at_15_and_60_fps(self):
        for fps, steps, pixels in [(60, 10, 3), (15, 3, 12)]:
            tracker = PlayerMovementTracker()
            image, obs = actor()
            tracker.update(image, 1, obs)
            tracker.update(image, 1.1, obs)
            for i in range(1, steps + 1):
                image, obs = actor(bottom=220 - i * pixels)
                result = tracker.update(image, 1.1 + i / fps, obs)
            self.assertEqual(result['movement'], 'JUMPING', fps)

    def test_discontinuous_identity_does_not_inherit_jump_baseline(self):
        tracker = PlayerMovementTracker()
        image, obs = actor()
        tracker.update(image, 1, obs)
        tracker.update(image, 1.1, obs)
        image, obs = actor(bottom=187)
        shifted = np.zeros_like(image)
        shifted[:, 216:276] = image[:, 170:230]
        obs['bbox'] = (216, 67, 276, 187)
        self.assertEqual(tracker.update(shifted, 1.11, obs)['movement'], 'UNKNOWN')

    def test_cap_only_landing_cannot_establish_running_baseline(self):
        tracker = PlayerMovementTracker()
        for t, bottom in [(0, 220), (.1, 220), (.2, 170)]:
            image, obs = actor(bottom=bottom)
            tracker.update(image, t, obs)
        for t, bottom in [(.25, 219), (.30, 220), (.35, 220)]:
            image, obs = actor(bottom=bottom)
            a, b, c, d = obs['bbox']
            image[b + 35:d, a:c] = (0, 210, 240)
            self.assertNotEqual(tracker.update(image, t, obs)['movement'], 'RUNNING')


class LaneChangePoseTests(unittest.TestCase):
    @staticmethod
    def shifted_actor(bottom, shift):
        image, obs = actor(bottom=bottom)
        shifted = np.zeros_like(image)
        shifted[:, 170 + shift:230 + shift] = image[:, 170:230]
        obs['bbox'] = (170 + shift, bottom - 120, 230 + shift, bottom)
        return shifted, obs

    def test_small_vertical_hop_during_lane_change_is_not_jump(self):
        tracker = PlayerMovementTracker()
        for t in [1, 1.1]:
            image, obs = actor()
            tracker.update(image, t, obs)
        for t, bottom, shift in [(1.2, 200, -20), (1.3, 185, -26), (1.4, 200, -26)]:
            image, obs = self.shifted_actor(bottom, shift)
            self.assertNotEqual(tracker.update(image, t, obs)['movement'], 'JUMPING')

    def test_established_jump_survives_airborne_lane_change(self):
        tracker = PlayerMovementTracker()
        for t in [1, 1.1]:
            image, obs = actor()
            tracker.update(image, t, obs)
        image, obs = actor(bottom=170)
        self.assertEqual(tracker.update(image, 1.2, obs)['movement'], 'JUMPING')
        image, obs = self.shifted_actor(140, -20)
        self.assertEqual(tracker.update(image, 1.3, obs)['movement'], 'JUMPING')

"""Related regression tests, grouped by subsystem."""

import unittest
from agent.player import PlayerEstimator, PlayerLaneTracker
from agent.state import GameState


class PlayerTests(unittest.TestCase):
    def test_visual_location_and_candidate_lane_do_not_fabricate_ground_state(self):
        class Localizer:
            last_diagnostics = {}

            def locate(self, image, timestamp):
                return dict(
                    bbox=(40, 40, 60, 60),
                    score=0.9,
                    source="test pixel observation",
                    bbox_kind="upperbody",
                    movement="UNKNOWN",
                )

        class Geometry:
            def player_candidates(self, *args):
                from agent.state import LaneEstimate

                return LaneEstimate((1,), "UNKNOWN", "Upperbody projection only")

        estimator = PlayerEstimator(localizer=Localizer())
        state = estimator.update(object(), 1.0, geometry=Geometry(), image_shape=(100, 100))
        self.assertEqual(state.bbox, (40, 40, 60, 60))
        self.assertEqual(state.lane_candidates, (1,))
        self.assertIsNone(state.lane)
        self.assertEqual(state.movement, "UNKNOWN")
        self.assertIsNone(state.confidence)
        self.assertIsNone(state.estimated_lane)
        stable = estimator.update(object(), 1.1, geometry=Geometry(), image_shape=(100, 100))
        self.assertEqual(stable.estimated_lane, 1)
        self.assertIsNone(stable.lane)
        stale = estimator.update(object(), 2.0, geometry=Geometry(), image_shape=(100, 100))
        self.assertIsNone(stale.estimated_lane)

    def test_unknown_without_observation(self):
        self.assertIsNone(PlayerEstimator().update(None, 1).lane)

    def test_reviewed_observations_never_propagate(self):
        estimator = PlayerEstimator(
            {
                "player_observations": {
                    "f1": {"lane": 0, "movement": "RUNNING", "provenance": "test review"},
                    "f2": {
                        "lane": 1,
                        "movement": "JUMPING",
                        "transitioning": True,
                        "provenance": "test review",
                    },
                }
            }
        )
        self.assertEqual(estimator.update(None, 1, "f1").lane, 0)
        self.assertTrue(estimator.update(None, 2, "f2").transitioning)
        self.assertEqual(estimator.update(None, 3, "f3").movement, "UNKNOWN")
        self.assertIsNone(estimator.update(None, 3, "f3").lane)

    def test_unreviewed_or_invalid_observation_unknown(self):
        estimator = PlayerEstimator(
            {"player_observations": {"f": {"lane": 2}, "bad": {"lane": 7, "provenance": "test"}}}
        )
        self.assertIsNone(estimator.update(None, 1, "f").lane)
        self.assertIsNone(estimator.update(None, 1, "bad").lane)

    def test_missing_frame_does_not_reuse_localizer_diagnostics(self):
        class Localizer:
            last_diagnostics = {"total_ms": 7.0, "reason": "prior frame match"}

            def locate(self, image, timestamp):
                return None

        estimator = PlayerEstimator(localizer=Localizer())
        estimator.update(object(), 1)
        estimator.update(None, 2)
        self.assertEqual(estimator.last_diagnostics, {})

    def test_localization_retains_template_provenance(self):
        class Localizer:
            last_diagnostics = {}

            def locate(self, image, timestamp):
                return {
                    "bbox": (40, 40, 60, 60),
                    "provenance": "reviewed crop",
                    "template_source": "session/frame.jpg",
                }

        state = PlayerEstimator(localizer=Localizer()).update(object(), 1, image_shape=(100, 100))
        self.assertEqual(state.localization["provenance"], "reviewed crop")
        self.assertEqual(state.localization["template_source"], "session/frame.jpg")

    def test_codex_player_bbox_produces_provisional_lane_without_new_detector(self):
        reference = {
            "provenance": "reviewed source screenshots",
            "centers": [0.4453, 0.5030, 0.5517],
            "aspect_ratio": 1354 / 823,
            "stable_frames": 2,
        }

        class Localizer:
            config = {"lane_tracking": reference}
            last_diagnostics = {}
            bbox = (650, 530, 710, 615)

            def locate(self, image, timestamp):
                if self.bbox is None:
                    return None
                return {
                    "bbox": self.bbox,
                    "bbox_kind": "upperbody",
                    "source": "automatic color-template NCC",
                }

        localizer = Localizer()
        player = PlayerEstimator(localizer=localizer)
        first = player.update(object(), 1.0, image_shape=(823, 1354))
        stable = player.update(object(), 1.1, image_shape=(823, 1354))
        self.assertEqual(first.estimated_lane, 1)
        self.assertFalse(first.localization["screen_lane"]["stable"])
        self.assertEqual(stable.estimated_lane, 1)
        self.assertTrue(stable.localization["screen_lane"]["stable"])
        self.assertIsNone(stable.lane)
        self.assertEqual(stable.movement, "UNKNOWN")
        self.assertEqual(stable.source, "automatic color-template NCC")
        self.assertEqual(stable.lane_candidates, (1,))
        self.assertTrue(stable.localization["screen_lane"]["provisional"])
        vector = GameState(1.1, (823, 1354), player=stable).to_vector()
        self.assertEqual(list(vector[:4]), [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(list(vector[-4:]), [0.0, 1.0, 0.0, 1.0])

        localizer.bbox = (685, 530, 745, 615)
        transitional = player.update(object(), 1.2, image_shape=(823, 1354))
        self.assertIsNone(transitional.estimated_lane)
        self.assertTrue(transitional.localization["screen_lane"]["transitioning"])
        localizer.bbox = (720, 530, 780, 615)
        self.assertEqual(player.update(object(), 1.3, image_shape=(823, 1354)).estimated_lane, 2)
        self.assertEqual(player.update(object(), 1.4, image_shape=(823, 1354)).estimated_lane, 2)
        localizer.bbox = None
        self.assertIsNone(player.update(object(), 1.5, image_shape=(823, 1354)).estimated_lane)
        localizer.bbox = (720, 530, 780, 615)
        self.assertEqual(player.update(object(), 1.6, image_shape=(823, 1354)).estimated_lane, 2)
        self.assertEqual(player.update(object(), 1.7, image_shape=(823, 1354)).estimated_lane, 2)
        self.assertEqual(player.update(object(), 2.4, image_shape=(823, 1354)).estimated_lane, 2)
        localizer.bbox = (574, 530, 634, 615)
        self.assertEqual(player.update(object(), 2.5, image_shape=(823, 1354)).estimated_lane, 0)
        self.assertEqual(player.update(object(), 2.6, image_shape=(823, 1354)).estimated_lane, 0)

    def test_screen_lane_independent_of_rail_geometry(self):
        reference = dict(
            provenance="reviewed gameplay",
            centers=[0.4453, 0.5030, 0.5517],
            boundaries=[0.468, 0.523],
            aspect_ratio=1000 / 600,
            stable_frames=2,
        )

        class Localizer:
            config = {"lane_tracking": reference}
            last_diagnostics = {}
            x = 0.443

            def locate(self, image, timestamp):
                center = self.x * 1000
                return dict(bbox=(center - 30, 300, center + 30, 400),
                            bbox_kind="upperbody")

        loc = Localizer()
        estimator = PlayerEstimator(localizer=loc)
        for n, (x, lane) in enumerate(((0.443, 0), (0.493, 1), (0.553, 2))):
            loc.x = x
            a = estimator.update(object(), 1.0 + 0.3 * n, image_shape=(600, 1000))
            b = estimator.update(object(), 1.1 + 0.3 * n, image_shape=(600, 1000))
            self.assertEqual(a.estimated_lane, lane)
            self.assertFalse(a.localization["screen_lane"]["stable"])
            self.assertEqual(b.estimated_lane, lane)
            self.assertTrue(b.localization["screen_lane"]["stable"])
            self.assertIsNone(b.lane)
        loc.x = 0.523
        transition = estimator.update(object(), 2.0, image_shape=(600, 1000))
        self.assertIsNone(transition.estimated_lane)
        self.assertTrue(transition.localization["screen_lane"]["transitioning"])

    def test_invalid_lane_reference_and_viewport_fail_closed(self):
        reference = {
            "provenance": "reviewed example", "centers": [0.4453, 0.5030, 0.5517],
            "aspect_ratio": 1354 / 823,
        }
        tracker = PlayerLaneTracker(reference)
        self.assertIsNone(tracker.estimate((650, 530, 710, 615), 1, (800, 800))["lane"])
        self.assertEqual(
            tracker.estimate((-5, 530, 710, 615), 1.1, (823, 1354))["candidates"], ()
        )
        for bad in (
            dict(reference, centers=[0.5, 0.5, 0.5]),
            dict(reference, boundaries=[0.6, 0.7]),
            dict(reference, max_gap_seconds=0),
            dict(reference, provenance=""),
        ):
            with self.assertRaises(ValueError):
                PlayerLaneTracker(bad)

    def test_rail_disagreement_stays_provisional_not_ground_truth(self):
        tracker = PlayerLaneTracker({
            "provenance": "reviewed example", "centers": [0.4453, 0.5030, 0.5517],
            "aspect_ratio": 1354 / 823,
        })
        tracker.estimate((650, 530, 710, 615), 1, (823, 1354), (2,))
        result = tracker.estimate((650, 530, 710, 615), 1.1, (823, 1354), (2,))
        self.assertEqual(result["lane"], 1)
        self.assertIs(result["geometry_agrees"], False)
        self.assertTrue(result["provisional"])

    def test_reviewed_observation_honors_exact_calibration_source(self):
        config = {
            "source_frame": "session_a/frame.jpg",
            "player_observations": {
                "frame.jpg": {"lane": 1, "movement": "RUNNING", "provenance": "review of session a"}
            },
        }
        estimator = PlayerEstimator(config, visual=False)
        self.assertEqual(estimator.update(None, 1, "session_a/frame.jpg").lane, 1)
        self.assertIsNone(estimator.update(None, 2, "session_b/frame.jpg").lane)


import unittest
import cv2
import numpy as np
from agent.player import PlayerMovementTracker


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


import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from agent.player_vision import PlayerLocalizer


class PlayerVisionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        rng = np.random.default_rng(4)
        self.template = rng.integers(0, 255, (30, 20, 3), dtype=np.uint8)
        p = Path(self.tmp.name) / "actor.png"
        cv2.imwrite(str(p), self.template)
        self.config = {
            "working_width": 200,
            "roi": [0, 0, 1, 1],
            "aspect_range": [0.5, 3.0],
            "score_threshold": 0.8,
            "margin_threshold": 0.1,
            "scales": [1.0],
            "templates": [
                {
                    "path": str(p),
                    "reference_height": 100,
                    "bbox_kind": "fullbody",
                    "provenance": "deterministic test patch",
                }
            ],
        }

    def test_positive_and_original_dimensions(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[40:70, 80:100] = self.template
        result = PlayerLocalizer(self.config).locate(image, 1.0)
        self.assertEqual(result["bbox"], (80.0, 40.0, 100.0, 70.0))
        self.assertEqual(result["movement"], "UNKNOWN")
        self.assertEqual(result["bbox_kind"], "fullbody")

    def test_default_search_region_includes_jump_height(self):
        import json

        path = Path(__file__).resolve().parents[1] / "config/player_templates.json"
        roi = json.loads(path.read_text())["roi"]
        localizer = PlayerLocalizer(dict(self.config, roi=roi))
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[20:50, 90:110] = self.template
        result = localizer.locate(image, 1.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["bbox"], (90.0, 20.0, 110.0, 50.0))

    def test_screen_lane_corridor_rejects_false_background_identity(self):
        config = dict(self.config)
        config["lane_tracking"] = {
            "centers": [0.4453, 0.5030, 0.5517],
            "max_error": 0.035,
        }
        image = np.zeros((100, 200, 3), np.uint8)
        # Both patches are perfect NCC matches. Only the center-positioned
        # patch can be the runner; the scenery patch must not compete.
        image[40:70, 20:40] = self.template
        image[40:70, 80:100] = self.template
        localizer = PlayerLocalizer(config)
        result = localizer.locate(image, 1.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["bbox"], (80.0, 40.0, 100.0, 70.0))
        # Without the actual runner, a convincing background template must
        # not seed a false character track or optical flow.
        image[40:70, 80:100] = 0
        self.assertIsNone(PlayerLocalizer(config).locate(image, 2.0))

    def test_no_match_does_not_propagate(self):
        localizer = PlayerLocalizer(self.config)
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[40:70, 80:100] = self.template
        self.assertIsNotNone(localizer.locate(image, 1))
        self.assertIsNone(localizer.locate(np.zeros_like(image), 10))

    def test_duplicate_and_occluded_rejected(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[40:70, 40:60] = self.template
        image[40:70, 120:140] = self.template
        self.assertIsNone(PlayerLocalizer(self.config).locate(image, 1))
        image[:] = 0
        image[40:55, 40:60] = self.template[:15]
        self.assertIsNone(PlayerLocalizer(self.config).locate(image, 2))

    def test_invalid_input_and_time(self):
        localizer = PlayerLocalizer(self.config)
        self.assertIsNone(localizer.locate(None, 1))
        self.assertIsNone(localizer.locate(np.zeros((100, 200, 3), dtype=np.uint8), float("nan")))

    def test_corrupt_scoped_template_rejected(self):
        self.config["templates"][0]["template_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            PlayerLocalizer(self.config)

    def test_real_heldout_frame_if_available(self):
        path = (
            Path(__file__).resolve().parents[1]
            / "data/raw/session_1795524944131662000/frame_000500.jpg"
        )
        if not path.is_file():
            self.skipTest("Local original footage unavailable")
        image = cv2.imread(str(path))
        if image is None:
            self.skipTest("Local original footage not readable")
        result = PlayerLocalizer().locate(image, 0.0)
        self.assertIsNotNone(result)
        self.assertEqual(result["bbox_kind"], "upperbody")
        self.assertFalse(result["footpoint_valid"])
        self.assertGreater(result["score"], 0.8)
        x1, y1, x2, y2 = result["bbox"]
        self.assertTrue(610 < x1 < 660 and 530 < y1 < 580 and 680 < x2 < 725 and 610 < y2 < 660)

    def flow_config(self):
        return dict(
            self.config,
            enable_flow=True,
            ncc_refresh_interval=0.15,
            flow_max_gap=0.2,
            flow_identity_ttl=0.4,
            flow_min_features=5,
            working_width=200,
        )

    def test_flow_translation_and_blank_occlusion(self):
        localizer = PlayerLocalizer(self.flow_config())
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[40:70, 80:100] = self.template
        self.assertIsNotNone(localizer.locate(image, 0))
        shifted = np.zeros_like(image)
        shifted[42:72, 84:104] = self.template
        result = localizer.locate(shifted, 0.04)
        self.assertIsNotNone(result)
        self.assertEqual(result["source"], "opticalflow")
        self.assertAlmostEqual(result["bbox"][0], 84, delta=1)
        __import__("json").dumps(result)
        self.assertIsNone(localizer.locate(np.zeros_like(image), 0.08))

    def test_flow_ttl_and_dimension_reset(self):
        localizer = PlayerLocalizer(self.flow_config())
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[40:70, 80:100] = self.template
        localizer.locate(image, 0)
        result = localizer.locate(image, 0.5)
        self.assertNotEqual(result["source"], "opticalflow")
        result = localizer.locate(cv2.resize(image, (100, 50)), 0.54)
        self.assertTrue(result is None or result["source"] != "opticalflow")

    def test_flow_identity_ttl_without_refresh(self):
        config = self.flow_config()
        config.update(ncc_refresh_interval=99, flow_identity_ttl=0.1)
        localizer = PlayerLocalizer(config)
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[40:70, 80:100] = self.template
        self.assertIsNotNone(localizer.locate(image, 0))
        self.assertEqual(localizer.locate(image, 0.04)["source"], "opticalflow")
        self.assertEqual(localizer.locate(image, 0.08)["source"], "opticalflow")
        self.assertEqual(localizer.locate(image, 0.12)["source"], "automatic color-template NCC")
        # A failed flow update can reacquire even before the next scheduled refresh.
        localizer._flow = lambda image, timestamp: None
        self.assertEqual(localizer.locate(image, 0.16)["source"], "automatic color-template NCC")

    def test_flow_refresh_rejects_ambiguous_identity(self):
        localizer = PlayerLocalizer(self.flow_config())
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        image[40:70, 40:60] = self.template
        localizer.locate(image, 0)
        image[40:70, 120:140] = self.template
        self.assertIsNone(localizer.locate(image, 0.16))
        self.assertIsNone(localizer.locate(image, 0.18))

    def test_invalid_configuration_fails_before_opencv(self):
        for extra in (
            {"roi": [0.8, 0, 0.2, 1]},
            {"working_width": float("nan")},
            {"flow_identity_ttl": float("inf")},
            {"scales": [0]},
            {
                "templates": [
                    {"path": str(Path(self.tmp.name) / "actor.png"), "reference_height": 0}
                ]
            },
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                PlayerLocalizer(dict(self.config, **extra))

    def test_malformed_timestamp_and_tiny_input_return_unknown(self):
        for flow in (False, True):
            localizer = PlayerLocalizer(dict(self.config, enable_flow=flow))
            self.assertIsNone(localizer.locate(np.zeros((100, 200, 3), np.uint8), "bad"))
            self.assertIsNone(localizer.locate(np.zeros((1, 2, 3), np.uint8), 0))

    def test_flow_refresh_uses_configured_ambiguity_margin(self):
        localizer = PlayerLocalizer(self.flow_config())
        image = np.zeros((100, 200, 3), np.uint8)
        image[40:70, 40:60] = self.template
        self.assertIsNotNone(localizer.locate(image, 0))
        noise = np.random.default_rng(9).normal(0, 24, self.template.shape)
        image[40:70, 120:140] = np.clip(self.template.astype(float) + noise, 0, 255).astype(
            np.uint8
        )
        self.assertIsNone(localizer.locate(image, 0.16))
        self.assertIsNone(localizer.locate(image, 0.18))

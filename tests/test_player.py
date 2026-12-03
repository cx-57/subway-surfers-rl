"""Related regression tests, grouped by subsystem."""

import unittest
from agent.player import PlayerEstimator, PlayerLaneTracker
from agent.state import GameState
import cv2
import numpy as np
import tempfile
from pathlib import Path
from agent.player_vision import PlayerLocalizer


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

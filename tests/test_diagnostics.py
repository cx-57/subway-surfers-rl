"""Related regression tests, grouped by subsystem."""

import unittest
from agent.diagnostics import Geometry
from agent.state import Detection


def calibration(**extra):
    return dict(
        lane_rows=[[0.2, 0.4, 0.5, 0.6], [0.9, 0.15, 0.5, 0.85]],
        provenance="synthetic test fixture",
        valid_frames=["frame_001.jpg"],
        **extra
    )


class GeometryTests(unittest.TestCase):
    def test_exact_source_path_cannot_match_another_recording(self):
        config = calibration()
        config["source_frame"] = "/recording_a/frame_001.jpg"
        g = Geometry(config)
        self.assertFalse(g.validate_frame((100, 100), "/recording_b/frame_001.jpg")[0])

    def test_missing_and_invalid_calibration(self):
        self.assertFalse(Geometry().valid)
        self.assertFalse(Geometry({"lane_rows": [[0.2, 0.6, 0.5, 0.4]]}).valid)

    def test_depth_interpolation_and_scope(self):
        g = Geometry(calibration())
        self.assertTrue(g.valid)
        self.assertAlmostEqual(g.lane_centers(0.55)[0], 0.275)
        d = Detection(1, 0.9, (40, 20, 60, 80), 0)
        self.assertEqual(
            g.assign(d, (100, 100), "other.jpg", footprint=(0.5, 0.8)).status, "UNKNOWN"
        )
        self.assertEqual(
            g.assign(d, (100, 100), "frame_001.jpg", footprint=(0.5, 0.8)).candidates, (1,)
        )

    def test_train_rectangle_does_not_define_lane(self):
        g = Geometry(calibration())
        self.assertEqual(
            g.assign(Detection(0, 0.9, (-20, 0, 95, 90), 0), (100, 100), "frame_001.jpg").status,
            "UNKNOWN",
        )

    def test_new_obstacle_classes_produce_candidates_not_certified_lanes(self):
        geometry = Geometry(calibration())
        for class_id in (3, 4, 5):
            with self.subTest(class_id=class_id):
                lane = geometry.assign(
                    Detection(class_id, 0.9, (40, 30, 60, 80), 0),
                    (100, 100), "frame_001.jpg"
                )
                self.assertEqual(lane.candidates, (1,))
                self.assertEqual(lane.status, "UNKNOWN")
                self.assertIn("unverified", lane.reason)

    def test_barrier_proxy_is_explicitly_uncertain(self):
        g = Geometry(calibration())
        estimate = g.assign(Detection(1, 0.9, (40, 30, 60, 80), 0), (100, 100), "frame_001.jpg")
        self.assertEqual(estimate.status, "UNKNOWN")
        self.assertEqual(estimate.candidates, (1,))
        self.assertIn("provisional", estimate.reason)

    def test_boundary_ambiguous_and_clipped_unknown(self):
        g = Geometry(calibration())
        centers = g.lane_centers(0.8)
        d = Detection(1, 0.9, (0, 0, 30, 80), 0)
        self.assertEqual(
            g.assign(
                d, (100, 100), "frame_001.jpg", footprint=((centers[0] + centers[1]) / 2, 0.8)
            ).status,
            "AMBIGUOUS",
        )
        self.assertEqual(g.assign(d, (100, 100), "frame_001.jpg").status, "UNKNOWN")
        self.assertEqual(
            g.assign(d, (100, 100), "frame_001.jpg", footprint=(0.5, 0.99)).status, "UNKNOWN"
        )

    def test_aspect_ratio_change_rejected(self):
        g = Geometry(calibration(aspect_ratio=1))
        self.assertEqual(
            g.assign(
                Detection(1, 0.9, (0, 0, 20, 80), 0),
                (100, 200),
                "frame_001.jpg",
                footprint=(0.5, 0.8),
            ).status,
            "UNKNOWN",
        )

    def test_invalid_scope_and_margin_rejected_at_load(self):
        for extra in (
            {"valid_frames": "frame_001.jpg"},
            {"frame_range": [5, 1]},
            {"boundary_margin": float("nan")},
            {"boundary_margin": -0.1},
        ):
            config = calibration()
            config.update(extra)
            self.assertFalse(Geometry(config).valid)

    def test_reviewed_train_footprint_mapping(self):
        config = calibration()
        config["footprints"] = {
            "frame_001.jpg": [
                {"bbox": [-20, 0, 95, 90], "point": [0.5, 0.8], "provenance": "synthetic test only"}
            ]
        }
        result = Geometry(config).assign(
            Detection(0, 0.9, (-20, 0, 95, 90), 0), (100, 100), "frame_001.jpg"
        )
        self.assertEqual(result.status, "KNOWN")
        self.assertEqual(result.candidates, (1,))

    def test_validate_current_frame_and_provisional_calibration(self):
        g = Geometry(calibration())
        self.assertTrue(g.validate_frame((100, 100), "frame_001.jpg")[0])
        self.assertFalse(g.validate_frame((100, 100), "frame_002.jpg")[0])
        g = Geometry(calibration(provisional=True))
        result = g.assign(
            Detection(1, 0.9, (40, 20, 60, 80), 0),
            (100, 100),
            "frame_001.jpg",
            footprint=(0.5, 0.8),
        )
        self.assertEqual(result.status, "UNKNOWN")
        self.assertIn("provisional", result.reason.lower())
        self.assertNotIn("measured", g.reason.lower())

    def test_map_player_respects_animation_scope_and_clipping(self):
        g = Geometry(calibration())
        box = (45, 55, 55, 80)
        self.assertEqual(g.map_player(box, (100, 100), "frame_001.jpg", "RUNNING").candidates, (1,))
        self.assertEqual(g.map_player(box, (100, 100), "frame_001.jpg", "RUNNING").status, "KNOWN")
        for movement in ("UNKNOWN", "JUMPING", "ON_TRAIN", "ROLLING"):
            self.assertEqual(
                g.map_player(box, (100, 100), "frame_001.jpg", movement).status, "UNKNOWN"
            )
        self.assertEqual(g.map_player(box, (100, 100), "other.jpg", "RUNNING").status, "UNKNOWN")
        self.assertEqual(
            g.map_player((45, 55, 55, 100), (100, 100), "frame_001.jpg", "RUNNING").status,
            "UNKNOWN",
        )

    def test_player_mapping_uses_observed_lane_curves_not_image_thirds(self):
        config = calibration()
        config["lane_rows"] = [[0.2, 0.25, 0.4, 0.55], [0.9, 0.3, 0.5, 0.7]]
        g = Geometry(config)
        # Player centered in the image still belongs to lane 2 at shallow depth.
        self.assertEqual(
            g.map_player((50, 10, 60, 20), (100, 100), "frame_001.jpg", "RUNNING").candidates, (2,)
        )

    def test_upperbody_candidates_never_claim_known_ground_lane(self):
        g = Geometry(calibration())
        estimate = g.player_candidates((45, 50, 55, 60), (100, 100), "frame_001.jpg")
        self.assertEqual(estimate.candidates, (1,))
        self.assertEqual(estimate.status, "UNKNOWN")
        self.assertIn("upper-body", estimate.reason)
        self.assertIn("foot contact unknown", estimate.reason)
        self.assertEqual(
            g.player_candidates((45, 70, 55, 95), (100, 100), "frame_001.jpg").candidates, ()
        )
        self.assertEqual(
            g.player_candidates((45, 50, 55, 60), (100, 100), "other.jpg").candidates, ()
        )

    def test_upperbody_candidate_union_respects_whole_span_and_supported_depth(self):
        g = Geometry(calibration())
        estimate = g.player_candidates((20, 50, 55, 60), (100, 100), "frame_001.jpg")
        self.assertEqual(estimate.candidates, (0, 1))
        self.assertEqual(estimate.status, "AMBIGUOUS")
        self.assertEqual(
            g.player_candidates((-5, 50, 55, 60), (100, 100), "frame_001.jpg").candidates, ()
        )
        self.assertEqual(
            Geometry().player_candidates((45, 50, 55, 60), (100, 100), "frame_001.jpg").candidates,
            (),
        )

    def test_malformed_box_and_nonfinite_shape_preserve_unknown(self):
        g = Geometry(calibration())
        for box in ((1, 2, 3), (1, None, 3, 4)):
            result = g.assign(Detection(1, 0.9, box, 0), (100, 100), "frame_001.jpg")
            self.assertEqual(result.status, "UNKNOWN")
        self.assertFalse(g.validate_frame((float("nan"), 100), "frame_001.jpg")[0])
        self.assertIsNone(g.lane_centers(None))


import unittest
from agent.diagnostics import HazardEstimator
from agent.state import Track, LaneEstimate, PlayerState


def track(lane=1, **kwargs):
    return Track(
        1,
        1,
        (40, 20, 60, 80),
        0.9,
        0,
        1,
        history=[(0, (40, 20, 60, 70)), (1, (40, 20, 60, 80))],
        lane=LaneEstimate((lane,), "KNOWN", depth=0.8),
        velocity_y=10,
        **kwargs
    )


class HazardTests(unittest.TestCase):
    def test_approaching_unknown_seconds(self):
        h = HazardEstimator().estimate(
            [track()], PlayerState(1, "RUNNING", timestamp=1), (100, 100), 0, True
        )[0]
        self.assertEqual(h.status, "THREAT")
        self.assertIsNone(h.ttc)
        self.assertEqual(h.feasible_actions, [])
        self.assertEqual(h.urgency, "HIGH")

    def test_neighbor_clear(self):
        self.assertEqual(
            HazardEstimator()
            .estimate([track(0)], PlayerState(1, "RUNNING"), (100, 100), 0, True)[0]
            .status,
            "CLEAR",
        )

    def test_unknown_stale_or_missed(self):
        e = HazardEstimator()
        for player, age, valid, t in [
            (PlayerState(), 0, True, track()),
            (PlayerState(1, "RUNNING"), 2, True, track()),
            (PlayerState(1, "RUNNING"), 0, False, track()),
            (PlayerState(1, "RUNNING"), 0, True, track(missed=True)),
        ]:
            self.assertEqual(e.estimate([t], player, (100, 100), age, valid)[0].status, "UNKNOWN")

    def test_noisy_motion_does_not_create_ttc(self):
        t = track()
        t.history = [(0, (0, 0, 20, 70)), (0.5, (0, 0, 20, 85)), (1, (0, 0, 20, 80))]
        h = HazardEstimator().estimate([t], PlayerState(1, "RUNNING"), (100, 100), 0, True)[0]
        self.assertIsNone(h.ttc)
        self.assertIn("unstable", h.reason)

    def test_vertical_player_states_and_static_depth_unknown_urgency(self):
        for movement in ("JUMPING", "ROLLING", "ON_TRAIN"):
            h = HazardEstimator().estimate(
                [track()], PlayerState(1, movement), (100, 100), 0, True
            )[0]
            self.assertEqual(h.status, "UNKNOWN")
        t = track()
        t.history = []
        t.velocity_y = None
        h = HazardEstimator().estimate([t], PlayerState(1, "RUNNING"), (100, 100), 0, True)[0]
        self.assertEqual(h.urgency, "UNKNOWN")

    def test_invalid_freshness_parameter_rejected(self):
        for value in (float("nan"), float("inf"), -1):
            with self.assertRaises(ValueError):
                HazardEstimator({"max_observation_age": value})

    def test_inconsistent_velocity_and_receding_history_unknown_urgency(self):
        t = track()
        t.history = [(0, (0, 0, 20, 85)), (1, (0, 0, 20, 80))]
        h = HazardEstimator().estimate([t], PlayerState(1, "RUNNING"), (100, 100), 0, True)[0]
        self.assertEqual(h.urgency, "UNKNOWN")


import unittest
from agent.diagnostics import ShadowPolicy
from agent.state import GameState, PlayerState, Hazard, Track, LaneEstimate


def state():
    t = Track(1, 1, (40, 20, 60, 80), 0.9, 0, 1, lane=LaneEstimate((1,), "KNOWN"))
    return GameState(
        1,
        (100, 100),
        player=PlayerState(1, "RUNNING", timestamp=1, transitioning=False),
        tracks=[t],
        hazards=[
            Hazard(1, "THREAT", "HIGH", 0.6, "test calibrated deadline", ["JUMP", "LEFT", "RIGHT"])
        ],
        available_actions=["JUMP", "LEFT", "RIGHT"],
        calibration_valid=True,
        valid=True,
    )


class PolicyTests(unittest.TestCase):
    def test_unknown_player_and_unknown_deadline(self):
        s = state()
        s.player = PlayerState()
        self.assertEqual(ShadowPolicy().recommend(s).action, "UNKNOWN")
        s = state()
        s.hazards[0].ttc = None
        self.assertEqual(ShadowPolicy().recommend(s).action, "UNKNOWN")

    def test_action_and_dedup(self):
        p = ShadowPolicy(
            {"provisional_action_durations": {"JUMP": 0.3}, "provisional_action_window": 0.8}
        )
        first = p.recommend(state())
        second = p.recommend(state())
        self.assertEqual(first.action, "JUMP")
        self.assertTrue(first.actionable)
        self.assertTrue(second.repeated)
        self.assertFalse(second.actionable)

    def test_no_early_jump_or_insufficient_reaction(self):
        p = ShadowPolicy({"provisional_action_durations": {"JUMP": 0.3}})
        for deadline in (0.1, 5):
            s = state()
            s.hazards[0].ttc = deadline
            self.assertEqual(p.recommend(s).action, "UNKNOWN")

    def test_unknown_neighbor_and_conflicting_hazards(self):
        s = state()
        s.tracks.append(Track(2, 0, (0, 0, 100, 100), 0.8, 0, 1))
        s.hazards.append(Hazard(2))
        p = ShadowPolicy({"provisional_action_durations": {"LEFT": 0.2, "RIGHT": 0.2}})
        self.assertEqual(p.recommend(s).action, "UNKNOWN")
        s = state()
        s.hazards.append(Hazard(2, "THREAT", "HIGH", 0.6, "test", ["ROLL"]))
        self.assertEqual(
            ShadowPolicy({"provisional_action_durations": {"JUMP": 0.3}}).recommend(s).action,
            "UNKNOWN",
        )

    def test_inconsistent_or_stale_player_cannot_drive_suggestion(self):
        p = ShadowPolicy({"provisional_action_durations": {"JUMP": 0.3}})
        s = state()
        s.tracks[0].lane.status = "UNKNOWN"
        self.assertEqual(p.recommend(s).action, "UNKNOWN")
        s = state()
        s.player.timestamp = 0
        self.assertEqual(p.recommend(s).action, "UNKNOWN")

    def test_adjacent_lane_needs_explicit_visibility(self):
        s = state()
        s.available_actions = ["LEFT"]
        s.hazards[0].feasible_actions = ["LEFT"]
        p = ShadowPolicy({"provisional_action_durations": {"LEFT": 0.2}})
        self.assertEqual(p.recommend(s).action, "UNKNOWN")
        s.lane_visibility = [True, None, None]
        self.assertEqual(p.recommend(s).action, "LEFT")

    def test_nonfinite_parameters_rejected(self):
        for config in (
            {"provisional_action_durations": {"JUMP": float("nan")}},
            {"max_observation_age": float("inf")},
            {"provisional_action_window": -1},
        ):
            with self.assertRaises(ValueError):
                ShadowPolicy(config)


import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from agent.state import GameState, Track, LaneEstimate, Hazard
from agent.visualization import render, toggle_key
from scripts.calibrate_lanes import calibration_config, collect_points


class VisualizationTests(unittest.TestCase):
    def test_distant_tracks_are_visible_before_becoming_nearby(self):
        image = np.zeros((100, 100, 3), np.uint8)
        state = GameState(
            0.0,
            (100, 100),
            tracks=[Track(1, 1, (20, 20, 40, 40), 0.9, 0.0, 0.0)],
            nearby_track_ids=[],
        )
        drawn = render(
            image, state, toggles=dict(status=False, player=False, lanes=False, hazards=False)
        )
        self.assertTrue(np.any(drawn != image))
        self.assertEqual(state.nearby_track_ids, [])
        self.assertEqual(state.hazards, [])
        # Crossing the proximity threshold changes the annotation, not visibility.
        state.nearby_track_ids = [1]
        nearby = render(
            image, state, toggles=dict(status=False, player=False, lanes=False, hazards=False)
        )
        self.assertTrue(np.any(nearby != image))
        self.assertTrue(np.any(nearby != drawn))

    def setUp(self):
        self.image = np.full((300, 517, 3), 60, dtype=np.uint8)
        self.state = GameState(1.25, (300, 517), calibration_valid=True)
        self.state.tracks = [
            Track(4, 1, (150, 130, 230, 205), 0.8, 1, 1.25, lane=LaneEstimate((1,), "KNOWN"))
        ]
        self.state.hazards = [Hazard(4, "UNKNOWN")]

    def test_preserves_source_and_dimensions(self):
        before = self.image.copy()
        result = render(
            self.image, self.state, {"lane_rows": [[0.2, 0.4, 0.5, 0.6], [0.9, 0.2, 0.5, 0.8]]}
        )
        self.assertEqual(result.shape, self.image.shape)
        self.assertFalse(np.shares_memory(result, self.image))
        np.testing.assert_array_equal(self.image, before)
        self.assertTrue(np.any(result != before))

    def test_all_overlays_disabled_is_exact_copy(self):
        result = render(
            self.image,
            self.state,
            toggles=dict.fromkeys(["boxes", "lanes", "player", "hazards", "status"], False),
        )
        np.testing.assert_array_equal(result, self.image)

    def test_each_toggle_has_visible_effect(self):
        config = {"lane_rows": [[0.2, 0.4, 0.5, 0.6], [0.9, 0.2, 0.5, 0.8]]}
        for category in ["boxes", "lanes", "player", "hazards", "status"]:
            with self.subTest(category=category):
                switches = dict.fromkeys(["boxes", "lanes", "player", "hazards", "status"], False)
                switches[category] = True
                self.assertTrue(
                    np.any(render(self.image, self.state, config, switches) != self.image)
                )
        switches = {}
        self.assertTrue(toggle_key(switches, ord("b")))
        self.assertFalse(switches["boxes"])
        self.assertFalse(toggle_key(switches, ord("x")))

    def test_missing_unknown_and_small_image(self):
        self.state.tracks[0].missed = True
        result = render(self.image, self.state)
        self.assertEqual(result.shape, self.image.shape)
        self.assertEqual(render(np.zeros((8, 13, 3), np.uint8), self.state).shape, (8, 13, 3))

    def test_clicks_normalized_and_source_hash_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "frame_001.png"
            source.write_bytes(b"original bytes")
            points = [(40, 20), (50, 20), (60, 20), (20, 90), (50, 90), (80, 90)]
            config = calibration_config(source, (100, 100, 3), points)
            self.assertEqual(config["lane_rows"], [[0.2, 0.4, 0.5, 0.6], [0.9, 0.2, 0.5, 0.8]])
            self.assertEqual(config["valid_frames"], ["frame_001.png"])
            self.assertEqual(len(config["provenance"]["image_sha256"]), 64)
            ranged = calibration_config(source, (100, 100, 3), points, "session", 1, 20)
            self.assertIn("PROVISIONAL", ranged["provenance"]["scope"])
            self.assertNotIn("valid_frames", ranged)
            from agent.diagnostics import Geometry

            geometry = Geometry(ranged)
            self.assertTrue(geometry.valid)
            self.assertIsNone(geometry._scope_reason((100, 100), "session/frame_010.png"))
            self.assertEqual(source.read_bytes(), b"original bytes")
            with self.assertRaises(ValueError):
                calibration_config(source, (100, 100, 3), points, first_frame=1)
            with self.assertRaises(ValueError):
                calibration_config(source, (100, 100, 3), points[:3])

    @patch("scripts.calibrate_lanes.cv2.destroyWindow")
    @patch("scripts.calibrate_lanes.cv2.waitKey", return_value=27)
    @patch("scripts.calibrate_lanes.cv2.imshow")
    @patch("scripts.calibrate_lanes.cv2.setMouseCallback")
    @patch("scripts.calibrate_lanes.cv2.namedWindow")
    def test_gui_cancel_creates_no_coordinates(self, *mocks):
        self.assertIsNone(collect_points(self.image))

"""Live recommendations use current screen observations, without calibration."""

import unittest
from time import monotonic
from unittest.mock import Mock

import numpy as np

from agent.capture import Frame
from agent.state import GameState, PlayerState, Track
from agent.live_inference import LiveEngine, recommend
from agent.visualization import render_live


class LiveInferenceTests(unittest.TestCase):
    def state(self, class_id=1, box=(43, 50, 57, 75)):
        return GameState(
            1.0, (100, 100),
            player=PlayerState(estimated_lane=1, bbox=(46, 75, 54, 95)),
            tracks=[Track(1, class_id, box, 0.9, 0.0, 1.0)],
            nearby_track_ids=[1],
        )

    def test_ground_barrier_only_recommends_jump_without_calibration(self):
        state = self.state()
        self.assertFalse(state.calibration_valid)
        self.assertEqual(recommend(state).action, "JUMP")

    def test_approaching_center_barrier_can_warn_before_nearby_cutoff(self):
        state = GameState(
            1.0, (823, 1427),
            player=PlayerState(estimated_lane=1, bbox_kind="fullbody",
                               bbox=(671, 523, 739, 637)),
            tracks=[Track(17, 1, (639, 301, 743, 378), 0.96, 0, 1, velocity_y=154)],
            nearby_track_ids=[],
        )
        self.assertEqual(recommend(state).action, "JUMP")
        state.tracks[0].velocity_y = 40
        self.assertEqual(recommend(state).action, "NO_OP")
        state.tracks[0].velocity_y = 154
        state.tracks[0].bbox = (500, 301, 604, 378)
        self.assertEqual(recommend(state).action, "NO_OP")

    def test_other_lane_ground_barrier_does_not_trigger_jump(self):
        self.assertEqual(recommend(self.state(box=(65, 50, 79, 75))).action, "NO_OP")

    def test_overhead_roll_and_ramp_continue(self):
        self.assertEqual(recommend(self.state(2)).action, "ROLL")
        self.assertEqual(recommend(self.state(6)).action, "NO_OP")

    def test_uncertain_obstacle_in_other_lanes_does_not_block_a_jump(self):
        state = self.state(box=(65, 50, 79, 75))
        state.player.estimated_lane = 2
        state.tracks.append(Track(2, 0, (34, 50, 49, 75), 0.9, 0, 1))
        state.nearby_track_ids.append(2)
        self.assertEqual(recommend(state).action, "JUMP")

    def test_blocking_train_avoids_occupied_adjacent_lane(self):
        state = self.state(0)
        state.tracks.append(Track(2, 5, (21, 50, 35, 75), 0.9, 0, 1))
        state.nearby_track_ids.append(2)
        self.assertEqual(recommend(state).action, "RIGHT")

    def test_poki_train_in_runner_path_with_camera_offset(self):
        state = GameState(
            1.0, (822, 1428),
            player=PlayerState(
                estimated_lane=2, bbox_kind="fullbody", bbox=(740, 613, 809, 719),
            ),
            tracks=[
                Track(21, 6, (287, 322, 659, 822), 0.9, 0, 1),
                Track(24, 0, (646, 276, 831, 674), 0.83, 0, 1, velocity_y=344),
            ],
            nearby_track_ids=[21, 24],
        )
        self.assertEqual(recommend(state).action, "LEFT")
        state.tracks[1].velocity_y = 0
        self.assertEqual(recommend(state).action, "NO_OP")
        state.tracks[1].velocity_y = 344
        state.tracks[1].bbox = (570, 276, 755, 674)
        self.assertEqual(recommend(state).action, "NO_OP")
        state.tracks[1].bbox = (646, 276, 831, 715)
        self.assertEqual(recommend(state).action, "NO_OP")

    def test_poki_overhead_barrier_aligns_with_runner_in_ambiguous_columns(self):
        state = GameState(
            1.0, (793, 1365),
            player=PlayerState(
                estimated_lane=2, bbox_kind="fullbody", bbox=(741, 513, 802, 628),
            ),
            tracks=[Track(26, 2, (656, 171, 848, 445), 0.98, 0, 1, velocity_y=225)],
            nearby_track_ids=[26],
        )
        self.assertEqual(recommend(state).action, "ROLL")
        state.tracks[0].velocity_y = 0
        self.assertEqual(recommend(state).action, "UNKNOWN")

    def test_blocking_train_only_allows_inward_moves_at_the_edges(self):
        for lane, box, action in (
            (0, (21, 50, 35, 75), "RIGHT"),
            (2, (65, 50, 79, 75), "LEFT"),
        ):
            with self.subTest(lane=lane):
                state = self.state(0, box)
                state.player.estimated_lane = lane
                self.assertEqual(recommend(state).action, action)

    def test_missing_low_confidence_and_distant_boxes_are_ignored(self):
        state = self.state()
        state.tracks[0].missed = True
        self.assertEqual(recommend(state).action, "NO_OP")
        state.tracks[0].missed = False
        state.tracks[0].confidence = 0.4
        self.assertEqual(recommend(state).action, "NO_OP")
        state.tracks[0].confidence = 0.9
        state.nearby_track_ids = []
        self.assertEqual(recommend(state).action, "NO_OP")

    def test_stale_or_unlocalized_player_does_not_get_action(self):
        state = self.state()
        state.observation_age = 1.0
        self.assertEqual(recommend(state).action, "UNKNOWN")
        state.observation_age = 0
        state.player.bbox = None
        self.assertEqual(recommend(state).action, "UNKNOWN")

    def test_live_engine_does_not_construct_geometry(self):
        detector = Mock(last_timings={})
        detector.detect.return_value = []
        engine = LiveEngine(detector)
        engine.player.update = Mock(return_value=self.state().player)
        state = engine.process(Frame(np.zeros((100, 100, 3), np.uint8), 1, monotonic()))
        self.assertIsNone(engine.geometry)
        self.assertEqual(state.recommendation.action, "NO_OP")

    def test_missing_gameplay_hud_suppresses_cutscene_recommendation(self):
        detector = Mock(last_timings={})
        hud = Mock()
        hud.update.return_value = (False, 0.3)
        engine = LiveEngine(detector, gameplay_hud=hud)
        state = engine.process(Frame(np.zeros((100, 100, 3), np.uint8), 1, monotonic()))
        self.assertEqual(state.recommendation.action, "UNKNOWN")
        self.assertFalse(state.valid)
        detector.detect.assert_not_called()
        hud.update.return_value = (True, 0.99)
        detector.detect.return_value = []
        engine.player.update = Mock(return_value=self.state().player)
        state = engine.process(Frame(np.zeros((100, 100, 3), np.uint8), 2, monotonic()))
        self.assertTrue(state.valid)
        self.assertEqual(state.recommendation.action, "NO_OP")

    def test_clean_overlay_drops_missing_boxes_and_preserves_original(self):
        state = self.state()
        state.tracks[0].missed = True
        state.player.bbox = None
        image = np.zeros((100, 100, 3), np.uint8)
        drawn = render_live(image, state, toggles={"status": False, "player": False})
        np.testing.assert_array_equal(drawn, image)
        self.assertFalse(np.shares_memory(drawn, image))

"""Related regression tests, grouped by subsystem."""

import unittest
import numpy as np
from agent.state import GameState, Track, LaneEstimate, Hazard, PlayerState, OBSERVATION_FIELDS, OBSERVATION_SCHEMA_VERSION


class StateTests(unittest.TestCase):
    def test_provisional_screen_lane_is_separately_masked(self):
        state = GameState(1, (600, 1000), player=PlayerState(estimated_lane=2))
        fields = dict(zip(OBSERVATION_FIELDS, state.to_vector()))
        self.assertEqual(fields["player.lane_known"], 0)
        self.assertEqual(fields["player.right"], 0)
        self.assertEqual(fields["player.screen_right"], 1)
        self.assertEqual(fields["player.screen_lane_available"], 1)
        state.player.estimated_lane = None
        fields = dict(zip(OBSERVATION_FIELDS, state.to_vector()))
        self.assertEqual(fields["player.screen_right"], 0)
        self.assertEqual(fields["player.screen_lane_available"], 0)

    def test_unknown_visibility_differs_from_known_occlusion(self):
        state = GameState(0.0, (100, 100), lane_visibility=[None, False, True])
        values = dict(zip(OBSERVATION_FIELDS, state.to_vector()))
        self.assertEqual(values["lane0.visibility_known"], 0)
        self.assertEqual(values["lane1.visibility_known"], 1)
        self.assertEqual(values["lane1.visible"], 0)
        self.assertEqual(values["lane2.visible"], 1)

    def test_invalid_depth_and_negative_age_are_not_marked_known_or_fresh(self):
        t = Track(1, 1, (0, 0, 10, 10), 0.8, 0.0, 1.0, lane=LaneEstimate((0,), "KNOWN", depth=2.0))
        state = GameState(1.0, (100, 100), tracks=[t], observation_age=-1)
        values = dict(zip(OBSERVATION_FIELDS, state.to_vector()))
        self.assertEqual(values["fresh"], 0)
        self.assertEqual(values["lane0.slot0.depth_known"], 0)

    def test_all_six_classes_have_distinct_observation_flags(self):
        self.assertEqual(OBSERVATION_SCHEMA_VERSION, 3)
        self.assertEqual(len(OBSERVATION_FIELDS), 141)
        names = ("train", "ground", "overhead", "bush", "small_obstacle", "pillar")
        for class_id, expected in enumerate(names):
            with self.subTest(class_id=class_id):
                track = Track(1, class_id, (0, 0, 10, 10), 0.8, 0, 1,
                              lane=LaneEstimate((1,), "KNOWN", depth=0.8))
                values = dict(zip(
                    OBSERVATION_FIELDS,
                    GameState(1, (100, 100), tracks=[track]).to_vector()
                ))
                for name in names:
                    self.assertEqual(values["lane1.slot0." + name], float(name == expected))

    def test_unlocated_new_class_remains_visible_without_inventing_a_lane(self):
        track = Track(7, 3, (10, 20, 30, 40), 0.9, 0, 1)
        state = GameState(1, (100, 100), tracks=[track])
        values = dict(zip(OBSERVATION_FIELDS, state.to_vector()))
        self.assertGreater(values["unlocated.bush"], 0.0)
        self.assertEqual(values["lane0.slot0.present"], 0.0)
        self.assertEqual(values["lane1.slot0.present"], 0.0)

    def test_empty_vector_is_finite_fixed_size_and_unknown_is_masked(self):
        state = GameState(0.0, (793, 1284))
        vector = state.to_vector()
        self.assertEqual(vector.shape, (len(OBSERVATION_FIELDS),))
        self.assertTrue(np.isfinite(vector).all())
        fields = dict(zip(OBSERVATION_FIELDS, vector))
        self.assertEqual(fields["player.lane_known"], 0)
        self.assertEqual(fields["lane0.slot0.present"], 0)
        self.assertEqual(fields["lane0.slot0.ttc_known"], 0)

    def test_unknown_ttc_differs_from_immediate_collision_and_missing_track(self):
        t = Track(1, 1, (0, 0, 10, 10), 0.8, 0.0, 1.0, lane=LaneEstimate((0,), "KNOWN", depth=0.8))
        state = GameState(1.0, (100, 100), tracks=[t], hazards=[Hazard(1)])
        a = dict(zip(OBSERVATION_FIELDS, state.to_vector()))
        self.assertEqual(a["lane0.slot0.present"], 1)
        self.assertEqual(a["lane0.slot0.observed"], 1)
        self.assertEqual(a["lane0.slot0.ttc_known"], 0)
        state.hazards[0].ttc = 0.0
        t.missed = True
        b = dict(zip(OBSERVATION_FIELDS, state.to_vector()))
        self.assertEqual(b["lane0.slot0.ttc_known"], 1)
        self.assertEqual(b["lane0.slot0.ttc"], 0)
        self.assertEqual(b["lane0.slot0.observed"], 0)

    def test_vector_order_is_independent_of_input_list_order(self):
        a = Track(2, 0, (0, 0, 10, 10), 0.9, 0.0, 1.0, lane=LaneEstimate((1,), "KNOWN", depth=0.4))
        b = Track(1, 2, (0, 0, 10, 10), 0.7, 0.0, 1.0, lane=LaneEstimate((1,), "KNOWN", depth=0.8))
        state = GameState(1.0, (100, 100), tracks=[a, b])
        first = state.to_vector()
        state.tracks.reverse()
        np.testing.assert_array_equal(first, state.to_vector())
        values = dict(zip(OBSERVATION_FIELDS, first))
        self.assertEqual(values["lane1.slot0.overhead"], 1)

    def test_unknown_lane_is_not_encoded_as_empty_scene(self):
        state = GameState(1.0, (100, 100), tracks=[Track(1, 0, (0, 0, 10, 10), 0.8, 0.0, 1.0)])
        values = dict(zip(OBSERVATION_FIELDS, state.to_vector()))
        self.assertGreater(values["unknown_lane_tracks"], 0)
        self.assertEqual(values["lane0.slot0.present"], 0)


import unittest
import numpy as np
from agent.state import GameState, LaneEstimate, PlayerState, Track
from agent.rl.observation import FIELDS, GLOBAL_FIELDS, SLOT_FIELDS, ObservationEncoder


def state(timestamp, box=(40, 55, 60, 85)):
    return GameState(timestamp, (100, 100), player=PlayerState(bbox=box),
                     observation_age=0.01, timestamp_quality="monotonic")


class ObservationTests(unittest.TestCase):
    def test_rl_v3_has_versioned_fixed_lane_slots(self):
        from agent.rl.observation import VERSION, schema
        self.assertEqual(VERSION, 3)
        self.assertEqual(len(FIELDS), 244)
        self.assertEqual(schema()["shape"], [len(FIELDS)])
        self.assertEqual(len(SLOT_FIELDS), 26)
        self.assertEqual(FIELDS[len(GLOBAL_FIELDS)], "lane0.slot0.present")
        self.assertEqual(FIELDS[-1], "unknown.slot1.candidate_right")

    def test_ramp_and_blocking_train_remain_distinct(self):
        for class_id, label in ((0, "blocking_train"), (6, "ramp_train")):
            with self.subTest(label=label):
                sample = state(1)
                sample.tracks = [Track(1, class_id, (10, 20, 30, 70), .9, 0, 1,
                                       lane=LaneEstimate((0,), "ESTIMATED"))]
                vector = ObservationEncoder().encode(sample)
                prefix = "lane0.slot0."
                self.assertEqual(vector[FIELDS.index(prefix + label)], 1)
                other = "ramp_train" if class_id == 0 else "blocking_train"
                self.assertEqual(vector[FIELDS.index(prefix + other)], 0)
                self.assertEqual(vector[FIELDS.index(prefix + "lane_provisional")], 1)

    def test_missing_player_preserves_provisional_obstacle_geometry_and_velocity(self):
        sample = state(1, box=None)
        sample.tracks = [Track(1, 2, (10, 20, 30, 60), .8, 0, 1, velocity_y=20)]
        vector = ObservationEncoder().encode(sample)
        self.assertEqual(vector.shape, (len(FIELDS),))
        self.assertEqual(vector.dtype, np.float32)
        self.assertTrue(np.isfinite(vector).all())
        self.assertEqual(vector[FIELDS.index("player_present")], 0)
        self.assertEqual(vector[FIELDS.index("player_lane_valid")], 0)
        self.assertAlmostEqual(vector[FIELDS.index("lane0.slot0.x_center")], .2)
        self.assertAlmostEqual(vector[FIELDS.index("lane0.slot0.approach_velocity")], .2)
        self.assertEqual(vector[FIELDS.index("lane0.slot0.velocity_known")], 1)
        self.assertEqual(vector[FIELDS.index("lane0.slot0.relative_player_known")], 0)
        self.assertEqual(vector[FIELDS.index("lane0.slot0.lane_provisional")], 1)

    def test_ambiguous_lane_uses_unknown_slot_and_keeps_candidates(self):
        sample = state(1)
        sample.tracks = [Track(1, 0, (30, 20, 50, 70), .9, 0, 1,
                               lane=LaneEstimate((0, 1), "ESTIMATED"))]
        vector = ObservationEncoder().encode(sample)
        self.assertEqual(vector[FIELDS.index("unknown.slot0.present")], 1)
        self.assertEqual(vector[FIELDS.index("unknown.slot0.candidate_left")], 1)
        self.assertEqual(vector[FIELDS.index("unknown.slot0.candidate_center")], 1)
        self.assertEqual(vector[FIELDS.index("lane0.slot0.present")], 0)
        self.assertEqual(vector[FIELDS.index("lane1.slot0.present")], 0)

    def test_slots_are_deterministic_with_overflow(self):
        tracks = []
        for ident, bottom in ((1, 60), (2, 90), (3, 80), (4, 70)):
            tracks.append(Track(ident, 0, (10, 10, 30, bottom), .9, 0, 1,
                                lane=LaneEstimate((0,), "KNOWN")))
        sample = state(1)
        sample.tracks = tracks
        first = ObservationEncoder().encode(sample)
        self.assertAlmostEqual(first[FIELDS.index("lane0.slot0.bottom")], .9)
        self.assertAlmostEqual(first[FIELDS.index("lane0.slot1.bottom")], .8)
        self.assertAlmostEqual(first[FIELDS.index("lane0_overflow")], .2)
        sample.tracks = list(reversed(tracks))
        second = ObservationEncoder().encode(sample)
        np.testing.assert_array_equal(first, second)
        self.assertTrue((np.abs(first) <= 1).all())

    def test_player_pose_action_velocity_and_episode_reset(self):
        encoder = ObservationEncoder()
        first = state(1)
        first.player.estimated_lane = 2
        first.player.movement = "UNKNOWN"
        first.player.transitioning = True
        observation = encoder.encode(first)
        self.assertEqual(observation[FIELDS.index("player_right")], 1)
        self.assertEqual(observation[FIELDS.index("player_lane_provisional")], 1)
        self.assertEqual(observation[FIELDS.index("player_movement_known")], 0)
        self.assertEqual(observation[FIELDS.index("player_transitioning")], 1)
        second = state(1.2, box=(42, 55, 62, 85))
        second.player.movement = "JUMPING"
        observation = encoder.encode(second, previous_action=2)
        self.assertAlmostEqual(observation[FIELDS.index("player_vx")], .1)
        self.assertEqual(observation[FIELDS.index("previous_right")], 1)
        self.assertEqual(observation[FIELDS.index("player_jumping")], 1)
        self.assertEqual(observation[FIELDS.index("player_velocity_known")], 1)
        with self.assertRaises(ValueError):
            encoder.encode(second)
        encoder.reset()
        observation = encoder.encode(state(.1))
        self.assertEqual(observation[FIELDS.index("player_velocity_known")], 0)
        self.assertEqual(observation[FIELDS.index("dt")], 0)

    def test_stale_and_ambiguous_tracks_never_claim_current_velocity(self):
        sample = state(2)
        sample.tracks = [Track(1, 0, (10, 20, 30, 70), .9, 0, 1.8,
                               missed=True, velocity_y=20)]
        vector = ObservationEncoder().encode(sample)
        self.assertEqual(vector[FIELDS.index("unknown.slot0.present")], 1)
        self.assertEqual(vector[FIELDS.index("unknown.slot0.lane_provisional")], 0)
        self.assertEqual(vector[FIELDS.index("unknown.slot0.velocity_known")], 0)
        self.assertEqual(vector[FIELDS.index("unknown.slot0.relative_player_known")], 0)
        sample.tracks[0].missed = False
        sample.tracks[0].association_ambiguous = True
        vector = ObservationEncoder().encode(sample)
        self.assertEqual(vector[FIELDS.index("unknown.slot0.velocity_known")], 0)

    def test_invalid_player_box_does_not_create_relative_measurements(self):
        sample = state(1, box=(float("nan"), 55, 60, 85))
        sample.player.estimated_lane = 2
        sample.tracks = [Track(1, 0, (10, 20, 30, 70), .9, 0, 1)]
        vector = ObservationEncoder().encode(sample)
        self.assertEqual(vector[FIELDS.index("player_present")], 0)
        self.assertEqual(vector[FIELDS.index("player_lane_valid")], 0)
        self.assertEqual(vector[FIELDS.index("lane0.slot0.relative_player_known")], 0)

    def test_velocity_resets_after_gap_or_box_kind_change(self):
        encoder = ObservationEncoder()
        sample = state(1)
        sample.player.bbox_kind = "upperbody"
        encoder.encode(sample)
        sample = state(1.2)
        sample.player.bbox_kind = "fullbody"
        vector = encoder.encode(sample)
        self.assertEqual(vector[FIELDS.index("player_velocity_known")], 0)
        sample.timestamp = 3
        vector = encoder.encode(sample)
        self.assertEqual(vector[FIELDS.index("player_velocity_known")], 0)

    def test_bad_obstacle_timestamp_and_box_fail_without_updating_history(self):
        encoder = ObservationEncoder()
        sample = state(1)
        encoder.encode(sample)
        sample = state(1.2)
        sample.tracks = [Track(1, 0, (10, 20, 30, 70), .9, 0, 2)]
        with self.assertRaisesRegex(ValueError, "timestamp"):
            encoder.encode(sample)
        sample.tracks[0].last_seen = 1.2
        sample.tracks[0].bbox = (10, 20, 5, 70)
        with self.assertRaisesRegex(ValueError, "bounding box"):
            encoder.encode(sample)
        sample.tracks = []
        vector = encoder.encode(sample, previous_action=np.int64(3))
        self.assertAlmostEqual(vector[FIELDS.index("dt")], .2)
        self.assertEqual(vector[FIELDS.index("previous_jump")], 1)

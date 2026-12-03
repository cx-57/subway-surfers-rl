"""Related regression tests, grouped by subsystem."""

import json
from pathlib import Path
import tempfile
import time
import unittest
import cv2
import numpy as np
from agent.capture import Frame, ReplaySource
from agent.state import Detection, PlayerState, GameState, Track, LaneEstimate
from agent.pipeline import (
    Engine, StateLog, LiveEngine, screen_lane_candidates, recommend, obstacle_lanes,
)
from time import monotonic
from unittest.mock import Mock
from agent.rl.observation import ObservationEncoder, FIELDS
from agent.visualization import render_live
from copy import deepcopy
from agent.offline import restore_state


class ExampleDetector:
    last_timings = {"preprocess_ms": 0.0, "inference_ms": 0.0, "postprocess_ms": 0.0}
    device = "cpu"

    def detect(self, image, timestamp):
        return [Detection(1, 0.8, (20, 20, 40, 40), timestamp)]


class PipelineTests(unittest.TestCase):
    def test_uncertain_distant_occupancy_does_not_advertise_safe_no_op(self):
        class Detector(ExampleDetector):
            def detect(self, image, timestamp):
                return [Detection(0, 0.9, (40, 10, 60, 30), timestamp)]

        config = dict(
            lane_rows=[[0.2, 0.4, 0.5, 0.6], [0.9, 0.15, 0.5, 0.85]],
            provenance="synthetic test",
            valid_frames=["f.jpg"],
            player_observations={
                "f.jpg": dict(
                    lane=1, movement="RUNNING", transitioning=False, provenance="synthetic test"
                )
            },
        )
        engine = Engine(detector=Detector(), calibration=config)
        state = engine.process(
            Frame(np.zeros((100, 100, 3), np.uint8), 1.0, time.monotonic(), frame_id="f.jpg")
        )
        self.assertEqual(state.recommendation.action, "UNKNOWN")
        self.assertNotIn("NO_OP", state.available_actions)

    def test_invalid_switch_and_capture_clock_are_rejected(self):
        for name in ("distance_filter", "automatic_geometry", "visual_player"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Engine(detector=ExampleDetector(), settings={name: "false"})
        engine = Engine(detector=ExampleDetector())
        with self.assertRaises(ValueError):
            engine.process(Frame(np.zeros((60, 100, 3), np.uint8), 1.0, float("nan")))

    def test_distance_gate_limits_hazards_but_preserves_lookahead_tracks(self):
        class Detector(ExampleDetector):
            def detect(self, image, timestamp):
                return [
                    Detection(1, 0.9, (40, 60, 60, 90), timestamp),
                    Detection(1, 0.9, (45, 10, 55, 20), timestamp),
                ]

        state = Engine(detector=Detector()).process(
            Frame(np.zeros((100, 100, 3), np.uint8), 1.0, time.monotonic())
        )
        self.assertEqual(len(state.tracks), 2)
        self.assertEqual(state.nearby_track_ids, [state.tracks[0].id])
        hazard_ids = []
        for hazard in state.hazards:
            hazard_ids.append(hazard.track_id)
        self.assertEqual(hazard_ids, state.nearby_track_ids)

    def test_missed_track_remains_in_history_but_not_nearby(self):
        class Detector(ExampleDetector):
            def detect(self, image, timestamp):
                return [Detection(1, 0.9, (40, 60, 60, 90), timestamp)] if timestamp == 1.0 else []

        engine = Engine(detector=Detector(), settings={"visual_player": False})
        image = np.zeros((100, 100, 3), np.uint8)
        first = engine.process(Frame(image, 1.0, time.monotonic()))
        second = engine.process(Frame(image, 1.1, time.monotonic()))
        self.assertEqual(first.nearby_track_ids, [first.tracks[0].id])
        self.assertEqual(second.tracks[0].id, first.tracks[0].id)
        self.assertTrue(second.tracks[0].missed)
        self.assertEqual(second.nearby_track_ids, [])
        self.assertEqual(second.hazards, [])

    def test_freshness_limit_is_shared_with_hazards_and_policy(self):
        engine = Engine(detector=ExampleDetector(), settings={"max_observation_age": 1.0})
        self.assertEqual(engine.hazards.max_age, 1.0)
        self.assertEqual(engine.policy.max_age, 1.0)

    def test_unknown_player_prevents_action_and_log_contains_vector(self):
        engine = Engine(detector=ExampleDetector())
        frame = Frame(
            np.zeros((60, 100, 3), np.uint8), 1.0, time.monotonic(), frame_id="frame_000001.jpg"
        )
        state = engine.process(frame)
        self.assertEqual(state.recommendation.action, "UNKNOWN")
        self.assertIsNone(state.player.lane)
        self.assertEqual(state.image_shape, (60, 100))
        self.assertEqual(len(state.tracks), 1)
        self.assertFalse(state.valid)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "states.jsonl"
            with StateLog(path) as log:
                log.write(state, frame.frame_id)
            row = json.loads(path.read_text())
            self.assertEqual(row["frame_id"], frame.frame_id)
            self.assertEqual(row["state"]["timestamp"], 1.0)
            np.testing.assert_array_equal(row["observation"], state.to_vector())

    def test_tracking_continues_but_stale_observation_is_not_actionable(self):
        engine = Engine(detector=ExampleDetector())
        image = np.zeros((60, 100, 3), np.uint8)
        first = engine.process(Frame(image, 1.0, time.monotonic()))
        second = engine.process(Frame(image, 1.1, time.monotonic() - 1))
        self.assertEqual(first.tracks[0].id, second.tracks[0].id)
        self.assertGreater(second.observation_age, 0.5)
        self.assertFalse(second.valid)
        self.assertFalse(second.recommendation.actionable)

    def test_replay_keeps_dimensions_and_marks_approximate_timestamps(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            for n in [2, 4]:
                cv2.imwrite(str(p / f"frame_{n:06d}.jpg"), np.zeros((12, 20, 3), np.uint8))
            (p / "metadata.json").write_text(json.dumps({"actual_fps": 20}))
            frames = list(ReplaySource(p))
            timestamps = []
            for frame in frames:
                timestamps.append(frame.timestamp)
            self.assertEqual(timestamps, [0.05, 0.15])
            self.assertEqual(frames[0].image.shape, (12, 20, 3))
            self.assertEqual(frames[0].timestamp_quality, "approximate")

    def test_exact_timestamps_and_missing_frame_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            image = p / "frame_000001.jpg"
            cv2.imwrite(str(image), np.zeros((12, 20, 3), np.uint8))
            source = ReplaySource(p, timestamps={image.name: 12.5})
            self.assertEqual(next(iter(source)).timestamp_quality, "exact")
            image.unlink()
            with self.assertRaises(FileNotFoundError):
                list(source)

    def test_no_assumed_fps_and_no_overwriting_existing_log(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            cv2.imwrite(str(p / "frame_000001.jpg"), np.zeros((12, 20, 3), np.uint8))
            with self.assertRaises(ValueError):
                list(ReplaySource(p))
            log = p / "states.jsonl"
            log.write_text("keep")
            with self.assertRaises(FileExistsError):
                with StateLog(log):
                    pass
            self.assertEqual(log.read_text(), "keep")


class HorizontalLaneTests(unittest.TestCase):
    def test_both_paths_encode_horizontal_lanes_without_rail_extraction(self):
        for cls in (Engine, LiveEngine):
            with self.subTest(engine=cls.__name__):
                detector = Mock(last_timings={})
                detector.detect.return_value = [
                    Detection(1, .9, (20, 50, 32, 80), 1.),
                    Detection(2, .9, (68, 50, 80, 80), 1.),
                ]
                engine = cls(detector, settings={'automatic_geometry': False}) if cls is Engine else cls(detector)
                engine.player.update = Mock(return_value=PlayerState(
                    estimated_lane=1, bbox=(46, 75, 54, 95), bbox_kind='fullbody',
                    localization={'screen_lane': {'stable': True, 'transitioning': False}}))
                state = engine.process(Frame(np.zeros((100, 100, 3), np.uint8), 1., monotonic(), frame_id='f'))
                v = ObservationEncoder().encode(state)
                for field in ('lane0.slot0.ground_barrier', 'lane2.slot0.overhead_barrier',
                              'lane0.slot0.lane_provisional', 'lane2.slot0.lane_provisional',
                              'player_center', 'player_lane_provisional', 'player_transition_known'):
                    self.assertEqual(v[FIELDS.index(field)], 1, field)
                self.assertEqual(v[FIELDS.index('player_transitioning')], 0)
                self.assertEqual(v[FIELDS.index('lane0.slot0.lane_observed')], 0)
                self.assertFalse(state.calibration_valid)
                self.assertEqual([t.lane.candidates for t in state.tracks], [(0,), (2,)])
                self.assertTrue(all(t.lane.status == 'ESTIMATED' for t in state.tracks))
                self.assertFalse(hasattr(engine, 'provisional_geometry'))
                self.assertFalse(hasattr(engine, 'auto_geometry'))

    def test_both_paths_default_to_same_single_frame_lane_estimates(self):
        image = np.zeros((100, 100, 3), np.uint8)
        for cls in (Engine, LiveEngine):
            with self.subTest(engine=cls.__name__):
                detector = Mock(last_timings={})
                detector.detect.side_effect = [
                    [Detection(0, .9, (31, 45, 45, 70), 1.)],
                    [Detection(0, .9, (31, 45, 45, 70), 1.1)],
                    [Detection(0, .9, (39, 45, 53, 70), 1.2)],
                ]
                engine = cls(detector)
                engine.player.update = Mock(return_value=PlayerState(
                    estimated_lane=1, bbox=(46, 76, 54, 97), bbox_kind="fullbody",
                    localization={"screen_lane": {"stable": True, "transitioning": False}}))
                states = [engine.process(Frame(image, t, monotonic()))
                          for t in (1., 1.1, 1.2)]
                self.assertEqual([s.tracks[0].lane.candidates for s in states],
                                 [(0,), (0,), (1,)])
                self.assertEqual(len({s.tracks[0].id for s in states}), 1)
                vector = ObservationEncoder().encode(states[-1])
                for field in ("lane1.slot0.present", "lane1.slot0.candidate_center"):
                    self.assertEqual(vector[FIELDS.index(field)], 1)
                self.assertEqual(vector[FIELDS.index("unknown.slot0.present")], 0)
                self.assertFalse(states[-1].calibration_valid)

    def test_horizontal_boundary_preserves_two_candidates(self):
        self.assertEqual(screen_lane_candidates((34, 45, 46, 85), (100, 100)), (0, 1))

    def test_distant_perspective_center_and_nearby_center(self):
        self.assertEqual(screen_lane_candidates((45, 25, 47, 33), (100, 100)), (1,))
        self.assertEqual(screen_lane_candidates((48, 25, 55, 37), (100, 100)), (2,))
        self.assertEqual(screen_lane_candidates((45, 60, 55, 85), (100, 100)), (1,))

    def test_legacy_automatic_geometry_setting_does_not_enable_rails(self):
        engine = Engine(Mock(last_timings={}), settings={'automatic_geometry': True})
        self.assertFalse(hasattr(engine, 'auto_geometry'))
        self.assertFalse(hasattr(engine, 'provisional_geometry'))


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


CASES = json.loads((Path(__file__).parent / "fixtures/train_lane_cases.json").read_text())["cases"]


def sample(case):
    return restore_state(dict(timestamp=1.2, image_shape=case["image_shape"],
                              player=case["player"], tracks=[case["track"]]))


class TrainLaneDisagreementTests(unittest.TestCase):
    def test_reviewed_errors_become_ambiguous_and_controls_keep_true_lane(self):
        changed = 0
        for case in CASES:
            with self.subTest(source=case["source"]):
                state = sample(case)
                candidates = obstacle_lanes(state.tracks[0], state.image_shape, state.player)
                self.assertIn(case["reviewed_train_lane"], candidates)
                self.assertTrue(set(case["old_candidates"]).issubset(candidates))
                if case["reviewed_train_lane"] not in case["old_candidates"]:
                    self.assertGreater(len(candidates), 1)
                    changed += 1
                if "negative control" in case["review_note"]:
                    self.assertEqual(candidates, tuple(case["old_candidates"]))
        self.assertEqual(changed, 3)

    def test_actual_rl_encoder_uses_unknown_slot_and_preserves_candidate_masks(self):
        case = next(case for case in CASES if case["source"].endswith("frame_001013.jpg"))
        state = sample(case)
        vector = ObservationEncoder().encode(state)
        for name in ("unknown.slot0.present", "unknown.slot0.blocking_train",
                     "unknown.slot0.candidate_left", "unknown.slot0.candidate_center"):
            self.assertEqual(vector[FIELDS.index(name)], 1, name)
        for name in ("lane0.slot0.present", "lane1.slot0.present", "unknown.slot0.lane_observed",
                     "unknown.slot0.candidate_right"):
            self.assertEqual(vector[FIELDS.index(name)], 0, name)
        # Reviewed, unambiguous geometry continues to take precedence in RL.
        state.tracks[0].lane = LaneEstimate((1,), "KNOWN")
        vector = ObservationEncoder().encode(state)
        self.assertEqual(vector[FIELDS.index("lane1.slot0.lane_observed")], 1)

    def test_fresh_compact_train_requires_stable_full_body_player(self):
        case = next(case for case in CASES if case["source"].endswith("frame_001013.jpg"))
        original = sample(case)
        mutations = [
            lambda state: setattr(state.player, "bbox", None),
            lambda state: setattr(state.player, "bbox_kind", "upperbody"),
            lambda state: setattr(state.player, "transitioning", True),
            lambda state: state.player.localization["screen_lane"].update(transitioning=True),
            lambda state: state.player.localization["screen_lane"].update(stable=False),
            lambda state: state.player.localization.clear(),
            lambda state: setattr(state.tracks[0], "missed", True),
            lambda state: setattr(state.tracks[0], "association_ambiguous", True),
            lambda state: setattr(state.tracks[0], "bbox", (100, 200, 800, 608)),
            lambda state: setattr(state.tracks[0], "bbox", (325, 200, 670, 814)),
            lambda state: setattr(state.tracks[0], "bbox", (325, 200, 670, 700)),
        ]
        for index, mutation in enumerate(mutations):
            with self.subTest(mutation=index):
                state = deepcopy(original)
                mutation(state)
                # Compare against the column result for the possibly mutated box.
                self.assertEqual(obstacle_lanes(state.tracks[0], state.image_shape, state.player),
                                 screen_lane_candidates(state.tracks[0].bbox, state.image_shape))

    def test_mirrored_layout_and_diagnostic_abstention(self):
        case = next(case for case in CASES if case["source"].endswith("frame_001013.jpg"))
        state = sample(case)
        width = state.image_shape[1]
        def mirror(box):
            return (width - box[2], box[1], width - box[0], box[3])
        state.player.bbox = mirror(state.player.bbox)
        state.player.estimated_lane = 0
        state.tracks[0].bbox = mirror(state.tracks[0].bbox)
        self.assertEqual(obstacle_lanes(state.tracks[0], state.image_shape, state.player), (1, 2))
        # If a possible train lane includes the runner, diagnostics abstain.
        state = GameState(1, (100, 100), player=PlayerState(
            estimated_lane=2, bbox=(51, 75, 59, 95), bbox_kind="fullbody",
            localization={"screen_lane": {"stable": True, "transitioning": False}}),
            tracks=[Track(1, 0, (40, 40, 58, 85), .9, 1, 1)], nearby_track_ids=[1])
        self.assertEqual(obstacle_lanes(state.tracks[0], state.image_shape, state.player), (1, 2))
        self.assertEqual(recommend(state).action, "UNKNOWN")

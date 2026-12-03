"""Provisional obstacle lanes and manually reviewed lane scoring."""

import json
from pathlib import Path
import tempfile
import unittest

from agent.lanes import LaneEstimator, obstacle_lanes
from agent.offline import lane_samples, score_lanes
from agent.state import GameState, PlayerState, Track
from agent.pipeline import recommend
from agent.rl.observation import FIELDS, ObservationEncoder


class LaneHistoryTests(unittest.TestCase):
    def setUp(self):
        self.estimator = LaneEstimator(temporal=True)
        self.player = PlayerState(estimated_lane=1, bbox=(46, 76, 54, 97),
                                  bbox_kind="fullbody",
                                  localization={"screen_lane": {"stable": True, "transitioning": False}})
        self.track = Track(1, 0, (31, 45, 45, 70), .9, 1, 1)

    def step(self, timestamp, center=38, nearby=True, fresh=True, shape=(100, 100)):
        self.track.bbox = (center - 7, 45, center + 7, 70)
        self.track.last_seen = timestamp
        self.estimator.apply([self.track], shape, self.player, timestamp,
                             [self.track.id] if nearby else [], fresh=fresh)
        return self.track.lane.candidates

    def seed(self):
        self.assertEqual(self.step(1), (0,))
        self.assertEqual(self.step(1.1), (0,))

    def test_conflicting_nearby_train_is_provisional_and_shared(self):
        self.seed()
        self.assertEqual(obstacle_lanes(self.track, (100, 100), self.player), (0,))
        self.assertEqual(self.step(1.2, 46), (0, 1))
        self.assertEqual(self.track.lane.status, "ESTIMATED")
        self.assertEqual(obstacle_lanes(self.track, (100, 100), self.player), (1,))
        state = GameState(1.2, (100, 100), player=self.player, tracks=[self.track],
                          nearby_track_ids=[1])
        self.assertEqual(recommend(state).action, "UNKNOWN")
        vector = ObservationEncoder().encode(state)
        for field in ("unknown.slot0.present", "unknown.slot0.candidate_left",
                      "unknown.slot0.candidate_center"):
            self.assertEqual(vector[FIELDS.index(field)], 1)
        self.assertEqual(self.step(1.3, 46), (1,))

    def test_default_estimator_does_not_change_raw_lane_assignments(self):
        self.estimator = LaneEstimator()
        self.seed()
        self.assertEqual(self.step(1.2, 46), (1,))
        self.assertEqual(self.estimator.history, {})

    def test_duplicate_and_backward_timestamps_clear_history(self):
        for timestamp in (1.1, 1.05):
            with self.subTest(timestamp=timestamp):
                self.setUp()
                self.seed()
                self.step(timestamp)
                self.assertEqual(self.step(1.2, 46), (1,))

    def test_one_old_sample_does_not_override_current_evidence(self):
        self.step(1)
        self.assertEqual(self.step(1.1, 46), (1,))

    def test_history_expires_or_is_cleared_on_missing_ambiguous_and_stale_frames(self):
        for mode in ("gap", "miss", "ambiguous", "stale", "transition", "reset", "distant"):
            with self.subTest(mode=mode):
                self.setUp()
                self.seed()
                if mode == "gap":
                    self.assertEqual(self.step(1.6, 46), (1,))
                    continue
                if mode == "reset":
                    self.estimator.reset()
                else:
                    self.track.missed = mode == "miss"
                    self.track.association_ambiguous = mode == "ambiguous"
                    self.player.transitioning = mode == "transition"
                    self.step(1.15, fresh=mode != "stale", nearby=mode != "distant")
                    self.track.missed = self.track.association_ambiguous = False
                    self.player.transitioning = False
                self.assertEqual(self.step(1.2, 46), (1,))

    def test_non_train_and_player_lane_changes_do_not_inherit_history(self):
        self.seed()
        self.player.estimated_lane = 2
        self.assertEqual(self.step(1.2, 46), (1,))
        self.setUp()
        self.track.class_id = 1
        self.seed()
        self.assertEqual(self.step(1.2, 46), (1,))


class LaneReviewTests(unittest.TestCase):
    def test_singleton_accuracy_distinct_from_candidate_recall(self):
        samples = {("a", 1): dict(candidates=(0, 1), distance="nearby", class_id=0,
                                 association_ambiguous=False),
                   ("b", 1): dict(candidates=(1,), distance="nearby", class_id=0,
                                 association_ambiguous=False),
                   ("c", 2): dict(candidates=(2,), distance="distant", class_id=1,
                                 association_ambiguous=False),
                   ("d", 2): dict(candidates=(), distance="distant", class_id=1,
                                 association_ambiguous=False)}
        marks = [dict(frame_id=key[0], track_id=key[1], lane=lane)
                 for key, lane in zip(samples, ("1", "1", "0", ""))]
        report = score_lanes(samples, marks)
        overall = report["groups"]["overall"]
        self.assertEqual(overall["reviewed"], 3)
        self.assertAlmostEqual(overall["unique_lane_accuracy"], 1/3)
        self.assertAlmostEqual(overall["candidate_recall"], 2/3)
        self.assertAlmostEqual(overall["singleton_accuracy"], 1/2)
        self.assertEqual(report["unreviewed_template_rows"], 1)
        self.assertEqual(report["groups"]["nearby_class_0"]["candidate_recall"], 1)
        for invalid in ([marks[0], marks[0]], [dict(marks[0], lane="3")],
                        [dict(marks[0], frame_id="missing")], [marks[-1]]):
            with self.assertRaises(ValueError):
                score_lanes(samples, invalid)

    def test_review_rejects_a_different_or_missing_log_hash(self):
        samples = {("a", 1): dict(candidates=(0,), distance="nearby", class_id=0,
                                  association_ambiguous=False)}
        mark = dict(frame_id="a", track_id=1, lane="0")
        for candidate in (mark, dict(mark, log_sha256="other")):
            with self.assertRaisesRegex(ValueError, "another recording"):
                score_lanes(samples, [candidate], log_sha256="expected")
        report = score_lanes(samples, [dict(mark, log_sha256="expected")], log_sha256="expected")
        self.assertEqual(report["groups"]["overall"]["unique_lane_accuracy"], 1)

    def test_log_index_excludes_missed_tracks(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "states.jsonl"
            track = Track(1, 0, (31, 45, 45, 70), .9, 1, 1)
            missed = Track(2, 1, (31, 45, 45, 70), .9, 1, 1, missed=True)
            state = GameState(1, (100, 100), tracks=[track, missed], nearby_track_ids=[1])
            row = dict(frame_id="a", state=state.to_dict())
            path.write_text(json.dumps(row) + "\n")
            samples = lane_samples(path)
            self.assertEqual(set(samples), {("a", 1)})
            self.assertEqual(samples[("a", 1)]["distance"], "nearby")
            path.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaises(ValueError):
                lane_samples(path)

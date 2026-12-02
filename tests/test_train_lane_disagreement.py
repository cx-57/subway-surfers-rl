"""Reviewed camera-offset examples and limits of the train ambiguity cross-check."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from agent.live_inference import obstacle_lanes, recommend, screen_lane_candidates
from agent.offline import restore_state
from agent.rl.observation import FIELDS, ObservationEncoder
from agent.state import GameState, LaneEstimate, PlayerState, Track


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


if __name__ == "__main__":
    unittest.main()

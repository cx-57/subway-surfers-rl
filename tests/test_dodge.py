import unittest

from agent.rl.dodge import blocking_train, correct_train_lanes
from agent.state import GameState, LaneEstimate, PlayerState, Track


class DodgeTests(unittest.TestCase):
    def test_right_follow_camera_recovers_own_lane_and_neighbor(self):
        player = PlayerState(estimated_lane=2, bbox=(525, 590, 575, 710))
        own = Track(1, 0, (449, 300, 559, 422), .9, 0., 0.,
                    lane=LaneEstimate((1,), "ESTIMATED"))
        center = Track(2, 0, (363, 300, 469, 422), .9, 0., 0.,
                       lane=LaneEstimate((0,), "ESTIMATED"))
        state = GameState(0., (822, 1000), player=player, tracks=[own, center])
        self.assertFalse(blocking_train(state))
        correct_train_lanes(state)
        self.assertEqual(own.lane.candidates, (2,))
        self.assertEqual(center.lane.candidates, (1,))
        self.assertTrue(blocking_train(state))

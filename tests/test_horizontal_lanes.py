"""Shared horizontal hypotheses in the actual RL encoder and live observer."""
import unittest
from time import monotonic
from unittest.mock import Mock
import numpy as np
from agent.capture import Frame
from agent.live_inference import LiveEngine, screen_lane_candidates
from agent.pipeline import Engine
from agent.rl.observation import ObservationEncoder, FIELDS
from agent.state import Detection, PlayerState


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
                self.assertFalse(hasattr(engine, 'provisional_geometry'))
                self.assertFalse(hasattr(engine, 'auto_geometry'))

    def test_horizontal_boundary_preserves_two_candidates(self):
        self.assertEqual(screen_lane_candidates((34, 45, 46, 85), (100, 100)), (0, 1))

    def test_legacy_automatic_geometry_setting_does_not_enable_rails(self):
        engine = Engine(Mock(last_timings={}), settings={'automatic_geometry': True})
        self.assertFalse(hasattr(engine, 'auto_geometry'))
        self.assertFalse(hasattr(engine, 'provisional_geometry'))

"""Provisional rail projection must preserve physical ambiguity, never certainty."""
import unittest
from unittest.mock import Mock
from time import monotonic
import numpy as np
from agent.geometry import Geometry


class LaneProjectionTests(unittest.TestCase):
    def geometry(self):
        return Geometry(dict(lane_rows=[[.6,.2,.35,.5],[.9,.05,.3,.55]],
                             automatic=True, valid_frames=['one.jpg'],
                             source_frame='clip/one.jpg', provenance={'method':'test rail fan'}))

    def test_camera_shifted_barrier_and_adjacent_train_use_rail_perspective(self):
        g=self.geometry()
        barrier=g.provisional_box_lanes((48,30,55,50),(100,100),'clip/one.jpg',1)
        train=g.provisional_box_lanes((36,25,44,50),(100,100),'clip/one.jpg',0)
        self.assertEqual(barrier.candidates,(2,))
        self.assertEqual(train.candidates,(1,))
        self.assertNotEqual(barrier.status,'KNOWN')
        self.assertNotEqual(train.status,'KNOWN')

    def test_large_clipped_train_keeps_multiple_possible_lanes(self):
        result=self.geometry().provisional_box_lanes((10,30,60,100),(100,100),'clip/one.jpg',0)
        self.assertGreater(len(result.candidates),1)
        self.assertNotEqual(result.status,'KNOWN')

    def test_horizon_and_wrong_frame_do_not_extrapolate_confident_lane(self):
        g=self.geometry()
        self.assertEqual(g.provisional_box_lanes((45,5,55,20),(100,100),'clip/one.jpg',1).candidates,(0,1,2))
        self.assertEqual(g.provisional_box_lanes((45,30,55,50),(100,100),'other/one.jpg',1).candidates,())

    def test_boundary_remains_ambiguous(self):
        result=self.geometry().provisional_box_lanes((26,50,29,60),(100,100),'clip/one.jpg',1)
        self.assertEqual(result.candidates,(0,1))

    def test_piecewise_rows_preserve_interior_camera_curve(self):
        g=Geometry(dict(lane_rows=[[.4,.2,.5,.8],[.7,.4,.6,.8],[.9,.2,.5,.8]],
                        provenance={'method':'review'},valid_frames=['f']))
        self.assertEqual(g.provisional_box_lanes((650,600,710,700),(1000,1000),'f',0).candidates,(1,))

    def test_detailed_and_live_engines_share_provisional_rail_lanes(self):
        from agent.pipeline import Engine
        from agent.live_inference import LiveEngine
        from agent.state import Detection, PlayerState
        from agent.capture import Frame
        from agent.rl.observation import ObservationEncoder, FIELDS
        for kind in (Engine, LiveEngine):
            detector=Mock(last_timings={})
            detector.detect.return_value=[Detection(1,.9,(48,30,55,50),1)]
            e=kind(detector,settings={'automatic_geometry':False,'provisional_lanes':True}) if kind is Engine else kind(detector)
            e.player.update=Mock(return_value=PlayerState(estimated_lane=2,bbox=(50,70,58,90)))
            e.provisional_geometry.estimate=Mock(return_value=self.geometry())
            state=e.process(Frame(np.zeros((100,100,3),np.uint8),1,monotonic(),frame_id='clip/one.jpg'))
            self.assertEqual(state.tracks[0].lane.candidates,(2,))
            self.assertNotEqual(state.tracks[0].lane.status,'KNOWN')
            self.assertEqual(state.player.lane_candidates,(2,))
            self.assertIsNone(state.player.lane)
            v=ObservationEncoder().encode(state)
            self.assertEqual(v[FIELDS.index('lane2.slot0.ground_barrier')],1)
            self.assertEqual(v[FIELDS.index('lane2.slot0.lane_observed')],0)
            e.provisional_geometry.estimate.return_value=Geometry()
            state=e.process(Frame(np.zeros((100,100,3),np.uint8),1.1,monotonic(),frame_id='clip/two.jpg'))
            self.assertGreater(len(state.tracks[0].lane.candidates),1)

    def test_disabled_automatic_geometry_respects_opt_out(self):
        from agent.pipeline import Engine
        from agent.capture import Frame
        detector=Mock(last_timings={});detector.detect.return_value=[]
        e=Engine(detector,settings={'automatic_geometry':False})
        e.provisional_geometry.estimate=Mock()
        e.process(Frame(np.zeros((100,100,3),np.uint8),1,monotonic(),frame_id='f'))
        e.provisional_geometry.estimate.assert_not_called()

    def test_rail_stability_does_not_inherit_screen_column_stability(self):
        from agent.live_inference import align_player_to_rails
        from agent.state import PlayerState
        p=PlayerState(timestamp=1,estimated_lane=1,bbox=(50,70,58,89),
                      localization={'screen_lane':{'stable':True}})
        history=align_player_to_rails(p,self.geometry(),(100,100),'clip/one.jpg')
        self.assertEqual(p.estimated_lane,2)
        self.assertFalse(p.localization['rail_lane']['stable'])
        p.timestamp=1.1
        align_player_to_rails(p,self.geometry(),(100,100),'clip/one.jpg',history)
        self.assertTrue(p.localization['rail_lane']['stable'])

    def test_missing_rails_do_not_force_camera_sensitive_box_into_center(self):
        from agent.live_inference import assign_provisional_lanes
        from agent.state import Track, PlayerState
        t=Track(1,1,(48,30,55,50),.9,0,1)
        assign_provisional_lanes([t],(100,100),PlayerState(),Geometry(),'clip/one.jpg')
        self.assertGreater(len(t.lane.candidates),1)
        self.assertIn(2,t.lane.candidates)


if __name__=='__main__':unittest.main()

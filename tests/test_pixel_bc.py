import unittest
import numpy as np
import torch
from pixel_bc.model import Policy, preprocess, ACTIONS
from pixel_bc.dataset import align_frames, split_sessions, mirror


class TestBC(unittest.TestCase):
    def test_paper_architecture(self):
        model=Policy()
        x=torch.zeros((2,3,84,84),dtype=torch.uint8)
        y=model(x)
        self.assertEqual(tuple(y.shape),(2,5))
        loss=torch.nn.functional.cross_entropy(y,torch.tensor([0,1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_rgb_preprocessing(self):
        bgr=np.full((120,200,3),(10,20,30),dtype=np.uint8)
        rgb=preprocess(bgr)
        self.assertEqual(tuple(rgb.shape),(3,84,84))
        self.assertEqual(rgb[:,0,0].tolist(),[30,20,10])

    def test_delay_maps_input_to_earlier_frame(self):
        t=np.arange(10)*.05
        labels,stats=align_frames(t,np.zeros(10),[(.31,"ArrowLeft")],lead=.10)
        self.assertEqual(labels[4],1)
        self.assertEqual(stats["mapped"],1)
        self.assertEqual(np.count_nonzero(labels),1)

    def test_no_cross_episode_alignment(self):
        t=np.arange(10)*.05
        labels,stats=align_frames(t,[0]*5+[1]*5,[(.31,"ArrowLeft")],lead=.10)
        self.assertEqual(stats["unmapped"],1)
        self.assertFalse((labels==1).any())

    def test_ambiguous_simultaneous_actions(self):
        t=np.arange(10)*.05
        labels,stats=align_frames(t,np.zeros(10),[(.31,"ArrowLeft"),(.31,"ArrowUp")])
        self.assertEqual(labels[4],-1)
        self.assertEqual(stats["conflicts"],1)

    def test_group_split_and_flip(self):
        train,val=split_sessions([("first",None,None),("second",None,None),("third",None,None)])
        self.assertFalse({x[0] for x in train}&{x[0] for x in val})
        image=np.arange(18).reshape(3,2,3)
        flipped,label=mirror(image,1)
        self.assertEqual(label,2)
        np.testing.assert_array_equal(flipped[:,:,0],image[:,:,-1])


if __name__=="__main__":
    unittest.main()

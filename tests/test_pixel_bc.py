import unittest
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import torch
from pixel_bc.model import Policy, preprocess, ACTIONS, load_policy, probabilities, device_for
from pixel_bc.dataset import align_frames, split_sessions, mirror, save_session
from pixel_bc.browser import Frame, Latest
from pixel_bc.train import train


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

    def test_no_alignment_across_capture_gap(self):
        stamps=[0., .05, .1, .27, .32, .37, .42]
        labels,stats=align_frames(stamps,[0]*len(stamps),[(.34,"ArrowLeft")])
        self.assertEqual(stats["unmapped"],1)
        self.assertFalse((labels==1).any())

    def test_latest_overwrites_unconsumed_frames(self):
        async def check():
            latest=Latest()
            for i in range(1,4):
                latest.publish(Frame(i,0.,0.,np.zeros((1,1,3),np.uint8),b""))
            self.assertEqual((await latest.get()).seq,3)
            self.assertEqual(latest.dropped,2)
            with self.assertRaises(asyncio.TimeoutError):
                await latest.get(3,timeout=.01)
        asyncio.run(check())

    def test_save_train_reload_infer(self):
        # Synthetic test fixture only. This proves data/checkpoint compatibility,
        # not learnability or actual gameplay performance.
        with TemporaryDirectory() as temp:
            root=Path(temp)
            data=root/"data"
            rng=np.random.default_rng(10)
            for i in range(2):
                session=data/str(i)
                session.mkdir(parents=True)
                stamps=np.arange(30)*.05
                frames=rng.integers(0,256,(30,3,84,84),dtype=np.uint8)
                events=[(.21,"ArrowLeft"),(.46,"ArrowRight"),(.71,"ArrowUp"),(.96,"ArrowDown")]
                report=save_session(session,frames,stamps,[0]*30,events,.10)
                self.assertEqual(report["class_counts"],[26,1,1,1,1])
            train(SimpleNamespace(data=data,output=root/"train", seed=42,lead=None,
                                  minimum_per_class=1,device="cpu",batch=8,epochs=1,balance=False))
            model=load_policy(root/"train/policy.pt", device_for("cpu"))
            p=probabilities(model,np.zeros((411,714,3),np.uint8),device_for("cpu"))
            self.assertEqual(p.shape,(5,))
            self.assertAlmostEqual(float(p.sum()),1.,places=6)



if __name__=="__main__":
    unittest.main()

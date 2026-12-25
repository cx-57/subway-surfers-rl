import unittest
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import torch
from pixel_bc.model import Policy, preprocess, ACTIONS, load_policy, probabilities, device_for
from pixel_bc.dataset import align_frames, split_sessions, mirror, save_session, read_sessions
from pixel_bc.browser import Frame, Latest, Browser
from pixel_bc.train import train
from pixel_bc.lifecycle import EpisodeClock, FrameSampler, GameplayProbe, menu_command, verified_dispatches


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
        self.assertEqual(stats["mapped"],0)
        self.assertEqual(stats["dropped"],2)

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

    def test_frame_sampler_no_clock_drift(self):
        sampler=FrameSampler(15)
        selected=[i for i in range(60) if sampler.accept(i/60,bytes([i]))]
        self.assertEqual(selected,list(range(0,60,4)))
        self.assertTrue(sampler.accept(10.,b"x"))
        self.assertFalse(sampler.accept(10.01,b"y"))
        sampler.reset()
        self.assertTrue(sampler.accept(10.02,b"y"))

    def test_episode_lifecycle_ignores_gaps_and_duplicate_terminal(self):
        clock=EpisodeClock()
        clock.update("gameplay_ui",1.)
        clock.update("gameplay_ui",1.1)
        clock.update("unknown",1.2)
        clock.update("gameplay_ui",2.)
        clock.update("gameplay_ui",2.1)
        clock.update("gameplay_ui",3.)
        self.assertTrue(clock.update("terminal_0",3.1))
        self.assertFalse(clock.update("restart_ui",3.2))
        self.assertAlmostEqual(clock.completed[0],.2)
        clock.update("gameplay_ui",4.)
        clock.update("gameplay_ui",4.1)
        clock.update("start_ui",4.2)
        self.assertEqual(len(clock.completed),1)
        self.assertAlmostEqual(clock.interrupted[0],.1)

    def test_menu_command_requires_continue_prompt(self):
        self.assertIsNone(menu_command("terminal_0",{}))
        self.assertIsNone(menu_command("unknown",{}))
        self.assertEqual(menu_command("restart_continue_ui",{}),{"type":"key","key":"Space"})

    def test_gameplay_probe_rejects_menu_only_and_missing_keys(self):
        menu=GameplayProbe()
        for i in range(120):
            menu.observe("start_ui",str(i).encode(),i/20)
        self.assertFalse(menu.finish(6.,[],0.,12.)["passed"])
        active=GameplayProbe()
        for i in range(120):
            active.observe("gameplay_ui",str(i).encode(),i/20)
        self.assertFalse(active.finish(6.,[(1.,"ArrowLeft")],5.9,12.)["passed"])

    def test_gameplay_probe_counts_missing_time_not_menu_frames(self):
        healthy=GameplayProbe()
        for i in range(120):
            healthy.observe("gameplay_ui",str(i).encode(),i/20)
        result=healthy.finish(6.,[(1.,"ArrowLeft"),(2.,"ArrowUp")],5.9,12.)
        self.assertTrue(result["passed"],result)
        self.assertAlmostEqual(result["distinct_fresh_fps"],20.)
        stalled=GameplayProbe()
        for i in range(120):
            stalled.observe("gameplay_ui",str(i).encode(),i/20)
        result=stalled.finish(12.,[(1.,"ArrowLeft"),(2.,"ArrowUp")],5.9,12.)
        self.assertFalse(result["passed"],result)

    def test_record_quality_rejects_slow_capture_and_missing_labels(self):
        def probe():
            p=GameplayProbe()
            for i in range(90):
                p.observe("gameplay_ui",str(i).encode(),i/15)
            return p
        events=[(1.,"ArrowLeft"),(2.,"ArrowUp"),(3.,"ArrowDown")]
        self.assertTrue(probe().recording_quality(6.,events,{"usable":90,"mapped":3},15.)["passed"])
        self.assertFalse(probe().recording_quality(12.,events,{"usable":90,"mapped":3},15.)["passed"])
        self.assertFalse(probe().recording_quality(6.,events,{"usable":90,"mapped":1},15.)["passed"])

    def test_keyboard_dispatch_has_deadline(self):
        async def test():
            async def hang(_):
                await asyncio.Event().wait()
            browser=Browser(None,{"region":{"left":0,"top":0,"width":10,"height":10}})
            browser.input_timeout=.01
            browser.page=SimpleNamespace(keyboard=SimpleNamespace(press=hang))
            with self.assertRaisesRegex(RuntimeError,"Keyboard dispatch timed out"):
                await browser.press("ArrowLeft")
        asyncio.run(test())

    def test_verify_dispatched_key_only_once_at_matching_time(self):
        windows=[(10.,10.01,"ArrowLeft"),(10.1,10.11,"ArrowLeft"),(11.,11.02,"ArrowRight")]
        events=[(1.,"ArrowLeft"),(10.01,"ArrowLeft"),(11.01,"ArrowUp")]
        self.assertEqual(verified_dispatches(windows,events),1)

    def test_invalid_training_data_rejected(self):
        with TemporaryDirectory() as temp:
            root=Path(temp)
            from pixel_bc.model import VERSION
            np.savez(root/"demo.npz",version=VERSION,frames=np.zeros((3,3,84,84),np.uint8),
                     labels=np.array([0,1,9]))
            with self.assertRaisesRegex(ValueError,"Invalid frame or label"):
                read_sessions([root])

    def test_nonfinite_timestamp_rejected(self):
        with self.assertRaises(ValueError):
            align_frames([0,.1,float("nan")],[0,0,0],[])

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

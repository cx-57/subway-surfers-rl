import asyncio
import json
from pathlib import Path
import unittest

from runner.policy import Box, Controller, Tracker, lane_candidates, player_lane
from runner.browser import Frame, Latest


def player(x=.503):
    return Box("player", .95, (x-.02, .65, x+.02, .82))


def obstacle(kind="blocking_train", x=.50, y=.68, width=.13):
    return Box(kind, .95, (x-width/2, y-.20, x+width/2, y))


class TestPolicy(unittest.TestCase):
    def ready(self, boxes, p=None):
        c = Controller()
        p = p or player()
        c.decide(1., 1., p, boxes)
        return c, c.decide(1.1, 1.12, p, boxes)

    def test_clear_track_stays_still(self):
        _, d = self.ready([])
        self.assertEqual(d.action, "noop")

    def test_blocking_train_moves_sideways(self):
        c, d = self.ready([obstacle()])
        self.assertIn(d.action, ("left", "right"))
        c.issued(d, 1.12)
        self.assertEqual(c.decide(1.18, 1.19, player(), [obstacle()]).action, "noop")

    def test_blocks_occupied_neighbor(self):
        _, d = self.ready([obstacle(), obstacle(x=.33)])
        self.assertEqual(d.action, "right")

    def test_no_jump_into_train(self):
        _, d = self.ready([obstacle(x=.33), obstacle(), obstacle(x=.67)])
        self.assertEqual(d.action, "noop")

    def test_barrier_jump_only_when_sides_blocked(self):
        _, d = self.ready([obstacle(x=.33), obstacle("ground_barrier"), obstacle(x=.67)])
        self.assertEqual(d.action, "jump")

    def test_overhead_roll(self):
        _, d = self.ready([obstacle(x=.33), obstacle("overhead_barrier"), obstacle(x=.67)])
        self.assertEqual(d.action, "roll")

    def test_unknown_and_stale(self):
        c = Controller()
        self.assertEqual(c.decide(1., 1., None, [obstacle()]).action, "noop")
        self.assertEqual(c.decide(1.1, 1.4, player(), [obstacle()]).reason, "stale frame")
        self.assertIsNone(player_lane(player(.468)))

    def test_duplicate_and_reset(self):
        c, _ = self.ready([])
        self.assertEqual(c.decide(1.1, 1.12, player(), []).reason, "duplicate frame")
        c.reset()
        self.assertEqual(c.decide(1.2, 1.2, player(), [obstacle()]).action, "noop")

    def test_matching_is_one_to_one(self):
        t = Tracker()
        old = t.update([obstacle()], 1.)
        new = t.update([obstacle(x=.49), obstacle(x=.51)], 1.1)
        self.assertEqual(len({x.id for x in new}), 2)
        self.assertTrue(any(x.id == old[0].id for x in new))

    def test_reviewed_geometry(self):
        # Existing six manually reviewed DEVELOPMENT cases, not independent validation.
        path = Path(__file__).parent / "fixtures/train_lane_cases.json"
        cases = json.loads(path.read_text())["cases"]
        hits, single = 0, 0
        for c in cases:
            h, w = c["image_shape"]
            def norm(coords):
                return tuple(v/(h if i%2 else w) for i,v in enumerate(coords))
            p = Box("player", c["player"]["match_score"], norm(c["player"]["bbox"]))
            b = Box("blocking_train", c["track"]["confidence"], norm(c["track"]["bbox"]))
            candidates = lane_candidates(b, player_lane(p), p)
            hits += c["reviewed_train_lane"] in candidates
            single += candidates == (c["reviewed_train_lane"],)
        self.assertEqual(hits, 6)
        self.assertGreaterEqual(single, 3)


class TestQuality(unittest.TestCase):
    def test_missing_detection_does_not_open_lane(self):
        c=Controller()
        boxes=[obstacle(),obstacle(x=.33)]
        c.decide(1.,1.,player(),boxes)
        d=c.decide(1.1,1.1,player(),[obstacle()])
        self.assertEqual(d.action,"right")

    def test_missed_only_not_actionable(self):
        c=Controller()
        c.decide(1.,1.,player(),[obstacle()])
        d=c.decide(1.1,1.1,player(),[])
        self.assertEqual(d.action,"noop")

    def test_comparison_needs_actual_verified_actions(self):
        from runner.workflow import evaluate
        b={"status":"finished","quality":{"passed":True},"median_completed_seconds":4.}
        p={"status":"finished","quality":{"passed":True,"verified_actions":5},"median_completed_seconds":12.}
        self.assertEqual(evaluate(b,p,10)[0],"passed")
        p["median_completed_seconds"]=6.
        self.assertEqual(evaluate(b,p,10)[0],"target_not_met")
        p["quality"]["passed"]=False
        self.assertEqual(evaluate(b,p,10)[0],"failed")

    def test_bad_capture_and_extra_keys_rejected(self):
        from runner.__main__ import quality
        from pixel_bc.lifecycle import GameplayProbe
        p=GameplayProbe()
        for i in range(20): p.observe("gameplay_ui",str(i).encode(),i/10)
        self.assertTrue(quality(p,2,[1]*20,[],1,1,[(1,"ArrowLeft")],8)["passed"])
        self.assertFalse(quality(p,2,[1]*20,[],1,1,[(1,"ArrowLeft"),(1,"ArrowRight")],8)["passed"])
        self.assertFalse(quality(p,2,[1]*5,[],0,0,[],8)["passed"])


class TestLatest(unittest.IsolatedAsyncioTestCase):
    async def test_overwrite(self):
        q = Latest()
        q.publish(Frame(1, 1., 1., None, b"1"))
        q.publish(Frame(2, 2., 2., None, b"2"))
        self.assertEqual((await q.get()).seq, 2)
        self.assertEqual(q.dropped, 1)
        with self.assertRaises(asyncio.TimeoutError):
            await q.get(after=2, timeout=.01)

    async def test_transient_compositor_resize_recovers_without_using_bad_frame(self):
        import base64
        from time import time, monotonic
        from types import SimpleNamespace
        import cv2
        import numpy as np
        from pixel_bc.browser import Browser
        class CDP:
            async def send(self,*args):
                return {}
        b=Browser(SimpleNamespace(viewport=(320,240)),{"region":{"left":0,"top":0,"width":320,"height":240}})
        b.cdp=CDP()
        b.seq=0
        image=cv2.imencode(".jpg",np.zeros((240,320,3),np.uint8))[1].tobytes()
        def payload(width,height,stamp):
            return {"sessionId":1,"data":base64.b64encode(image).decode(),
                    "metadata":{"deviceWidth":width,"deviceHeight":height,"timestamp":stamp,
                                "pageScaleFactor":1,"offsetTop":0,"scrollOffsetX":0,"scrollOffsetY":0}}
        t=time()-.1
        await b.accept_screencast(payload(320,240,t))
        self.assertIsNotNone(b.latest.frame)
        await b.accept_screencast(payload(800,600,t+.01))
        self.assertIsNone(b.latest.frame, "wrong geometry must invalidate the old frame")
        self.assertIsNone(b.latest.error, "transient geometry must not crash")
        # An out-of-order old frame cannot resurrect outdated geometry.
        await b.accept_screencast(payload(320,240,t+.005))
        self.assertIsNone(b.latest.frame)
        await b.accept_screencast(payload(320,240,t+.02))
        self.assertEqual(b.latest.frame.seq,2)
        self.assertIsNone(b.latest.error)
        await b.accept_screencast(payload(800,600,t+.03))
        b.invalid_geometry_since=monotonic()-3
        await b.accept_screencast(payload(800,600,t+.04))
        self.assertIsNotNone(b.latest.error, "persistent invalid geometry must still fail")

    async def test_capture_error(self):
        q = Latest()
        q.error = ValueError("capture failed")
        with self.assertRaises(RuntimeError):
            await q.get()


if __name__ == "__main__":
    unittest.main()

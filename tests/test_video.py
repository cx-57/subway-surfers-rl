from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from agent.rl.video import EpisodeVideo


class EpisodeVideoTests(unittest.TestCase):
    def test_saves_entire_episode_only_above_twenty_seconds(self):
        with TemporaryDirectory() as directory:
            video = EpisodeVideo(directory, (32, 24))
            for duration in (20.0, 21.0):
                for elapsed, brightness in ((0, 35), (11, 180)):
                    _, encoded = cv2.imencode(".png", np.full((24, 32, 3), brightness, np.uint8))
                    video.latest = (100 + elapsed, encoded.tobytes())
                    video.add()
                saved = video.finish(100, duration)
                if duration == 20:
                    self.assertIsNone(saved)
                    self.assertEqual(list(Path(directory).iterdir()), [])
                else:
                    capture = cv2.VideoCapture(saved)
                    try:
                        ok, frame = capture.read()
                        self.assertTrue(ok)
                        self.assertLess(frame.mean(), 50)
                        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                        fps = capture.get(cv2.CAP_PROP_FPS)
                        self.assertAlmostEqual(frames / fps, duration, delta=0.1)
                    finally:
                        capture.release()

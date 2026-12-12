"""Keep gameplay footage only when an episode lasts more than 20 seconds."""

from pathlib import Path
from tempfile import SpooledTemporaryFile
from time import time_ns

import cv2
import numpy as np

from agent.capture import VideoRecorder


class EpisodeVideo:
    def __init__(self, folder, size):
        self.folder = Path(folder)
        self.size = size
        self.latest = None
        self.buffer = None
        self.frames = []
        self.failed = False

    def reset(self):
        if self.buffer is not None:
            self.buffer.close()
        self.buffer = None
        self.latest = None
        self.frames.clear()
        self.failed = False

    def add(self):
        if self.latest is None or self.failed:
            return
        timestamp, data = self.latest
        try:
            if self.buffer is None:
                self.buffer = SpooledTemporaryFile(max_size=8 * 1024 * 1024)
            offset = self.buffer.tell()
            self.buffer.write(data)
            self.frames.append((timestamp, offset, len(data)))
        except OSError as error:
            self.reset()
            self.failed = True
            print(f"Video capture unavailable: {error}", flush=True)

    def finish(self, start, survival):
        try:
            if survival <= 20 or not self.frames:
                return None
            path = self.folder / f"run-{time_ns()}.mp4"
            staging = path.with_suffix(".tmp.mp4")
            recorder = VideoRecorder(staging)
            end = start + survival
            try:
                for timestamp, offset, size in self.frames:
                    if timestamp >= end:
                        break
                    self.buffer.seek(offset)
                    self.write(recorder, self.buffer.read(size), timestamp)
                if self.latest is not None:
                    self.write(recorder, self.latest[1], end)
                recorder.close()
                staging.replace(path)
            finally:
                if not recorder.closed:
                    recorder.close()
                staging.unlink(missing_ok=True)
            print(f"Saved {survival:.2f}s gameplay video: {path}", flush=True)
            return str(path)
        except (OSError, ValueError, cv2.error) as error:
            print(f"Video save failed: {error}", flush=True)
            return None
        finally:
            self.reset()

    def write(self, recorder, data, timestamp):
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unreadable gameplay frame")
        if image.shape[:2] != self.size[::-1]:
            image = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        recorder.write(image, timestamp)

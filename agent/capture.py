"""Frame capture, timestamped replay, preview video and UI detection."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic, sleep

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray
    timestamp: float
    captured_at: float
    capture_ms: float = 0.0
    frame_id: str | int = 0
    timestamp_quality: str = "monotonic"


class LatestFrame:
    def __init__(self, source):
        self.source = source
        self.dropped = 0
        self.captured = 0
        self._slot = None
        self._error = None
        self._condition = Condition()
        self._stop = Event()
        self._thread = None

    @property
    def alive(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        if self._thread is not None:
            raise RuntimeError("Capture cannot be restarted")
        self.started_at = monotonic()
        self._thread = Thread(target=self._run, daemon=True, name="latest-frame")
        self._thread.start()
        return self

    def _run(self):
        try:
            while not self._stop.is_set():
                start = monotonic()
                value = self.source()
                end = monotonic()
                if value is None:
                    break
                frame = (
                    value
                    if isinstance(value, Frame)
                    else Frame(value, start, end, (end - start) * 1000, self.captured)
                )
                with self._condition:
                    self.captured += 1
                    self.dropped += self._slot is not None
                    self._slot = frame
                    self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._error = exc
                self._condition.notify_all()
        finally:
            # Capture handles such as MSS must close on their creating thread.
            try:
                if hasattr(self.source, "close"):
                    self.source.close()
            except Exception as exc:
                with self._condition:
                    if self._error is None:
                        self._error = exc
            self._stop.set()
            with self._condition:
                self._condition.notify_all()

    def _ready(self):
        # Wake the reader for a frame, an error, or the end of capture.
        return self._slot is not None or self._error is not None or self._stop.is_set()

    def get(self, timeout=None):
        with self._condition:
            ready = self._condition.wait_for(self._ready, timeout)
            if not ready:
                raise TimeoutError("Timed out waiting for capture")
            if self._error is not None:
                raise RuntimeError(f"Frame capture failed: {self._error}") from self._error
            if self._slot is None:
                raise EOFError("Capture stopped")
            frame, self._slot = self._slot, None
            return frame

    def frames(self, duration):
        """Yield the latest frames until the run ends or capture stops."""
        start = monotonic()
        while monotonic() - start < duration:
            try:
                yield self.get(timeout=2.0)
            except EOFError:
                return

    def close(self):
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self.alive:
            raise RuntimeError("Capture source did not stop within two seconds")

    def __enter__(self):
        return self.start()

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.close()
        except Exception as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"Capture cleanup also failed: {cleanup_error}")


# Original screenshots and thread-owned screen capture.
def frame_number(path):
    """Read the number in frame_000123.jpg; reject other filename formats."""
    number = path.name.removeprefix("frame_").removesuffix(".jpg")
    if not path.name.startswith("frame_") or path.suffix != ".jpg" or not number.isdecimal():
        raise ValueError("Replay filenames must follow frame_NUMBER.jpg")
    return int(number)


class ReplaySource:
    def __init__(self, folder, start=1, limit=None, step=1, fps=None, timestamps=None):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Recording folder not found: {folder}")
        if start < 1 or step < 1 or (limit is not None and limit < 1):
            raise ValueError("Replay start, step and limit must be positive")
        # Sort numerically, then apply the same frame selection as the CLI.
        paths = sorted(self.folder.glob("frame_*.jpg"), key=frame_number)
        self.paths = [path for path in paths if frame_number(path) >= start][::step][:limit]
        if not self.paths:
            raise ValueError("No replay frames selected")
        metadata = self.folder / "metadata.json"
        self.metadata = json.loads(metadata.read_text()) if metadata.exists() else {}
        self.fps = fps if fps is not None else self.metadata.get("actual_fps")
        self.timestamps = timestamps or self.metadata.get("frame_timestamps", {})

    def __iter__(self):
        previous = -math.inf
        for path in self.paths:
            start = monotonic()
            if not path.is_file():
                raise FileNotFoundError(f"Missing replay frame: {path}")
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot decode replay frame: {path}")
            number = frame_number(path)
            if path.name in self.timestamps:
                timestamp = float(self.timestamps[path.name])
                quality = "exact"
            else:
                if self.fps is None or not math.isfinite(float(self.fps)) or float(self.fps) <= 0:
                    raise ValueError(
                        "No frame timestamps or actual recording FPS; supply --fps explicitly"
                    )
                timestamp = (number - 1) / float(self.fps)
                quality = "approximate"
            if not math.isfinite(timestamp) or timestamp <= previous:
                raise ValueError("Replay timestamps must be finite and strictly increasing")
            previous = timestamp
            end = monotonic()
            yield Frame(image, timestamp, end, (end - start) * 1000, str(path), quality)


def select_region(monitor_number=1):
    """Reuse the recorder's two-click selector and Retina coordinate conversion."""
    import mss
    from scripts.gameplay import select_area

    with mss.MSS() as screen:
        if monitor_number < 1 or monitor_number >= len(screen.monitors):
            raise ValueError("Monitor number is unavailable")
        monitor = screen.monitors[monitor_number]
        image = cv2.cvtColor(np.asarray(screen.grab(monitor)), cv2.COLOR_BGRA2BGR)
        height, width = image.shape[:2]
        scale = min(1.0, 1200 / width, 750 / height)
        preview = cv2.resize(image, (round(width * scale), round(height * scale)))
        selection = select_area(preview)
        if selection is None:
            return None
        x, y, w, h = selection
        sx, sy = monitor["width"] / preview.shape[1], monitor["height"] / preview.shape[0]
        return dict(
            left=monitor["left"] + round(x * sx),
            top=monitor["top"] + round(y * sy),
            width=max(1, round(w * sx)),
            height=max(1, round(h * sy)),
        )


class ScreenSource:
    """Created on the main thread, but MSS is opened and closed on its worker."""

    def __init__(self, region, fps=60.0):
        if fps <= 0 or not math.isfinite(fps):
            raise ValueError("Capture FPS must be positive")
        self.region = dict(region)
        if self.region.get("width", 0) <= 0 or self.region.get("height", 0) <= 0:
            raise ValueError("Capture region must have positive dimensions")
        self.interval = 1 / fps
        self.screen = None
        self.number = 0

    def __call__(self):
        import mss

        if self.screen is None:
            self.screen = mss.MSS()
        start = monotonic()
        try:
            image = cv2.cvtColor(np.asarray(self.screen.grab(self.region)), cv2.COLOR_BGRA2BGR)
            if not image.size or not np.any(image):
                raise RuntimeError(
                    "Blank screen capture; check Screen Recording permission and region"
                )
        except Exception as exc:
            raise RuntimeError(
                f"Screen capture failed; check macOS Screen Recording permission: {exc}"
            ) from exc
        end = monotonic()
        self.number += 1
        frame = Frame(
            image,
            start,
            end,
            (end - start) * 1000,
            f"live/frame_{self.number:06d}.jpg",
            "monotonic",
        )
        sleep(max(0.0, self.interval - (monotonic() - start)))
        return frame

    def close(self):
        if self.screen is not None:
            self.screen.close()


# Timestamp-resampled diagnostic video.
class VideoRecorder:
    def __init__(self, path, fps=15):
        self.path = Path(path)
        if self.path.exists() or self.path.with_suffix(".json").exists():
            raise FileExistsError(self.path)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS must be positive")
        self.fps = fps
        self.writer = None
        self.first = self.last = None
        self.previous = None
        self.count = 0
        self.input_shape = None
        self.closed = False

    def write(self, image, timestamp):
        if self.closed:
            raise RuntimeError("Video recorder is closed")
        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
            or image.dtype != np.uint8
        ):
            raise ValueError("Expected nonempty uint8 BGR video frame")
        if not math.isfinite(timestamp) or (self.last is not None and timestamp < self.last):
            raise ValueError("Video timestamps must be finite and nondecreasing")
        if self.input_shape is not None and image.shape[:2] != self.input_shape:
            raise ValueError("Capture dimensions changed during video recording")
        h, w = image.shape[:2]
        scale = min(1.0, 960 / w)
        frame = cv2.resize(image, (max(2, round(w * scale)), max(2, round(h * scale))))
        # MP4 codecs require even dimensions. Pad rather than stretch the image.
        frame = cv2.copyMakeBorder(
            frame, 0, frame.shape[0] % 2, 0, frame.shape[1] % 2, cv2.BORDER_CONSTANT
        )
        if self.writer is None:
            self.input_shape = (h, w)
            self.first = timestamp
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = cv2.VideoWriter(
                str(self.path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                self.fps,
                (frame.shape[1], frame.shape[0]),
            )
            if not self.writer.isOpened():
                self.writer.release()
                self.writer = None
                raise OSError(f"Cannot open video encoder: {self.path}")
        target = int(math.floor((timestamp - self.first) * self.fps + 1e-7))
        # Hold the preceding frame across capture gaps; never speed up the footage.
        while self.count < target:
            self.writer.write(self.previous)
            self.count += 1
        if self.count == target:
            self.writer.write(frame)
            self.count += 1
        self.previous = frame
        self.last = timestamp

    def close(self):
        self.closed = True
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            self.path.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        fps=self.fps,
                        frames_written=self.count,
                        input_shape=self.input_shape,
                        source_duration_seconds=self.last - self.first,
                        playback_duration_seconds=self.count / self.fps,
                        note="Annotated preview, no audio. Width capped at 960 pixels; aspect preserved with even-dimension padding. Actual source timestamps drive constant-FPS resampling; gaps hold the preceding frame. Original screenshots are unchanged.",
                    ),
                    indent=2,
                )
                + "\n"
            )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.close()
        except Exception as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"Video cleanup also failed: {cleanup_error}")


# UI matching is independent of gameplay detection; missing boxes never mean death.
class GameOverDetector:
    def __init__(self, template, roi, threshold=0.94, confirmations=2, minimum_seconds=0.1,
                 normalize=False):
        self.template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        self.roi = tuple(roi)
        self.threshold = float(threshold)
        self.confirmations = int(confirmations)
        self.minimum_seconds = float(minimum_seconds)
        self.normalize = normalize
        if (self.template.size == 0 or self.template.std() < 5
                or len(self.roi) != 4 or not 0 <= self.roi[0] < self.roi[2] <= 1
                or not 0 <= self.roi[1] < self.roi[3] <= 1
                or not 0 < self.threshold <= 1 or self.confirmations < 1
                or not np.isfinite(self.minimum_seconds) or self.minimum_seconds < 0):
            raise ValueError("Invalid game-over template, ROI, or thresholds")
        self.reset()

    def reset(self):
        self.first_match = None
        self.count = 0

    def update(self, image, timestamp):
        height, width = image.shape[:2]
        x1, y1, x2, y2 = self.roi
        crop = image[round(y1 * height):round(y2 * height),
                     round(x1 * width):round(x2 * width)]
        if crop.size == 0:
            raise ValueError("Game-over ROI is empty")
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (self.template.shape[1], self.template.shape[0]))
        if self.normalize:
            score = max(0.0, cv2.matchTemplate(gray, self.template, cv2.TM_CCOEFF_NORMED).item())
        else:
            error = np.abs(gray.astype(np.float32) - self.template.astype(np.float32)).mean()
            score = float(1.0 - error / 255.0)
        if score >= self.threshold:
            if self.first_match is None:
                self.first_match = timestamp
            self.count += 1
        else:
            self.reset()
        done = (self.count >= self.confirmations and self.first_match is not None
                and timestamp - self.first_match >= self.minimum_seconds)
        return bool(done), score

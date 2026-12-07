"""YOLO inference, shared thresholds and timestamped obstacle association."""

from contextlib import contextmanager
import math
import os
from pathlib import Path
from threading import get_ident
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OBSTACLE_CHECKPOINT = ROOT / "models/class/best.pt"
DEFAULT_PLAYER_CHECKPOINT = ROOT / "models/player/best.pt"

CONFIDENCE = 0.5
# Selected on retained validation predictions, not an unseen accuracy estimate.
# Keep raw checkpoint/AP inference at CONFIDENCE; apply only to live detections.
LIVE_PILLAR_CONFIDENCE = 0.8


def default_device():
    """Retain macOS MPS acceleration and the portable CPU default elsewhere."""
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def live_detection_accepted(class_id, confidence, base_confidence=CONFIDENCE):
    """Apply the live class operating point without changing raw evaluation."""
    threshold = max(base_confidence, LIVE_PILLAR_CONFIDENCE) if class_id == 5 else base_confidence
    return confidence >= threshold


CLASS_NAMES = ('train', 'ground_barrier', 'overhead_barrier', 'bush', 'small_obstacle', 'pillar')
LEGACY_CLASS_NAMES = CLASS_NAMES[:3]
RAMP_TRAIN_ID = len(CLASS_NAMES)
SPLIT_TRAIN_CLASS_NAMES = ("blocking_train",) + CLASS_NAMES[1:] + ("ramp_train",)
TRAIN_CLASS_IDS = (0, RAMP_TRAIN_ID)


def validate_checkpoint_classes(names):
    """Reject silent class-ID remapping between checkpoint and game-state code."""
    if isinstance(names, dict):
        count = len(names)
        if all(index in names for index in range(count)):
            ordered = tuple(names[index] for index in range(count))
        elif all(str(index) in names for index in range(count)):
            ordered = tuple(names[str(index)] for index in range(count))
        else:
            raise ValueError("Checkpoint class IDs must be consecutive from zero")
    elif isinstance(names, (tuple, list)):
        ordered = tuple(names)
    else:
        raise ValueError("Checkpoint is missing usable class names")
    if ordered not in (LEGACY_CLASS_NAMES, CLASS_NAMES, SPLIT_TRAIN_CLASS_NAMES):
        raise ValueError(
            f"Checkpoint class IDs/names {ordered!r} are incompatible with "
            f"expected a known class order, including {SPLIT_TRAIN_CLASS_NAMES!r}"
        )
    return ordered


# Minimum normalized box bottom and width; proximity estimates, not meters.
NEARBY_LIMITS = {
    class_id: (0.65, 0.12) if class_id in TRAIN_CLASS_IDS else (0.55, 0.06)
    for class_id in range(len(SPLIT_TRAIN_CLASS_NAMES))
}


class IncompleteNMS(RuntimeError):
    """Postprocessing stopped before all predictions were processed."""


def nearby_indexes(predictions, image_shape):
    """Select confident, nearby candidates. Lane occupancy must be checked separately."""
    height, width = image_shape
    nearby = []
    for index, prediction in enumerate(predictions):
        if prediction["confidence"] < CONFIDENCE:
            continue
        limits = NEARBY_LIMITS.get(prediction["class_id"])
        if limits is None:
            continue
        left, top, right, bottom = prediction["xyxy"]
        min_bottom, min_width = limits
        if bottom >= min_bottom * height and right - left >= min_width * width:
            nearby.append(index)
    return nearby


def overlap(a, b):
    """Intersection-over-union: shared box area divided by total covered area."""
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


@contextmanager
def complete_nms():
    """Do not accept scores if Ultralytics abandons part of NMS processing."""
    from ultralytics.utils import LOGGER

    errors = []
    caller = get_ident()

    def watch(record):
        if record.thread == caller and "NMS time limit" in record.getMessage():
            errors.append(record.getMessage())
        return True

    LOGGER.addFilter(watch)
    try:
        yield
    finally:
        LOGGER.removeFilter(watch)
    if errors:
        raise IncompleteNMS("Incomplete NMS output: " + "; ".join(errors))


# Retained inference models and startup warmup.
def _load_model(path):
    # Ultralytics can otherwise install optional packages during import/use.
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    return YOLO(str(path))


def warm_models(detector, player_localizer, image, timestamp=0.0):
    """Warm retained YOLOs without touching engine or template-tracker histories.

    Use the actual capture shape; learned player localization applies its normal
    corridor crop. Outputs are deliberately discarded before gameplay begins.
    """
    from .player_vision import LearnedPlayerLocalizer

    started = perf_counter()
    detector.detect(image, timestamp)
    if isinstance(player_localizer, LearnedPlayerLocalizer):
        player_localizer.device = detector.device
        player_localizer.locate(image, timestamp)
    return (perf_counter() - started) * 1000


class Detector:
    def __init__(
        self,
        checkpoint=DEFAULT_OBSTACLE_CHECKPOINT,
        device="auto",
        imgsz=640,
        confidence=CONFIDENCE,
    ):
        path = Path(checkpoint)
        if not path.is_file():
            raise ValueError(f"Detector checkpoint does not exist: {path}")
        if imgsz <= 0 or not 0 <= confidence <= 1:
            raise ValueError("Invalid detector resolution/confidence")
        if device == "auto":
            device = default_device()
        self.device, self.imgsz, self.confidence = device, imgsz, confidence
        self.last_timings = {}
        self.image_shape = None
        self.fallback_reason = None
        try:
            self.model = _load_model(path)
            self.class_names = validate_checkpoint_classes(self.model.names)
        except Exception as exc:
            raise RuntimeError(f"Cannot load detector {path}: {exc}") from exc

    def detect(self, image, timestamp):
        # Import at call time: state contracts use class constants in this module.
        from .state import Detection

        if (
            not isinstance(image, np.ndarray)
            or image.ndim != 3
            or image.shape[2] != 3
            or not image.size
            or image.dtype != np.uint8
        ):
            raise ValueError("Expected nonempty uint8 BGR frame")
        if not math.isfinite(timestamp):
            raise ValueError("Timestamp must be finite")
        self.image_shape = image.shape[:2]
        start = perf_counter()

        def predict():
            # A cold postprocessing timeout is not evidence of an MPS backend error.
            for attempt in range(2):
                try:
                    with complete_nms():
                        return self.model.predict(
                            image,
                            imgsz=self.imgsz,
                            conf=self.confidence,
                            device=self.device,
                            verbose=False,
                        )[0]
                except IncompleteNMS:
                    if attempt:
                        raise

        try:
            result = predict()
        except IncompleteNMS:
            raise
        except Exception as exc:
            if self.device != "mps":
                raise RuntimeError(f"Detector inference failed: {exc}") from exc
            self.fallback_reason = str(exc)
            self.device = "cpu"
            self.model.to("cpu")
            try:
                result = predict()
            except Exception as cpu_exc:
                raise RuntimeError(f"Detector CPU fallback failed: {cpu_exc}") from cpu_exc
        boxes = result.boxes
        detections = []
        # Copy model tensors into ordinary Python values for the rest of the engine.
        for class_id, confidence, box in zip(
            boxes.cls.cpu().numpy(), boxes.conf.cpu().numpy(), boxes.xyxy.cpu().numpy()
        ):
            if int(class_id) < 0 or int(class_id) >= len(self.class_names):
                raise RuntimeError(f"Unexpected detector class ID {class_id}")
            if not live_detection_accepted(int(class_id), float(confidence), self.confidence):
                continue
            detection = Detection(
                int(class_id), float(confidence), tuple(map(float, box)), float(timestamp)
            )
            detections.append(detection)
        self.last_timings = {stage + "_ms": float(result.speed.get(stage, 0))
                             for stage in ("preprocess", "inference", "postprocess")}
        self.last_timings.update(total_ms=(perf_counter() - start) * 1000, device=self.device)
        return detections


# Match observations conservatively; ambiguous candidates remain uncertain.
class ObstacleTracker:
    def __init__(
        self,
        max_age=0.6,
        history_size=12,
        iou_threshold=0.15,
        ambiguity_margin=0.08,
        max_tracks=128,
    ):
        if (
            not isinstance(max_age, (int, float))
            or isinstance(max_age, bool)
            or not math.isfinite(max_age)
            or max_age <= 0
        ):
            raise ValueError("Track lifetime must be finite and positive")
        for value in (history_size, max_tracks):
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(
                    "History size and track capacity must be positive integers (history >=2)"
                )
        if history_size < 2 or max_tracks < 1:
            raise ValueError(
                "History size and track capacity must be positive integers (history >=2)"
            )
        if (
            not math.isfinite(iou_threshold)
            or not 0 < iou_threshold <= 1
            or not math.isfinite(ambiguity_margin)
            or not 0 <= ambiguity_margin <= 1
        ):
            raise ValueError("Invalid tracker matching thresholds")
        self.max_age, self.history_size = max_age, history_size
        self.iou_threshold, self.ambiguity_margin = iou_threshold, ambiguity_margin
        self.max_tracks = max_tracks
        self._tracks = {}
        self._next_id = 1
        self._timestamp = None
        self.metrics = dict(
            created=0,
            expired=0,
            lost_events=0,
            ambiguous_associations=0,
            capacity_evictions=0,
            id_switches=None,
            id_switch_proxy="ambiguous_associations; no identity ground truth",
        )

    def update(self, detections, timestamp, image_shape):
        from .state import Track

        if not math.isfinite(timestamp) or (
            self._timestamp is not None and timestamp < self._timestamp
        ):
            raise ValueError("Tracking timestamps must be finite and nondecreasing")
        if len(image_shape) < 2 or min(image_shape[:2]) <= 0:
            raise ValueError("Invalid image dimensions")
        self._timestamp = timestamp
        for ident, track in list(self._tracks.items()):
            if timestamp - track.last_seen > self.max_age:
                del self._tracks[ident]
                self.metrics["expired"] += 1
        candidates = []
        for ident, track in self._tracks.items():
            track.association_ambiguous = False
            predicted = track.bbox
            if len(track.history) >= 2:
                t0, b0 = track.history[-2]
                t1, b1 = track.history[-1]
                dt = t1 - t0
                if dt > 0:
                    horizon = min(timestamp - t1, self.max_age)
                    # Extrapolate each box edge from the last two observations.
                    predicted = [end + (end - start) / dt * horizon
                                 for start, end in zip(b0, b1)]
            for j, detection in enumerate(detections):
                if detection.class_id != track.class_id:
                    continue
                score = max(
                    overlap(predicted, detection.bbox), overlap(track.bbox, detection.bbox) * 0.8
                )
                if score >= self.iou_threshold:
                    candidates.append((score, ident, j))
        ambiguous_tracks = set()
        ambiguous_detections = set()
        for score, ident, j in candidates:
            alternatives = []
            for other_score, other_track, other_detection in candidates:
                same_track = other_track == ident and other_detection != j
                same_detection = other_detection == j and other_track != ident
                if same_track or same_detection:
                    alternatives.append(other_score)
            if alternatives and abs(score - max(alternatives)) <= self.ambiguity_margin:
                ambiguous_tracks.add(ident)
                ambiguous_detections.add(j)
        self.metrics["ambiguous_associations"] += len(ambiguous_detections)
        used_tracks = set()
        used_detections = set()
        for score, ident, j in sorted(candidates, reverse=True):
            if (
                ident in used_tracks
                or j in used_detections
                or ident in ambiguous_tracks
                or j in ambiguous_detections
            ):
                continue
            track = self._tracks[ident]
            detection = detections[j]
            track.bbox = detection.bbox
            track.confidence = detection.confidence
            track.last_seen = timestamp
            track.missed = False
            track.history.append((timestamp, detection.bbox))
            track.history = track.history[-self.history_size :]
            if len(track.history) >= 2:
                t0, b0 = track.history[0]
                t1, b1 = track.history[-1]
                track.velocity_y = (b1[3] - b0[3]) / (t1 - t0) if t1 > t0 else None
            used_tracks.add(ident)
            used_detections.add(j)
        for ident, track in self._tracks.items():
            if ident not in used_tracks:
                if not track.missed:
                    self.metrics["lost_events"] += 1
                track.missed = True
                track.velocity_y = None
                track.association_ambiguous = ident in ambiguous_tracks
        for j, detection in enumerate(detections):
            if j in used_detections:
                continue
            ident = self._next_id
            self._next_id += 1
            self._tracks[ident] = Track(
                ident,
                detection.class_id,
                detection.bbox,
                detection.confidence,
                timestamp,
                timestamp,
                history=[(timestamp, detection.bbox)],
                association_ambiguous=j in ambiguous_detections,
            )
            self.metrics["created"] += 1
        while len(self._tracks) > self.max_tracks:
            # Evict missing tracks first, then the oldest observation.
            def eviction_order(ident):
                track = self._tracks[ident]
                return not track.missed, track.last_seen, ident

            ident = min(self._tracks, key=eviction_order)
            del self._tracks[ident]
            self.metrics["capacity_evictions"] += 1
        # Track IDs are the dictionary keys, so no custom sorting function is needed.
        return [self._tracks[ident] for ident in sorted(self._tracks)]

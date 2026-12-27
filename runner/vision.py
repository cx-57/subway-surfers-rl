"""Direct detector adapters, retaining the user's trained weights."""
import os
from math import isfinite
from pathlib import Path
from time import monotonic

from .policy import Box


def detection_rows(obstacles, players):
    """Read packed [xyxy, optional track id, confidence, class] rows once per device."""
    if obstacles.device.type == "cpu":
        # No transfer or concatenation needed for host tensors.
        return obstacles.tolist(), players.tolist()
    if not len(players):
        return obstacles.tolist(), []
    if not len(obstacles):
        return [], players.tolist()
    import torch
    rows = torch.cat((obstacles, players), dim=0).tolist()
    return rows[:len(obstacles)], rows[len(obstacles):]


def decode_boxes(rows, names, shape, offset=0, minimum=.35):
    h, w = shape[:2]
    output = []
    for row in rows:
        coords, score, cls = row[:4], row[-2], row[-1]
        if not all(isfinite(v) for v in (*coords,score,cls)):
            continue
        kind = names[int(cls)]
        if score < (.80 if kind == "pillar" else minimum):
            continue
        x1, y1, x2, y2 = coords
        xyxy = (max(0., (x1 + offset) / w), max(0., y1 / h),
                min(1., (x2 + offset) / w), min(1., y2 / h))
        if xyxy[0] < xyxy[2] and xyxy[1] < xyxy[3]:
            output.append(Box(kind, float(score), xyxy))
    return output


def boxes_from_result(result, names, shape, offset=0, minimum=.35):
    return decode_boxes(result.boxes.data.tolist(), names, shape, offset, minimum)


class Vision:
    def __init__(self, root, device="auto", imgsz=640):
        os.environ["YOLO_AUTOINSTALL"] = "false"
        import torch
        from ultralytics import YOLO
        from ultralytics.utils import LOGGER
        import logging

        self.nms_failed = False
        class Watch(logging.Filter):
            def filter(inner, record):
                if "NMS time limit" in record.getMessage():
                    self.nms_failed = True
                return True
        self.log = LOGGER
        self.watch = Watch()
        self.log.addFilter(self.watch)
        # The predictor resets intra-op threads when it selects a device.
        # Apply the budget again in its worker before each forward pass.
        self.threads = int(os.getenv("YOLO_CPU_THREADS", "1"))
        if self.threads < 1:
            raise ValueError("YOLO_CPU_THREADS must be a positive integer")
        def limit_threads(_):
            if torch.get_num_threads() != self.threads:
                torch.set_num_threads(self.threads)
        limit_threads(None)
        self.device = ("mps" if torch.backends.mps.is_available() else
                       "cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.imgsz = imgsz or (512 if self.device == "cpu" else 640)
        root = Path(root)
        obstacle_path, player_path = root / "models/class/best.pt", root / "models/player/best.pt"
        if not obstacle_path.is_file() or not player_path.is_file():
            raise FileNotFoundError("Both existing models/class/best.pt and models/player/best.pt are required")
        self.obstacles = YOLO(str(obstacle_path))
        self.player = YOLO(str(player_path))
        for model in (self.obstacles, self.player):
            model.add_callback("on_predict_start", limit_threads)
        allowed = {"train", "blocking_train", "ground_barrier", "overhead_barrier",
                   "bush", "small_obstacle", "pillar", "ramp_train"}
        if (not set(self.obstacles.names.values()) <= allowed
                or not set(self.obstacles.names.values()) & {"train", "blocking_train"}
                or set(self.player.names.values()) != {"player"}):
            raise ValueError("Unexpected detector classes; refusing silent remapping")

    def infer(self, image):
        self.nms_failed = False
        self.infer_start = monotonic()
        obstacles = self.obstacles.predict(image, imgsz=self.imgsz, conf=.35, device=self.device,
                                        verbose=False, max_det=30)[0]
        self.player_start = monotonic()
        w = image.shape[1]
        left, right = int(w * .28), int(w * .72)
        player = self.player.predict(image[:, left:right], imgsz=384, conf=.15, max_det=1,
                                     device=self.device, verbose=False)[0]
        if self.nms_failed:
            raise RuntimeError("Detector NMS exceeded its time limit")
        # Both results belong to this frame. Submit both detector calls before
        # reading any box coordinates into Python, including on Apple Silicon.
        self.box_start = monotonic()
        obj, person = obstacles.boxes.data, player.boxes.data
        self.box_bytes = obj.nbytes + person.nbytes
        objects, people = detection_rows(obj, person)
        boxes = decode_boxes(objects, obstacles.names, image.shape)
        players = decode_boxes(people, player.names, image.shape, offset=left, minimum=.25)
        self.box_end = monotonic()
        self.box_unpack_ms = (self.box_end - self.box_start) * 1000
        return (players[0] if players else None), boxes

    def close(self):
        self.log.removeFilter(self.watch)

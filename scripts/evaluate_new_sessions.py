"""Compare saved checkpoints on the reviewed, held-out recording."""

import json
from pathlib import Path
import sys
import time

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.detection import complete_nms, SPLIT_TRAIN_CLASS_NAMES
from scripts.evaluate import match_objects

ROOT = Path(__file__).resolve().parents[1]


def main():
    from ultralytics import YOLO

    dataset = ROOT / "data/obstacles"
    review = json.loads((ROOT / "models/evaluation/new_sessions_review/session_1795833504870170000/annotations.json").read_text())
    reports = {}
    for checkpoint in ("models/training/weights/best.pt", "models/train_split/best.pt", "models/obstacle_refit/best.pt"):
        model = YOLO(str(ROOT / checkpoint))
        counts = {name: dict(tp=0, fp=0, fn=0) for name in SPLIT_TRAIN_CLASS_NAMES}
        elapsed = 0
        for frame in review["frames"]:
            name = "session_1795833504870170000_" + Path(frame["image"]).name
            image = cv2.imread(str(dataset / "images" / name))
            if image is None:
                raise ValueError("Missing held-out image")
            start = time.perf_counter()
            with complete_nms():
                boxes = model.predict(image, imgsz=640, conf=0.5, device="mps", verbose=False)[0].boxes
            elapsed += time.perf_counter() - start
            predictions = []
            for class_id, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
                predictions.append(dict(class_id=int(class_id), confidence=score, xyxy=box))
            matched, extra = match_objects(frame["boxes"], predictions)
            for truth, match in zip(frame["boxes"], matched):
                counts[SPLIT_TRAIN_CLASS_NAMES[truth["class_id"]]]["fn" if match is None else "tp"] += 1
            for index in extra:
                counts[SPLIT_TRAIN_CLASS_NAMES[predictions[index]["class_id"]]]["fp"] += 1
        for row in counts.values():
            row["recall"] = row["tp"] / (row["tp"] + row["fn"]) if row["tp"] + row["fn"] else None
            row["precision"] = row["tp"] / (row["tp"] + row["fp"]) if row["tp"] + row["fp"] else None
        reports[checkpoint] = dict(images=len(review["frames"]), confidence=0.5, iou=0.5, classes=counts,
                                   mean_inference_ms=1000 * elapsed / len(review["frames"]))
        print(checkpoint, counts, flush=True)
    output = ROOT / "models/evaluation/new_sessions_review/evaluation.json"
    output.write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()

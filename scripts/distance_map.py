"""Fresh distance-ROI AP50 on reviewed holdouts whose source images are retained."""

import argparse
import json
from pathlib import Path
import sys
from time import time_ns

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.detection import CLASS_NAMES, DEFAULT_OBSTACLE_CHECKPOINT, nearby_indexes, complete_nms
from scripts.evaluate import match_objects, write_json
from scripts.train import ROOT, file_sha256


def score_records(records, distance=True, names=CLASS_NAMES):
    from ultralytics.utils.metrics import ap_per_class

    true_positive, scores, classes, targets = [], [], [], []
    for record in records:
        truth, predictions = record["truth"], record["predictions"]
        if distance:
            truth = select_nearby(truth, record["image_shape"])
            predictions = select_nearby(predictions, record["image_shape"])
        matched, _ = match_objects(truth, predictions)
        hits = set(matched)
        hits.discard(None)
        for i, p in enumerate(predictions):
            true_positive.append([i in hits])
            scores.append(p["confidence"])
            classes.append(p["class_id"])
        for obj in truth:
            targets.append(obj["class_id"])
    values = ap_per_class(
        np.asarray(true_positive, dtype=bool).reshape(-1, 1),
        np.asarray(scores),
        np.asarray(classes),
        np.asarray(targets),
        names=dict(enumerate(names)),
    )
    ap, class_ids = values[5], values[6]
    per_class = {}
    for index, class_id in enumerate(class_ids):
        per_class[str(int(class_id))] = dict(
            objects=targets.count(int(class_id)), ap50=float(ap[index, 0])
        )
    return dict(
        map50=float(ap.mean()) if ap.size else None,
        per_class=per_class,
        predictions=len(scores),
        frames=len(records),
        objects=len(targets),
    )


def select_nearby(objects, image_shape):
    """AP sweeps confidence; use geometry alone when selecting its distance subset."""
    candidates = []
    for obj in objects:
        candidates.append(dict(obj, confidence=1.0))
    selected = []
    for index in nearby_indexes(candidates, image_shape):
        selected.append(objects[index])
    return selected


def evaluate_distance(checkpoint, dataset):
    """Score nearby labels and predictions with the live geometry thresholds."""
    from ultralytics import YOLO
    import torch
    from agent.detection import CONFIDENCE, validate_checkpoint_classes

    checkpoint, dataset = Path(checkpoint).resolve(), Path(dataset).resolve()
    config = json.loads(dataset.read_text())
    listing = dataset.parent / config["val"]
    paths = []
    for line in listing.read_text().splitlines():
        path = Path(line)
        paths.append(path if path.is_absolute() else listing.parent / path)
    model = YOLO(str(checkpoint))
    names = validate_checkpoint_classes(model.names)
    records = []
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    checksum = file_sha256(checkpoint)
    for path in paths:
        with complete_nms():
            result = model.predict(
                str(path), imgsz=640, conf=0.001, iou=0.7, max_det=300,
                device=device, verbose=False,
            )[0]
        if len(result.boxes) >= 300:
            raise RuntimeError("Detection cap reached; AP would be incomplete")
        height, width = result.orig_shape
        label = path.parent.parent / "labels" / path.with_suffix(".txt").name
        truth = []
        for line in label.read_text().splitlines():
            class_id, x, y, w, h = map(float, line.split())
            if int(class_id) != class_id or not 0 <= class_id < len(names):
                raise ValueError("Label class differs from checkpoint")
            truth.append(dict(class_id=int(class_id), xyxy=[
                (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]))
        predictions = []
        for class_id, score, box in zip(
            result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
        ):
            predictions.append(dict(class_id=int(class_id), confidence=score, xyxy=box))
        records.append(dict(image=str(path), image_shape=[height, width],
                            truth=truth, predictions=predictions))
        if len(records) % 50 == 0:
            print("Validated", len(records), "/", len(paths), flush=True)
    if checksum != file_sha256(checkpoint):
        raise ValueError("Checkpoint changed during evaluation")
    distance = score_records(records, names=names)
    live_records = []
    for record in records:
        live_records.append(dict(record, predictions=[
            p for p in record["predictions"] if p["confidence"] >= CONFIDENCE]))
    live = score_records(live_records, names=names)
    summary = dict(checkpoint=str(checkpoint), checkpoint_sha256=checksum,
                   dataset=str(dataset), primary_metric="distance_map50",
                   distance=distance, live_confidence_50=live,
                   class_names=list(names),
                   protocol="Identical observe_live class-specific bottom/width geometry on labels and predictions. AP sweeps confidence from 0.001. Live-confidence result retains predictions at 0.50. IoU matching 0.50; NMS IoU 0.70.")
    output = ROOT / f"models/evaluation/distance_map50_{time_ns()}"
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    for index, name in enumerate(names):
        entry = distance["per_class"].get(str(index))
        print(name, entry, flush=True)
    print("Distance mAP50:", distance["map50"], "Saved:", output, flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT_OBSTACLE_CHECKPOINT)
    parser.add_argument("dataset", type=Path, nargs="?", default=ROOT / "data/combined/dataset.yaml")
    args = parser.parse_args(argv)
    return evaluate_distance(args.checkpoint, args.dataset)


if __name__ == "__main__":
    main()

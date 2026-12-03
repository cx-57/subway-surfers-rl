"""Detection evaluation and stress testing on reviewed validation images."""

import argparse
import hashlib
import json
from operator import methodcaller
from pathlib import Path
import platform
import sys
from time import perf_counter, time_ns

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.detection import (
    CLASS_NAMES, CONFIDENCE, DEFAULT_OBSTACLE_CHECKPOINT, nearby_indexes, overlap,
    complete_nms, default_device, live_detection_accepted, validate_checkpoint_classes,
)
from scripts.train import ROOT, file_sha256


def barrier_strokes(predictions, image_shape):
    """Suggest keys per nearby barrier; check player path and timing before sending."""
    strokes = {1: ("up", "jump"), 2: ("down", "roll"), 3: ('up', 'jump'), 4: ('up', 'jump')}
    recommendations = []
    for index in nearby_indexes(predictions, image_shape):
        stroke = strokes.get(predictions[index]["class_id"])
        if stroke is not None:
            key, action = stroke
            recommendations.append(dict(prediction_index=index, key=key, action=action))
    return recommendations


def write_json(path, value):
    # Ultralytics includes NumPy integer scalars in some metric summaries.
    path.write_text(json.dumps(value, indent=2, default=methodcaller("item")) + "\n")


def predict_frames(model, image_list, device):
    with complete_nms():
        # A Python list bypasses file-loader batching. Pass the split file itself.
        yield from model.predict(
            str(image_list),
            imgsz=640,
            batch=2,
            device=device,
            conf=CONFIDENCE,
            iou=0.7,
            max_det=300,
            half=False,
            augment=False,
            stream=True,
            verbose=False,
        )


def check_coverage(expected, seen):
    """Reject incomplete, duplicated or unexpected inference results."""
    if (
        len(expected) != len(set(expected))
        or len(seen) != len(set(seen))
        or set(expected) != set(seen)
    ):
        raise ValueError("Prediction coverage does not match the requested split.")


def match_objects(truth, predictions, iou_threshold=0.5):
    """Match each detection once, in confidence order; duplicates remain errors."""
    matched = [None] * len(truth)
    false_positives = []

    def confidence_order(index):
        return -predictions[index]["confidence"]

    for index in sorted(range(len(predictions)), key=confidence_order):
        prediction = predictions[index]
        choices = []
        for truth_index, obj in enumerate(truth):
            if matched[truth_index] is None and obj["class_id"] == prediction["class_id"]:
                choices.append((overlap(obj["xyxy"], prediction["xyxy"]), truth_index))
        score, target = max(choices, default=(0, -1))
        if target >= 0 and score >= iou_threshold:
            matched[target] = index
        else:
            false_positives.append(index)
    return matched, false_positives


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
    candidates = [dict(obj, confidence=1.0) for obj in objects]
    return [objects[index] for index in nearby_indexes(candidates, image_shape)]


def evaluate_distance(checkpoint, dataset):
    """Score nearby labels and predictions with the live geometry thresholds."""
    from ultralytics import YOLO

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
    device = default_device()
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


# Optional image stress conditions use the same matching and proximity metric.
def validation_frames(dataset):
    """Resolve only declared validation sources; verify original pixels and labels."""
    dataset = Path(dataset).resolve()
    config = json.loads(dataset.read_text())
    manifest = json.loads((dataset.parent / "manifest.json").read_text())
    entries = {frame["image"]: frame for frame in manifest["frames"]}
    available, missing = [], []
    listing = dataset.parent / config["val"]
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        name = Path(line).name
        entry = entries[name]
        if entry["split"] != "val":
            raise ValueError(f"Non-validation frame in validation list: {name}")
        image = listing.parent / line
        if not image.is_file():
            image = ROOT / entry["source"]
        label = dataset.parent / "labels" / Path(name).with_suffix(".txt")
        if not image.is_file():
            missing.append(name)
            continue
        if file_sha256(image) != entry["sha256"]:
            raise ValueError(f"Manifest hash mismatch: {image}")
        # Git can check text labels out as CRLF on Windows; preserve image bytes.
        label_hash = hashlib.sha256(label.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if label_hash != entry["label_sha256"]:
            raise ValueError(f"Manifest hash mismatch: {label}")
        available.append((image, label))
    return available, missing


def transform(image, condition):
    """Keep coordinates unchanged; never write transformed source images."""
    if condition == "original":
        return image
    if condition == "dim":
        return np.round(image.astype(np.float32) * 0.6).astype(np.uint8)
    if condition == "bright":
        return np.clip(image.astype(np.float32) * 1.4, 0, 255).astype(np.uint8)
    if condition == "blur":
        return cv2.GaussianBlur(image, (5, 5), 1.5)
    if condition == "half_resolution":
        height, width = image.shape[:2]
        small = cv2.resize(image, (max(1, width // 2), max(1, height // 2)),
                           interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    raise ValueError(f"Unknown condition: {condition}")


def operating_counts(records, names):
    counts = {str(i): dict(name=name, tp=0, fp=0, fn=0) for i, name in enumerate(names)}
    for record in records:
        truth = select_nearby(record["truth"], record["image_shape"])
        predictions = select_nearby([
            p for p in record["predictions"]
            if live_detection_accepted(p["class_id"], p["confidence"])
        ], record["image_shape"])
        matched, extras = match_objects(truth, predictions)
        for obj, match in zip(truth, matched):
            counts[str(obj["class_id"])]["fn" if match is None else "tp"] += 1
        for index in extras:
            counts[str(predictions[index]["class_id"])]["fp"] += 1
    for row in counts.values():
        tp, fp, fn = row["tp"], row["fp"], row["fn"]
        row["precision"] = tp / (tp + fp) if tp + fp else None
        row["recall"] = tp / (tp + fn) if tp + fn else None
    return counts


def benchmark(args):
    import torch
    import ultralytics
    from ultralytics import YOLO

    frames, missing = validation_frames(args.dataset)
    if missing and not args.available_only:
        raise ValueError(f"Missing {len(missing)} validation images; restore them or explicitly "
                         "use --available-only for a partial regression benchmark")
    if not frames:
        raise ValueError("No validation images available")
    model = YOLO(str(args.checkpoint))
    if model.task != "detect":
        raise ValueError("This benchmark requires a bounding-box detection checkpoint")
    names = validate_checkpoint_classes(model.names)
    checksum = file_sha256(args.checkpoint)
    device = default_device()
    output = ROOT / "models/evaluation" / f"robustness_{time_ns()}"
    output.mkdir(parents=True)
    summary = dict(
        checkpoint=str(args.checkpoint), checkpoint_sha256=checksum,
        dataset=str(args.dataset), task=model.task, class_names=list(names),
        frames=len(frames), missing=missing, partial=bool(missing),
        versions=dict(python=sys.version, torch=torch.__version__,
                      ultralytics=ultralytics.__version__, platform=platform.platform()),
        device=device, conditions={},
        protocol="imgsz=640, confidence=0.001, NMS IoU=0.7, matching IoU=0.5. "
                 "Nearby AP uses identical geometry on truth and predictions. Live counts "
                 "use confidence 0.5, pillar 0.8. Synthetic stress; not unseen generalization.",
    )
    print(f"Available validation: {len(frames)}; missing: {len(missing)}; output: {output}", flush=True)
    for condition in ("original", "dim", "bright", "blur", "half_resolution"):
        records, timings = [], []
        for index, (path, label) in enumerate(frames):
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot decode {path}")
            height, width = image.shape[:2]
            truth = []
            for line in label.read_text().splitlines():
                class_id, x, y, w, h = map(float, line.split())
                if class_id != int(class_id) or not 0 <= class_id < len(names):
                    raise ValueError(f"Invalid class in {label}")
                truth.append(dict(class_id=int(class_id), xyxy=[
                    (x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height]))
            changed = transform(image, condition)
            started = perf_counter()
            with complete_nms():
                result = model.predict(changed, imgsz=640, conf=0.001, iou=0.7,
                                       max_det=300, device=device, verbose=False)[0]
            timings.append((perf_counter() - started) * 1000)
            if len(result.boxes) >= 300:
                raise RuntimeError("Detection cap reached")
            predictions = [dict(class_id=int(c), confidence=s, xyxy=b) for c, s, b in zip(
                result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist())]
            records.append(dict(image=str(path), image_shape=[height, width],
                                truth=truth, predictions=predictions))
            if (index + 1) % 100 == 0:
                print(condition, index + 1, "/", len(frames), flush=True)
        write_json(output / f"{condition}.json", records)
        summary["conditions"][condition] = dict(
            nearby=score_records(records, names=names),
            full_frame=score_records(records, distance=False, names=names),
            live_nearby=operating_counts(records, names),
            warm_median_ms=float(np.median(timings[1:])),
        )
        write_json(output / "summary.json", summary)
        print(condition, summary["conditions"][condition]["nearby"], flush=True)
    if file_sha256(args.checkpoint) != checksum:
        raise ValueError("Checkpoint changed during benchmark")
    summary["status"] = "complete"
    write_json(output / "summary.json", summary)


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "benchmark":
        parser = argparse.ArgumentParser(description="Stress-test the detector.")
        parser.add_argument("--checkpoint", type=Path, default=DEFAULT_OBSTACLE_CHECKPOINT)
        parser.add_argument("--dataset", type=Path, default=ROOT / "data/combined/dataset.yaml")
        parser.add_argument("--available-only", action="store_true")
        return benchmark(parser.parse_args(arguments[1:]))
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use benchmark for optional image stress tests.")
    parser.add_argument("checkpoint", type=Path, nargs="?", default=DEFAULT_OBSTACLE_CHECKPOINT)
    parser.add_argument("dataset", type=Path, nargs="?", default=ROOT / "data/combined/dataset.yaml")
    args = parser.parse_args(arguments)
    return evaluate_distance(args.checkpoint, args.dataset)


if __name__ == "__main__":
    main()

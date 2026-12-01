"""Audit retained validation images and stress-test bounding-box detection offline."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter, time_ns

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.detection import (
    DEFAULT_OBSTACLE_CHECKPOINT, complete_nms, live_detection_accepted,
    validate_checkpoint_classes, default_device,
)
from scripts.distance_map import score_records, select_nearby
from scripts.evaluate import match_objects, write_json
from scripts.train import ROOT, file_sha256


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_OBSTACLE_CHECKPOINT)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/combined/dataset.yaml")
    parser.add_argument("--available-only", action="store_true")
    benchmark(parser.parse_args())


if __name__ == "__main__":
    main()

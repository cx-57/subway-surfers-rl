"""Train the seven-class obstacle detector and validate reviewed dataset inputs."""

import argparse
import json
import hashlib
import math
import os
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.detection import CLASS_NAMES, SPLIT_TRAIN_CLASS_NAMES, complete_nms, default_device, validate_checkpoint_classes

# Keep settings here instead of adding command-line options.
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/training"
IMAGE_SIZE = 640
BATCH_SIZE = 2
FRAME_STEP = 3
TRAIN_END = 780
VAL_START = 850
# Fine-tune the existing model; a separate run keeps the first model intact.
MODEL = ROOT / "models/7class_seed/best.pt"
ACTIVE_DATASET = ROOT / "data/combined/dataset.yaml"
LEARNING_RATE = 0.0003


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_labels(path, class_count=len(CLASS_NAMES)):
    """Read YOLO labels; reject invalid classes, sizes and visible bounds."""
    rows = []
    for line in path.read_text().splitlines():
        values = list(map(float, line.split()))
        if len(values) != 5:
            raise ValueError(f"Invalid YOLO row in {path}: {line}")
        for value in values:
            if not math.isfinite(value):
                raise ValueError(f"Invalid YOLO row in {path}: {line}")
        c, x, y, w, h = values
        if (
            c != int(c) or not 0 <= c < class_count
            or w <= 0
            or h <= 0
            or min(x - w / 2, y - h / 2) < -1e-6
            or max(x + w / 2, y + h / 2) > 1 + 1e-6
        ):
            raise ValueError(f"Invalid YOLO bounds/class in {path}: {line}")
        rows.append(values)
    return rows


def verify_images(batch=DATA):
    """Compare every original screenshot with its recorded SHA256 fingerprint."""
    manifest = json.loads((batch / "manifest.json").read_text())
    frames = manifest.get("all_source_frames", manifest["frames"])
    for frame in frames:
        paths = [batch / "images" / frame["image"]]
        if "source" in frame:
            source = ROOT / frame['source']
            # GitHub shares the curated original; the full raw clip is optional.
            if source.is_file() and source != paths[0]:
                paths.append(source)
        for path in paths:
            if file_sha256(path) != frame["sha256"]:
                raise ValueError(f"Original image changed: {path}")
    return len(frames)


def training_settings():
    """One conservative training configuration; existing checkpoints stay intact."""
    return dict(
        epochs=10,
        patience=0,
        time=None,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        seed=42,
        optimizer="AdamW",
        lr0=LEARNING_RATE,
        warmup_epochs=1,
        mosaic=0,
        close_mosaic=3,
        scale=0.2,
        translate=0.05,
        mixup=0,
        cutmix=0,
        degrees=0,
        perspective=0,
        flipud=0,
    )


def prepare_data(batch=DATA, output=DATA):
    """Write image lists without copying images or changing their labels."""
    manifest = json.loads((batch / "manifest.json").read_text())
    if "splits" in manifest:
        # These images were already sampled before cleanup. Never sample them twice.
        selected = manifest["splits"]
        if set(selected["train"]) & set(selected["val"]):
            raise ValueError("Training and validation splits overlap")
        by_name = {}
        for frame in manifest["frames"]:
            by_name[frame["image"]] = frame
        groups = {}
        for split in ("train", "val"):
            groups[split] = []
            names = selected[split]
            if len(names) != len(set(names)):
                raise ValueError("Duplicate image in split")
            for name in names:
                frame = by_name[name]
                if frame.get("annotation_uncertain") or not frame.get("training_eligible", True):
                    raise ValueError("Excluded frame in saved split: " + name)
                groups[split].append(frame)
        training, validation = groups["train"], groups["val"]
    else:
        frames = []
        for frame in manifest["frames"]:
            if frame["training_eligible"] is True:
                frames.append(frame)
        frames.sort(key=source_frame_number)
        # Neighboring frames are almost identical. Keep one in three for training.
        training, validation = [], []
        for frame in frames:
            if frame["source_frame"] <= TRAIN_END:
                training.append(frame)
            if frame["source_frame"] >= VAL_START and not frame.get("annotation_uncertain", False):
                validation.append(frame)
        # A later time block and a gap reduce overlap; this is still one session.
        # Filter after sampling so an uncertain frame does not shift later selections.
        sampled = training[::FRAME_STEP]
        training = []
        for frame in sampled:
            if not frame.get("annotation_uncertain", False):
                training.append(frame)
    if not training or not validation:
        raise ValueError("Need usable frames in both training and validation time ranges.")
    train_hashes = set()
    for frame in training:
        if "sha256" in frame:
            train_hashes.add(frame["sha256"])
    for frame in validation:
        if "sha256" in frame and frame["sha256"] in train_hashes:
            raise ValueError("An identical screenshot occurs in training and validation.")

    # Force a fresh label scan even when coordinate edits keep the same file size.
    (batch / "labels.cache").unlink(missing_ok=True)

    output.mkdir(parents=True, exist_ok=True)
    for name, group in [("train", training), ("val", validation)]:
        images = []
        for frame in group:
            image = batch / "images" / frame["image"]
            label = batch / "labels" / Path(frame["image"]).with_suffix(".txt")
            if not image.is_file() or not label.is_file():
                raise FileNotFoundError(f'Missing image or label: {frame["image"]}')
            if not read_labels(label) and not frame.get("verified_background", False):
                raise ValueError(f"Empty label needs a visual background review: {label}")
            # Keep /images/ in the path so YOLO finds the matching /labels/ file.
            # YOLO resolves ./ paths relative to this split file, on any computer.
            images.append('./' + os.path.relpath(image.absolute(), output.absolute()))
        (output / f"{name}.txt").write_text("\n".join(images) + "\n")

    # JSON is valid YAML and safely handles spaces in paths and class names.
    config = output / "dataset.yaml"
    config.write_text(
        json.dumps(
            dict(
                train='train.txt',
                val='val.txt',
                names=(batch / "classes.txt").read_text().splitlines(),
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Training: {len(training)} frames; validation: {len(validation)} frames.")
    print("Validation includes an older chronological block and a continuation clip; collect a truly independent test recording.")
    return config


def source_frame_number(frame):
    return frame["source_frame"]


def check_coverage(expected, seen):
    """Reject incomplete, duplicated or unexpected inference results."""
    if (
        len(expected) != len(set(expected))
        or len(seen) != len(set(seen))
        or set(expected) != set(seen)
    ):
        raise ValueError("Prediction coverage does not match the requested split.")


def dataset_frames(dataset, split, root=ROOT, source_fallback=False):
    """Verify split coverage, original image bytes and recorded label hashes."""
    dataset = Path(dataset).resolve()
    config = json.loads(dataset.read_text())
    manifest = json.loads((dataset.parent / "manifest.json").read_text())
    entries = {frame["image"]: frame for frame in manifest["frames"]}
    available, missing = [], []
    listing = dataset.parent / config[split]
    seen = set()
    for line in listing.read_text().splitlines():
        if not line.strip():
            continue
        name = Path(line).name
        if name in seen:
            raise ValueError(f"Duplicate {'validation' if split == 'val' else split} image: {name}")
        seen.add(name)
        entry = entries[name]
        if entry["split"] != split:
            raise ValueError(f"Wrong manifest split for {name}: expected {split}")
        image = listing.parent / line
        if not image.is_file() and source_fallback:
            image = root / entry["source"]
        label = dataset.parent / "labels" / Path(name).with_suffix(".txt")
        if not image.is_file():
            missing.append(name)
            continue
        if file_sha256(image) != entry["sha256"]:
            raise ValueError(f"Manifest hash mismatch: {image}")
        # Git can check text labels out as CRLF on Windows; preserve image bytes.
        label_hash = hashlib.sha256(label.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        # Earlier source revisions lack a recorded label hash.
        if entry.get("label_sha256") is not None and label_hash != entry["label_sha256"]:
            raise ValueError(f"Manifest hash mismatch: {label}")
        available.append((image, label))
    # A shortened split list must not silently change the evaluation cohort.
    check_coverage([frame["image"] for frame in manifest["frames"] if frame["split"] == split], list(seen))
    return available, missing


def train_detector(dataset=ACTIVE_DATASET):
    """Train from the retained seven-class seed without overwriting a checkpoint."""
    import torch
    from ultralytics import YOLO, settings

    dataset = Path(dataset).resolve()
    config = json.loads(dataset.read_text())
    if validate_checkpoint_classes(config["names"]) != SPLIT_TRAIN_CLASS_NAMES:
        raise ValueError("Training requires the seven-class dataset")
    manifest_path = dataset.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    hashes = {split: {f["sha256"] for f in manifest["frames"] if f["split"] == split}
              for split in ("train", "val")}
    if hashes["train"] & hashes["val"]:
        raise ValueError("Identical image crosses train/validation splits")
    files = [dataset, manifest_path]
    for split in ("train", "val"):
        frames, missing = dataset_frames(dataset, split)
        if missing or not frames:
            raise ValueError(f"Incomplete {split} split: {len(missing)} missing images")
        files.append(dataset.parent / config[split])
        for _, label in frames:
            read_labels(label, len(SPLIT_TRAIN_CLASS_NAMES))
            files.append(label)
    original_hashes = {str(path): file_sha256(path) for path in files}
    (dataset.parent / "labels.cache").unlink(missing_ok=True)
    settings.update({"sync": False})
    seed_hash = file_sha256(MODEL)
    model = YOLO(str(MODEL))
    if validate_checkpoint_classes(model.names) != SPLIT_TRAIN_CLASS_NAMES:
        raise ValueError("Training checkpoint class order differs from the dataset")
    options = training_settings()
    device = default_device()
    record = dict(settings=options, initial_checkpoint=str(MODEL),
                  checkpoint_sha256=seed_hash, inputs=original_hashes, status="running")

    def save_run(trainer):
        (trainer.save_dir / "run.json").write_text(json.dumps(record, indent=2) + "\n")

    model.add_callback("on_train_start", save_run)
    if device == "mps":
        model.add_callback("on_train_epoch_end", lambda trainer: torch.mps.empty_cache())
    with complete_nms():
        model.train(data=str(dataset), **options, device=device, workers=0, cache=False,
                    project=str(ROOT / "models"), name="combined_training", plots=False)
    if any(file_sha256(path) != original_hashes[str(path)] for path in files):
        raise ValueError("Dataset inputs changed during training")
    if file_sha256(MODEL) != seed_hash:
        raise ValueError("Starting checkpoint changed during training")
    record.update(status="complete", epochs_completed=model.trainer.epoch + 1)
    save_run(model.trainer)
    print(f"Best checkpoint: {model.trainer.best}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    train_detector()

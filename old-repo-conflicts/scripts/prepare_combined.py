"""Combine original and new reviewed labels with a visually checked ramp split."""

import hashlib
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.detection import SPLIT_TRAIN_CLASS_NAMES, validate_checkpoint_classes
from scripts.train import training_settings

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/combined"


def prepare():
    old = ROOT / "data/training"
    new = ROOT / "data/obstacles"
    original = json.loads((old / "manifest.json").read_text())
    additions = json.loads((new / "manifest.json").read_text())
    reviewed = {}
    ramps = set()
    excluded = set()
    # Keep visual box repairs separate so rebuilding preserves the originals.
    corrections = json.loads((old / "box_corrections.json").read_text())
    box_repairs = {}
    for correction in corrections:
        box_repairs.setdefault(correction["image"], []).append(correction)
    # Full-image train reviews can also remove false boxes or add missing trains.
    label_corrections = json.loads((old / "train_label_corrections.json").read_text())
    reviewed_labels = {entry["image"]: entry for entry in label_corrections}
    for group in range(3):
        path = ROOT / f"models/evaluation/older_train_review/group{group}.json"
        audit = json.loads(path.read_text())
        for entry in audit["reviewed"]:
            if entry["image"] in reviewed:
                raise ValueError("Duplicate image review")
            reviewed[entry["image"]] = set(entry["train_rows"])
        for entry in audit["ramps"]:
            ramps.add((entry["image"], entry["row"]))
        for entry in audit.get("uncertain", []):
            excluded.add(entry["image"])
    for name, index in ramps:
        if index not in reviewed.get(name, set()):
            raise ValueError("Ramp correction refers to an unreviewed train")
    splits = {"train": [], "val": []}
    source_splits = {}
    for split, names in original["splits"].items():
        for name in names:
            source_splits[name] = split
    hashes = {"train": set(), "val": set()}
    records = []
    for kind in ("images", "labels"):
        (OUTPUT / kind).mkdir(parents=True, exist_ok=True)
    for batch, frames in ((old, original["frames"]), (new, additions["frames"])):
        for frame in frames:
            name = frame["image"]
            source = batch / "images" / name
            checksum = hashlib.sha256(source.read_bytes()).hexdigest()
            if checksum != frame["sha256"]:
                raise ValueError("Original changed: " + name)
            lines = (batch / "labels" / Path(name).with_suffix(".txt")).read_text().splitlines()
            if batch == old:
                train_rows = {i for i, line in enumerate(lines) if line.split()[0] == "0"}
                if reviewed.get(name) != train_rows:
                    raise ValueError("Incomplete visual train review: " + name)
                if name in excluded:
                    continue
                for index in train_rows:
                    if (name, index) in ramps:
                        lines[index] = "6" + lines[index][lines[index].index(" "):]
                for repair in box_repairs.get(name, []):
                    height, width = frame["height"], frame["width"]
                    x1, y1, x2, y2 = repair["xyxy"]
                    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                        raise ValueError("Invalid reviewed box: " + name)
                    index = repair["row"]
                    if (name, index) not in ramps:
                        raise ValueError("Box repair must refer to a reviewed ramp")
                    lines[index] = f"6 {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}"
                split = source_splits[name]
            else:
                split = frame["split"]
            if name in reviewed_labels:
                repair = reviewed_labels[name]
                original_text = "\n".join(lines) + ("\n" if lines else "")
                if hashlib.sha256(original_text.encode()).hexdigest() != repair["label_sha256"]:
                    raise ValueError("Train review is stale: " + name)
                lines = repair["rows"]
            if checksum in hashes[split]:
                continue
            hashes[split].add(checksum)
            target = OUTPUT / "images" / name
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
                    raise ValueError("Conflicting curated image: " + name)
            else:
                os.link(source, target)
            label = OUTPUT / "labels" / Path(name).with_suffix(".txt")
            temporary = label.with_suffix(".pending")
            temporary.write_text(
                "\n".join(lines) + ("\n" if lines else "")
            )
            temporary.replace(label)
            splits[split].append("./images/" + name)
            records.append(dict(image=name, split=split, sha256=checksum,
                                source=str(source.relative_to(ROOT)),
                                label_sha256=hashlib.sha256(
                                    ("\n".join(lines) + ("\n" if lines else "")).encode()
                                ).hexdigest()))
    if hashes["train"] & hashes["val"]:
        raise ValueError("Identical image crosses train/validation splits")
    for split, names in splits.items():
        (OUTPUT / (split + ".txt")).write_text("\n".join(names) + "\n")
    dataset = OUTPUT / "dataset.yaml"
    dataset.write_text(json.dumps(dict(train="train.txt", val="val.txt",
                                      names=list(SPLIT_TRAIN_CLASS_NAMES)), indent=2) + "\n")
    (OUTPUT / "manifest.json").write_text(json.dumps(
        dict(classes=list(SPLIT_TRAIN_CLASS_NAMES), frames=records,
             excluded_ambiguous_images=sorted(excluded),
             box_corrections=corrections,
             train_label_corrections=label_corrections,
             ramp_relabels=[dict(image=name, row=index) for name, index in sorted(ramps)]),
        indent=2) + "\n")
    print({split: len(names) for split, names in splits.items()})
    return dataset


if __name__ == "__main__":
    dataset = prepare()
    if "--train" in sys.argv[1:]:
        from ultralytics import YOLO
        import torch

        settings = training_settings()
        settings.update(epochs=10, patience=0)
        model = YOLO(str(ROOT / "models/train_split/best.pt"))
        if validate_checkpoint_classes(model.names) != SPLIT_TRAIN_CLASS_NAMES:
            raise ValueError("Combined training requires the seven-class checkpoint")
        # A new output directory preserves the earlier detector checkpoints.
        model.train(
            data=str(dataset),
            **settings,
            device="mps" if torch.backends.mps.is_available() else "cpu",
            workers=0,
            cache=False,
            project=str(ROOT / "models"),
            name="combined_training",
            plots=False,
        )

"""Import visually reviewed seven-class recordings without copying image bytes."""

import hashlib
import json
import os
from pathlib import Path
import sys

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.detection import SPLIT_TRAIN_CLASS_NAMES
from scripts.prepare_obstacles import label_rows

ROOT = Path(__file__).resolve().parents[1]


def main():
    destination = ROOT / "data/obstacles"
    documents = sorted((ROOT / "models/evaluation/new_sessions_review").glob("session_*/annotations.json"))
    if not documents:
        raise ValueError("No reviewed recordings found")
    splits = {"train": [], "val": []}
    records = []
    hashes = {"train": set(), "val": set()}
    for directory in ("images", "labels"):
        (destination / directory).mkdir(parents=True, exist_ok=True)
    for document in documents:
        review = json.loads(document.read_text())
        if review["class_names"] != list(SPLIT_TRAIN_CLASS_NAMES):
            raise ValueError("Review class order differs from detector")
        session = document.parent.name
        default_split = "val" if session.endswith("3504870170000") else "train"
        for frame in review["frames"]:
            # New ramp encounters have explicit, separated temporal splits.
            split = frame.get("split", default_split)
            if split not in splits:
                raise ValueError("Review split must be train or val")
            if not frame.get("reviewed"):
                raise ValueError("Only reviewed frames can be imported")
            source = ROOT / "data/raw" / session / Path(frame["image"]).name
            if "/" in frame["image"] and (ROOT / frame["image"]).resolve() != source.resolve():
                raise ValueError("Review image belongs to a different recording")
            image = cv2.imread(str(source))
            if image is None:
                raise ValueError("Unreadable image: " + str(source))
            height, width = image.shape[:2]
            rows = []
            for box in frame["boxes"]:
                class_id = box["class_id"]
                if type(class_id) is not int or not 0 <= class_id < len(SPLIT_TRAIN_CLASS_NAMES):
                    raise ValueError("Invalid class ID")
                checked = dict(box, class_id=0 if class_id == 6 else class_id)
                row = label_rows([checked], width, height)[0]
                rows.append(str(class_id) + row[row.index(" "):])
            if not rows and not frame.get("verified_background"):
                raise ValueError("Unverified empty label")
            checksum = hashlib.sha256(source.read_bytes()).hexdigest()
            if checksum in hashes[split]:
                continue
            hashes[split].add(checksum)
            name = session + "_" + source.name
            target = destination / "images" / name
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest() != checksum:
                    raise ValueError("Existing image changed")
            else:
                os.link(source, target)
            label = destination / "labels" / Path(name).with_suffix(".txt")
            # Replace completed labels together; iCloud can stall overwriting in place.
            temporary = label.with_suffix(".pending")
            temporary.write_text(
                "\n".join(rows) + ("\n" if rows else "")
            )
            temporary.replace(label)
            splits[split].append("./images/" + name)
            records.append(dict(image=name, source=str(source.relative_to(ROOT)), sha256=checksum,
                                split=split, annotation_file=str(document.relative_to(ROOT))))
    if hashes["train"] & hashes["val"]:
        raise ValueError("Identical screenshot crosses splits")
    for split, images in splits.items():
        if not images:
            raise ValueError("Empty split")
        (destination / (split + ".txt")).write_text("\n".join(images) + "\n")
    (destination / "dataset.yaml").write_text(json.dumps(
        dict(train="train.txt", val="val.txt", names=list(SPLIT_TRAIN_CLASS_NAMES)), indent=2) + "\n")
    (destination / "manifest.json").write_text(json.dumps(dict(frames=records), indent=2) + "\n")
    print({split: len(images) for split, images in splits.items()})


if __name__ == "__main__":
    main()

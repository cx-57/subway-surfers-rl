"""Rebuild reviewed datasets without altering original screenshots.

The combined seven-class dataset is active; the legacy and new-session imports
are explicit source-data operations. Never infer labels from unreviewed frames.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

import cv2

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.detection import CLASS_NAMES, SPLIT_TRAIN_CLASS_NAMES, validate_checkpoint_classes, default_device
from scripts.train import prepare_data, read_labels, file_sha256, training_settings

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/combined"


def label_rows(boxes, width, height):
    """Convert reviewed native-pixel boxes to YOLO coordinates without resizing images."""
    rows = []
    for box in boxes:
        class_id = box['class_id']
        if not isinstance(class_id, int) or isinstance(class_id, bool) or not 0 <= class_id < len(CLASS_NAMES):
            raise ValueError('Unsupported class ID')
        left, top, right, bottom = box['xyxy']
        for value in (left, top, right, bottom):
            if not math.isfinite(value):
                raise ValueError('Box coordinates must be finite')
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError('Box outside original image')
        x = (left + right) / (2 * width)
        y = (top + bottom) / (2 * height)
        w = (right - left) / width
        h = (bottom - top) / height
        rows.append(f'{class_id} {x:.8f} {y:.8f} {w:.8f} {h:.8f}')
    return rows


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def integrate(root=ROOT):
    dataset = root / 'data/training'
    annotations = root / 'models/evaluation/obstacle_labels'
    manifest = json.loads((dataset / 'manifest.json').read_text())
    frames = {}
    for frame in manifest['frames']:
        frames[frame['image']] = frame
    splits = manifest['splits']
    legacy = json.loads((annotations / 'legacy_new_objects.json').read_text())
    legacy_reviewed = set(legacy['reviewed'])
    legacy_uncertain = {}
    for item in legacy.get('uncertain', []):
        legacy_uncertain[item['image']] = item['reason']
    updates = []
    assets = []

    # Old images need the new-class audit too; otherwise omitted bushes become false negatives.
    for name, frame in frames.items():
        if frame.get('annotation_file'):
            continue
        if name not in legacy_reviewed:
            raise ValueError('Legacy image has not been reviewed for new classes: ' + name)
        image_path = dataset / 'images' / name
        if file_sha256(image_path) != frame['sha256']:
            raise ValueError('Legacy original image changed: ' + name)
        source = frame.get('source')
        if source and file_sha256((root / source)) != frame['sha256']:
            raise ValueError('Legacy source image changed: ' + name)
        if name in legacy_uncertain:
            frame['annotation_uncertain'] = True
            for split in ('train', 'val'):
                if name in splits[split]:
                    splits[split].remove(name)
            continue
        additions = legacy.get('additions', {}).get(name, [])
        if additions:
            image = cv2.imread(str(dataset / 'images' / name))
            height, width = image.shape[:2]
            label = dataset / 'labels' / Path(name).with_suffix('.txt')
            rows = label.read_text().splitlines()
            for row in label_rows(additions, width, height):
                if row not in rows:
                    rows.append(row)
            updates.append((label, '\n'.join(rows) + '\n'))

    imported = {}
    active_imports = set()
    for annotation_file in sorted(annotations.glob('session_*/annotations.json')):
        session = annotation_file.parent.name
        source_folder = root / 'data/raw' / session
        review = json.loads((source_folder / 'review.json').read_text())
        # A whole recording stays in one split, including every adjacent rare-object view.
        split = 'val' if review.get('reserved_for_validation') else 'train'
        source_hashes = {}
        for record in review['files']:
            source_hashes[record['image']] = record['sha256']
        annotation_bytes = annotation_file.read_bytes()
        document = json.loads(annotation_bytes)
        annotation_checksum = hashlib.sha256(annotation_bytes).hexdigest()
        if document['class_names'] != list(CLASS_NAMES):
            raise ValueError('Annotation class order differs from the detector')
        imported[session] = 0
        seen = set()
        for item in document['frames']:
            name = item['image']
            if Path(name).name != name or not item.get('reviewed'):
                raise ValueError('Only reviewed frames with plain filenames can be imported')
            if name in seen:
                raise ValueError('Duplicate reviewed image: ' + name)
            seen.add(name)
            number = int(Path(name).stem.split('_')[-1])
            for excluded in review.get('excluded_ranges', []):
                if excluded['first'] <= number <= excluded['last']:
                    raise ValueError('Non-gameplay frame in reviewed labels: ' + name)
            source = source_folder / name
            checksum = file_sha256(source)
            if checksum != source_hashes[name]:
                raise ValueError('Original image changed: ' + str(source))
            image = cv2.imread(str(source))
            if image is None:
                raise ValueError('Unreadable original: ' + str(source))
            height, width = image.shape[:2]
            rows = label_rows(item['boxes'], width, height)
            if not rows and not item.get('verified_background'):
                raise ValueError('Empty label requires a visual background review: ' + name)
            unique_name = session + '_' + name
            active_imports.add(unique_name)
            other = 'train' if split == 'val' else 'val'
            if unique_name in splits[other]:
                raise ValueError('Recording would cross train/validation splits')
            destination = dataset / 'images' / unique_name
            label = dataset / 'labels' / Path(unique_name).with_suffix('.txt')
            updates.append((label, '\n'.join(rows) + ('\n' if rows else '')))
            appearances = []
            for box in item['boxes']:
                if box.get('appearance'):
                    appearances.append(box['appearance'])
            frames[unique_name] = dict(image=unique_name, source=str(source.relative_to(root)),
                source_session=session, source_frame=number, sha256=checksum, width=width, height=height,
                training_eligible=True, annotation_uncertain=False, split=split,
                verified_background=item.get('verified_background', False),
                annotation_status='AI-assisted visually reviewed draft; not verified human ground truth',
                annotation_file=str(annotation_file.relative_to(root)), review_notes=item.get('notes', ''),
                object_appearances=appearances,
                annotation_sha256=annotation_checksum,
                label_sha256=hashlib.sha256(('\n'.join(rows) + ('\n' if rows else '')).encode()).hexdigest())
            if unique_name not in splits[split]:
                splits[split].append(unique_name)
            imported[session] += 1
            # Hard links retain original bytes and avoid duplicating large screenshots.
            if destination.exists():
                if file_sha256(destination) != checksum:
                    raise ValueError('Existing curated image differs: ' + unique_name)
            else:
                assets.append((source, destination))

    retired = []
    for name, frame in list(frames.items()):
        if frame.get('annotation_file') and name not in active_imports:
            retired.append(frame)
            del frames[name]
            for split in ('train', 'val'):
                if name in splits[split]:
                    splits[split].remove(name)

    # Reject leaks before changing labels, classes, manifests or active image files.
    train_hashes = set()
    if set(splits['train']) & set(splits['val']):
        raise ValueError('Training and validation splits overlap')
    for name in splits['train']:
        train_hashes.add(frames[name]['sha256'])
    for name in splits['val']:
        if frames[name]['sha256'] in train_hashes:
            raise ValueError('An identical screenshot occurs in training and validation')
    for frame in retired:
        source = root / frame['source']
        if not source.is_file() or file_sha256(source) != frame['sha256']:
            raise ValueError('Cannot retire a curated copy without its unchanged original')

    # Publish labels and split metadata only after every input has passed validation.
    for source, destination in assets:
        try:
            os.link(source, destination)
        except OSError:
            shutil.copyfile(source, destination)
    for path, text in updates:
        temporary = path.with_suffix('.tmp')
        temporary.write_text(text)
        temporary.replace(path)
        read_labels(path)
    manifest['frames'] = list(frames.values())
    manifest['classes'] = list(CLASS_NAMES)
    manifest['annotation_revision'] = 'six_obstacles_v1'
    manifest['new_recording_imports'] = imported
    write_json(dataset / 'manifest.json', manifest)
    (dataset / 'classes.txt').write_text('\n'.join(CLASS_NAMES) + '\n')
    prepare_data(dataset, dataset)
    for frame in retired:
        name = frame['image']
        (dataset / 'images' / name).unlink(missing_ok=True)
        (dataset / 'labels' / Path(name).with_suffix('.txt')).unlink(missing_ok=True)
    report = dict(classes=list(CLASS_NAMES), splits={}, source_sessions=imported,
                  counting='Labeled boxes and labeled frames; repeated views are not distinct physical obstacles.',
                  label_quality='AI-assisted visual drafts; not independently human-verified.',
                  validation_note='Whole recordings stay in one split. Clips may continue or revisit the same game, so this is not an independent unseen test.')
    for split in ('train', 'val'):
        counts, image_counts = {}, {}
        appearance_counts = {}
        for name in CLASS_NAMES:
            counts[name] = 0
            image_counts[name] = 0
        for name in splits[split]:
            for appearance in frames[name].get('object_appearances', []):
                appearance_counts[appearance] = appearance_counts.get(appearance, 0) + 1
            present = set()
            for row in read_labels(dataset / 'labels' / Path(name).with_suffix('.txt')):
                class_name = CLASS_NAMES[int(row[0])]
                counts[class_name] += 1
                present.add(class_name)
            for class_name in present:
                image_counts[class_name] += 1
        report['splits'][split] = dict(images=len(splits[split]), boxes=counts, frames_by_class=image_counts,
                                      appearances=appearance_counts)
    write_json(dataset / 'dataset_report.json', report)
    print('Reviewed frames imported:', imported)
    return manifest


# Import separately reviewed seven-class sessions.
def import_new_sessions():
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


# Publish the active combined dataset.
def prepare_combined():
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


def train_combined(dataset):
    from ultralytics import YOLO

    settings = training_settings()
    settings.update(epochs=10, patience=0)
    model = YOLO(str(ROOT / "models/train_split/best.pt"))
    if validate_checkpoint_classes(model.names) != SPLIT_TRAIN_CLASS_NAMES:
        raise ValueError("Combined training requires the seven-class checkpoint")
    model.train(data=str(dataset), **settings, device=default_device(), workers=0,
                cache=False, project=str(ROOT / "models"), name="combined_training", plots=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("combined", "new", "legacy"), nargs="?", default="combined")
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if args.train and args.dataset != "combined":
        parser.error("--train is only available for the combined dataset")
    if args.dataset == "legacy":
        integrate()
    elif args.dataset == "new":
        import_new_sessions()
    else:
        dataset = prepare_combined()
        if args.train:
            train_combined(dataset)


if __name__ == "__main__":
    main()

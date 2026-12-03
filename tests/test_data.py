"""Related regression tests, grouped by subsystem."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from scripts import train
import cv2
import numpy as np
from agent.detection import CLASS_NAMES
from scripts.prepare import integrate, label_rows, publish_dataset, publish_frame


class DatasetTests(unittest.TestCase):
    def test_shared_dataset_publisher_preserves_class_order_and_split_format(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            splits = dict(train=["./images/a.jpg"], val=["./images/b.jpg"])
            manifest = dict(frames=[dict(image="a.jpg", split="train")])
            dataset = publish_dataset(root, splits, manifest)
            self.assertEqual(dataset, root / "dataset.yaml")
            self.assertEqual(json.loads(dataset.read_text()), dict(
                train="train.txt", val="val.txt",
                names=["blocking_train", "ground_barrier", "overhead_barrier",
                       "bush", "small_obstacle", "pillar", "ramp_train"]))
            self.assertEqual((root / "train.txt").read_text(), "./images/a.jpg\n")
            self.assertEqual((root / "val.txt").read_text(), "./images/b.jpg\n")
            self.assertEqual(json.loads((root / "manifest.json").read_text()), manifest)

    def test_shared_frame_publisher_preserves_pixels_and_rejects_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, target, label = root / "source.jpg", root / "target.jpg", root / "label.txt"
            source.write_bytes(b"original")
            checksum = train.file_sha256(source)
            text = publish_frame(source, target, label, ["0 .5 .5 .2 .2"], checksum, "conflict")
            self.assertEqual(text, "0 .5 .5 .2 .2\n")
            self.assertEqual(target.read_bytes(), source.read_bytes())
            self.assertEqual(label.read_text(), text)
            self.assertEqual(publish_frame(source, target, label, [], checksum, "conflict"), "")
            self.assertEqual(label.read_bytes(), b"")
            self.assertFalse(label.with_suffix(".pending").exists())
            target.unlink()
            target.write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "conflict"):
                publish_frame(source, target, label, ["wrong"], checksum, "conflict")
            self.assertEqual(source.read_bytes(), b"original")
            self.assertEqual(label.read_bytes(), b"")


    def test_shared_curated_image_can_be_verified_without_optional_raw_clip(self):
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder)
            (batch / 'images').mkdir()
            image = batch / 'images/frame.jpg'
            image.write_bytes(b'original pixels')
            frame = dict(image=image.name, source=str(batch/'unshared_raw/frame.jpg'),
                         sha256=hashlib.sha256(image.read_bytes()).hexdigest())
            (batch/'manifest.json').write_text(json.dumps(dict(frames=[frame])))
            self.assertEqual(train.verify_images(batch), 1)

    def test_new_obstacle_classes_are_valid_but_unknown_classes_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            label = Path(folder) / 'objects.txt'
            label.write_text('3 .5 .5 .2 .2\n4 .5 .5 .2 .2\n5 .5 .5 .2 .2\n')
            self.assertEqual(len(train.read_labels(label)), 3)
            label.write_text('6 .5 .5 .2 .2\n')
            with self.assertRaises(ValueError):
                train.read_labels(label)
            self.assertEqual(len(train.read_labels(label, 7)), 1)

    def test_valid_edge_boxes_and_empty_background_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            label = Path(folder) / "frame.txt"
            label.write_text("0 0.5 0.5 1 1\n2 0.75 0.05 0.5 0.1\n")
            self.assertEqual(len(train.read_labels(label)), 2)
            label.write_text("")
            self.assertEqual(train.read_labels(label), [])

    def test_invalid_class_nan_size_and_out_of_bounds_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            label = Path(folder) / "frame.txt"
            for row in [
                "6 .5 .5 .2 .2",
                "1.5 .5 .5 .2 .2",
                "2 nan .5 .2 .2",
                "2 .5 .5 0 .1",
                "0 .05 .5 .2 .2",
                "1 .9 .5 .3 .2",
                "2 .5 .5 .1",
            ]:
                with self.subTest(row=row):
                    label.write_text(row)
                    with self.assertRaises(ValueError):
                        train.read_labels(label)

    def test_source_hash_detects_changes_without_rewriting_image(self):
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder)
            (batch / "images").mkdir()
            image = batch / "images/frame.jpg"
            image.write_bytes(b"original image bytes")
            manifest = {
                "frames": [
                    {"image": image.name, "sha256": hashlib.sha256(image.read_bytes()).hexdigest()}
                ]
            }
            (batch / "manifest.json").write_text(json.dumps(manifest))
            self.assertEqual(train.verify_images(batch), 1)
            image.write_bytes(b"different image bytes")
            with self.assertRaises(ValueError):
                train.verify_images(batch)
            self.assertEqual(image.read_bytes(), b"different image bytes")

    def test_uncertain_frames_are_excluded_without_shifting_sampling(self):
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder) / "batch"
            (batch / "images").mkdir(parents=True)
            (batch / "labels").mkdir()
            frames = []
            for n in [105, 108, 111, 114, 117, 120, 123, 850, 853]:
                name = f"frame_{n:06}.jpg"
                (batch / "images" / name).write_bytes(b"original")
                (batch / "labels" / name.replace(".jpg", ".txt")).write_text("")
                frames.append(
                    dict(
                        image=name,
                        source_frame=n,
                        training_eligible=True,
                        annotation_uncertain=n in [114, 850],
                        verified_background=True,
                    )
                )
            (batch / "classes.txt").write_text("train\nground_barrier\noverhead_barrier\n")
            (batch / "manifest.json").write_text(json.dumps({"frames": frames}))
            output = Path(folder) / "prepared"
            train.prepare_data(batch, output)
            training, validation = [], []
            for filename in (output / "train.txt").read_text().splitlines():
                training.append(Path(filename).name)
            for filename in (output / "val.txt").read_text().splitlines():
                validation.append(Path(filename).name)
            self.assertEqual(training, ["frame_000105.jpg", "frame_000123.jpg"])
            self.assertEqual(validation, ["frame_000853.jpg"])
            before = (output / "dataset.yaml").read_bytes()
            train.prepare_data(batch, output)
            self.assertEqual(before, (output / "dataset.yaml").read_bytes())
            # Empty labels without a visual background review are not negatives.
            frames[0]["verified_background"] = False
            (batch / "manifest.json").write_text(json.dumps({"frames": frames}))
            with self.assertRaises(ValueError):
                train.prepare_data(batch, output)
            frames[0]["verified_background"] = True
            frames[0]["sha256"] = frames[-1]["sha256"] = "same-image-hash"
            (batch / "manifest.json").write_text(json.dumps({"frames": frames}))
            with self.assertRaisesRegex(ValueError, "identical screenshot"):
                train.prepare_data(batch, output)


class TrainingDataTests(unittest.TestCase):
    def test_cleaned_dataset_preserves_selected_frames_without_resampling(self):
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder) / "kept"
            (batch / "images").mkdir(parents=True)
            (batch / "labels").mkdir()
            frames = []
            for number in (105, 108, 111, 850):
                name = f"frame_{number:06d}.jpg"
                (batch / "images" / name).write_bytes(b"original")
                (batch / "labels" / Path(name).with_suffix(".txt")).write_text("")
                frames.append(
                    dict(
                        image=name,
                        source_frame=number,
                        training_eligible=True,
                        verified_background=True,
                    )
                )
            splits = dict(
                train=["frame_000105.jpg", "frame_000108.jpg", "frame_000111.jpg"],
                val=["frame_000850.jpg"],
            )
            (batch / "manifest.json").write_text(json.dumps(dict(frames=frames, splits=splits)))
            (batch / "classes.txt").write_text("train\nground_barrier\noverhead_barrier\n")
            train.prepare_data(batch, batch)
            self.assertEqual(len((batch / "train.txt").read_text().splitlines()), 3)
            for line in (batch / 'train.txt').read_text().splitlines():
                self.assertTrue(line.startswith('./'))
                self.assertTrue((batch / line).is_file())
            config = json.loads((batch / 'dataset.yaml').read_text())
            self.assertNotIn('path', config)
            self.assertEqual(config['train'], 'train.txt')
            splits["val"] = ["frame_000105.jpg"]
            (batch / "manifest.json").write_text(json.dumps(dict(frames=frames, splits=splits)))
            with self.assertRaisesRegex(ValueError, "overlap"):
                train.prepare_data(batch, batch)

    def test_excludes_bad_frames_and_separates_time_ranges(self):
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder) / "batch"
            (batch / "images").mkdir(parents=True)
            (batch / "labels").mkdir()
            frames = []
            # The excluded frame and the gap must never appear in either list.
            for number, eligible in [
                (105, True),
                (108, True),
                (111, True),
                (114, True),
                (120, False),
                (780, True),
                (783, True),
                (849, True),
                (850, True),
                (853, True),
                (900, False),
            ]:
                name = f"frame_{number:06}.jpg"
                (batch / "images" / name).write_bytes(b"image")
                (batch / "labels" / name.replace(".jpg", ".txt")).write_text("0 0.5 0.5 0.1 0.2\n")
                frames.append(dict(image=name, source_frame=number, training_eligible=eligible))
            (batch / "manifest.json").write_text(json.dumps({"frames": frames}))
            (batch / "classes.txt").write_text("train\nground_barrier\noverhead_barrier\n")
            # YOLO's scan cache can miss coordinate edits with the same file size.
            stale_cache = batch / "labels.cache"
            stale_cache.write_bytes(b"old annotation scan")

            output = Path(folder) / "training"
            config = train.prepare_data(batch, output)

            training = []
            for p in (output / "train.txt").read_text().splitlines():
                training.append(Path(p).name)
            validation = []
            for p in (output / "val.txt").read_text().splitlines():
                validation.append(Path(p).name)
            self.assertEqual(training, ["frame_000105.jpg", "frame_000114.jpg"])
            self.assertEqual(validation, ["frame_000850.jpg", "frame_000853.jpg"])
            self.assertTrue(config.is_file())
            self.assertFalse(stale_cache.exists())
            # Preparing training data must leave the annotations untouched.
            self.assertEqual((batch / "labels/frame_000105.txt").read_text(), "0 0.5 0.5 0.1 0.2\n")

    def test_empty_usable_dataset_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            batch = Path(folder) / "batch"
            batch.mkdir()
            (batch / "manifest.json").write_text(json.dumps({"frames": []}))
            with self.assertRaises(ValueError):
                train.prepare_data(batch, Path(folder) / "training")


class PrepareObstaclesTests(unittest.TestCase):
    def fixture(self, root):
        dataset = root / 'data/training'
        (dataset / 'images').mkdir(parents=True)
        (dataset / 'labels').mkdir()
        frames = []
        for name, color in [('train.jpg', 0), ('val.jpg', 255)]:
            path = dataset / 'images' / name
            cv2.imwrite(str(path), np.full((40, 80, 3), color, np.uint8))
            (dataset / 'labels' / Path(name).with_suffix('.txt')).write_text('0 .5 .5 .2 .2\n')
            frames.append(dict(image=name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        manifest = dict(frames=frames, splits=dict(train=['train.jpg'], val=['val.jpg']))
        (dataset / 'manifest.json').write_text(json.dumps(manifest))
        annotations = root / 'models/evaluation/obstacle_labels'
        annotations.mkdir(parents=True)
        (annotations / 'legacy_new_objects.json').write_text(json.dumps(dict(
            reviewed=['train.jpg', 'val.jpg'], additions={}, uncertain=[])))
        session = 'session_123'
        raw = root / 'data/raw' / session
        raw.mkdir(parents=True)
        source = raw / 'frame_000001.jpg'
        cv2.imwrite(str(source), np.full((40, 80, 3), 127, np.uint8))
        (raw / 'review.json').write_text(json.dumps(dict(reserved_for_validation=True,
            files=[dict(image=source.name, sha256=hashlib.sha256(source.read_bytes()).hexdigest())])))
        folder = annotations / session
        folder.mkdir()
        document = dict(class_names=list(CLASS_NAMES), frames=[dict(image=source.name,
            reviewed=True, boxes=[dict(class_id=3, xyxy=[20, 10, 40, 30])])])
        path = folder / 'annotations.json'
        path.write_text(json.dumps(document))
        return source, path

    def test_holdout_stays_separate_and_repeat_import_is_idempotent(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, _ = self.fixture(root)
            before = source.read_bytes()
            first = integrate(root)
            second = integrate(root)
            self.assertEqual(first['splits'], second['splits'])
            self.assertEqual(len(second['splits']['train']), 1)
            self.assertEqual(len(second['splits']['val']), 2)
            self.assertEqual(source.read_bytes(), before)
            label = root / 'data/training/labels/session_123_frame_000001.txt'
            self.assertEqual(label.read_text(), '3 0.37500000 0.50000000 0.25000000 0.50000000\n')

    def test_unreviewed_empty_frames_cannot_become_negatives(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, path = self.fixture(root)
            document = json.loads(path.read_text())
            document['frames'][0]['boxes'] = []
            path.write_text(json.dumps(document))
            before = (root / 'data/training/manifest.json').read_bytes()
            with self.assertRaisesRegex(ValueError, 'background review'):
                integrate(root)
            self.assertEqual((root / 'data/training/manifest.json').read_bytes(), before)

    def test_boxes_cannot_be_clipped_or_invalid_classes_silently_accepted(self):
        for box in [dict(class_id=6, xyxy=[0, 0, 20, 20]),
                    dict(class_id=3, xyxy=[-1, 0, 20, 20])]:
            with self.assertRaises(ValueError):
                label_rows([box], 80, 40)

    def test_removed_annotation_is_removed_from_the_active_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, path = self.fixture(root)
            integrate(root)
            document = json.loads(path.read_text())
            document['frames'] = []
            document['excluded'] = [dict(image=source.name, reason='ambiguous')]
            path.write_text(json.dumps(document))
            result = integrate(root)
            self.assertEqual(result['splits']['val'], ['val.jpg'])
            self.assertTrue(source.is_file())

    def test_legacy_pixel_change_fails_before_publishing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.fixture(root)
            manifest = root / 'data/training/manifest.json'
            before = manifest.read_bytes()
            (root / 'data/training/images/train.jpg').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                integrate(root)
            self.assertEqual(manifest.read_bytes(), before)

    def test_duplicate_pixels_across_splits_fail_before_publishing(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, _ = self.fixture(root)
            source.write_bytes((root / 'data/training/images/train.jpg').read_bytes())
            review = source.parent / 'review.json'
            record = json.loads(review.read_text())
            record['files'][0]['sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
            review.write_text(json.dumps(record))
            manifest = root / 'data/training/manifest.json'
            before = manifest.read_bytes()
            with self.assertRaisesRegex(ValueError, 'identical'):
                integrate(root)
            self.assertEqual(manifest.read_bytes(), before)

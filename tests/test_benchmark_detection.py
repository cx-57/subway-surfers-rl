import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.benchmark_detection import operating_counts, transform, validation_frames


class BenchmarkDetectionTests(unittest.TestCase):
    def test_source_resolution_hash_checks_and_missing_coverage(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "labels").mkdir()
            image = root / "source.jpg"
            image.write_bytes(b"original pixels")
            label = root / "labels/source.txt"
            label.write_bytes(b"0 0.5 0.5 0.2 0.2\r\n")
            entry = dict(image="source.jpg", source="source.jpg", split="val",
                         sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                         label_sha256=hashlib.sha256(label.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
            missing = dict(entry, image="missing.jpg", source="missing.jpg")
            (root / "manifest.json").write_text(json.dumps(dict(frames=[entry, missing])))
            (root / "val.txt").write_text("./images/source.jpg\n./images/missing.jpg\n")
            dataset = root / "dataset.yaml"
            dataset.write_text(json.dumps(dict(val="val.txt")))
            with patch("scripts.benchmark_detection.ROOT", root):
                frames, absent = validation_frames(dataset)
                self.assertEqual(frames, [(image, label)])
                self.assertEqual(absent, ["missing.jpg"])
                image.write_bytes(b"changed pixels")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    validation_frames(dataset)

    def test_live_counts_use_pillar_threshold_and_count_duplicates_and_misses(self):
        box = [40, 60, 60, 90]
        record = dict(image_shape=[100, 100], truth=[dict(class_id=5, xyxy=box)],
                      predictions=[dict(class_id=5, confidence=0.7, xyxy=box)])
        names = [str(i) for i in range(7)]
        self.assertEqual(operating_counts([record], names)["5"]["fn"], 1)
        record["predictions"] = [dict(class_id=5, confidence=0.9, xyxy=box)] * 2
        result = operating_counts([record], names)["5"]
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))

    def test_stress_preserves_shape_dtype_and_original_pixels(self):
        image = np.arange(15 * 17 * 3, dtype=np.uint8).reshape(15, 17, 3)
        original = image.copy()
        for condition in ("original", "dim", "bright", "blur", "half_resolution"):
            result = transform(image, condition)
            self.assertEqual(result.shape, image.shape)
            self.assertEqual(result.dtype, np.uint8)
            np.testing.assert_array_equal(image, original)

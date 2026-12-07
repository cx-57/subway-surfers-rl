"""Related regression tests, grouped by subsystem."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from scripts.distance import (
    operating_counts, transform, validation_frames, score_records, match_objects, write_json, check_coverage, complete_nms,
)
from agent.detection import (
    CONFIDENCE, live_detection_accepted, default_device, Detector, ObstacleTracker,
)
from types import SimpleNamespace
from agent.state import Detection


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
            with patch("scripts.distance.ROOT", root):
                frames, absent = validation_frames(dataset)
                self.assertEqual(frames, [(image, label)])
                self.assertEqual(absent, ["missing.jpg"])
                label.write_text("0 0.5 0.5 0.3 0.2\n")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    validation_frames(dataset)
                label.write_bytes(b"0 0.5 0.5 0.2 0.2\r\n")
                (root / "val.txt").write_text("./images/source.jpg\n./images/source.jpg\n")
                with self.assertRaisesRegex(ValueError, "Duplicate validation"):
                    validation_frames(dataset)
                (root / "val.txt").write_text("./images/source.jpg\n")
                with self.assertRaisesRegex(ValueError, "coverage"):
                    validation_frames(dataset)
                (root / "val.txt").write_text("./images/source.jpg\n./images/missing.jpg\n")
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


class LiveDetectionOperatingPointTests(unittest.TestCase):
    def test_default_device_preserves_mps_and_cpu_backends(self):
        for available, expected in ((True, "mps"), (False, "cpu")):
            with patch("torch.backends.mps.is_available", return_value=available):
                self.assertEqual(default_device(), expected)

    def test_rejects_pillar_false_positive_score_band(self):
        self.assertFalse(live_detection_accepted(5, 0.5))
        self.assertFalse(live_detection_accepted(5, 0.799999))
        self.assertTrue(live_detection_accepted(5, 0.8))
        self.assertTrue(live_detection_accepted(5, 0.999))

    def test_other_classes_retain_original_confidence_threshold(self):
        for class_id in (0, 1, 2, 3, 4, 6):
            with self.subTest(class_id=class_id):
                self.assertFalse(live_detection_accepted(class_id, 0.499999))
                self.assertTrue(live_detection_accepted(class_id, 0.5))
                self.assertTrue(live_detection_accepted(class_id, 0.799999))
        self.assertEqual(CONFIDENCE, 0.5)

    def test_nonfinite_score_is_not_accepted(self):
        for class_id in (0, 5, 6):
            self.assertFalse(live_detection_accepted(class_id, float('nan')))


class DistanceMapTests(unittest.TestCase):
    def test_ap_sweeps_below_live_cutoff_and_excludes_distant_objects(self):
        record = dict(
            image_shape=[100, 100],
            truth=[
                dict(class_id=1, xyxy=[40, 60, 60, 90]),
                dict(class_id=2, xyxy=[45, 10, 55, 20]),
            ],
            predictions=[dict(class_id=1, confidence=0.2, xyxy=[40, 60, 60, 90])],
        )
        result = score_records([record])
        self.assertGreater(result["per_class"]["1"]["ap50"], 0.99)
        self.assertEqual(result["per_class"]["1"]["objects"], 1)
        self.assertNotIn("2", result["per_class"])

    def test_distance_evaluation_rejects_missing_images_before_loading_model(self):
        from scripts import distance as distance_map

        with patch.object(distance_map, "validation_frames", return_value=([], ["missing.jpg"])), \
             tempfile.TemporaryDirectory() as folder, patch("ultralytics.YOLO") as load:
            dataset = Path(folder) / "dataset.yaml"
            dataset.write_text(json.dumps({"val": "val.txt"}))
            with self.assertRaisesRegex(ValueError, "Incomplete validation set"):
                distance_map.evaluate_distance(Path(folder) / "model.pt", dataset)
            load.assert_not_called()

    def test_unmatched_nearby_prediction_counts_as_false_positive(self):
        record = dict(
            image_shape=[100, 100],
            truth=[dict(class_id=1, xyxy=[40, 60, 60, 90])],
            predictions=[
                dict(class_id=1, confidence=0.9, xyxy=[10, 60, 30, 90]),
                dict(class_id=1, confidence=0.8, xyxy=[40, 60, 60, 90]),
            ],
        )
        result = score_records([record])
        self.assertLess(result["per_class"]["1"]["ap50"], 0.6)
        self.assertEqual(result["predictions"], 2)

    def test_cli_uses_active_detector_and_dataset(self):
        from agent.detection import DEFAULT_OBSTACLE_CHECKPOINT
        from scripts import distance as distance_map

        with patch.object(distance_map, "evaluate_distance") as evaluate:
            distance_map.main([])
        evaluate.assert_called_once_with(
            DEFAULT_OBSTACLE_CHECKPOINT, distance_map.ROOT / "data/combined/dataset.yaml"
        )

    def test_cli_accepts_explicit_paths(self):
        from scripts import distance as distance_map

        with patch.object(distance_map, "evaluate_distance") as evaluate:
            distance_map.main(["custom.pt", "custom.yaml"])
        evaluate.assert_called_once_with(Path("custom.pt"), Path("custom.yaml"))


class MatchingTests(unittest.TestCase):
    def test_proximity_waits_for_exposed_barrier_but_rejects_low_confidence(self):
        from scripts.distance import nearby_indexes

        # Real predictions: frame 880 is farther away; frame 885 is closer.
        boxes = [
            dict(class_id=2, confidence=0.532, xyxy=[585, 317, 681, 405]),
            dict(class_id=2, confidence=0.836, xyxy=[584, 347, 693, 446]),
            dict(class_id=1, confidence=0.49, xyxy=[330, 690, 510, 792]),
        ]
        self.assertEqual(nearby_indexes(boxes, (793, 1284)), [1])

    def test_tiny_low_screen_boxes_do_not_count_as_nearby(self):
        from scripts.distance import nearby_indexes

        boxes = [
            dict(class_id=1, confidence=0.9, xyxy=[400, 700, 410, 730]),
            dict(class_id=1, confidence=0.9, xyxy=[330, 690, 510, 792]),
        ]
        self.assertEqual(nearby_indexes(boxes, (793, 1284)), [1])

    def test_train_proximity_uses_size_and_position_without_changing_detections(self):
        from scripts.distance import nearby_indexes

        boxes = [
            dict(class_id=0, confidence=0.9, xyxy=[600, 300, 680, 790]),
            dict(class_id=0, confidence=0.9, xyxy=[490, 427, 810, 793]),
            dict(class_id=0, confidence=0.9, xyxy=[100, 100, 500, 300]),
        ]
        before = json.dumps(boxes)
        self.assertEqual(nearby_indexes(boxes, (793, 1284)), [1])
        scaled = []
        for prediction in boxes:
            half_size = []
            for coordinate in prediction["xyxy"]:
                half_size.append(coordinate / 2)
            scaled.append(dict(prediction, xyxy=half_size))
        self.assertEqual(nearby_indexes(scaled, (396.5, 642)), [1])
        self.assertEqual(json.dumps(boxes), before)

    def test_validation_nms_warning_cannot_produce_a_successful_score(self):
        from ultralytics.utils import LOGGER

        with self.assertRaisesRegex(RuntimeError, "Incomplete NMS"):
            with complete_nms():
                LOGGER.warning("NMS time limit 2.100s exceeded")

    def test_missing_duplicate_and_unexpected_predictions_are_rejected(self):
        check_coverage(["a.jpg", "b.jpg"], ["b.jpg", "a.jpg"])
        for seen in [["a.jpg"], ["a.jpg", "a.jpg"], ["a.jpg", "c.jpg"]]:
            with self.subTest(seen=seen), self.assertRaises(ValueError):
                check_coverage(["a.jpg", "b.jpg"], seen)

    def test_numpy_metric_scalars_are_saved_as_numbers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "summary.json"
            write_json(path, {"instances": np.int64(8), "recall": np.float64(0.375)})
            self.assertEqual(json.loads(path.read_text()), {"instances": 8, "recall": 0.375})

    def test_duplicate_predictions_and_wrong_classes_are_false_positives(self):
        truth = [
            {"class_id": 2, "xyxy": [10, 10, 30, 30]},
            {"class_id": 1, "xyxy": [40, 40, 50, 50]},
        ]
        predictions = [
            dict(class_id=2, confidence=0.9, xyxy=[10, 10, 30, 30]),
            dict(class_id=2, confidence=0.8, xyxy=[10, 10, 30, 30]),
            dict(class_id=0, confidence=0.7, xyxy=[40, 40, 50, 50]),
        ]
        matched, false_positives = match_objects(truth, predictions)
        self.assertEqual(matched, [0, None])
        self.assertEqual(false_positives, [1, 2])

    def test_zero_iou_threshold_cannot_match_missing_or_wrong_class_truth(self):
        prediction = dict(class_id=1, confidence=0.9, xyxy=[10, 10, 30, 30])
        self.assertEqual(match_objects([], [prediction], iou_threshold=0), ([], [0]))
        truth = [dict(class_id=2, xyxy=[10, 10, 30, 30])]
        self.assertEqual(match_objects(truth, [prediction], iou_threshold=0), ([None], [0]))

    def test_poor_localization_and_empty_background_are_handled(self):
        truth = [dict(class_id=2, xyxy=[10, 10, 30, 30])]
        predictions = [dict(class_id=2, confidence=0.9, xyxy=[20, 20, 40, 40])]
        self.assertEqual(match_objects(truth, predictions), ([None], [0]))
        self.assertEqual(match_objects([], predictions), ([], [0]))
        self.assertEqual(match_objects(truth, []), ([None], []))


class Array:
    def __init__(self, x):
        self.x = np.array(x)

    def cpu(self):
        return self

    def numpy(self):
        return self.x


class Model:
    names = {0: "train", 1: "ground_barrier", 2: "overhead_barrier", 3: "bush",
             4: "small_obstacle", 5: "pillar"}

    def predict(self, image, **kwargs):
        return [
            SimpleNamespace(
                boxes=SimpleNamespace(
                    cls=Array([1]), conf=Array([0.8]), xyxy=Array([[1, 2, 20, 30]])
                ),
                speed={"preprocess": 1, "inference": 2, "postprocess": 3},
            )
        ]


class PerceptionTests(unittest.TestCase):
    def test_nms_timeout_logging_does_not_cross_actor_threads(self):
        from threading import Thread

        from ultralytics.utils import LOGGER

        from agent.detection import complete_nms

        with complete_nms():
            worker = Thread(target=LOGGER.warning, args=("NMS time limit 2.050s exceeded",))
            worker.start()
            worker.join()

    def test_postprocessing_timeout_retries_without_disabling_mps(self):
        from ultralytics.utils import LOGGER

        class ColdStart(Model):
            calls = 0

            def predict(self, image, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    LOGGER.warning("NMS time limit 2.050s exceeded")
                return super().predict(image, **kwargs)

        with tempfile.NamedTemporaryFile(suffix=".pt") as f, patch(
            "agent.detection._load_model", return_value=ColdStart()
        ):
            detector = Detector(f.name, device="mps")
            result = detector.detect(np.zeros((30, 40, 3), np.uint8), 0.0)
            self.assertEqual(result[0].class_id, 1)
            self.assertEqual(detector.device, "mps")
            self.assertIsNone(detector.fallback_reason)
            self.assertEqual(detector.model.calls, 2)

    def test_repeated_postprocessing_timeout_fails_without_cpu_fallback(self):
        from ultralytics.utils import LOGGER

        class TimedOut(Model):
            calls = 0

            def predict(self, image, **kwargs):
                self.calls += 1
                LOGGER.warning("NMS time limit 2.050s exceeded")
                return super().predict(image, **kwargs)

        with tempfile.NamedTemporaryFile(suffix=".pt") as f, patch(
            "agent.detection._load_model", return_value=TimedOut()
        ):
            detector = Detector(f.name, device="mps")
            with self.assertRaisesRegex(RuntimeError, "Incomplete NMS"):
                detector.detect(np.zeros((30, 40, 3), np.uint8), 0.0)
            self.assertEqual(detector.device, "mps")
            self.assertEqual(detector.model.calls, 2)

    def test_six_class_metadata_and_legacy_checkpoint(self):
        with tempfile.NamedTemporaryFile(suffix=".pt") as file, patch(
            "agent.detection._load_model", return_value=Model()
        ):
            self.assertEqual(len(Detector(file.name, device="cpu").class_names), 6)

        class OldModel(Model):
            names = {0: "train", 1: "ground_barrier", 2: "overhead_barrier"}

        with tempfile.NamedTemporaryFile(suffix=".pt") as file, patch(
            "agent.detection._load_model", return_value=OldModel()
        ):
            self.assertEqual(len(Detector(file.name, device="cpu").class_names), 3)

    def test_mismatched_checkpoint_is_rejected(self):
        class BadModel(Model):
            names = {0: "pillar", 1: "ground_barrier", 2: "train"}

        with tempfile.NamedTemporaryFile(suffix=".pt") as file, patch(
            "agent.detection._load_model", return_value=BadModel()
        ):
            with self.assertRaisesRegex(RuntimeError, "incompatible"):
                Detector(file.name, device="cpu")

    def test_missing_path(self):
        with self.assertRaises(ValueError):
            Detector("/missing/checkpoint.pt")

    def test_schema_dimensions_timestamp(self):
        with tempfile.NamedTemporaryFile(suffix=".pt") as f, patch(
            "agent.detection._load_model", return_value=Model()
        ):
            detector = Detector(f.name, device="cpu")
            result = detector.detect(np.zeros((60, 80, 3), dtype=np.uint8), 12.5)
            self.assertEqual(result[0].timestamp, 12.5)
            self.assertEqual(result[0].bbox, (1.0, 2.0, 20.0, 30.0))
            self.assertEqual(detector.image_shape, (60, 80))
            self.assertEqual(detector.last_timings["inference_ms"], 2)
            with self.assertRaises(ValueError):
                detector.detect(None, 13)

    def test_mps_failure_falls_back_once(self):
        class FailingMPS(Model):
            def to(self, device):
                self.device = device

            def predict(self, image, **kwargs):
                if kwargs["device"] == "mps":
                    raise RuntimeError("MPS unavailable")
                return super().predict(image, **kwargs)

        with tempfile.NamedTemporaryFile(suffix=".pt") as f, patch(
            "agent.detection._load_model", return_value=FailingMPS()
        ):
            detector = Detector(f.name, device="mps")
            detector.detect(np.zeros((30, 40, 3), dtype=np.uint8), 0)
            self.assertEqual(detector.device, "cpu")
            self.assertIn("MPS", detector.fallback_reason)


class TrackingTests(unittest.TestCase):
    def test_invalid_limits_fail_before_tracking(self):
        for settings in [
            {"max_age": float("nan")},
            {"max_age": float("inf")},
            {"history_size": 2.5},
            {"max_tracks": True},
            {"iou_threshold": float("nan")},
            {"iou_threshold": 1.1},
            {"ambiguity_margin": -0.1},
        ]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                ObstacleTracker(**settings)

    def d(self, x, t=0, c=0):
        return Detection(c, 0.9, (x, 10, x + 20, 40), t)

    def test_motion_missing_expiration(self):
        tr = ObstacleTracker(max_age=0.5, history_size=3)
        ident = tr.update([self.d(10)], 0, (100, 100))[0].id
        result = tr.update([self.d(12, 0.1)], 0.1, (100, 100))[0]
        self.assertEqual(ident, result.id)
        self.assertEqual(tr.update([], 0.3, (100, 100))[0].missed, True)
        self.assertEqual(tr.update([], 0.7, (100, 100)), [])
        self.assertEqual(tr.metrics["expired"], 1)

    def test_ambiguity_and_class(self):
        tr = ObstacleTracker()
        tr.update([self.d(10), self.d(10)], 0, (100, 100))
        tracks = tr.update([self.d(11, 0.1)], 0.1, (100, 100))
        self.assertTrue(all(t.association_ambiguous for t in tracks))
        self.assertGreater(tr.metrics["ambiguous_associations"], 0)

    def test_irregular_time_bounded_history(self):
        tr = ObstacleTracker(history_size=2)
        for t, y in [(0, 10), (0.1, 12), (0.4, 18)]:
            result = tr.update([Detection(0, 0.9, (10, y, 30, y + 20), t)], t, (100, 100))
        self.assertAlmostEqual(result[0].velocity_y, 20)
        self.assertEqual(len(result[0].history), 2)
        with self.assertRaises(ValueError):
            tr.update([], 0.2, (100, 100))

    def test_class_separation_and_capacity(self):
        tracker = ObstacleTracker(max_tracks=2)
        first = tracker.update([self.d(10)], 0, (100, 100))[0].id
        result = tracker.update([self.d(10, 0.1, c=1)], 0.1, (100, 100))
        self.assertNotEqual(first, next(t.id for t in result if not t.missed))
        result = tracker.update([self.d(70, 0.2, c=2)], 0.2, (100, 100))
        self.assertEqual(len(result), 2)
        self.assertEqual(tracker.metrics["capacity_evictions"], 1)

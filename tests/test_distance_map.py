from pathlib import Path
import unittest
from unittest.mock import patch
from scripts.distance_map import score_records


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
        from scripts import distance_map

        with patch.object(distance_map, "evaluate_distance") as evaluate:
            distance_map.main([])
        evaluate.assert_called_once_with(
            DEFAULT_OBSTACLE_CHECKPOINT, distance_map.ROOT / "data/combined/dataset.yaml"
        )

    def test_cli_accepts_explicit_paths(self):
        from scripts import distance_map

        with patch.object(distance_map, "evaluate_distance") as evaluate:
            distance_map.main(["custom.pt", "custom.yaml"])
        evaluate.assert_called_once_with(Path("custom.pt"), Path("custom.yaml"))

"""The live pillar threshold must not alter other class operating points or AP."""

import unittest
from unittest.mock import patch
from agent.detection import CONFIDENCE, live_detection_accepted, default_device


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


if __name__ == '__main__':
    unittest.main()

"""Optical transport contract on pixel patterns, not gameplay accuracy claims."""
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from agent.geometry import Geometry
from agent import track_geometry


def texture(seed=7):
    rng = np.random.default_rng(seed)
    image = np.zeros((400, 640, 3), np.uint8)
    image[220:] = rng.integers(0, 255, (180, 640, 3), dtype=np.uint8)
    return cv2.GaussianBlur(image, (3, 3), 0)


def seed_geometry():
    return Geometry({"lane_rows": [[.60, .30, .50, .70], [.90, .20, .50, .80]],
                     "provenance": {"test": "transport fixture only"},
                     "source_frame": "a", "valid_frames": ["a"], "aspect_ratio": 1.6})


class TrackedGeometryTests(unittest.TestCase):
    def tracker(self):
        self.assertTrue(hasattr(track_geometry, "TrackedLaneGeometry"), "bounded optical tracker missing")
        tracker = track_geometry.TrackedLaneGeometry()
        self.estimator_patch = patch.object(tracker.estimator, "estimate", side_effect=[seed_geometry()] + [Geometry()] * 10)
        self.estimator_patch.start()
        self.addCleanup(self.estimator_patch.stop)
        return tracker

    def test_current_pixels_transport_calibration_and_scope(self):
        tracker = self.tracker()
        first = texture()
        tracker.estimate(first, 1.0, "a")
        moved = cv2.warpAffine(first, np.float32([[1, 0, 8], [0, 1, 4]]), (640, 400))
        result = tracker.estimate(moved, 1.1, "b")
        self.assertTrue(result.valid, result.reason)
        self.assertTrue(result.config["provisional"])
        self.assertTrue(result.validate_frame(moved.shape, "b")[0])
        self.assertFalse(result.validate_frame(moved.shape, "a")[0])
        self.assertAlmostEqual(result.rows[0][1], .30 + 8 / 640, delta=.004)
        self.assertAlmostEqual(result.rows[0][0], .60 + 4 / 400, delta=.004)
        self.assertNotEqual(result.map_player((300, 270, 330, 310), moved.shape, "b", "RUNNING").status, "KNOWN")

    def test_blank_cut_and_fully_masked_current_ground_reject(self):
        for current, boxes in [(np.zeros((400, 640, 3), np.uint8), ()),
                               (texture(88), ()), (texture(), ((0, 220, 640, 400),))]:
            tracker = self.tracker()
            tracker.estimate(texture(), 1., "a")
            self.assertFalse(tracker.estimate(current, 1.1, "b", boxes).valid)

    def test_positive_bounded_gap_shape_and_reset(self):
        for timestamp, image in [(1., texture()), (.9, texture()), (1.4, texture()),
                                 (1.1, np.zeros((401, 640, 3), np.uint8))]:
            tracker = self.tracker()
            tracker.estimate(texture(), 1., "a")
            self.assertFalse(tracker.estimate(image, timestamp, "b").valid)
        tracker = self.tracker()
        tracker.estimate(texture(), 1., "a")
        tracker.reset()
        self.assertFalse(tracker.estimate(texture(), 1.1, "b").valid)

    def test_propagation_does_not_renew_source_age(self):
        tracker = self.tracker()
        tracker.estimate(texture(), 1., "a")
        for timestamp in (1.2, 1.4):
            self.assertTrue(tracker.estimate(texture(), timestamp, str(timestamp)).valid)
        self.assertFalse(tracker.estimate(texture(), 1.6, "expired").valid)

    def test_previous_object_mask_prevents_object_only_flow(self):
        tracker = self.tracker()
        image = texture()
        tracker.estimate(image, 1., "a", ((0, 220, 640, 400),))
        self.assertFalse(tracker.estimate(image, 1.1, "b").valid)

    def test_fresh_geometry_remains_provisional(self):
        tracker = self.tracker()
        result = tracker.estimate(texture(), 1., "a")
        self.assertTrue(result.valid)
        self.assertTrue(result.config.get("provisional"))

    def test_small_feature_cluster_cannot_support_whole_track(self):
        tracker = self.tracker()
        image = texture()
        image[:, :270] = 0
        image[:, 370:] = 0
        tracker.estimate(image, 1., "a")
        self.assertFalse(tracker.estimate(image, 1.1, "b").valid)

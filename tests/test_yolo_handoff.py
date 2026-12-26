"""Protect the packed YOLO to Double DQN interface."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from runner.policy import Box
from runner.vision import decode_boxes, detection_rows


class TestBoxes(unittest.TestCase):
    def test_host_rows_preserve_offset_and_filtering(self):
        obs = torch.tensor([[-1, 20, 90, 120, .875, 0], [1, 2, 3, 4, .75, 1],
                            [1, 2, 3, 4, float("nan"), 0], [4, 4, 4, 4, 1, 0]])
        player = torch.tensor([[0, 30, 10, 50, .25, 0]])
        with patch("torch.cat", side_effect=AssertionError("extra CPU copy")):
            objects, people = detection_rows(obs, player)
        self.assertEqual(decode_boxes(objects, ["train","pillar"], (100,100)),
                         [Box("train", .875, (0.,.2,.9,1.))])
        self.assertEqual(decode_boxes(people, ["player"], (100,100), 40, .25),
                         [Box("player", .25, (.4,.3,.5,.5))])

    def test_accelerator_batches_both_detectors_for_one_read(self):
        class DeviceRows(list):
            device = SimpleNamespace(type="mps")
            def tolist(self):
                raise AssertionError("Read before batching")
        obs = DeviceRows([[1,2,3,4,.875,1],[4,5,6,7,.75,0]])
        player = DeviceRows([[10,20,30,40,.5,0]])
        with patch("torch.cat") as cat:
            cat.return_value.tolist.return_value = list(obs) + list(player)
            self.assertEqual(detection_rows(obs, player), (obs, player))
            cat.assert_called_once_with((obs,player),dim=0)
            cat.return_value.tolist.assert_called_once_with()

    def test_empty_detections(self):
        empty = torch.empty((0,6))
        player = torch.tensor([[0,10,20,30,.5,0]])
        self.assertEqual(detection_rows(empty, empty), ([], []))
        self.assertEqual(detection_rows(empty, player), ([], player.tolist()))
        self.assertEqual(detection_rows(player, empty), (player.tolist(), []))

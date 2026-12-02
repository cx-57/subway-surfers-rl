"""Saved-log checks run without screen capture or desktop input."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from agent.offline import (build_report, compare_replay, distribution, evaluation_report,
                           markdown_report, observation_report)


def frame(timestamp=1, age=.1):
    return dict(state=dict(timestamp=timestamp, observation_age=age, image_shape=[100, 100],
                           player=dict(bbox=[40, 55, 60, 85], estimated_lane=1, movement="UNKNOWN"),
                           tracks=[], recommendation=dict(action="NO_OP")))


class OfflineTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.path = self.root / "states.jsonl"

    def write(self, rows, path=None):
        (path or self.path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_percentiles_empty_and_single(self):
        self.assertIsNone(distribution([])["p95"])
        self.assertEqual(distribution([7])["p95"], 7)
        self.assertAlmostEqual(distribution([0, 10])["p95"], 9.5)

    def test_visibility_staleness_and_diagnostics_are_separate(self):
        missing = frame(2, .8)
        missing["state"]["player"] = dict(bbox=None, estimated_lane=2)
        self.write([frame(), missing])
        result = observation_report(self.path)
        self.assertEqual(result["player_visible_frames"], 1)
        self.assertEqual(result["player_lane_available_frames"], 1)
        self.assertEqual(result["movement_available_frames"], 0)
        self.assertEqual(result["stale_fraction"], .5)
        self.assertEqual(result["diagnostic_recommendations"], {"NO_OP": 2})
        self.assertEqual(result["interval_seconds"]["mean"], 1)

    def test_replay_is_deterministic_and_resets_between_recordings(self):
        self.write([frame(), frame(1.2)])
        other = self.root / "second"
        other.mkdir()
        self.write([frame(), frame(1.2)], other / "states.jsonl")
        report = build_report([self.root], replay_encoder=True)
        self.assertEqual(report["errors"], [])
        hashes = [item["summary"]["encoded_vectors_sha256"] for item in report["sources"]]
        self.assertEqual(hashes[0], hashes[1])
        baseline = json.loads(json.dumps(report))
        self.assertEqual(compare_replay(report, baseline), [])
        self.assertEqual(compare_replay(build_report([self.root], True), baseline), [])

    def test_exact_regression_detects_feature_schema_and_source_changes(self):
        self.write([frame()])
        report = build_report([self.path], True)
        for field, value, message in (
            ("encoded_vectors_sha256", "different", "Encoded features changed"),
            ("encoder_schema", {}, "Encoder schema changed"),
        ):
            baseline = copy.deepcopy(report)
            baseline["sources"][0]["summary"][field] = value
            self.assertIn(message, compare_replay(report, baseline)[0])
        baseline = copy.deepcopy(report)
        baseline["sources"][0]["sha256"] = "changed"
        self.assertIn("Source bytes changed", compare_replay(report, baseline)[0])
        baseline["sources"] = []
        self.assertIn("source set differs", compare_replay(report, baseline)[0])

    def test_monotonicity_invalid_age_and_malformed_json_fail_with_line(self):
        for bad in (frame(1), frame(2, -1), frame(2, float("nan"))):
            self.write([frame(), bad])
            report = build_report([self.path])
            self.assertEqual(report["sources"][0]["status"], "error")
            self.assertIn(":2:", report["errors"][0])
        self.path.write_text("{broken\n", encoding="utf-8")
        self.assertIn(":1:", build_report([self.path])["errors"][0])

    def test_invalid_boxes_fail_encoder_contract(self):
        bad = frame()
        bad["state"]["tracks"] = [dict(id=1, class_id=0, confidence=.9, bbox=[5, 5, 500, 50],
                                        first_seen=1, last_seen=1, lane={})]
        self.write([bad])
        report = build_report([self.path], True)
        self.assertIn("Invalid obstacle bounding box", report["errors"][0])

    def test_empty_files_are_explicit_and_not_comparable(self):
        self.write([])
        report = build_report([self.path], True)
        self.assertEqual(report["sources"][0]["status"], "empty")
        self.assertIsNone(report["sources"][0]["summary"]["encoded_vectors_sha256"])
        self.assertIn("empty/invalid", compare_replay(report, report)[0])

    def test_missing_sources_fail_instead_of_empty_success(self):
        with self.assertRaisesRegex(ValueError, "No states"):
            build_report([self.root])
        with self.assertRaisesRegex(ValueError, "No supported"):
            build_report([self.root / "absent"])

    def test_evaluation_statistics_censoring_and_single_episode(self):
        path = self.root / "evaluation_episodes.jsonl"
        episodes = [dict(policy="dqn", episode=i, survival_seconds=value, reward=value - 1,
                         terminated=True, truncated=False) for i, value in enumerate([2, 4, 6])]
        episodes.append(dict(policy="noop", episode=0, survival_seconds=10, reward=10,
                             terminated=False, truncated=True))
        self.write(episodes, path)
        result = evaluation_report(path)
        self.assertEqual(result["dqn"]["survival_seconds"]["median"], 4)
        self.assertIsNotNone(result["dqn"]["mean_survival_bootstrap_95_interval"])
        self.assertEqual(result["noop"]["truncations"], 1)
        self.assertIsNone(result["noop"]["mean_survival_bootstrap_95_interval"])
        self.assertEqual(result, evaluation_report(path))
        self.assertIn("| dqn | 3 |", markdown_report(build_report([path])))
        self.write(episodes + [episodes[0]], path)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluation_report(path)

    def test_cli_writes_report_preserves_sources_and_fails_regression(self):
        self.write([frame()])
        original = self.path.read_bytes()
        output = self.root / "report"
        command = [sys.executable, "scripts/offline_report.py", str(self.path),
                   "--replay-encoder", "--output", str(output)]
        completed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(original, self.path.read_bytes())
        self.assertTrue((output / "report.md").is_file())
        baseline = output / "report.json"
        contents = json.loads(baseline.read_text())
        contents["sources"][0]["summary"]["encoded_vectors_sha256"] = "changed"
        baseline.write_text(json.dumps(contents))
        command[-1] = str(self.root / "comparison")
        completed = subprocess.run(command + ["--baseline", str(baseline)], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 1, completed.stderr)
        completed = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 2)


if __name__ == "__main__":
    unittest.main()

"""Related regression tests, grouped by subsystem."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from agent.offline import (build_report, compare_replay, distribution, evaluation_report,
                           markdown_report, observation_report)
from scripts.review import (
    encounter_timings, reviewed_encounters, reviewed_frames, load_attempt, timing_range,
)
from tempfile import TemporaryDirectory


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
        command = [sys.executable, "scripts/review.py", "report", str(self.path),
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


class EncounterTimingsTests(unittest.TestCase):
    def test_reviewed_pass_preserves_motion_and_warning_uncertainty(self):
        marks = [{
            "track_id": "17", "lane": "1", "outcome": "passed",
            "event_start_s": "8.30", "event_end_s": "8.40",
            "motion_start_s": "7.73", "motion_end_s": "7.80",
        }]
        tracks = [(17, 1, 7.30, 8.0, 8.11, "JUMP", 110)]
        self.assertEqual(list(reviewed_encounters(tracks, marks)), [
            (17, 1, "1", "passed", 8.3, 8.4, 7.73, 7.8,
             7.3, 8.0, 8.11, "JUMP", 110, 0.5, 0.67, 0.19, 0.29),
        ])
        marks[0].update(outcome="crashed", event_start_s="8.01", event_end_s="8.10",
                        motion_start_s="", motion_end_s="")
        result = list(reviewed_encounters(tracks, marks))[0]
        self.assertEqual(result[13:], (None, None, -0.1, -0.01))

    def test_reviewed_frames_match_by_time_and_leave_capture_gaps_blank(self):
        player = {"estimated_lane": 0, "movement": "UNKNOWN",
                  "localization": {"footpoint_valid": False}}
        frames = [(0.0, "first", player), (0.12, "second", player)]
        marks = [
            {"video_s": "0.11", "lane": "0", "pose": "ROLLING", "support": "track"},
            {"video_s": "0.5", "lane": "1", "pose": "JUMPING", "support": "air"},
        ]
        self.assertEqual(list(reviewed_frames(frames, marks)), [
            (0.11, "second", 0.12, "0", 0, "ROLLING", "UNKNOWN", "track", False),
            (0.5, None, None, "1", None, "JUMPING", None, "air", None),
        ])

    def test_keeps_first_warning_per_track_and_leaves_missing_events_blank(self):
        def event(time, kind, track, action):
            return (time, "", kind, 1, "UNKNOWN", True, track, 0, 0.9,
                    [1], [], action, "", 80)

        rows = [
            event(1, "first detected", 4, "NO_OP"),
            event(1, "first detected", 5, "NO_OP"),
            event(2, "first nearby", 4, "NO_OP"),
            event(2.5, "recommendation changed", 4, "LEFT"),
            event(3, "recommendation changed", 4, "RIGHT"),
            event(4, "recommendation changed", None, "UNKNOWN"),
        ]
        self.assertEqual(list(encounter_timings(rows)), [
            (4, 0, 1, 2, 2.5, "LEFT", 80),
            (5, 0, 1, None, None, None, None),
        ])


class AvoidanceTrialTests(unittest.TestCase):
    def test_proximity_accepts_live_capture_array(self):
        from agent.offline import proximity_samples
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'states.json'
            state = dict(timestamp=1., observation_age=.1,
                         tracks=[dict(id=2, class_id=0)], nearby_track_ids=[2])
            path.write_text(json.dumps([dict(image='0015.jpg', state=state)]))
            self.assertTrue(proximity_samples(path)[('0015.jpg', 2)]['nearby'])

    def test_proximity_cli_template_round_trip(self):
        from scripts.review import proximity_main
        from contextlib import redirect_stdout
        from io import StringIO
        import csv
        with TemporaryDirectory() as folder:
            log, marks = Path(folder) / 'states.jsonl', Path(folder) / 'marks.csv'
            state = dict(timestamp=1., observation_age=.1, tracks=[
                dict(id=1, class_id=0, missed=False)], nearby_track_ids=[1])
            log.write_text(json.dumps(dict(frame_id='f', state=state)) + '\n')
            proximity_main([str(log), '--template', str(marks)])
            with marks.open(newline='') as stream:
                reader = csv.DictReader(stream)
                fields, entries = reader.fieldnames, list(reader)
            self.assertEqual(entries[0]['nearby'], '')
            entries[0]['nearby'] = '1'
            with marks.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                writer.writerows(entries)
            output = StringIO()
            with redirect_stdout(output):
                proximity_main([str(log), '--marks', str(marks)])
            report = json.loads(output.getvalue())
            self.assertEqual(report['groups']['overall']['precision'], 1.)
            self.assertEqual(report['groups']['overall']['false_negative'], 0)

    def test_proximity_rejects_empty_review_and_invalid_latency_without_crossing(self):
        from agent.offline import score_proximity
        sample = {('f', 1): dict(class_id=0, nearby=False, eligible=True,
                                timestamp=1., age=.1)}
        mark = dict(log_sha256='x', frame_id='f', track_id='1', nearby='')
        with self.assertRaisesRegex(ValueError, 'reviewed'):
            score_proximity(sample, [mark], log_sha256='x')
        mark.update(nearby='0', keyboard_latency_seconds='-1')
        with self.assertRaisesRegex(ValueError, 'latency'):
            score_proximity(sample, [mark], log_sha256='x')

    def test_proximity_reviews_do_not_infer_truth_or_latency(self):
        from agent.offline import score_proximity
        samples = {('f1', 2): dict(class_id=0, nearby=True, eligible=True,
                                  timestamp=10., age=.1),
                   ('f2', 2): dict(class_id=0, nearby=False, eligible=True,
                                  timestamp=11., age=.1)}
        marks = [dict(log_sha256='abc', frame_id='f1', track_id='2', nearby='0'),
                 dict(log_sha256='abc', frame_id='f2', track_id='2', nearby='1')]
        result = score_proximity(samples, marks, log_sha256='abc')
        self.assertEqual(result['groups']['overall']['false_positive'], 1)
        self.assertEqual(result['groups']['overall']['false_negative'], 1)
        self.assertEqual(result['encounters'], 1)
        self.assertIsNone(result['reaction_budget_seconds']['median'])
        with self.assertRaises(ValueError):
            score_proximity(samples, marks, log_sha256='wrong')

    def test_proximity_reaction_budget_and_ineligible_observation(self):
        from agent.offline import score_proximity
        samples = {('f1', 2): dict(class_id=1, nearby=True, eligible=True,
                                  timestamp=10., age=.2),
                   ('f2', 3): dict(class_id=0, nearby=True, eligible=False,
                                  timestamp=10., age=1.)}
        marks = [dict(log_sha256='x', frame_id='f1', track_id='2', nearby='1',
                      event_timestamp='11', keyboard_latency_seconds='.1'),
                 dict(log_sha256='x', frame_id='f2', track_id='3', nearby='0')]
        result = score_proximity(samples, marks, log_sha256='x')
        self.assertAlmostEqual(result['reaction_budget_seconds']['median'], .7)
        self.assertEqual(result['ineligible_or_unknown'], 1)
        self.assertEqual(result['groups']['overall']['true_positive'], 1)
        self.assertNotIn('class_0', result['groups'])

    def test_uses_video_clock_and_dispatch_interval(self):
        with TemporaryDirectory() as folder:
            run = Path(folder)
            (run / "states.jsonl").write_text('{"state":{"timestamp":100}}\n')
            event = dict(event="command", sent=True, action="JUMP",
                         scheduled_offset_s=2, issued_at=102.3, dispatch_finished_at=102.4)
            (run / "controls.jsonl").write_text(json.dumps(event) + "\n")
            row = dict(recording=".", action="JUMP", scheduled_offset_s="2",
                       reference_start_s="1.9", reference_end_s="2.0",
                       outcome="passed", scenario="center_barrier", class_id="1", lane="1")
            attempt = load_attempt(row, run)
            self.assertEqual(attempt.delay, (0.3, 0.5))
            self.assertEqual(attempt.group, ("center_barrier", 1, 1, "JUMP"))
            event["sent"] = False
            (run / "controls.jsonl").write_text(json.dumps(event) + "\n")
            with self.assertRaisesRegex(ValueError, "successful dispatch"):
                load_attempt(row, run)

    def test_range_requires_ordered_attempts_from_distinct_recordings(self):
        from scripts.review import Attempt

        group = ("center_barrier", 1, 1, "JUMP")
        passed = Attempt(Path("pass"), group, "passed", (0.30, 0.40))
        failed = Attempt(Path("fail"), group, "late_collision", (0.45, 0.55))
        self.assertEqual(timing_range([passed, failed]), ("bracketed", 0.30, 0.55))
        overlap = Attempt(Path("overlap"), group, "late_collision", (0.39, 0.51))
        self.assertEqual(timing_range([passed, overlap]), ("overlap", None, None))
        early = Attempt(Path("early"), group, "late_collision", (0.10, 0.20))
        self.assertEqual(timing_range([passed, failed, early]), ("inconsistent", None, None))
        other = Attempt(Path("other"), ("other", 1, 1, "JUMP"),
                        "late_collision", (0.45, 0.55))
        self.assertEqual(timing_range([passed, other]), ("unmatched", None, None))
        same_run = Attempt(passed.recording, group, "late_collision", (0.45, 0.55))
        self.assertEqual(timing_range([passed, same_run]), ("unmatched", None, None))

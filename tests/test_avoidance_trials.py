import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.review_avoidance_trials import load_attempt, timing_range


class AvoidanceTrialTests(unittest.TestCase):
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
        from scripts.review_avoidance_trials import Attempt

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

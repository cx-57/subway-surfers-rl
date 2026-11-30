import unittest

from scripts.review_observation import encounter_timings, reviewed_encounters, reviewed_frames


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

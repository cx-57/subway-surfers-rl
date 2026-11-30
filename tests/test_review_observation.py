import unittest

from scripts.review_observation import encounter_timings, reviewed_frames


class EncounterTimingsTests(unittest.TestCase):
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

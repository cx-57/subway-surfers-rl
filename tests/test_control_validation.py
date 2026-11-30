import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.control_validation import ControlValidation, read_schedule
from agent.state import GameState


class ControlValidationTests(unittest.TestCase):
    def test_timed_trial_stops_if_gameplay_hud_disappears(self):
        with tempfile.TemporaryDirectory() as folder:
            sent = []
            validation = ControlValidation(Path(folder), sent.append,
                                           schedule=((0.5, "JUMP", None),))
            state = GameState(10, (100, 100))
            validation.update(state, "playing")
            state.timestamp = 10.4
            validation.update(state, "score_screen", gameplay_visible=False)
            state.timestamp = 10.5
            validation.update(state, "later_hud")
            self.assertTrue(validation.aborted)
            self.assertEqual(sent, [])

    def test_timed_trial_uses_custom_schedule_and_aborts_late_dispatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            schedule_path = path / "trial.json"
            schedule_path.write_text('[[1.0, "JUMP"], [2.0, "ROLL"]]')
            schedule = read_schedule(schedule_path, 3.0)
            sent = []
            validation = ControlValidation(path, sent.append, schedule=schedule, max_lateness=0.15)
            state = GameState(10.0, (100, 100))
            validation.update(state, "menu", gameplay_visible=False)
            self.assertFalse((path / "controls.jsonl").exists())
            validation.update(state, "start")
            state.timestamp = 11.05
            with patch("agent.control_validation.monotonic", side_effect=[11.10, 11.12]):
                validation.update(state, "jump")
            state.timestamp = 12.2
            validation.update(state, "late")
            self.assertEqual(sent, ["JUMP"])
            self.assertTrue(validation.aborted)
            commands = [
                json.loads(line) for line in (path / "controls.jsonl").read_text().splitlines()
            ]
            self.assertEqual(commands[1]["scheduled_offset_s"], 1.0)
            self.assertIsNone(commands[1]["command_expected_lane"])

    def test_timed_trial_rejects_late_actual_dispatch_even_if_capture_is_timely(self):
        with tempfile.TemporaryDirectory() as folder:
            sent = []
            validation = ControlValidation(Path(folder), sent.append,
                                           schedule=((0.5, "JUMP", None),), max_lateness=.15)
            state = GameState(10, (100, 100))
            validation.update(state, "start")
            state.timestamp = 10.55
            with patch("agent.control_validation.monotonic", side_effect=[10.75, 10.76]):
                validation.update(state, "late_processing")
            self.assertTrue(validation.aborted)
            self.assertEqual(sent, [])

    def test_schedule_rejects_unknown_actions_and_out_of_order_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trial.json"
            for contents in ('[[1, "SPACE"]]', '[[2, "LEFT"], [1, "RIGHT"]]', '[[3, "JUMP"]]'):
                path.write_text(contents)
                with self.assertRaises(ValueError):
                    read_schedule(path, 3.0)

    def test_dispatch_log_brackets_the_keypress(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            validation = ControlValidation(path, lambda action: None)
            state = GameState(100.0, (100, 100))
            validation.update(state, "start")
            state.timestamp = 105.0
            with patch("agent.control_validation.monotonic", side_effect=[105.08, 105.13]):
                validation.update(state, "before_keypress")
            event = json.loads((path / "controls.jsonl").read_text().splitlines()[-1])
            self.assertEqual(event["issued_at"], 105.08)
            self.assertEqual(event["dispatch_finished_at"], 105.13)

    def test_commands_are_bounded_and_observations_are_not_ground_truth(self):
        with tempfile.TemporaryDirectory() as folder:
            sent = []
            validation = ControlValidation(Path(folder), sent.append)
            state = GameState(100.0, (100, 100))
            validation.update(state, "first")
            state.timestamp = 105.0
            validation.update(state, "left")
            validation.update(state, "same_frame")
            self.assertEqual(sent, ["LEFT"])
            state.timestamp = 105.7
            state.player.lane_candidates = (0,)
            validation.update(state, "settled")
            events = []
            for x in (Path(folder) / "controls.jsonl").read_text().splitlines():
                events.append(json.loads(x))
            observation = next(x for x in events if x["event"] == "observation")
            self.assertEqual(observation["command_expected_lane"], 0)
            self.assertEqual(observation["lane_candidates"], [0])
            self.assertIsNone(state.player.lane)
            state.timestamp = 140.0
            validation.update(state, "late")
            self.assertEqual(sent, ["LEFT"])  # Never burst overdue commands.

    def test_focus_failure_aborts_remaining_commands(self):
        with tempfile.TemporaryDirectory() as folder:

            def failed(action):
                raise RuntimeError("Chrome is not focused")

            validation = ControlValidation(Path(folder), failed)
            state = GameState(0.0, (100, 100))
            validation.update(state, "start")
            state.timestamp = 5.0
            validation.update(state, "attempt")
            self.assertTrue(validation.aborted)
            state.timestamp = 8.0
            validation.update(state, "later")
            events = []
            for x in (Path(folder) / "controls.jsonl").read_text().splitlines():
                events.append(json.loads(x))
            self.assertEqual(sum(x["event"] == "command" for x in events), 1)
            self.assertFalse(events[-1]["sent"])

"""Related regression tests, grouped by subsystem."""

import time
import sys
import unittest
import threading
import numpy as np
from agent.capture import Frame, LatestFrame, VideoRecorder
import json
from pathlib import Path
import tempfile
import cv2
import contextlib
import importlib.util
import io
import os
import signal
from unittest.mock import patch
from scripts import gameplay as g


class CaptureTests(unittest.TestCase):
    def test_demo_disk_full_alignment_preserves_frame_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = dict(status='recording', frames_saved=0)
            with patch.object(g, 'align_demonstration', side_effect=OSError(28, 'No space')):
                g.finalize_demonstration(path, metadata, 652, 3, 51.)
            saved = json.loads((path/'metadata.json').read_text())
            self.assertEqual(saved['frames_saved'], 652)
            self.assertEqual(saved['status'], 'needs_alignment')

    @unittest.skipUnless(sys.platform == 'darwin', 'macOS fixed-key listener')
    def test_demo_native_arrow_decoder_ignores_text_keys(self):
        from Quartz import CGEventCreateKeyboardEvent
        listener = g.arrow_listener(lambda *args: None)
        for code, name in ((123, 'left'), (124, 'right'), (125, 'down'), (126, 'up')):
            key = listener._event_to_key(CGEventCreateKeyboardEvent(None, code, True))
            self.assertEqual(key.name, name)
        self.assertIsNone(listener._event_to_key(CGEventCreateKeyboardEvent(None, 0, True)))

    def test_demo_waits_for_permission_flag_initialization(self):
        from unittest.mock import Mock
        listener = Mock(IS_TRUSTED=False)
        listener.wait.side_effect = lambda: setattr(listener, 'IS_TRUSTED', True)
        g.start_key_listener(listener)
        listener.start.assert_called_once()
        listener.wait.assert_called_once()
        listener.wait.side_effect = None
        listener.IS_TRUSTED = False
        with self.assertRaisesRegex(RuntimeError, 'Accessibility'):
            g.start_key_listener(listener)

    def test_demo_alignment_never_crosses_episode(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            frames = [dict(episode=1, image='one.jpg', timestamp=1., capture_start=.9, capture_end=1.1),
                      dict(episode=1, image='two.jpg', timestamp=2., capture_start=1.9, capture_end=2.1),
                      dict(episode=2, image='three.jpg', timestamp=3., capture_start=2.9, capture_end=3.1)]
            (path/'frames.jsonl').write_text(''.join(json.dumps(f)+'\n' for f in frames))
            events = [dict(episode=1, timestamp=1.5), dict(episode=1, timestamp=2.5)]
            (path/'actions.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in events))
            result = g.align_demonstration(path)
            self.assertEqual(result['unbracketed_events'], 1)
            saved = [json.loads(x) for x in (path/'actions.jsonl').read_text().splitlines()]
            self.assertEqual(saved[0]['frame_after'], 'two.jpg')
            self.assertIsNone(saved[1]['frame_after'])

    def test_demo_key_repeats_and_boundary_exclusion(self):
        with tempfile.TemporaryDirectory() as folder:
            with g.DemonstrationLog(Path(folder)) as log:
                log.key('left', True, 1.)
                log.begin(2.)
                log.key('left', True, 2.1)
                log.key('left', True, 2.2)
                log.key('left', False, 2.3)
                log.end(3., 'hud lost')
                log.key('right', True, 3.1)
            events = [json.loads(x) for x in (Path(folder)/'actions.jsonl').read_text().splitlines()]
            self.assertEqual([x['event'] for x in events], ['press', 'repeat', 'release'])
            self.assertEqual([x['timestamp'] for x in events], [2.1, 2.2, 2.3])

    def test_bounded_frame_iterator_keeps_final_frame_and_stops_at_eof(self):
        values = iter([Frame(np.zeros((2, 2, 3), dtype=np.uint8), 2, 3), None])
        with LatestFrame(lambda: next(values)) as capture:
            frames = list(capture.frames(duration=1))
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0].timestamp, 2)

    def test_zero_duration_does_not_read_a_frame(self):
        capture = LatestFrame(lambda: None)
        self.assertEqual(list(capture.frames(duration=0)), [])

    def test_source_resources_close_on_the_capture_thread(self):
        class Source:
            def __call__(self):
                self.thread = threading.get_ident()
                return None

            def close(self):
                self.closed_on = threading.get_ident()

        source = Source()
        with LatestFrame(source) as capture:
            with self.assertRaises(EOFError):
                capture.get(timeout=1)
        self.assertEqual(source.closed_on, source.thread)
        self.assertNotEqual(source.closed_on, threading.get_ident())

    def test_latest_slot_and_shutdown(self):
        def source():
            time.sleep(0.001)
            return np.zeros((3, 4, 3), dtype=np.uint8)

        with LatestFrame(source) as capture:
            time.sleep(0.03)
            frame = capture.get(timeout=1)
            self.assertEqual(frame.image.shape, (3, 4, 3))
            self.assertGreater(capture.dropped, 0)
        self.assertFalse(capture.alive)

    def test_failure_propagates(self):
        def source():
            raise ValueError("permission")

        with LatestFrame(source) as capture:
            with self.assertRaisesRegex(RuntimeError, "capture"):
                capture.get(timeout=1)

    def test_eof_consumes_final_frame(self):
        values = iter([Frame(np.zeros((2, 2, 3), dtype=np.uint8), 2, 3), None])
        with LatestFrame(lambda: next(values)) as capture:
            self.assertEqual(capture.get(timeout=1).timestamp, 2)
            with self.assertRaises(EOFError):
                capture.get(timeout=1)

    def test_cleanup_does_not_mask_primary_failure(self):
        from unittest.mock import patch

        capture = LatestFrame(lambda: None)
        with patch.object(capture, "close", side_effect=RuntimeError("cleanup")):
            with self.assertRaisesRegex(ValueError, "primary"):
                with capture:
                    raise ValueError("primary")


class VideoTests(unittest.TestCase):
    def test_time_resampling_and_readable_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "observation.mp4"
            image = np.full((80, 120, 3), 120, np.uint8)
            with VideoRecorder(path, fps=10) as recorder:
                recorder.write(image, 4.0)
                recorder.write(image, 4.05)
                recorder.write(image, 4.3)
            np.testing.assert_array_equal(image, np.full((80, 120, 3), 120, np.uint8))
            capture = cv2.VideoCapture(str(path))
            self.assertTrue(capture.isOpened())
            self.assertEqual(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)), 4)
            self.assertTrue(capture.read()[0])
            capture.release()
            info = json.loads(path.with_suffix(".json").read_text())
            self.assertEqual(info["frames_written"], 4)
            self.assertAlmostEqual(info["source_duration_seconds"], 0.3)

    def test_existing_file_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "observation.mp4"
            path.write_bytes(b"keep")
            with self.assertRaises(FileExistsError):
                with VideoRecorder(path):
                    pass
            self.assertEqual(path.read_bytes(), b"keep")

    def test_close_is_terminal_and_empty_recording_creates_nothing(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "empty.mp4"
            recorder = VideoRecorder(path)
            recorder.close()
            recorder.close()
            self.assertFalse(path.exists())
            with self.assertRaisesRegex(RuntimeError, "closed"):
                recorder.write(np.zeros((4, 4, 3), np.uint8), 0.0)

    def test_existing_sidecar_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "observation.mp4"
            path.with_suffix(".json").write_text("keep")
            with self.assertRaises(FileExistsError):
                VideoRecorder(path)
            self.assertEqual(path.with_suffix(".json").read_text(), "keep")

    def test_context_preserves_primary_failure_when_cleanup_also_fails(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as folder:
            recorder = VideoRecorder(Path(folder) / "observation.mp4")
            with patch.object(recorder, "close", side_effect=OSError("cleanup")):
                with self.assertRaisesRegex(ValueError, "primary"):
                    with recorder:
                        raise ValueError("primary")


class Screen:
    monitors = [{}, dict(left=-200, top=0, width=200, height=100)]

    def __init__(self, error=None):
        self.error = error
        self.regions = []
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def grab(self, region):
        self.regions.append(dict(region))
        if self.error and len(self.regions) > 1:
            raise self.error
        # Simulate a Retina screenshot with twice as many image pixels.
        return np.zeros((region["height"] * 2, region["width"] * 2, 4), np.uint8)


class GameplayTests(unittest.TestCase):
    def run_collector(self, output, screen=None, selection=None, fps=2):
        screen = screen or Screen()
        # A fake clock makes the capture loop run without waiting in real time.
        now = [0.0]

        def sleep(seconds):
            now[0] += seconds

        def select(preview):
            if selection is not None:
                return selection
            height, width = preview.shape[:2]
            return width // 4, height // 4, width // 2, height // 2

        with (
            patch.multiple(
                g, FPS=fps, DURATION=1, START_DELAY=0, SELECTION_DELAY=0, OUTPUT=Path(output)
            ),
            patch.object(g.mss, "MSS", return_value=screen),
            patch.object(g.time, "perf_counter", side_effect=lambda: now[0]),
            patch.object(g.time, "sleep", side_effect=sleep),
            patch.object(g, "select_area", side_effect=select),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            g.main()
        return screen

    def test_captures_readable_images_and_maps_retina_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            screen = self.run_collector(tmp)
            frames = list(Path(tmp).glob("session_*/frame_*.jpg"))
            self.assertEqual(len(frames), 2)
            self.assertTrue(all(cv2.imread(str(frame)) is not None for frame in frames))
            names = []
            for frame in sorted(frames):
                names.append(frame.name)
            self.assertEqual(names, ["frame_000001.jpg", "frame_000002.jpg"])
            region = screen.regions[1]
            for key, expected in dict(left=-150, top=25, width=100, height=50).items():
                self.assertAlmostEqual(region[key], expected, delta=1)
            self.assertTrue(screen.closed)
            metadata = json.loads(next(Path(tmp).glob("session_*/metadata.json")).read_text())
            self.assertEqual(metadata["status"], "completed")
            self.assertEqual(metadata["frames_saved"], len(frames))
            self.assertEqual(metadata["requested_fps"], 2)
            self.assertEqual(metadata["requested_duration"], 1)
            self.assertEqual(metadata["region"], region)
            self.assertIsNotNone(metadata["start_timestamp"])
            self.assertIsNotNone(metadata["end_timestamp"])

    def test_twenty_fps_saves_twenty_frames_in_one_second(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_collector(tmp, fps=20)
            metadata = json.loads(next(Path(tmp).glob("session_*/metadata.json")).read_text())
            self.assertEqual(metadata["frames_saved"], 20)
            self.assertEqual(len(list(Path(tmp).glob("session_*/frame_*.jpg"))), 20)
            self.assertAlmostEqual(metadata["actual_fps"], 20)

    def select_with_clicks(self, steps):
        callbacks = []

        def next_key(delay):
            clicks, key = steps.pop(0)
            for x, y in clicks:
                callbacks[0](cv2.EVENT_LBUTTONDOWN, x, y, 0, None)
            return key

        with (
            patch.object(cv2, "namedWindow"),
            patch.object(
                cv2,
                "setMouseCallback",
                side_effect=lambda title, callback: callbacks.append(callback),
            ),
            patch.object(cv2, "imshow"),
            patch.object(cv2, "waitKey", side_effect=next_key),
            patch.object(cv2, "getWindowProperty", return_value=1),
            patch.object(cv2, "destroyAllWindows"),
        ):
            return g.select_area(np.zeros((100, 100, 3), np.uint8))

    def test_two_click_selection_works_in_either_direction(self):
        self.assertEqual(self.select_with_clicks([([(80, 90), (10, 20)], 13)]), (10, 20, 70, 70))

    def test_two_click_selection_can_be_redone(self):
        self.assertEqual(
            self.select_with_clicks([([(1, 1), (4, 4)], ord("r")), ([(10, 20), (80, 90)], 13)]),
            (10, 20, 70, 70),
        )

    def test_two_click_selection_can_be_cancelled(self):
        self.assertIsNone(self.select_with_clicks([([], 27)]))

    def test_cancel_creates_no_session(self):
        with tempfile.TemporaryDirectory() as tmp:
            screen = self.run_collector(tmp, selection=(0, 0, 0, 0))
            self.assertEqual(list(Path(tmp).iterdir()), [])
            self.assertEqual(len(screen.regions), 1)
            self.assertTrue(screen.closed)

    def test_recordings_never_replace_previous_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_collector(tmp)
            original = {}
            for path in Path(tmp).glob("session_*/*.jpg"):
                original[path] = path.read_bytes()
            self.run_collector(tmp)
            self.assertEqual(len(list(Path(tmp).glob("session_*"))), 2)
            self.assertTrue(all(path.read_bytes() == data for path, data in original.items()))

    def test_failed_write_removes_partial_image_and_closes_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            screen = Screen()

            def fail_write(filename, *args):
                Path(filename).write_bytes(b"partial")
                return False

            with patch.object(cv2, "imwrite", side_effect=fail_write), self.assertRaises(OSError):
                self.run_collector(tmp, screen)
            self.assertEqual(list(Path(tmp).glob("session_*/*.jpg")), [])
            self.assertTrue(screen.closed)
            metadata = json.loads(next(Path(tmp).glob("session_*/metadata.json")).read_text())
            self.assertEqual(metadata["status"], "failed")
            self.assertEqual(metadata["frames_saved"], 0)
            self.assertIn("Could not save", metadata["reason"])

    def test_keyboard_interrupt_closes_screen(self):
        with tempfile.TemporaryDirectory() as tmp:
            screen = self.run_collector(tmp, Screen(error=KeyboardInterrupt()))
            self.assertTrue(screen.closed)
            metadata = json.loads(next(Path(tmp).glob("session_*/metadata.json")).read_text())
            self.assertEqual(metadata["status"], "interrupted")
            self.assertEqual(metadata["frames_saved"], 0)

    def test_image_is_published_only_after_a_successful_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            real_write = cv2.imwrite
            real_link = os.link
            published = []

            def write(filename, *args):
                self.assertFalse((folder / "frame_000001.jpg").exists())
                return real_write(filename, *args)

            def publish(source, destination):
                self.assertIsNotNone(cv2.imread(str(source)))
                real_link(source, destination)
                published.append(destination)

            folder = Path(tmp) / "writer"
            folder.mkdir()
            with patch.object(cv2, "imwrite", side_effect=write), patch.object(
                os, "link", side_effect=publish
            ):
                g.save_image(folder / "frame_000001.jpg", np.zeros((8, 8, 3), np.uint8))
            self.assertEqual(len(published), 1)
            self.assertEqual(len(list(folder.iterdir())), 1)
            before = published[0].read_bytes()
            with self.assertRaises(FileExistsError):
                g.save_image(published[0], np.ones((8, 8, 3), np.uint8))
            self.assertEqual(published[0].read_bytes(), before)

    def test_ctrl_c_after_publication_keeps_metadata_count_correct(self):
        real_link = os.link

        def interrupt(source, destination):
            real_link(source, destination)
            signal.raise_signal(signal.SIGINT)

        with tempfile.TemporaryDirectory() as tmp, patch.object(os, "link", side_effect=interrupt):
            self.run_collector(tmp)
            metadata = json.loads(next(Path(tmp).glob("session_*/metadata.json")).read_text())
            frames = list(Path(tmp).glob("session_*/frame_*.jpg"))
            self.assertEqual(metadata["status"], "interrupted")
            self.assertEqual(metadata["frames_saved"], len(frames))
            self.assertEqual(len(frames), 1)

    def test_windows_signal_fallback_restores_handler_and_defers_interrupt(self):
        import types

        handlers = {signal.SIGINT: signal.default_int_handler}

        def install(signum, handler):
            previous = handlers[signum]
            handlers[signum] = handler
            return previous

        def interrupt(signum):
            handlers[signum](signum, None)

        windows_signals = types.SimpleNamespace(
            SIGINT=signal.SIGINT, signal=install, raise_signal=interrupt)
        counted = False
        with patch.object(g, "signal", windows_signals):
            with self.assertRaises(KeyboardInterrupt):
                with g.finish_frame_before_stopping():
                    interrupt(signal.SIGINT)
                    counted = True
        self.assertTrue(counted)
        self.assertIs(handlers[signal.SIGINT], signal.default_int_handler)

    def test_posix_signal_mask_is_restored_after_write_failure(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        mask = Mock(return_value={signal.SIGINT})
        posix_signals = SimpleNamespace(
            SIGINT=signal.SIGINT, SIG_BLOCK=0, SIG_SETMASK=2, pthread_sigmask=mask)
        with patch.object(g, "signal", posix_signals):
            with self.assertRaisesRegex(OSError, "write failed"):
                with g.finish_frame_before_stopping():
                    raise OSError("write failed")
        self.assertEqual(mask.call_args_list[0].args, (0, {signal.SIGINT}))
        self.assertEqual(mask.call_args_list[1].args, (2, {signal.SIGINT}))

    def test_metadata_write_failure_preserves_previous_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original = {"status": "recording", "frames_saved": 0}
            g.save_metadata(folder, original)
            with patch.object(Path, "replace", side_effect=OSError("disk error")):
                with self.assertRaises(OSError):
                    g.save_metadata(folder, {"status": "completed", "frames_saved": 2})
            self.assertEqual(json.loads((folder / "metadata.json").read_text()), original)
            names = []
            for path in folder.iterdir():
                names.append(path.name)
            self.assertEqual(names, ["metadata.json"])

    def test_import_does_not_start_capture(self):
        spec = importlib.util.spec_from_file_location("collector_import", g.__file__)
        with patch.object(
            g.mss, "MSS", side_effect=AssertionError("Capture started during import")
        ):
            spec.loader.exec_module(importlib.util.module_from_spec(spec))

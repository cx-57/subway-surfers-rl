"""Select the game and save screenshots while you play. Run with F5."""

from contextlib import contextmanager, suppress
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import shutil
import time
import argparse
import threading
import sys
from bisect import bisect_left

import cv2
import mss
import numpy as np

# Change these settings when needed.
FPS = 10
DURATION = 120
START_DELAY = 10
SELECTION_DELAY = 5
MONITOR = 1
JPEG_QUALITY = 85
DISK_RESERVE = 32 * 1024 * 1024
OUTPUT = Path(__file__).resolve().parents[1] / "data/raw"

def countdown(seconds):
    for remaining in range(seconds, 0, -1):
        print(f"{remaining}...", flush=True)
        time.sleep(1)

def select_area(image):
    """Click two corners instead of holding down the mouse to drag."""
    title = "Click 2 corners | Enter: confirm | R: redo | Esc: cancel"
    corners = []
    cursor = [0, 0]

    def mouse(event, x, y, flags, data):
        cursor[:] = [x, y]
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(corners) == 2:
                corners.clear()
            corners.append((x, y))

    cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(title, mouse)
    try:
        while True:
            preview = image.copy()
            if corners:
                end = corners[1] if len(corners) == 2 else tuple(cursor)
                cv2.rectangle(preview, corners[0], end, (0, 255, 0), 2)
            cv2.imshow(title, preview)
            key = cv2.waitKey(20) & 0xFF
            if key in (27, ord("c")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord("r"):
                corners.clear()
            if key in (13, 10, 32) and len(corners) == 2:
                left, right = sorted((corners[0][0], corners[1][0]))
                top, bottom = sorted((corners[0][1], corners[1][1]))
                if right > left and bottom > top:
                    return left, top, right - left, bottom - top
    finally:
        cv2.destroyAllWindows()

def save_image(filename, frame):
    """Publish a complete JPEG without overwriting an existing image."""
    temporary = filename.with_name("." + filename.name)
    try:
        if (
            not cv2.imwrite(str(temporary), frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            or temporary.stat().st_size == 0
        ):
            raise OSError(f"Could not save {filename}")
        # A hard link publishes the finished file and refuses to replace a frame.
        os.link(temporary, filename)
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)

def save_metadata(folder, metadata):
    """Replace metadata only after the new JSON has been written completely."""
    temporary = folder / ".metadata.tmp"
    try:
        temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        temporary.replace(folder / "metadata.json")
    finally:
        with suppress(OSError):
            temporary.unlink(missing_ok=True)

@contextmanager
def finish_frame_before_stopping():
    """Defer Ctrl+C until the saved frame has also been counted."""
    if hasattr(signal, "pthread_sigmask"):
        previous = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        try:
            yield
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous)
        return

    # Windows has no POSIX signal masks. Defer the Python handler instead so a
    # Ctrl+C between publishing the JPEG and counting it cannot lose a frame.
    interrupted = False

    def defer(signum, frame):
        nonlocal interrupted
        interrupted = True

    previous = signal.signal(signal.SIGINT, defer)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, previous)
        if interrupted:
            signal.raise_signal(signal.SIGINT)

def select_recording_region(screen):
    monitor = screen.monitors[MONITOR]
    print("Bring Chrome forward. Taking the selection screenshot in:")
    countdown(SELECTION_DELAY)
    image = cv2.cvtColor(np.asarray(screen.grab(monitor)), cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]
    scale = min(
        1,
        min(1200, monitor["width"] * 0.85) / width,
        min(750, monitor["height"] * 0.85) / height,
    )
    preview = cv2.resize(
        image, (max(1, round(width * scale)), max(1, round(height * scale)))
    )

    selection = select_area(preview)
    if selection is None or selection[2] == 0 or selection[3] == 0:
        print("Selection cancelled.")
        return None
    x, y, w, h = selection

    # Convert preview pixels to MSS desktop coordinates (also on Retina).
    sx = monitor["width"] / preview.shape[1]
    sy = monitor["height"] / preview.shape[0]
    region = dict(
        left=monitor["left"] + round(x * sx),
        top=monitor["top"] + round(y * sy),
        width=max(1, round(w * sx)),
        height=max(1, round(h * sy)),
    )
    return region

def main():
    if '--demonstration' in sys.argv:
        return record_demonstration()
    folder = None
    metadata = None
    start = None
    count = 0
    try:
        with mss.MSS() as screen:
            region = select_recording_region(screen)
            if region is None:
                return
            folder = OUTPUT / f"session_{time.time_ns()}"
            folder.mkdir(parents=True)
            metadata = dict(
                session_id=folder.name,
                start_timestamp=None,
                end_timestamp=None,
                requested_fps=FPS,
                requested_duration=DURATION,
                countdown=START_DELAY,
                monitor=MONITOR,
                region=region,
                jpeg_quality=JPEG_QUALITY,
                frames_saved=0,
                frame_width=None,
                frame_height=None,
                actual_duration=0,
                actual_fps=0,
                status="countdown",
                reason=None,
            )
            save_metadata(folder, metadata)
            print(f"Saving to: {folder}")
            print("Switch back to the game. Recording starts in:")
            countdown(START_DELAY)
            print(f"Recording at up to {FPS} FPS. Press Ctrl+C in the terminal to stop early.")
            start = time.perf_counter()
            metadata.update(
                status="recording", start_timestamp=datetime.now(timezone.utc).isoformat()
            )
            save_metadata(folder, metadata)
            while time.perf_counter() - start < DURATION:
                if shutil.disk_usage(folder).free < DISK_RESERVE:
                    metadata.update(status="interrupted", reason="Low disk space")
                    print("Stopped early because disk space is low.")
                    break
                before = time.perf_counter()
                frame = cv2.cvtColor(np.asarray(screen.grab(region)), cv2.COLOR_BGRA2BGR)
                filename = folder / f"frame_{count + 1:06d}.jpg"
                with finish_frame_before_stopping():
                    save_image(filename, frame)
                    count += 1
                    metadata.update(
                        frames_saved=count, frame_width=frame.shape[1], frame_height=frame.shape[0]
                    )
                # Account for capture time instead of adding it to every interval.
                time.sleep(
                    max(
                        0,
                        min(
                            1 / FPS - (time.perf_counter() - before),
                            DURATION - (time.perf_counter() - start),
                        ),
                    )
                )
            else:
                metadata["status"] = "completed"
    except KeyboardInterrupt:
        if metadata is not None:
            metadata.update(status="interrupted", reason="Ctrl+C")
        print("\nStopped.")
    except Exception as error:
        if metadata is not None:
            metadata.update(status="failed", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        if metadata is not None:
            elapsed = time.perf_counter() - start if start is not None else 0
            metadata.update(
                end_timestamp=datetime.now(timezone.utc).isoformat(),
                actual_duration=elapsed,
                actual_fps=count / elapsed if elapsed else 0,
            )
            save_metadata(folder, metadata)
            print(f'Saved {count} images at {metadata["actual_fps"]:.1f} FPS to {folder}')

class DemonstrationLog:
    """Serialize monotonic arrow events and explicit episode boundaries."""

    def __init__(self, folder):
        self.lock = threading.RLock()
        self.actions = (folder / 'actions.jsonl').open('x', buffering=1)
        self.episodes = (folder / 'episodes.jsonl').open('x', buffering=1)
        self.episode = 0
        self.active = False
        self.episode_start = None
        self.held = set()
        self.stop = threading.Event()

    def begin(self, timestamp):
        with self.lock:
            if not self.active:
                self.episode += 1
                self.active = True
                self.episode_start = timestamp
                self.held.clear()
                self.episodes.write(json.dumps(dict(event='start', episode=self.episode,
                                                    timestamp=timestamp)) + '\n')

    def end(self, timestamp, reason):
        with self.lock:
            if self.active:
                self.episodes.write(json.dumps(dict(event='end', episode=self.episode,
                    timestamp=timestamp, reason=reason, canceled_held=sorted(self.held))) + '\n')
            self.active = False
            self.held.clear()

    def key(self, key, pressed, timestamp):
        with self.lock:
            if not self.active or timestamp < self.episode_start:
                return
            if pressed:
                event = 'repeat' if key in self.held else 'press'
                self.held.add(key)
            else:
                if key not in self.held:
                    return
                event = 'release'
                self.held.remove(key)
            self.actions.write(json.dumps(dict(timestamp=timestamp, episode=self.episode,
                                               key=key, event=event)) + '\n')

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.end(time.monotonic(), 'session stopped')
        self.actions.close()
        self.episodes.close()

def align_demonstration(folder):
    """Add neighboring frames without silently clamping across episode boundaries."""
    by_episode = {}
    path = folder/'frames.jsonl'
    if path.exists():
        for line in path.read_text().splitlines():
            frame = json.loads(line)
            by_episode.setdefault(frame['episode'], []).append(frame)
    actions = folder/'actions.jsonl'
    events = [json.loads(line) for line in actions.read_text().splitlines()]
    clocks = {episode: [f['timestamp'] for f in frames] for episode, frames in by_episode.items()}
    unaligned = 0
    maximum_gap = 0.
    for event in events:
        frames = by_episode.get(event['episode'], [])
        times = clocks.get(event['episode'], [])
        index = bisect_left(times, event['timestamp'])
        previous = frames[index-1] if index else None
        following = frames[index] if index < len(frames) else None
        event.update(frame_before=previous['image'] if previous else None,
                     frame_after=following['image'] if following else None,
                     bracket_seconds=(following['timestamp']-previous['timestamp']
                                      if previous and following else None),
                     overlaps_capture=any(f['capture_start'] <= event['timestamp'] <= f['capture_end']
                                          for f in (previous, following) if f))
        unaligned += previous is None or following is None
        if event['bracket_seconds'] is not None:
            maximum_gap = max(maximum_gap, event['bracket_seconds'])
    temporary = folder/'.actions.tmp'
    temporary.write_text(''.join(json.dumps(event)+'\n' for event in events))
    temporary.replace(actions)
    return dict(key_events=len(events), unbracketed_events=unaligned,
                maximum_action_bracket_seconds=maximum_gap,
                maximum_frame_gap_seconds=max((b['timestamp']-a['timestamp']
                    for frames in by_episode.values() for a, b in zip(frames, frames[1:])), default=0.),
                alignment='neighboring frame midpoints in same episode; no extrapolation')

def finalize_demonstration(folder, metadata, count, dropped, elapsed):
    metadata.update(frames_saved=count, missed_capture_slots=dropped, actual_duration=elapsed)
    if metadata['status'] != 'failed':
        metadata['status'] = 'completed'
    save_metadata(folder, metadata)  # Save actual counts before optional log rewriting.
    try:
        metadata['alignment'] = align_demonstration(folder)
    except OSError as error:
        metadata.update(status='needs_alignment', reason=f'Raw recording saved; alignment failed: {error}')
    save_metadata(folder, metadata)

def start_key_listener(listener):
    listener.start()
    ready = threading.Event()
    threading.Thread(target=lambda: (listener.wait(), ready.set()), daemon=True).start()
    if not ready.wait(5):
        raise RuntimeError('Keyboard listener startup timed out; no recording started')
    if not listener.IS_TRUSTED:
        raise RuntimeError('Grant Accessibility/Input Monitoring to the recording terminal, then restart it')
    if not listener.is_alive():
        listener.join()
        raise RuntimeError('Keyboard event tap could not start; check macOS Input Monitoring')

def arrow_listener(callback):
    from pynput import keyboard
    from pynput._util.darwin import ListenerMixin
    from Quartz import CGEventGetIntegerValueField, kCGKeyboardEventKeycode
    keys = {k.value.vk: k for k in (keyboard.Key.left, keyboard.Key.right, keyboard.Key.up,
                                   keyboard.Key.down, keyboard.Key.f8, keyboard.Key.f9, keyboard.Key.esc)}
    class ArrowListener(keyboard.Listener):
        def _run(self):
            ListenerMixin._run(self)  # Avoid Carbon keyboard-layout lookup on a worker thread.
        def _event_to_key(self, event):
            return keys.get(CGEventGetIntegerValueField(event, kCGKeyboardEventKeycode))
    return ArrowListener(on_press=lambda key: callback(key, True),
                         on_release=lambda key: callback(key, False))

def record_demonstration():
    """Opt-in macOS capture. F8 arms an episode, F9 ends it, Escape stops."""
    if sys.platform != 'darwin':
        raise RuntimeError('Demonstration key capture currently requires macOS')
    from AppKit import NSWorkspace
    # Keep imports lightweight: no model or observation extraction during capture.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent.capture import GameOverDetector
    parser = argparse.ArgumentParser(description=record_demonstration.__doc__)
    parser.add_argument('--demonstration', action='store_true')
    parser.add_argument('--config', type=Path, default=None)
    parser.add_argument('--fps', type=float, default=30)
    parser.add_argument('--duration', type=float, default=600)
    args = parser.parse_args()
    if not np.isfinite(args.fps) or not 1 <= args.fps <= 120 or not np.isfinite(args.duration) or args.duration <= 0:
        parser.error('FPS must be 1–120 and duration must be finite and positive')
    config = json.loads(args.config.read_text()) if args.config else {}
    with mss.MSS() as screen:
        region = select_recording_region(screen)
    if region is None:
        return
    config['region'] = region
    hud = None
    if args.config:
        spec = config['gameplay_ui']
        template = cv2.imread(str(args.config.parent/spec['template']))
        if template is None:
            parser.error('Gameplay HUD template is missing')
        hud = GameOverDetector(template, spec['roi'], spec.get('threshold', .94))
    print('Switch back to the game. Recording starts in:', flush=True)
    countdown(START_DELAY)
    folder = OUTPUT / 'demonstrations' / f'session_{time.time_ns()}'
    folder.mkdir(parents=True)
    metadata = dict(mode='human_demonstration', clock='time.monotonic', region=config['region'],
                    requested_fps=args.fps, frames_saved=0, missed_capture_slots=0,
                    status='starting', reason=None, training_requires_review=True)
    save_metadata(folder, metadata)
    state = dict(armed=True, visible=False, focused=False)
    physical_down = set()
    count = dropped = 0
    start = time.monotonic()
    print(f'{folder}\nStarting keyboard listener. F9: pause; F8: resume; Esc/Ctrl+C: save and stop.', flush=True)
    with DemonstrationLog(folder) as log:
        def callback(key, pressed):
            now = time.monotonic()
            name = getattr(key, 'name', None)
            with log.lock:
                if name == 'esc' and pressed:
                    log.stop.set()
                elif name == 'f8' and pressed:
                    state['armed'] = True
                elif name == 'f9' and pressed:
                    state['armed'] = False
                    log.end(now, 'manual end')
                elif name in ('left', 'right', 'up', 'down'):
                    if pressed:
                        physical_down.add(name)
                    else:
                        physical_down.discard(name)
                    app = NSWorkspace.sharedWorkspace().frontmostApplication()
                    focused = app is not None and app.bundleIdentifier() == 'com.google.Chrome'
                    if not focused:
                        log.end(now, 'focus lost')
                        state['armed'] = False
                    elif state['visible']:
                        log.key(name, pressed, now)
        listener = arrow_listener(callback)
        try:
            start_key_listener(listener)
            start = time.monotonic()
            metadata.update(status='recording')
            save_metadata(folder, metadata)
            print('Keyboard ready — capturing frames and arrows.', flush=True)
            with mss.MSS() as screen, (folder/'frames.jsonl').open('x', buffering=1) as frames:
                deadline = start
                while not log.stop.is_set() and time.monotonic()-start < args.duration:
                    if not listener.is_alive():
                        listener.join()
                        raise RuntimeError('Keyboard listener stopped')
                    if shutil.disk_usage(folder).free < 256 * 1024 * 1024:
                        metadata['reason'] = 'Low disk space; stopped safely with saved files retained'
                        print(metadata['reason'], flush=True)
                        break
                    before = time.monotonic()
                    image = np.asarray(screen.grab(config['region']))[:, :, :3].copy()
                    after = time.monotonic()
                    visible, score = hud.update(image, after) if hud else (True, None)
                    app = NSWorkspace.sharedWorkspace().frontmostApplication()
                    focused = app is not None and app.bundleIdentifier() == 'com.google.Chrome'
                    with log.lock:
                        state.update(visible=visible, focused=focused)
                        if not visible or not focused:
                            log.end(time.monotonic(), 'HUD absent or Chrome unfocused')
                            state['armed'] = False
                        if state['armed'] and visible and focused and not physical_down:
                            log.begin(before)
                        if log.active:
                            filename = folder/f'frame_{count+1:06d}.jpg'
                            with finish_frame_before_stopping():
                                save_image(filename, image)
                                frames.write(json.dumps(dict(image=filename.name, episode=log.episode,
                                    capture_start=before, capture_end=after, timestamp=(before+after)/2,
                                    held_keys=sorted(log.held), held_keys_timestamp=time.monotonic(),
                                    hud_score=score, requires_gameplay_review=True))+'\n')
                                count += 1
                    deadline += 1/args.fps
                    now = time.monotonic()
                    if now > deadline:
                        missed = int((now-deadline)*args.fps)+1
                        dropped += missed
                        deadline += missed/args.fps
                    log.stop.wait(max(0, deadline-time.monotonic()))
        except KeyboardInterrupt:
            metadata.update(reason='Ctrl+C')
        except Exception as error:
            metadata.update(status='failed', reason=f'{type(error).__name__}: {error}')
            raise
        finally:
            listener.stop()
            try:
                listener.join(timeout=2)
            except Exception as error:
                metadata.update(status='failed', reason=f'Keyboard listener: {error}')
            log.end(time.monotonic(), 'recording finished')
            log.actions.flush()
            finalize_demonstration(folder, metadata, count, dropped, time.monotonic()-start)
            print(f'Saved {count} frames; missed {dropped} scheduled capture slots.', flush=True)


if __name__ == "__main__":
    main()

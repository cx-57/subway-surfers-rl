"""Time the actual observation and input path without synchronizing accelerators."""
from bisect import bisect_right
from collections import defaultdict
import json
from statistics import median

from pixel_bc.lifecycle import dispatch_matches


def stats(values):
    if not values:
        return dict(n=0, median=None, p95=None, p99=None, maximum=None)
    ordered = sorted(values)
    n = len(ordered)
    return dict(n=n, median=median(ordered), p95=ordered[round((n-1)*.95)],
                p99=ordered[round((n-1)*.99)], maximum=ordered[-1])


def split(row, names, *marks):
    for name, a, b in zip(names.split(), marks[:-1], marks[1:], strict=True):
        row[name] = (b-a)*1000


def capture_times(frame):
    row = {}
    if getattr(frame, "capture_marks", ()):
        split(row, "compositor_to_python ack_schedule_and_geometry base64 jpeg crop digest",
              frame.stamp, *frame.capture_marks, frame.captured)
    return row


class Latency:
    def __init__(self):
        self.frames = []
        self.capture = defaultdict(list)
        self.rows = []
        self.actions = []
        self.callbacks = []
        self.training = []
        self.sizes = defaultdict(list)

    def observe(self, frame, now):
        self.frames.append((frame.stamp, now))
        # Include observations rejected before HUD classification or inference.
        for key, value in capture_times(frame).items():
            self.capture[key].append(value)
        if hasattr(frame, "captured"):
            self.capture["queue"].append((now-frame.captured)*1000)

    def sample(self, frame, now, classified, tick):
        row = {}
        if getattr(frame, "jpeg_bytes", 0):
            self.sizes["viewport_jpeg"].append(frame.jpeg_bytes)
            self.sizes["canvas_bgr"].append(frame.image.nbytes)
        row.update(capture_times(frame))
        split(row, "queue hud sampling", frame.captured, now, classified, tick)
        self.rows.append((frame.seq, frame.stamp, row))
        return row

    def detected(self, row, tick, vision, ready):
        if hasattr(vision, "box_end"):
            split(row, "worker_wait obstacles player box_unpack worker_return",
                  tick, vision.infer_start, vision.player_start, vision.box_start,
                  vision.box_end, ready)
            self.sizes["box_tensors"].append(vision.box_bytes)
        row["detector_round_trip"] = (ready-tick)*1000

    def decision(self, row, ready, begin, dqn, decided):
        split(row, "hud_recheck policy_total", ready, begin, decided)
        if dqn and dqn.input_ready is not None:
            self.sizes["dqn_input"].append(dqn.input_bytes)
            split(row, "tracking state encoding transition q_network selection",
                  begin, dqn.tracked, dqn.state_ready, dqn.input_ready, dqn.q_start,
                  dqn.q_end, decided)
        row["frame_to_decision"] = (decided-self.rows[-1][1])*1000

    def pressed(self, row, decided, issued, done):
        split(row, "action_check press_round_trip", decided, issued, done)
        stamp = self.rows[-1][1]
        row["frame_to_press_return"] = (done-stamp)*1000
        self.actions.append((stamp, row))

    def finish(self, output, sent, events, training_ms):
        stamps = [s for s, _ in self.frames]
        matched = 0
        for index, event in dispatch_matches(sent, events):
            matched += 1
            stamp, row = self.actions[index]
            issued, done, _ = sent[index]
            received, _ = events[event]
            # Browser timestamps mapped to the local clock can have small
            # signed offsets. Keep them visible instead of clipping to zero.
            row["frame_to_keydown"] = (received-stamp)*1000
            row["press_to_keydown"] = (received-issued)*1000
            row["keydown_to_press_return"] = (done-received)*1000
            row["keydown_to_callback"] = (self.callbacks[event]-received)*1000
            nxt = bisect_right(stamps, received)
            if nxt < len(stamps):
                captured, consumed = self.frames[nxt]
                row["keydown_to_next_frame"] = (captured-received)*1000
                row["keydown_to_next_consumed"] = (consumed-received)*1000
                row["frame_to_next_consumed"] = (consumed-stamp)*1000
        samples = defaultdict(list)
        with (output/"timing.jsonl").open("w") as stream:
            for seq, stamp, row in self.rows:
                for key, value in row.items():
                    samples[key].append(value)
                stream.write(json.dumps(dict(seq=seq, timestamp=stamp, ms=row))+"\n")
        samples["end_round"] = self.training
        samples.update(training_ms)
        return dict(attempts=len(self.rows), matched=matched, unmatched=len(sent)-matched,
                    extra_events=len(events)-matched,
                    all_capture_ms={k:stats(v) for k,v in self.capture.items()},
                    bytes={k:stats(v) for k,v in self.sizes.items()},
                    ms={k:stats(v) for k,v in samples.items()})

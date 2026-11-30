"""Estimate an avoidance timing range from matched, video-reviewed trials."""

import argparse
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys


@dataclass(frozen=True)
class Attempt:
    recording: Path
    group: tuple[str, int, int, str]
    outcome: str
    delay: tuple[float, float]


def load_attempt(row, base):
    recording = (base / row["recording"]).resolve()
    scenario, action, outcome = row["scenario"].strip(), row["action"], row["outcome"]
    class_id, lane = int(row["class_id"]), int(row["lane"])
    scheduled = float(row["scheduled_offset_s"])
    reference_start = float(row["reference_start_s"])
    reference_end = float(row["reference_end_s"])
    if (not scenario or class_id not in range(7) or lane not in range(3)
            or action not in ("LEFT", "RIGHT", "JUMP", "ROLL")
            or outcome not in ("passed", "late_collision", "ambiguous")
            or not 0 <= reference_start <= reference_end < math.inf
            or not 0 <= scheduled < math.inf):
        raise ValueError(f"Invalid reviewed attempt for {recording}")

    with (recording / "states.jsonl").open() as stream:
        video_start = json.loads(stream.readline())["state"]["timestamp"]
    matches = []
    with (recording / "controls.jsonl").open() as stream:
        for line in stream:
            event = json.loads(line)
            offset = event.get("scheduled_offset_s")
            if (event["event"] == "command" and event.get("sent") is True
                    and event["action"] == action and offset is not None
                    and math.isclose(offset, scheduled, abs_tol=1e-6)):
                matches.append(event)
    if len(matches) != 1:
        raise ValueError(f"Expected one successful dispatch for {action} at {scheduled:g}s in {recording}")
    issued = matches[0].get("issued_at")
    finished = matches[0].get("dispatch_finished_at")
    if issued is None or finished is None or not 0 <= video_start <= issued <= finished < math.inf:
        raise ValueError(f"Invalid dispatch interval in {recording}")

    # The reference and dispatch are both intervals. Preserve their combined uncertainty.
    earliest = issued - video_start - reference_end
    latest = finished - video_start - reference_start
    return Attempt(recording, (scenario, class_id, lane, action), outcome,
                   (round(earliest, 6), round(latest, 6)))


def timing_range(attempts):
    passed = [attempt for attempt in attempts if attempt.outcome == "passed"]
    failed = [attempt for attempt in attempts if attempt.outcome == "late_collision"]
    compared = False
    best = None
    for success in passed:
        for failure in failed:
            if success.group != failure.group or success.recording == failure.recording:
                continue
            compared = True
            if failure.delay[1] < success.delay[0]:
                return "inconsistent", None, None
            if success.delay[1] < failure.delay[0]:
                lower, upper = success.delay[0], failure.delay[1]
                if best is None or upper - lower < best[1] - best[0]:
                    best = (lower, upper)
    if best is not None:
        return "bracketed", *best
    return ("overlap" if compared else "unmatched"), None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path, help="CSV of visually reviewed attempts")
    args = parser.parse_args()
    groups = {}
    try:
        with args.reviews.open(newline="") as stream:
            for row in csv.DictReader(stream):
                attempt = load_attempt(row, args.reviews.resolve().parent)
                groups.setdefault(attempt.group, []).append(attempt)
        if not groups:
            raise ValueError("No reviewed attempts")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    writer = csv.writer(sys.stdout)
    writer.writerow(("scenario", "class_id", "lane", "action", "attempts",
                     "status", "latest_safe_delay_min_s", "latest_safe_delay_max_s"))
    for group, attempts in groups.items():
        writer.writerow((*group, len(attempts), *timing_range(attempts)))


if __name__ == "__main__":
    main()

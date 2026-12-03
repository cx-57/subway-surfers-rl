"""Read-only review tools for saved gameplay, model features and avoidance trials."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import sys
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.offline import (build_report, compare_replay, markdown_report, lane_samples,
                           score_lanes, proximity_samples, score_proximity)


def report_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="Saved log files or folders (recursive)")
    parser.add_argument("--output", required=True, type=Path, help="New folder for JSON and Markdown reports")
    parser.add_argument("--replay-encoder", action="store_true", help="Encode saved states; no detector inference")
    parser.add_argument("--baseline", type=Path, help="Prior report.json for exact encoder regression comparison")
    parser.add_argument("--max-age", type=float, default=.5, help="Stale observation threshold in seconds")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; choose a new folder to preserve previous reports")
    if args.baseline and not args.replay_encoder:
        parser.error("--baseline requires --replay-encoder")
    try:
        report = build_report(args.inputs, args.replay_encoder, args.max_age)
        if args.baseline:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            report["baseline"] = str(args.baseline.resolve())
            report["errors"].extend(compare_replay(report, baseline))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    args.output.mkdir(parents=True)
    (args.output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    empty = sum(source["status"] == "empty" for source in report["sources"])
    print(f"{len(report['sources'])} sources; {empty} empty; {len(report['errors'])} failed checks. {args.output / 'report.md'}")
    return 1 if report["errors"] else 0


def timeline(stream):
    start = None
    previous_player = None
    previous_action = None
    detected = set()
    nearby = set()
    for line in stream:
        row = json.loads(line)
        state = row["state"]
        timestamp = state["timestamp"]
        if start is None:
            start = timestamp
        player = state["player"]
        lane = player.get("lane")
        if lane is None:
            lane = player.get("estimated_lane")
        pose = player.get("movement", "UNKNOWN")
        visible = player.get("bbox") is not None
        position = (lane, pose, visible)
        action = state["recommendation"]
        action_key = (action["action"], action.get("track_id"))
        events = []
        if position != previous_player:
            events.append(("player changed", "", "", "", "", player.get("bbox")))
        previous_player = position
        tracks = {}
        for track in state["tracks"]:
            if track.get("missed"):
                continue
            track_id = track["id"]
            tracks[track_id] = track
            details = (track_id, track["class_id"], track["confidence"],
                       track["lane"]["candidates"], track["bbox"])
            if track_id not in detected:
                events.append(("first detected", *details))
                detected.add(track_id)
            if track_id in (state.get("nearby_track_ids") or []) and track_id not in nearby:
                events.append(("first nearby", *details))
                nearby.add(track_id)
        if action_key != previous_action:
            track = tracks.get(action.get("track_id"), {})
            events.append(("recommendation changed", action.get("track_id"), track.get("class_id"),
                           track.get("confidence"), track.get("lane", {}).get("candidates"),
                           track.get("bbox")))
        previous_action = action_key
        for event, track_id, class_id, confidence, obstacle_lane, box in events:
            yield (
                round(timestamp - start, 3), row["frame_id"], event, lane, pose, visible,
                track_id, class_id, confidence, obstacle_lane, box, action["action"],
                action.get("reason"), round(state["observation_age"] * 1000),
            )


def encounter_timings(rows):
    """Collect the first logged milestone of each type for each observed track."""
    tracks = {}
    for row in rows:
        time, _, event, _, _, _, track_id, class_id, _, _, _, action, _, age = row
        if event == "first detected":
            tracks[track_id] = {
                "class_id": class_id, "detected": time, "nearby": None,
                "warning": None, "action": None, "age": None,
            }
        track = tracks.get(track_id)
        if track is None:
            continue
        if event == "first nearby":
            track["nearby"] = time
        if (event == "recommendation changed" and track["warning"] is None
                and action in ("LEFT", "RIGHT", "JUMP", "ROLL")):
            track["warning"] = time
            track["action"] = action
            track["age"] = age
    for track_id, track in tracks.items():
        yield (
            track_id, track["class_id"], track["detected"], track["nearby"],
            track["warning"], track["action"], track["age"],
        )


def reviewed_frames(frames, marks):
    """Compare hand-reviewed video frames with the nearest captured state."""
    for mark in marks:
        video_time = float(mark["video_s"])
        log_time, frame_id, player = min(frames, key=lambda frame: abs(frame[0] - video_time))
        if abs(log_time - video_time) > 0.10:
            log_time, frame_id, player = None, None, {}
        lane = player.get("lane")
        if lane is None:
            lane = player.get("estimated_lane")
        yield (
            video_time, frame_id, log_time, mark["lane"], lane, mark["pose"],
            player.get("movement"), mark["support"],
            player.get("localization", {}).get("footpoint_valid"),
        )


def reviewed_encounters(tracks, marks):
    """Join video-reviewed outcomes to tracks without inventing input times."""
    by_id = {track[0]: track for track in tracks}
    for mark in marks:
        track_id = int(mark["track_id"])
        if track_id not in by_id:
            raise ValueError(f"Reviewed track {track_id} was not found in this recording")
        _, class_id, detected, nearby, warning, action, age = by_id[track_id]
        start = float(mark["event_start_s"])
        end = float(mark["event_end_s"])
        motion_start = mark["motion_start_s"] or None
        motion_end = mark["motion_end_s"] or None
        if mark["outcome"] not in ("passed", "crashed") or not 0 <= start <= end < math.inf:
            raise ValueError(f"Invalid event or outcome for track {track_id}")
        if bool(motion_start) != bool(motion_end):
            raise ValueError(f"Track {track_id} requires both motion timestamps or neither")
        motion_min = motion_max = None
        if motion_start is not None:
            motion_start, motion_end = float(motion_start), float(motion_end)
            if not 0 <= motion_start <= motion_end <= start:
                raise ValueError(f"Invalid motion interval for track {track_id}")
            motion_min = round(start - motion_end, 3)
            motion_max = round(end - motion_start, 3)
        yield (
            track_id, class_id, mark["lane"], mark["outcome"], start, end,
            motion_start, motion_end, detected, nearby, warning, action, age,
            motion_min, motion_max,
            None if warning is None else round(start - warning, 3),
            None if warning is None else round(end - warning, 3),
        )


def timeline_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Folder containing states.jsonl")
    parser.add_argument("--reviewed-frames", type=Path, help="CSV of visually reviewed video frames")
    parser.add_argument("--reviewed-encounters", type=Path, help="CSV of visually reviewed outcomes")
    args = parser.parse_args(argv)
    with (args.recording / "states.jsonl").open() as stream:
        rows = list(timeline(stream))
    if not rows:
        parser.error("The recording has no logged frames")
    output = args.recording / "review_timeline.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "seconds_from_first_log", "frame", "event", "estimated_player_lane",
            "reported_pose", "player_visible", "track_id", "class_id", "confidence",
            "obstacle_lane_candidates", "box_xyxy", "suggested_action", "reason", "frame_age_ms",
        ))
        writer.writerows(rows)
    print(output)
    encounters = args.recording / "review_encounters.csv"
    track_timings = list(encounter_timings(rows))
    with encounters.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "track_id", "class_id", "first_detected_s", "first_nearby_s",
            "first_warning_s", "first_warning_action", "warning_frame_age_ms",
        ))
        writer.writerows(track_timings)
    print(encounters)
    if args.reviewed_encounters:
        with args.reviewed_encounters.open(newline="") as marks:
            try:
                comparisons = list(reviewed_encounters(track_timings, csv.DictReader(marks)))
            except (ValueError, KeyError) as error:
                parser.error(str(error))
        output = args.recording / "review_outcome_comparison.csv"
        with output.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "track_id", "class_id", "reviewed_lane", "outcome", "event_start_s",
                "event_end_s", "motion_start_s", "motion_end_s", "first_detected_s",
                "first_nearby_s", "first_warning_s", "first_warning_action", "warning_frame_age_ms",
                "observed_motion_lead_min_s", "observed_motion_lead_max_s",
                "warning_frame_lead_min_s", "warning_frame_lead_max_s",
            ))
            writer.writerows(comparisons)
        print(output)
    if args.reviewed_frames:
        frames = []
        with (args.recording / "states.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                state = row["state"]
                if not frames:
                    start = state["timestamp"]
                frames.append((round(state["timestamp"] - start, 3),
                               row["frame_id"], state["player"]))
        comparison = args.recording / "review_frame_comparison.csv"
        with args.reviewed_frames.open(newline="") as marks, comparison.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow((
                "video_s", "logged_frame", "logged_s", "reviewed_lane", "logged_lane",
                "reviewed_pose", "logged_pose", "reviewed_support", "footpoint_valid",
            ))
            writer.writerows(reviewed_frames(frames, csv.DictReader(marks)))
        print(comparison)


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


def avoidance_main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviews", type=Path, help="CSV of visually reviewed attempts")
    args = parser.parse_args(argv)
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


def movement_main(argv):
    # Only this command loads the vision model; log review needs no inference.
    import cv2
    from agent.detection import DEFAULT_PLAYER_CHECKPOINT
    from agent.player import PlayerEstimator
    from agent.player_vision import LearnedPlayerLocalizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', type=Path, nargs='+')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_PLAYER_CHECKPOINT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    localizer = LearnedPlayerLocalizer(args.checkpoint, args.device)
    output = {'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'note': 'Replay availability and diagnostics, not independently labeled accuracy. Video timestamps may differ from capture-log timestamps.',
              'clips': []}
    for path in args.videos:
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or fps <= 0:
            cap.release()
            raise ValueError(f'Cannot read video with a valid frame rate: {path}')
        estimator = PlayerEstimator(localizer=localizer)
        frames = []
        started = perf_counter()
        try:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                timestamp = len(frames) / fps
                state = estimator.update(image, timestamp)
                frames.append(dict(video_seconds=timestamp, movement=state.movement,
                                   bbox=state.bbox, match_score=state.match_score,
                                   estimated_lane=state.estimated_lane,
                                   diagnostics=state.localization.get('movement', {})))
        finally:
            cap.release()
        counts = dict(Counter(frame['movement'] for frame in frames))
        clip = dict(video=str(path), video_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    fps=fps, counts=counts, elapsed_seconds=perf_counter() - started,
                    frames=frames)
        output['clips'].append(clip)
        print(path.name, len(frames), counts, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + '\n')


def lanes_main(argv):
    parser = argparse.ArgumentParser(description="Review physical obstacle lanes from exact log frames.")
    parser.add_argument("log", type=Path, help="states.jsonl from a live observation")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", type=Path, help="Write a new CSV with blank ground-truth lanes")
    group.add_argument("--marks", type=Path, help="Score manually reviewed lanes in CSV")
    args = parser.parse_args(argv)
    try:
        digest = hashlib.sha256(args.log.read_bytes()).hexdigest()
        samples = lane_samples(args.log)
        if digest != hashlib.sha256(args.log.read_bytes()).hexdigest():
            raise ValueError("Recording changed during review; use a completed log")
        if args.template:
            with args.template.open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("log_sha256", "frame_id", "track_id", "timestamp", "class_id", "distance",
                                 "x1", "y1", "x2", "y2", "lane"))
                for (frame_id, ident), sample in samples.items():
                    writer.writerow((digest, frame_id, ident, sample["timestamp"], sample["class_id"],
                                     sample["distance"], *sample["bbox"], ""))
        else:
            with args.marks.open(newline="", encoding="utf-8") as stream:
                report = score_lanes(samples, csv.DictReader(stream), log_sha256=digest)
                report["log_sha256"] = digest
            print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


def proximity_main(argv):
    parser = argparse.ArgumentParser(description='Review logged proximity without controlling gameplay.')
    parser.add_argument('log', type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--template', type=Path)
    group.add_argument('--marks', type=Path)
    args = parser.parse_args(argv)
    try:
        digest = hashlib.sha256(args.log.read_bytes()).hexdigest()
        samples = proximity_samples(args.log)
        if digest != hashlib.sha256(args.log.read_bytes()).hexdigest():
            raise ValueError('Recording changed during review; use a completed log')
        if args.template:
            with args.template.open('x', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(('log_sha256', 'frame_id', 'track_id', 'timestamp',
                                 'class_id', 'predicted_nearby', 'eligible', 'nearby',
                                 'event_timestamp', 'keyboard_latency_seconds'))
                for (frame, ident), sample in samples.items():
                    writer.writerow((digest, frame, ident, sample['timestamp'],
                                     sample['class_id'], sample['nearby'], sample['eligible'], '', '', ''))
        else:
            with args.marks.open(newline='', encoding='utf-8') as stream:
                report = score_proximity(samples, csv.DictReader(stream), log_sha256=digest)
            report['log_sha256'] = digest
            print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


def main(argv=None):
    arguments = list(sys.argv[1:] if argv is None else argv)
    commands = {"report": report_main, "timeline": timeline_main,
                "avoidance": avoidance_main, "movement": movement_main, "lanes": lanes_main,
                "proximity": proximity_main}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=commands)
    # Pass command-specific arguments (including --help) to the original parser.
    if not arguments or arguments[0] in ("-h", "--help"):
        parser.parse_args(arguments)
        return
    command = parser.parse_args(arguments[:1]).command
    return commands[command](arguments[1:])


if __name__ == "__main__":
    raise SystemExit(main())

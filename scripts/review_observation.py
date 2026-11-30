"""Make a timeline for manually reviewing a saved live observation."""

import argparse
import csv
import json
import math
from pathlib import Path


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Folder containing states.jsonl")
    parser.add_argument("--reviewed-frames", type=Path, help="CSV of visually reviewed video frames")
    parser.add_argument("--reviewed-encounters", type=Path, help="CSV of visually reviewed outcomes")
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()

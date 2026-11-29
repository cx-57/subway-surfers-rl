"""Make a timeline for manually reviewing a saved live observation."""

import argparse
import csv
import json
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Folder containing states.jsonl")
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


if __name__ == "__main__":
    main()

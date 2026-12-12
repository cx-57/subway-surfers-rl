"""Summarize manually reviewed train outcomes from live dodge recordings."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    counts = defaultdict(Counter)
    seen = set()
    with args.labels.open() as stream:
        for row in csv.DictReader(stream):
            policy, episode, step, track, outcome = (
                row[key] for key in ("policy", "episode", "step", "track", "outcome"))
            key = policy, episode
            if key in seen or outcome not in {"passed", "crashed", "unpassed"}:
                raise ValueError(f"Duplicate encounter or invalid outcome: {row}")
            seen.add(key)
            folder = args.recordings / policy / episode
            frames = json.loads((folder / "frames.json").read_text())
            frame = frames[int(step)]
            if not any(t["id"] == int(track) and t["kind"] == 0 for t in frame["tracks"]):
                raise ValueError(f"Blocking train missing from cited frame: {row}")
            counts[policy][outcome] += 1

    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("policy", "completed_episodes", "reviewed_trains", "passed",
                         "not_passed", "pass_rate", "median_survival_seconds", "jump_roll_rate"))
        for policy, outcomes in counts.items():
            episodes = [json.loads(path.read_text()) for path in
                        (args.recordings / policy).glob("*/episode.json")]
            actions = [row["action"] for path in (args.recordings / policy).glob("*/frames.json")
                       for row in json.loads(path.read_text())]
            total = sum(outcomes.values())
            writer.writerow((policy, len(episodes), total, outcomes["passed"], total - outcomes["passed"],
                             f'{outcomes["passed"] / total:.3f}',
                             f'{median(episode["survival"] for episode in episodes):.2f}',
                             f'{sum(action in {"JUMP", "ROLL"} for action in actions) / len(actions):.3f}'))


if __name__ == "__main__":
    main()

"""Attach real human input events to earlier observations, then split by session."""
import bisect
import json
from pathlib import Path
import random

import numpy as np

from .model import KEYS, SIZE, VERSION


def align_frames(stamps, episodes, events, lead=.10, max_gap=.15):
    """Assign each tap exactly once to the closest preceding eligible screenshot.

    Events are (monotonic_timestamp, arrow_key). Human reaction-time offset follows
    Kanervisto et al. Section IV-C. Drop conflicts instead of inventing a label.
    A frame belongs to an observed gameplay interval; don't bridge a reset/gap.
    """
    stamps = np.asarray(stamps, dtype=np.float64)
    episodes = np.asarray(episodes, dtype=np.int64)
    if len(stamps) != len(episodes) or np.any(np.diff(stamps) <= 0):
        raise ValueError("Frame timestamps must be strictly increasing")
    labels = np.zeros(len(stamps), dtype=np.int64)
    counts = {"mapped": 0, "unmapped": 0, "conflicts": 0}
    for time, key in sorted(events):
        if key not in KEYS[1:]:
            continue
        target = time - lead
        i = bisect.bisect_right(stamps, target) - 1
        actual = bisect.bisect_right(stamps, time) - 1
        if (i < 0 or actual < 0 or actual == len(stamps)-1 or
                target - stamps[i] > max_gap or time - stamps[actual] > max_gap or
                episodes[i] != episodes[actual] or
                np.any(np.diff(stamps[i:actual+1]) > max_gap) or
                episodes[actual] != episodes[actual+1] or stamps[actual+1]-stamps[actual] > max_gap):
            counts["unmapped"] += 1
            # If a tap lands near an uncertain sample, do not mark that sample noop.
            if i >= 0 and target-stamps[i] <= max_gap:
                labels[i] = -1
            continue
        action = KEYS.index(key)
        if labels[i] != 0:
            labels[i] = -1
            counts["conflicts"] += 1
        else:
            labels[i] = action
            counts["mapped"] += 1
    return labels, counts


def save_session(path, frames, stamps, episodes, events, lead):
    path = Path(path)
    labels, stats = align_frames(stamps, episodes, events, lead=lead)
    keep = labels >= 0
    images = np.asarray(frames, dtype=np.uint8)
    if images.shape != (len(labels), 3, SIZE, SIZE):
        raise ValueError("Unexpected image array shape")
    if not keep.any():
        raise ValueError("No usable gameplay frames")
    # Keep raw events and timestamp metadata for reproducible re-alignment.
    np.savez_compressed(path / "demo.npz", frames=images, stamps=np.asarray(stamps),
                        episodes=np.asarray(episodes), events=np.asarray(events, dtype=str).reshape(-1,2),
                        labels=labels, version=VERSION, lead=lead)
    report = {**stats, "frames": len(labels), "usable": int(keep.sum()),
              "class_counts": np.bincount(labels[keep], minlength=5).tolist(), "lead_seconds": lead}
    (path / "session.json").write_text(json.dumps(report, indent=2)+"\n")
    return report


def read_sessions(paths, lead=None):
    sessions = []
    for path in paths:
        with np.load(Path(path) / "demo.npz", allow_pickle=False) as data:
            if data["version"].item() != VERSION:
                raise ValueError(f"Bad dataset format: {path}")
            frames = data["frames"]
            if lead is None:
                labels = data["labels"]
            else:
                events = [(float(t), key) for t, key in data["events"]]
                labels, _ = align_frames(data["stamps"], data["episodes"], events, lead=lead)
            keep = labels >= 0
            if keep.any() and np.any(labels[keep] > 0):
                sessions.append((str(path), frames[keep], labels[keep]))
    return sessions


def split_sessions(sessions, seed=42):
    if len(sessions) < 2:
        raise ValueError("Record at least two separate sessions; adjacent frames cannot be a valid holdout")
    order = list(sessions)
    random.Random(seed).shuffle(order)
    n = max(1, round(.2 * len(order)))
    train, val = order[n:], order[:n]
    return train, val


def mirror(image, label):
    # Horizontal symmetry swaps left/right; vertical directions and no-op are unchanged.
    return image[:, :, ::-1].copy(), {1: 2, 2: 1}.get(int(label), int(label))

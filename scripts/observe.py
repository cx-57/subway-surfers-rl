"""Observe live gameplay or replay original screenshots without controlling the game."""

import argparse
import json
import math
from pathlib import Path
import sys
from time import sleep

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.capture import LatestFrame, ScreenSource, ReplaySource, select_region
from agent.runtime import live_arguments, add_common_options, run
from agent.controls import enable_control_check
from scripts.gameplay import countdown


def observe():
    args = live_arguments()
    if args.validate_controls:
        enable_control_check(args)
    # Choose an explicit rectangle or ask for two corners on the screen.
    if args.region:
        left, top, width, height = args.region
        region = dict(left=left, top=top, width=width, height=height)
    else:
        print(
            f"Switch to Chrome; selecting gameplay area in {args.countdown:g} seconds.", flush=True
        )
        sleep(args.countdown)
        region = select_region(args.monitor)
    if region is None:
        print("Selection cancelled.")
        return
    print("Region selected. Return to Chrome; capture starts in:", flush=True)
    countdown(args.start_delay)
    print(
        "CAPTURING — screen capture is starting. Loading the detector; the live preview will follow.",
        flush=True,
    )
    source = ScreenSource(region, args.capture_fps)
    # Capture runs in the background; the engine always gets the newest frame.
    with LatestFrame(source) as mailbox:
        run(mailbox.frames(args.duration), args, "live", mailbox)


def replay(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--step", type=int, default=1)
    parser.add_argument(
        "--fps", type=float, help="Explicit approximate source FPS if metadata is absent"
    )
    parser.add_argument(
        "--timestamps", type=Path, help="JSON mapping frame filenames to measured seconds"
    )
    parser.add_argument(
        "--speed", type=float, default=0.0, help="0: process freely; 1: source-time pacing"
    )
    add_common_options(parser)
    args = parser.parse_args(argv)
    if not math.isfinite(args.speed) or args.speed < 0:
        parser.error("Speed cannot be negative")
    timestamps = json.loads(args.timestamps.read_text()) if args.timestamps else None
    frames = ReplaySource(args.recording, args.start, args.limit, args.step, args.fps, timestamps)
    run(frames, args, "replay")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "replay":
        return replay(sys.argv[2:])
    return observe()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Observation failed: {error}")

"""Audit recorded real gameplay videos; never treats replay as autonomous survival."""
import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import monotonic

import cv2
import numpy as np

from .policy import Controller
from .vision import Vision


def main():
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--imgsz", type=int, default=0)
    p.add_argument("--stride", type=int, default=3)
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--benchmark-dqn", action="store_true",
                   help="Time the YOLO to DQN path with a fresh network and no learning or inputs")
    args = p.parse_args()
    if args.stride < 1 or args.limit < 1:
        p.error("stride and limit must be positive")
    root = Path(__file__).resolve().parents[1]
    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or not fps > 0:
        raise RuntimeError("Cannot open source video or determine frame rate")
    args.output.mkdir(parents=True, exist_ok=False)
    controller = Controller()
    dqn = None
    if args.benchmark_dqn:
        from .dqn import DQNController
        dqn = DQNController(training=True, seed=0)
    handoff, policy, total = [], [], []
    v = Vision(root, args.device, args.imgsz)
    timings, counts = [], Counter()
    index = -1
    try:
        v.infer(np.zeros((822, 1428, 3), dtype=np.uint8))
        with (args.output / "frames.jsonl").open("w") as out:
            while len(timings) < args.limit:
                ok, image = capture.read()
                if not ok:
                    break
                index += 1
                if index % args.stride:
                    continue
                source_time = index / fps
                start = monotonic()
                player, boxes = v.infer(image)
                ready = monotonic()
                ms = (ready-start)*1000
                if dqn is not None:
                    # Keep the video timeline for tracking and the measured
                    # inference age for the same freshness check as live play.
                    # Never call applied/end_round or use a replayed action.
                    dqn.decide(source_time, source_time+(ready-start), player, boxes)
                    decided = monotonic()
                    if dqn.input_ready is not None:
                        handoff.append((dqn.input_ready-v.box_start)*1000)
                        policy.append((decided-dqn.input_ready)*1000)
                        total.append((decided-start)*1000)
                timings.append(ms)
                decision = controller.decide(source_time, source_time, player, boxes)
                counts[decision.action] += 1
                counts["player_found"] += player is not None
                counts["lane_known"] += decision.lane is not None
                counts["obstacles"] += len(boxes)
                out.write(json.dumps({"source_frame": index, "source_seconds": source_time,
                                      "inference_ms": ms, "player": asdict(player) if player else None,
                                      "boxes": [asdict(b) for b in boxes], "decision": asdict(decision)})+"\n")
                # Do not pretend suggested actions were actually dispatched into the source video.
        result = {"source": str(args.video), "frames": len(timings), "device": v.device, "imgsz": v.imgsz,
                  "median_inference_ms": median(timings) if timings else None,
                  "p95_inference_ms": sorted(timings)[round((len(timings)-1)*.95)] if timings else None,
                  "counts": dict(counts), "note": "Offline, no game inputs or survival measurement."}
        if dqn is not None:
            from .__main__ import stats
            result["benchmark"] = {
                "box_to_dqn_ms": stats(handoff), "dqn_policy_ms": stats(policy),
                "detectors_through_policy_ms": stats(total),
                "stale_skipped": len(timings)-len(total),
                "note": "Fresh network, synchronous replay. No browser, training or keyboard time.",
            }
        (args.output / "summary.json").write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(result, indent=2))
    finally:
        capture.release()
        v.close()


if __name__ == "__main__":
    main()

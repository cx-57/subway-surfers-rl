"""Replay recorded video through the actual player detector and movement tracker."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
from agent.detection import DEFAULT_PLAYER_CHECKPOINT
from agent.player import PlayerEstimator
from agent.player_vision import LearnedPlayerLocalizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('videos', type=Path, nargs='+')
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_PLAYER_CHECKPOINT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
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


if __name__ == '__main__':
    main()

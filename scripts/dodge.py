"""Collect live blocking-train encounters for visual review."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from agent.detection import DEFAULT_OBSTACLE_CHECKPOINT
from agent.rl.chrome import load_config
from agent.rl.dodge import correct_train_lanes, dodge_action
from agent.rl.env import SubwayEnv, TransitionTimingError
from agent.rl.headless import HeadlessBackend
from agent.rl.learning import load_model
from agent.rl.observation import ObservationEncoder
from agent.state import ACTIONS


def collect(args):
    torch.set_num_threads(1)
    config = load_config(ROOT / "config/rl.headless.json")
    browser = SimpleNamespace(
        viewport=[1428, 886], headed=False, browser_channel="chromium",
        game_url="https://poki.com/en/g/subway-surfers", canvas_url=".gdn.poki.com/",
        fullscreen_button="Fullscreen", capture_method="cdp-jpeg", complete_tutorial=False,
        browser_storage_state=args.storage, video_dir=ROOT / "results",
    )
    model = load_model(args.model)
    clone = load_model(args.clone) if args.clone else None
    env = SubwayEnv(HeadlessBackend(config, DEFAULT_OBSTACLE_CHECKPOINT, browser),
                    max_episode_seconds=args.seconds)
    encode = env.encoder.encode
    clone_encoder = ObservationEncoder() if clone else None
    state = None
    clone_obs = None

    def remember(sample, action=0):
        nonlocal state, clone_obs
        state = sample
        observation = encode(sample, action)
        if clone_encoder is not None:
            correct_train_lanes(state)
            clone_obs = clone_encoder.encode(state, action)
        return observation

    env.encoder.encode = remember
    args.output.mkdir(parents=True)
    try:
        for episode in range(args.episodes):
            frames = []
            try:
                if clone_encoder is not None:
                    clone_encoder.reset()
                obs, info = env.reset(seed=args.seed + episode)
                while True:
                    action = dodge_action(model, clone, state, obs, clone_obs)
                    player = state.player
                    row = dict(
                        step=info["episode_steps"], seconds=info["survival_seconds"],
                        action=ACTIONS[action], player=player.bbox,
                        lane=player.lane if player.lane is not None else player.estimated_lane,
                        movement=player.movement, transitioning=player.transitioning,
                        tracks=[dict(id=t.id, kind=t.class_id, box=t.bbox, lanes=t.lane.candidates,
                                     speed=t.velocity_y, ambiguous=t.association_ambiguous)
                                for t in state.tracks if not t.missed],
                    )
                    obs_time, image = env.video.latest
                    assert obs_time == state.timestamp
                    obs, _, dead, truncated, info = env.step(action)
                    frames.append((row, image))
                    if dead or truncated:
                        folder = args.output / str(episode)
                        folder.mkdir()
                        for row, image in frames:
                            (folder / f'{row["step"]}.jpg').write_bytes(image)
                        (folder / "frames.json").write_text(json.dumps([row for row, _ in frames]))
                        (folder / "episode.json").write_text(json.dumps(dict(
                            survival=info["survival_seconds"], dead=dead, truncated=truncated)))
                        print(f'{episode}: {info["survival_seconds"]:.2f}s', flush=True)
                        break
            except TransitionTimingError as error:
                print(f"{episode}: timing rejection: {error}", flush=True)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--storage", type=Path, default=Path("models/rl/subway_tutorial_complete.json"))
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--clone", type=Path, help="Train-avoidance clone used near a blocking train")
    parser.add_argument("--seconds", type=float, default=25)
    parser.add_argument("--seed", type=int, default=10000)
    collect(parser.parse_args())


if __name__ == "__main__":
    main()

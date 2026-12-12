"""Train a blocking-train dodge model from recorded human gameplay."""
import argparse
from bisect import bisect_right
import json
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from agent.capture import Frame
from agent.pipeline import Engine
from agent.rl.chrome import VisualBackend, load_config
from agent.rl.dodge import blocking_train, correct_train_lanes
from agent.rl.learning import load_model, save_model
from agent.rl.observation import ObservationEncoder


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def examples(folder, backend, hud):
    frames = read_rows(folder / "frames.jsonl")
    presses = [row for row in read_rows(folder / "actions.jsonl") if row["event"] == "press"]
    times = [row["timestamp"] for row in presses]
    captured = [row["capture_end"] for row in frames]
    labels = {}
    for press in presses:
        if press["key"] not in {"left", "right"}:
            continue
        i = bisect_right(captured, press["timestamp"]) - 1
        if i >= 0 and frames[i]["episode"] == press["episode"] and press["timestamp"] - captured[i] <= .15:
            labels[i] = 1 if press["key"] == "left" else 2
    for i in range(0, len(frames), 22):
        t = captured[i]
        first = bisect_right(times, t - .25)
        if not frames[i]["held_keys"] and (first == len(times) or times[first] > t + .25):
            labels.setdefault(i, 0)

    samples, actions = [], []
    encoder = ObservationEncoder()
    engine = Engine(detector=backend.detector)
    engine.player.localizer = backend.player_localizer
    last = None
    for i, action in sorted(labels.items()):
        row = frames[i]
        image = cv2.imread(str(folder / row["image"]))
        if image is None:
            continue
        gray = cv2.cvtColor(image[:115, :125], cv2.COLOR_BGR2GRAY)
        if float(cv2.matchTemplate(gray, hud, cv2.TM_CCOEFF_NORMED).max()) < .94:
            last = None
            continue
        image = cv2.resize(image, (1428, 822), interpolation=cv2.INTER_AREA)
        timestamp = row["timestamp"]
        if last is None or last[0] != row["episode"] or timestamp - last[1] > .6:
            encoder.reset()
            engine = Engine(detector=backend.detector)
            engine.player.localizer = backend.player_localizer
        last = row["episode"], timestamp
        dt = (row["capture_end"] - row["capture_start"]) * 1000
        state = engine.process(Frame(image, timestamp, monotonic(), dt, row["image"]))
        correct_train_lanes(state)
        j = bisect_right(times, row["capture_start"]) - 1
        previous = 0
        if j >= 0 and timestamp - times[j] <= .35:
            previous = {"left": 1, "right": 2, "up": 3, "down": 4}.get(presses[j]["key"], 0)
        observation = encoder.encode(state, previous)
        if blocking_train(state):
            samples.append(observation)
            actions.append(action)
    return np.asarray(samples, dtype=np.float32), np.asarray(actions, dtype=np.int64)


def fit(model, x, y, test_x, test_y):
    torch.manual_seed(0)
    x, y, test_x, test_y = map(torch.from_numpy, (x, y, test_x, test_y))
    counts = torch.bincount(y, minlength=3)
    if (counts == 0).any() or len(test_y) == 0:
        raise ValueError("Training needs all three actions and a separate validation recording")
    weights = counts.float().rsqrt()
    optimizer = torch.optim.Adam(model.q_net.parameters(), lr=0.001)
    best = (-1., None)
    for epoch in range(30):
        for index in torch.randperm(len(y)).split(32):
            loss = F.cross_entropy(model.q_net(x[index])[:, :3], y[index], weight=weights)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            predicted = model.q_net(test_x)[:, :3].argmax(dim=1)
            recalls = [float((predicted[test_y == label] == label).float().mean())
                       for label in test_y.unique()]
            score = sum(recalls) / len(recalls)
        if score > best[0]:
            best = score, {key: value.detach().clone() for key, value in model.q_net.state_dict().items()}
    model.q_net.load_state_dict(best[1])
    model.q_net_target.load_state_dict(best[1])
    return best[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("demos", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = load_config(ROOT / "config/rl.headless.json")
    hud = cv2.imread(config["gameplay_ui"]["template_path"], cv2.IMREAD_GRAYSCALE)
    backend = VisualBackend(config)
    folders = sorted(p.parent for p in args.demos.glob("*/frames.jsonl"))
    if len(folders) < 2:
        raise ValueError("Provide at least two human recordings")
    data = []
    for folder in folders:
        x, y = examples(folder, backend, hud)
        data.append((x, y))
        print(folder.name, np.bincount(y, minlength=3).tolist(), flush=True)
    held_x, held_y = data[-1]
    train_x = np.concatenate([x for x, y in data[:-1] if len(y)])
    train_y = np.concatenate([y for _, y in data[:-1]])
    model = load_model(args.model)
    score = fit(model, train_x, train_y, held_x, held_y)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, args.output, include_replay=False)
    stats = dict(training=np.bincount(train_y, minlength=3).tolist(),
                 validation=np.bincount(held_y, minlength=3).tolist(),
                 validation_macro_recall=score, held_out=folders[-1].name)
    args.output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    main()

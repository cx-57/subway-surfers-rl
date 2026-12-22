"""Published Nature CNN, with a five-action behavioral cloning head.

Kanervisto, Pussinen & Hautamäki (2020), section III-B; filters from Mnih et al.
(2015). Single RGB image and cross-entropy as in the BC paper, not a DQN.
"""
import os
import cv2
import numpy as np
import torch
from torch import nn

ACTIONS = ("noop", "left", "right", "jump", "roll")
KEYS = (None, "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")
SIZE = 84
VERSION = "cog2020-rgb84-v1"


def preprocess(bgr):
    rgb = cv2.cvtColor(cv2.resize(bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64*7*7, 512), nn.ReLU(),
            nn.Linear(512, len(ACTIONS)),
        )

    def forward(self, images):
        return self.net(images.float() / 255.)


def device_for(name):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_policy(path, device):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("version") != VERSION or tuple(data.get("actions", ())) != ACTIONS:
        raise ValueError("Checkpoint does not belong to the paper-based pixel policy")
    model = Policy()
    model.load_state_dict(data["model"])
    return model.to(device).eval()


@torch.inference_mode()
def probabilities(model, frame, device):
    image = torch.from_numpy(preprocess(frame)).unsqueeze(0).to(device)
    return model(image).softmax(-1)[0].cpu().numpy()

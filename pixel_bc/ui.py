"""Recognize only the existing calibrated game's UI; unknown UI never receives keys."""
from pathlib import Path
import json
import cv2
import numpy as np


class UI:
    def __init__(self, path):
        path = Path(path)
        self.config = json.loads(path.read_text())
        self.markers = {}
        for key in ("gameplay_ui", "start_ui", "game_over", "restart_ui", "restart_continue_ui"):
            if key in self.config:
                self.load(key, self.config[key], path.parent)
        for index, spec in enumerate(self.config.get("terminal_alternatives", [])):
            self.load(f"terminal_{index}", spec, path.parent)

    def load(self, key, spec, directory):
        template = cv2.imread(str(directory / spec["template"]), cv2.IMREAD_GRAYSCALE)
        if template is None or template.std() < 1:
            raise ValueError(f"Missing or invalid UI template: {spec['template']}")
        self.markers[key] = (spec, template)

    def scores(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        scores = {}
        for key, (spec, template) in self.markers.items():
            x1, y1, x2, y2 = spec["roi"]
            crop = gray[round(y1*h):round(y2*h), round(x1*w):round(x2*w)]
            # Only the calibrated fixed ROI; allow a tiny pixel offset for rounding.
            if crop.shape != template.shape:
                crop = cv2.resize(crop, (template.shape[1], template.shape[0]))
            if spec.get("normalize"):
                scores[key] = max(0., float(cv2.matchTemplate(crop, template, cv2.TM_CCOEFF_NORMED)[0, 0]))
            else:
                scores[key] = float(1. - np.abs(crop.astype(np.float32) - template.astype(np.float32)).mean() / 255.)
        return scores

    def classify(self, image):
        scores = self.scores(image)
        def present(key):
            return key in scores and scores[key] >= self.markers[key][0].get("threshold", .96)
        # Terminal markers override a still-visible gameplay HUD.
        for key in ("game_over", "restart_ui", "restart_continue_ui", *self.markers):
            if key in ("gameplay_ui", "start_ui"):
                continue
            if present(key):
                return key, scores
        if present("start_ui"):
            return "start_ui", scores
        if present("gameplay_ui"):
            return "gameplay_ui", scores
        return "unknown", scores

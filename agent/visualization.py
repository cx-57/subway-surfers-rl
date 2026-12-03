"""Read-only BGR overlays shared by offline replay and live observation.

Cyan boxes are observations; muted boxes marked UPCOMING are distant tracks.
Amber annotations are inferences. Missing tracks
use gray boxes. Display owners may use TOGGLE_KEYS with ``toggle_key``.
"""

import textwrap

import cv2
import numpy as np
from .detection import CLASS_NAMES as DETECTOR_CLASSES, RAMP_TRAIN_ID

CLASS_NAMES = dict(enumerate(DETECTOR_CLASSES))
CLASS_NAMES[RAMP_TRAIN_ID] = "ramp_train"
TOGGLE_KEYS = {"b": "boxes", "l": "lanes", "p": "player", "h": "hazards", "s": "status"}
OBSERVED = (255, 220, 30)
UPCOMING = (170, 140, 60)
INFERRED = (0, 190, 255)
MISSING = (150, 150, 150)
LIVE_NAMES = {0: "Train", 1: "Ground barrier", 2: "Overhead barrier",
              3: "Bush", 4: "Small obstacle", 5: "Pillar", 6: "Ramp"}


def toggle_key(toggles, key):
    """Mutate overlay switches; return whether a recognized key was received."""
    name = TOGGLE_KEYS.get(chr(key & 0xFF))
    if name:
        toggles[name] = not toggles.get(name, True)
    return name is not None


def _label(image, text, x, y, color, scale=0.4):
    h, w = image.shape[:2]
    x, y = max(0, min(int(x), w - 1)), max(10, min(int(y), h - 2))
    cv2.putText(
        image, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA
    )
    cv2.putText(image, str(text), (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def render_live(image, state, geometry=None, toggles=None, detector_classes=None):
    """Clean live view: current detections, player, and one action recommendation."""
    output = image.copy()
    switches = dict(boxes=True, lanes=True, player=True, status=True)
    switches.update(toggles or {})
    height, width = image.shape[:2]
    nearby = set(state.nearby_track_ids or [])
    if switches["boxes"]:
        for track in state.tracks:
            if track.missed or track.confidence < 0.5:
                continue
            x1, y1, x2, y2 = map(round, track.bbox)
            color = OBSERVED if track.id in nearby else UPCOMING
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)
            if x2 - x1 < width * 0.045:
                continue  # Tiny distant boxes stay visible without overlapping text.
            name = LIVE_NAMES.get(track.class_id, str(track.class_id))
            label = f"{name} {track.confidence:.0%}"
            if switches["lanes"] and track.id in nearby:
                candidates = "/".join("LCR"[lane] for lane in track.lane.candidates) or "?"
                label += f" #{track.id} {candidates}" + ("?" if track.lane.candidates else "")
            _label(output, label, x1, y1 - 6, color, 0.45)
    if switches["player"] and state.player.bbox is not None:
        x1, y1, x2, y2 = map(round, state.player.bbox)
        cv2.rectangle(output, (x1, y1), (x2, y2), (80, 255, 80), 2)
        _label(output, "Player", x1, y1 - 6, (80, 255, 80), 0.45)
    if switches["status"]:
        lane = state.player.lane
        if lane is None:
            lane = state.player.estimated_lane
        lane_name = ("LEFT", "CENTER", "RIGHT")[lane] if lane in (0, 1, 2) else "?"
        fps = state.timings.get("processed_fps", 0)
        action = state.recommendation.action
        if action == "NO_OP":
            action = "CONTINUE"
        elif action == "UNKNOWN":
            action = "WAIT"
        lines = [f"{action}  |  Lane: {lane_name}  |  {fps:.0f} FPS",
                 state.recommendation.reason]
        panel_height = min(height, 54)
        panel_width = min(width, 650)
        output[:panel_height, :panel_width] //= 3
        for index, line in enumerate(lines):
            text = line[:max(8, panel_width // 7)]
            _label(output, text, 8, 21 + index * 23, (255, 255, 255), 0.5)
    return output


def _lane_curves(geometry):
    if geometry is None:
        return []
    config = getattr(geometry, "config", geometry if isinstance(geometry, dict) else {})
    rows = config.get("lane_rows", []) if isinstance(config, dict) else []
    if rows:
        depths = [row[0] for row in rows]
        lo, hi = min(depths), max(depths)
    else:
        lo, hi = 0.15, 1.0
    samples = []
    calibrated = hasattr(geometry, "lane_centers")
    columns = np.asarray(sorted(rows)).T if rows and not calibrated else None
    for y in np.linspace(lo, hi, 45):
        if calibrated:
            centers = geometry.lane_centers(float(y))
        elif columns is not None:
            centers = [np.interp(y, columns[0], columns[lane + 1]) for lane in range(3)]
        else:
            return []
        if centers is None or len(centers) != 3:
            continue
        a, b, c = map(float, centers)
        samples.append((y, (a - (b - a) / 2, (a + b) / 2, (b + c) / 2, c + (c - b) / 2)))
    return samples


def render(image, state, geometry=None, toggles=None, detector_classes=None):
    """Return an annotated copy with exactly the input dimensions and aspect ratio."""
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels")
    output = image.copy()
    switches = dict.fromkeys(TOGGLE_KEYS.values(), True)
    switches.update(toggles or {})
    h, w = image.shape[:2]
    if switches["lanes"] and state.calibration_valid:
        samples = _lane_curves(geometry)
        for boundary in range(4):
            points = []
            for y, xs in samples:
                points.append((round(xs[boundary] * (w - 1)), round(y * (h - 1))))
            points = np.array(points, dtype=np.int32)
            if len(points) > 1:
                cv2.polylines(output, [points], False, INFERRED, 1, cv2.LINE_AA)
    hazards = {hazard.track_id: hazard for hazard in state.hazards}
    for track in state.tracks:
        # Show early detections; proximity gates hazards, not box visibility.
        distant = state.nearby_track_ids is not None and track.id not in state.nearby_track_ids
        proximity = (
            (" UPCOMING" if distant else " NEARBY") if state.nearby_track_ids is not None else ""
        )
        x1, y1, x2, y2 = map(round, track.bbox)
        color = MISSING if track.missed else (UPCOMING if distant else OBSERVED)
        if switches["boxes"]:
            class_label = CLASS_NAMES.get(track.class_id, track.class_id)
            if detector_classes and 0 <= track.class_id < len(detector_classes):
                class_label = detector_classes[track.class_id]
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 1)
            _label(
                output,
                f"#{track.id} {class_label} "
                f"{track.confidence:.2f}" + proximity + (" MISSING" if track.missed else ""),
                x1,
                y1 - 5,
                color,
            )
        if distant:
            continue
        if switches["lanes"]:
            candidates = ",".join(map(str, track.lane.candidates)) or "?"
            _label(output, f"lane {candidates} {track.lane.status}", x1, y2 + 14, INFERRED)
        if switches["hazards"] and track.id in hazards:
            hazard = hazards[track.id]
            ttc = "?" if hazard.ttc is None else f"{hazard.ttc:.2f}s"
            _label(output, f"{hazard.status} {hazard.urgency} TTC {ttc}", x1, y2 + 28, INFERRED)
    if switches["player"]:
        player = state.player
        if player.bbox is not None:
            x1, y1, x2, y2 = map(round, player.bbox)
            cv2.rectangle(output, (x1, y1), (x2, y2), (80, 255, 80), 2)
            match = "" if player.match_score is None else f" NCC={player.match_score:.2f}"
            _label(output, f"Player {player.bbox_kind}{match}", x1, y1 - 6, (80, 255, 80))
        candidates = ",".join(map(str, player.lane_candidates)) or "?"
        if player.lane is not None:
            shown_lane = ("LEFT", "CENTER", "RIGHT")[player.lane] + " REVIEWED"
        elif player.estimated_lane is not None:
            stable = player.localization.get("screen_lane", {}).get("stable", False)
            status = "STABLE SCREEN ESTIMATE" if stable else "SCREEN CANDIDATE"
            shown_lane = ("LEFT", "CENTER", "RIGHT")[player.estimated_lane] + " " + status
        else:
            shown_lane = "? (transition or uncertain)"
        screen = player.localization.get("screen_lane", {})
        x = screen.get("normalized_x")
        x_label = f" | x={x * 100:.1f}%" if isinstance(x, (int, float)) else ""
        _label(
            output,
            f"Player lane {shown_lane}{x_label} | {player.movement}",
            6,
            h - 10,
            INFERRED,
        )
    if switches["status"]:
        recommendation = state.recommendation
        timings = state.timings
        fps = timings.get("processed_fps")
        latency = timings.get("inference_ms", timings.get("inference"))
        lines = [
            f"t={state.timestamp:.3f} {state.timestamp_quality} "
            f"age={state.observation_age*1000:.0f}ms"
            + (f" FPS={fps:.1f}" if fps is not None else ""),
            f"Action {recommendation.action} | "
            + ("actionable" if recommendation.actionable else "uncertain"),
            recommendation.reason,
            f'Calibration: {"valid" if state.calibration_valid else "UNKNOWN"} {state.calibration_reason}',
        ]
        if state.nearby_track_ids is not None:
            lines[1] += f" | nearby {len(state.nearby_track_ids)}/{len(state.tracks)}"
        if latency is not None:
            lines[0] += f" inference={latency:.1f}ms"
        if timings.get("capture_fps") is not None:
            lines[0] += f' capture={timings["capture_fps"]:.1f}FPS'
        # Keep the status to a narrow, bounded corner, even with verbose reasons.
        chars = max(12, min(68, int(w * 0.72 / 7)))
        wrapped = []
        for line in lines:
            wrapped.extend(textwrap.wrap(line, chars)[:2])
        lines = wrapped[:7]
        panel_h, panel_w = min(h, 8 + 15 * len(lines)), min(w, chars * 7 + 12)
        patch = output[:panel_h, :panel_w]
        patch[:] = (patch.astype(np.float32) * 0.35).astype(np.uint8)
        for index, line in enumerate(lines):
            _label(output, line, 6, 15 + index * 15, (235, 235, 235))
    return output

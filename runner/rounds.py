"""Distinguish confirmed post-crash animation from capture stalls and tutorials."""
import asyncio
from pathlib import Path
from time import monotonic

import cv2
from pixel_bc.lifecycle import GameplayProbe, is_terminal, verified_dispatches
from pixel_bc.ui import UI
from .policy import KEYS


class RoundProbe(GameplayProbe):
    def __init__(self, grace):
        super().__init__()
        self.grace = grace
        self.fade = self.last_stamp = None
        self.confirmed_fades = 0

    def frame(self, state, digest, stamp, now):
        # Charge unknowns to capture quality unless a continuous sequence of
        # fresh observations leads directly to a confirmed end screen.
        end = stamp
        contiguous = self.last_stamp is not None and 0 < stamp - self.last_stamp <= .25
        self.last_stamp = stamp
        if self.started is not None and state == "unknown":
            if self.fade is None and contiguous:
                self.fade = (stamp, now, self.total)
            if not contiguous:
                self.fade = False
        else:
            if (self.fade and contiguous and is_terminal(state)
                    and stamp - self.fade[0] <= self.grace):
                end, stopped, self.total = self.fade
                self._end(stopped)
                self.confirmed_fades += 1
            self.fade = None
        self.observe(state, digest, now)
        return end


class Tutorial:
    """Read the existing glyph masks with a small compositor rounding allowance."""
    def __init__(self, config, path):
        self.markers = []
        for spec in config.get("tutorial", []):
            mask = cv2.imread(str(Path(path).parent / spec["template"]), 0)
            if mask is None or not mask.any():
                raise ValueError(f"Missing tutorial template: {spec['template']}")
            x, y = spec["x"], spec["y"]
            h, w = mask.shape
            action = ("done", "left", "right", "jump", "roll")[spec["action"]]
            self.markers.append((action, mask, slice(y-3,y+h+3), slice(x-3,x+w+3)))

    def match(self, image):
        if not self.markers:
            return None
        matches = []
        for action, mask, ys, xs in self.markers:
            tile = image[ys, xs]
            if tile.shape[:2] != (mask.shape[0]+6, mask.shape[1]+6):
                return None
            gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
            score = cv2.matchTemplate((gray > 230).astype("uint8"), mask,
                                      cv2.TM_CCOEFF_NORMED).max()
            matches.append((score, action))
        matches.sort(reverse=True)
        if matches[0][0] >= .75 and matches[0][0] - matches[1][0] >= .055:
            return matches[0][1]
        return None

    async def complete(self, browser, ui, first, events, timeout=165):
        """Follow visible tutorial prompts only. This run is discarded in full."""
        deadline = monotonic() + timeout
        sent = []
        frame = first
        cue = None
        last = -100.
        since = frame.stamp
        attempts = {}
        seen = -100.
        answered = False
        while monotonic() < deadline:
            if monotonic() - frame.stamp <= .20:
                action = self.match(frame.image)
                if action is None:
                    if frame.stamp - seen > .25:
                        cue = None
                else:
                    seen = frame.stamp
                    if action != cue:
                        cue, since, answered = action, frame.stamp, False
                        attempts[action] = attempts.get(action, -1) + 1
                # Different device speeds stretch the visible prompt. Vary
                # the delay on a repeated cue, always rechecking the glyph.
                delays = (.42, .65, .25, .84, .14, .52)
                delay = delays[attempts.get(action, 0) % len(delays)]
                if action in ("left", "right"):
                    delay = .08
                if action == "done" and frame.stamp - since >= .10:
                    if not sent or verified_dispatches(sent, events) != len(sent) or len(events) != len(sent):
                        raise RuntimeError("Tutorial inputs did not match the game iframe")
                    # The completion banner appears before the game saves the
                    # tutorial. Let the first run finish without further keys.
                    print("Tutorial cleared. Waiting for the results screen.", flush=True)
                    return await self.wait_for_results(browser, ui, frame, sent, events)
                if (action in KEYS and not answered and frame.stamp - since >= delay and monotonic() - last >= .55
                        and ui.classify(frame.image)[0] == "gameplay_ui"
                        and monotonic() - frame.stamp <= .20):
                    key = KEYS[action]
                    issued = monotonic()
                    await browser.press(key)
                    last = monotonic()
                    sent.append((issued, last, key))
                    answered = True
                    print("Tutorial:", action, "delay", delay, flush=True)
            frame = await browser.latest.get(frame.seq, timeout=5)
        raise RuntimeError("Tutorial did not finish. Complete it in the dedicated profile with --policy observe.")


    @staticmethod
    async def wait_for_results(browser, ui, frame, sent, events):
        deadline = monotonic() + 90
        while monotonic() < deadline:
            frame = await browser.latest.get(frame.seq, timeout=5)
            if monotonic() - frame.stamp > .20:
                continue
            state = ui.classify(frame.image)[0]
            if state == "restart_ui" or state == "restart_continue_ui" or state.startswith("terminal_"):
                if verified_dispatches(sent, events) != len(sent) or len(events) != len(sent):
                    raise RuntimeError("Unexpected tutorial inputs before results")
                await asyncio.sleep(2.)
                return [key for _, _, key in sent]
        raise RuntimeError("Tutorial results missing. Finish a run with --policy observe.")


def aligned_score(image, spec, template, smooth=False):
    """Recheck a near-match within two pixels without changing its threshold."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = spec["roi"]
    x, y = round(x1*w), round(y1*h)
    th, tw = template.shape
    if (round(x2*w)-x, round(y2*h)-y) != (tw, th) or x < 2 or y < 2:
        return 0.
    tile = cv2.cvtColor(image[y-2:y+th+2, x-2:x+tw+2], cv2.COLOR_BGR2GRAY)
    if spec.get("normalize"):
        if smooth:
            tile = cv2.GaussianBlur(tile, (9, 9), 1.5)
            template = cv2.GaussianBlur(template, (9, 9), 1.5)
        return float(cv2.matchTemplate(tile, template, cv2.TM_CCOEFF_NORMED).max())
    _, _, (dx,dy), _ = cv2.minMaxLoc(cv2.matchTemplate(tile, template, cv2.TM_SQDIFF))
    return 1. - cv2.mean(cv2.absdiff(tile[dy:dy+th,dx:dx+tw],template))[0]/255.


class RunnerUI(UI):
    def scores(self, image):
        scores = super().scores(image)
        for key in ("game_over", "restart_continue_ui", "restart_ui", "start_ui"):
            if key not in scores:
                continue
            spec, template = self.markers[key]
            if scores[key] < spec.get("threshold", .96) and (spec.get("normalize") or scores[key] >= .80):
                scores[key] = max(scores[key], aligned_score(image, spec, template))
        # The continue text pulses over a moving background. Only on a
        # verified high-score screen, compare the smoothed glyphs too.
        key = "restart_continue_ui"
        if key in scores and "terminal_0" in scores:
            high, _ = self.markers["terminal_0"]
            spec, template = self.markers[key]
            if (high.get("await_continue") and scores["terminal_0"] >= high.get("threshold", .96)
                    and .80 <= scores[key] < spec.get("threshold", .96)):
                scores[key] = max(scores[key], aligned_score(image, spec, template, smooth=True))
        return scores

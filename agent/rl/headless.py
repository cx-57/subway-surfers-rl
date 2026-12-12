"""Playwright Chromium transport for the shared visual Gymnasium backend."""
import base64
from contextlib import ExitStack
from math import ceil
from time import monotonic, sleep

import cv2

from .chrome import GameplayHUDLost, VisualBackend
from .probe import KEYS, chromium_options, decode_frame, validate_game_url


class TerminalScreens:
    """Evaluate each calibrated end screen with its own confirmation history."""

    def __init__(self, primary, alternatives):
        self.threshold = primary.threshold
        self.detectors = [primary, *alternatives]

    def reset(self):
        for detector in self.detectors:
            detector.reset()

    def update(self, image, timestamp):
        confirmed = False
        scores = []
        for detector in self.detectors:
            matched, score = detector.update(image, timestamp)
            confirmed |= matched
            # Preserve the primary detector's threshold contract for callers.
            scores.append(score + self.threshold - detector.threshold)
        return confirmed, min(1.0, max(0.0, max(scores)))


class BrowserSession:
    def __init__(self, args, region):
        self.args = args
        self.clip = dict(x=region["left"], y=region["top"],
                         width=region["width"], height=region["height"])
        width, height = args.viewport
        if (min(self.clip["x"], self.clip["y"]) < 0
                or self.clip["x"] + self.clip["width"] > width
                or self.clip["y"] + self.clip["height"] > height):
            raise ValueError("Headless capture crop must fit inside the viewport")
        self.resources = ExitStack()
        self.page = None
        self.canvas = None
        self.number = 0
        self.capture_ms = self.decode_ms = None
        self.startup_ms = None
        self.navigation_ms = None
        self.last_capture_timings = {}
        directory = getattr(args, "video_dir", None)
        self.video = None
        if directory is not None:
            from .video import EpisodeVideo

            self.video = EpisodeVideo(directory, (region["width"], region["height"]))

    def open(self, deadline):
        from playwright.sync_api import sync_playwright

        if self.page is not None:
            self.check()
            return
        started = monotonic()
        try:
            with ExitStack() as resources:
                playwright = resources.enter_context(sync_playwright())
                endpoint = getattr(self.args, "browser_endpoint", None)
                if endpoint:
                    self.browser = playwright.chromium.connect(endpoint, timeout=self.timeout(deadline))
                else:
                    self.browser = playwright.chromium.launch(**chromium_options(
                        self.args, self.timeout(deadline)))
                resources.callback(self.browser.close)
                width, height = self.args.viewport
                storage = getattr(self.args, "browser_storage_state", None)
                context_options = {"storage_state": storage} if storage is not None else {}
                context = self.browser.new_context(
                    viewport=dict(width=width, height=height), device_scale_factor=1,
                    **context_options,
                )
                resources.callback(context.close)
                self.page = context.new_page()
                self.page.set_default_timeout(5000)
                self.cdp = context.new_cdp_session(self.page)
                self.resources = resources.pop_all()
                self.startup_ms = (monotonic() - started) * 1000
        except BaseException:
            self.page = None
            raise

    @staticmethod
    def timeout(deadline):
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise RuntimeError("Headless reset timed out")
        return max(1, int(remaining * 1000))

    def load(self, deadline):
        from playwright.sync_api import Error, TimeoutError

        self.open(deadline)
        self.canvas = None
        started = monotonic()
        response = self.page.goto(self.args.game_url, wait_until="domcontentloaded",
                                  timeout=self.timeout(deadline))
        self.navigation_ms = (monotonic() - started) * 1000
        if response is None or not response.ok:
            status = response.status if response else "no response"
            raise RuntimeError(f"Game navigation failed: {status}")
        box = None
        fullscreen_requested = False
        while monotonic() < deadline:
            matches = [frame for frame in self.page.frames if self.args.canvas_url in frame.url]
            if len(matches) == 1:
                frame = matches[0]
                canvas = frame.locator("canvas")
                try:
                    current_box = (canvas.bounding_box(timeout=min(250, self.timeout(deadline)))
                                   if canvas.count() == 1 else None)
                except TimeoutError:
                    current_box = None
                except Error:
                    if not frame.is_detached():
                        raise
                    current_box = None
                if current_box is not None:
                    box = current_box
                    if self.matches_crop(box):
                        if (getattr(self.args, "headed", False)
                                and getattr(self.args, "mode", None) == "train"):
                            self.page.evaluate("document.title = 'Subway Surfers | AI Training'")
                        self.canvas = canvas
                        return
                    if self.args.fullscreen_button and not fullscreen_requested:
                        self.page.get_by_role("button", name=self.args.fullscreen_button, exact=True).click(
                            timeout=self.timeout(deadline))
                        fullscreen_requested = True
            self.wait(0.1)
        if box is None:
            seen = [frame.url.split("?")[0] for frame in self.page.frames]
            raise RuntimeError(f"No unique visible canvas found in the configured game iframe; frames: {seen}")
        raise RuntimeError(f"Game canvas did not match the calibrated crop {self.clip}; last box: {box}")

    def matches_crop(self, box):
        return box is not None and all(abs(box[key] - value) < 0.5
                                       for key, value in self.clip.items())

    def check(self):
        if self.page is None or self.page.is_closed() or not self.browser.is_connected():
            raise RuntimeError("Headless game page or browser closed")

    def wait(self, seconds):
        self.check()
        # Pump Playwright events so new frames and disconnects are delivered.
        if seconds > 0:
            deadline = monotonic() + seconds
            self.page.wait_for_timeout(ceil(seconds * 1000))
            sleep(max(0, deadline - monotonic()))

    def click(self, point, deadline):
        self.check()
        if self.canvas is None or not self.matches_crop(
                self.canvas.bounding_box(timeout=self.timeout(deadline))):
            raise RuntimeError("Game canvas moved before the start click")
        self.timeout(deadline)
        # The calibrated UI and canvas geometry have already been verified.
        self.page.mouse.click(self.clip["x"] + point["x"] * self.clip["width"],
                              self.clip["y"] + point["y"] * self.clip["height"])

    def act(self, action):
        self.check()
        issued = monotonic()
        if action:
            self.page.keyboard.press(KEYS[action - 1], delay=40)
        return issued, monotonic()

    def __call__(self):
        return self.capture(self.clip)

    def capture(self, clip):
        self.check()
        started = monotonic()
        self.number += 1
        expected = (clip["height"], clip["width"])
        use_cdp = self.args.capture_method in {"cdp", "cdp-jpeg"}
        if use_cdp:
            options = dict(format="png", clip=dict(clip, scale=1), captureBeyondViewport=False)
            if self.args.capture_method == "cdp-jpeg":
                options.update(format="jpeg", quality=95)
            result = self.cdp.send("Page.captureScreenshot", options)
            transferred = monotonic()
            data = base64.b64decode(result["data"])
        else:
            data = self.page.screenshot(clip=clip, scale="css", timeout=5000)
            transferred = monotonic()
        captured = monotonic()
        frame = decode_frame(data, started, captured, self.number)
        height, width = frame.image.shape[:2]
        if (height, width) != expected:
            if not (use_cdp and getattr(self.args, "headed", False) and width > expected[1]
                    and height * expected[1] == width * expected[0]):
                raise RuntimeError(f"Browser returned {width}x{height}, expected {expected[1]}x{expected[0]}")
            # Applying the Retina correction in CDP briefly shrinks the visible game.
            frame.image = cv2.resize(frame.image, expected[::-1], interpolation=cv2.INTER_AREA)
        self.capture_ms = frame.capture_ms
        self.decode_ms = (monotonic() - captured) * 1000
        self.last_capture_timings = dict(
            capture_protocol_ms=(transferred - started) * 1000,
            capture_base64_ms=(captured - transferred) * 1000,
            image_decode_ms=self.decode_ms, capture_attempts=1, encoded_image_bytes=len(data),
        )
        if self.video is not None and clip == self.clip:
            self.video.latest = frame.timestamp, data
        return frame

    def close(self):
        try:
            self.resources.close()
        finally:
            self.page = None
            self.canvas = None

    def save_failure(self, path):
        if self.page is not None:
            try:
                self.page.screenshot(path=str(path), timeout=3000)
            except Exception:
                # Preserve the original exception if the browser is unavailable.
                pass


class HeadlessBackend(VisualBackend):
    def __init__(self, config, checkpoint, args):
        validate_game_url(args.game_url)
        if not args.canvas_url:
            raise ValueError("Headless backend requires --canvas-url")
        super().__init__(config, checkpoint)
        self.revive_ui = self.terminal
        self.restart_ui = self._ui_detector(config["restart_ui"]) if "restart_ui" in config else None
        prompt = config.get("restart_continue_ui")
        self.restart_continue_ui = self._ui_detector(prompt) if prompt else None
        alternatives = []
        self.restart_score_ui = None
        for spec in config.get("terminal_alternatives", []):
            detector = self._ui_detector(spec)
            alternatives.append(detector)
            if prompt and spec.get("await_continue"):
                self.restart_score_ui = detector
        if alternatives:
            self.terminal = TerminalScreens(self.terminal, alternatives)
        self.source = self.controller = BrowserSession(args, config["region"])
        self.episode_video = self.source.video
        self.start_point = (config.get("opening_ui") or {}).get("click")
        if self.start_point is None:
            self.start_point = next((cmd for cmd in config["reset_commands"]
                                     if cmd["type"] == "click"), None)
        if self.start_point is None or not all(0 <= self.start_point[axis] < 1 for axis in ("x", "y")):
            raise ValueError("Headless UI config requires a calibrated start click inside the canvas")
        self.tutorial = []
        if getattr(args, "complete_tutorial", False):
            for marker in config.get("tutorial", []):
                mask = cv2.imread(marker["template_path"], cv2.IMREAD_GRAYSCALE)
                x, y, action = marker["x"], marker["y"], marker["action"]
                if mask is None or not mask.any() or action not in range(5):
                    raise ValueError("Invalid headless tutorial marker")
                h, w = mask.shape
                region = config["region"]
                if not (0 <= x <= region["width"] - w and 0 <= y <= region["height"] - h):
                    raise ValueError("Headless tutorial marker is outside the calibrated crop")
                self.tutorial.append((action, slice(y, y + h), slice(x, x + w), mask > 0))
            if {marker[0] for marker in self.tutorial} != set(range(5)):
                raise ValueError("Tutorial completion requires all five calibrated tutorial markers")

    def _complete_tutorial(self, deadline):
        print("RESET: following the calibrated first-run tutorial prompts.", flush=True)
        left = min(xs.start for _, _, xs, _ in self.tutorial)
        right = max(xs.stop for _, _, xs, _ in self.tutorial)
        top = min(ys.start for _, ys, _, _ in self.tutorial)
        bottom = max(ys.stop for _, ys, _, _ in self.tutorial)
        clip = dict(x=self.source.clip["x"] + left, y=self.source.clip["y"] + top,
                    width=right - left, height=bottom - top)
        prompts = [(action, slice(ys.start - top, ys.stop - top),
                    slice(xs.start - left, xs.stop - left), mask)
                   for action, ys, xs, mask in self.tutorial]
        handled_action = None
        last_action = -float("inf")
        last_prompt = None
        sent_actions = []
        frames = 0
        max_capture_age_ms = 0
        best_scores = [0.0] * 5
        while monotonic() < deadline:
            frame = self.source.capture(clip)
            frames += 1
            max_capture_age_ms = max(max_capture_age_ms, (monotonic() - frame.timestamp) * 1000)
            gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY)
            candidates = [((gray[ys, xs][mask] > 205).mean(), action)
                          for action, ys, xs, mask in prompts]
            for score, action in candidates:
                best_scores[action] = max(best_scores[action], float(score))
            score, action = max(candidates)
            if score < 0.82:
                handled_action = None
                continue
            last_prompt = action
            if action == 0:
                self.tutorial.clear()
                return
            # A prompt can persist when the tutorial has not accepted the key.
            cooldown = 1.25 if action == handled_action else 0.55
            if frame.timestamp - last_action > cooldown:
                # The cue precedes the obstacle; this delay was measured on the live game.
                self.controller.wait(min(0.42, max(0, deadline - monotonic())))
                if monotonic() >= deadline:
                    break
                self.controller.act(action)
                last_action = monotonic()
                handled_action = action
                sent_actions.append(action)
        raise RuntimeError(
            f"First-run tutorial timed out after {frames} frames; last prompt={last_prompt}, "
            f"inputs sent={sent_actions}, best marker scores={[round(v, 3) for v in best_scores]}, "
            f"max capture age={max_capture_age_ms:.0f} ms"
        )

    def _restart_in_page(self, deadline, wait_for_terminal=False):
        """Dismiss the known revive dialog and start from the verified results menu."""
        self.restart_ui.reset()
        if self.restart_continue_ui is not None:
            self.restart_continue_ui.reset()
        dismissed = continued = score_screen = False
        menu_deadline = min(deadline, monotonic() + (2.0 if wait_for_terminal else 1.2))
        while monotonic() < menu_deadline:
            frame = self.source()
            if monotonic() >= deadline:
                return False
            play, play_score = self.restart_ui.update(frame.image, frame.timestamp)
            if play:
                return self._click_restart(self.config["restart_ui"]["click"], deadline)
            if self.restart_score_ui is not None and not score_screen:
                _, score = self.restart_score_ui.update(frame.image, frame.timestamp)
                if score >= self.restart_score_ui.threshold:
                    score_screen = True
                    menu_deadline = min(deadline, monotonic() + 5.0)
            if score_screen and not continued:
                ready, _ = self.restart_continue_ui.update(frame.image, frame.timestamp)
                if ready:
                    self.controller.page.keyboard.press("Space")
                    continued = True
            elif not dismissed and not continued:
                _, revive_score = self.revive_ui.update(frame.image, frame.timestamp)
                if revive_score >= self.revive_ui.threshold:
                    if not self._click_restart(self.config["revive_dismiss"], deadline):
                        return False
                    dismissed = True
                    menu_deadline = min(deadline, monotonic() + 1.2)
                elif play_score < self.restart_ui.threshold and not wait_for_terminal:
                    return False
            self.controller.wait(0.05)
        return False

    def _click_restart(self, point, deadline):
        from playwright.sync_api import TimeoutError

        try:
            self.controller.click(point, min(deadline, monotonic() + 2))
        except TimeoutError:
            print("RESET: timed out waiting for the canvas during in-page restart.", flush=True)
            return False
        return True

    def _begin_episode(self, deadline):
        restart_ui = self.restart_ui if self.config.get("revive_dismiss") else None
        while True:
            try:
                return super()._begin_episode(deadline, restart_ui=restart_ui)
            except GameplayHUDLost:
                if restart_ui is None or not self._restart_in_page(deadline, wait_for_terminal=True):
                    raise

    def reset(self):
        if self.closed:
            raise RuntimeError("Backend is closed")
        deadline = monotonic() + self.config.get("reset_timeout", 90)
        if self.revive_pending:
            self.revive_pending = False
            if self.restart_ui is not None and self.config.get("revive_dismiss"):
                # Bound the menu attempt and preserve the normal navigation fallback.
                if self._restart_in_page(deadline):
                    return self._begin_episode(deadline)
        self.controller.load(deadline)
        self._wait_for_ui(self.opening_ui or self.start_ui, "opening menu", deadline)
        self.controller.click(self.start_point, deadline)
        if self.tutorial:
            self._complete_tutorial(deadline)
        return self._begin_episode(deadline)

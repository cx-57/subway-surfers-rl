"""Browser transport. One in-flight capture, one overwrite-only observation slot."""
import asyncio
import base64
from contextlib import suppress
from dataclasses import dataclass
from hashlib import blake2b
from time import monotonic, time

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    seq: int
    stamp: float
    captured: float
    image: np.ndarray
    digest: bytes


class Latest:
    def __init__(self):
        self.frame = None
        self.event = asyncio.Event()
        self.error = None
        self.dropped = 0
        self.consumed = 0

    def publish(self, frame):
        if self.frame is not None and self.frame.seq > self.consumed:
            self.dropped += 1
        self.frame = frame
        self.event.set()

    async def get(self, after=0, timeout=3):
        async def wait():
            while self.frame is None or self.frame.seq <= after:
                if self.error:
                    raise RuntimeError("Frame capture stopped") from self.error
                self.event.clear()
                await self.event.wait()
            if self.error:
                raise RuntimeError("Frame capture stopped") from self.error
            self.consumed = self.frame.seq
            return self.frame
        return await asyncio.wait_for(wait(), timeout)


class Browser:
    def __init__(self, args, config):
        self.args, self.config = args, config
        self.latest = Latest()
        self.task = self.playwright = self.browser = self.context = self.page = None
        region = config["region"]
        self.clip = {"x": region["left"], "y": region["top"],
                     "width": region["width"], "height": region["height"], "scale": 1}

    async def open(self, on_key=None):
        from playwright.async_api import async_playwright
        self.playwright = await async_playwright().start()
        options = dict(headless=not self.args.headed, args=["--disable-dev-shm-usage"])
        if self.args.executable:
            options["executable_path"] = self.args.executable
        else:
            options["channel"] = "chromium"
        if self.args.proxy:
            options["proxy"] = {"server": self.args.proxy}
        self.browser = await self.playwright.chromium.launch(**options)
        width, height = self.args.viewport
        context_args = dict(viewport={"width": width, "height": height}, device_scale_factor=1)
        if self.args.storage_state:
            context_args["storage_state"] = self.args.storage_state
        self.context = await self.browser.new_context(**context_args)
        self.page = await self.context.new_page()
        if on_key is not None:
            def receive(source, key, wall_ms):
                frame = source["frame"]
                if self.args.canvas_url not in frame.url:
                    return
                # Browser event clock and Python capture clock are synchronized via wall time.
                event_time = monotonic() + (float(wall_ms)/1000 - time())
                if abs(monotonic() - event_time) < 1.0:
                    on_key(event_time, key)
            await self.page.expose_binding("__bc_record_arrow", receive)
            await self.page.add_init_script("""
                window.addEventListener('keydown', event => {
                    if (event.isTrusted && !event.repeat &&
                        ['ArrowLeft','ArrowRight','ArrowUp','ArrowDown'].includes(event.key)) {
                        window.__bc_record_arrow(event.key, performance.timeOrigin + performance.now());
                    }
                }, true);
            """)
        response = await self.page.goto(self.args.game_url, wait_until="domcontentloaded", timeout=60000)
        if response is None or not response.ok:
            raise RuntimeError(f"Game navigation failed: {response.status if response else 'no response'}")
        deadline = monotonic() + 60
        fullscreen = False
        while monotonic() < deadline:
            frames = [f for f in self.page.frames if self.args.canvas_url in f.url]
            if len(frames) == 1:
                canvas = frames[0].locator("canvas")
                if await canvas.count() == 1:
                    box = await canvas.bounding_box(timeout=1000)
                    if box and all(abs(box[k] - self.clip[k]) < .5 for k in ("x", "y", "width", "height")):
                        self.canvas = canvas
                        break
                    if box and self.args.fullscreen_button and not fullscreen:
                        await self.page.get_by_role("button", name=self.args.fullscreen_button, exact=True).click(timeout=5000)
                        fullscreen = True
            await asyncio.sleep(.2)
        else:
            raise RuntimeError("Game canvas not found at calibrated dimensions; inspect screenshot, do not send input")
        self.cdp = await self.context.new_cdp_session(self.page)
        self.task = asyncio.create_task(self.capture_loop())

    async def capture_loop(self):
        seq = 0
        try:
            while True:
                stamp = monotonic()
                data = await asyncio.wait_for(self.cdp.send("Page.captureScreenshot", {
                    "format": "jpeg", "quality": 85, "captureBeyondViewport": False, "clip": self.clip}), 3)
                captured = monotonic()
                raw = base64.b64decode(data["data"])
                digest = blake2b(raw, digest_size=12).digest()
                image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None or image.shape[:2] != (self.clip["height"], self.clip["width"]):
                    raise RuntimeError("Received invalid or mis-sized canvas image")
                seq += 1
                self.latest.publish(Frame(seq, stamp, captured, image, digest))
                # Yield for input and avoid saturating Chromium on static UI.
                await asyncio.sleep(max(.005, .04 - (monotonic() - stamp)))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.latest.error = exc
            self.latest.event.set()

    async def press(self, key):
        await self.page.keyboard.press(key)

    async def click(self, point):
        box = await self.canvas.bounding_box(timeout=1000)
        if box is None or not all(abs(box[k] - self.clip[k]) < .5 for k in ("x", "y", "width", "height")):
            raise RuntimeError("Canvas moved; input blocked")
        await self.page.mouse.click(box["x"] + point["x"] * box["width"],
                                    box["y"] + point["y"] * box["height"])

    async def close(self):
        if self.task:
            self.task.cancel()
            with suppress(asyncio.CancelledError):
                await self.task
        try:
            if self.browser:
                await self.browser.close()
        finally:
            if self.playwright:
                await self.playwright.stop()

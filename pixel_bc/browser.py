"""Browser transport. Chromium compositor stream, one overwrite-only observation slot."""
import asyncio
import base64
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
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
    capture_marks: tuple = ()
    jpeg_bytes: int = 0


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
                    raise RuntimeError(f"Frame capture stopped: {self.error}") from self.error
                self.event.clear()
                await self.event.wait()
            if self.error:
                raise RuntimeError(f"Frame capture stopped: {self.error}") from self.error
            self.consumed = self.frame.seq
            return self.frame
        return await asyncio.wait_for(wait(), timeout)


class Browser:
    input_timeout = 2.0
    shutdown_timeout = 5.0

    def __init__(self, args, config):
        self.args, self.config = args, config
        self.latest = Latest()
        self.playwright = self.browser = self.context = self.page = None
        self.pending = set()
        self.last_seen_stamp = None
        self.invalid_geometry_since = None
        self.geometry_drops = 0
        region = config["region"]
        self.clip = {"x": region["left"], "y": region["top"],
                     "width": region["width"], "height": region["height"], "scale": 1}

    async def open(self, on_key=None):
        from playwright.async_api import async_playwright, TimeoutError as PlaywrightTimeout
        self.playwright = await async_playwright().start()
        width, height = self.args.viewport
        options = dict(headless=not self.args.headed, args=["--disable-dev-shm-usage", "--disable-background-networking", "--disable-sync"])
        if not self.args.headed:
            # Align native headless surface with the emulated viewport.
            options["args"].append(f"--window-size={width},{height}")
        if self.args.executable:
            options["executable_path"] = self.args.executable
        else:
            options["channel"] = "chromium"
        if self.args.proxy:
            options["proxy"] = {"server": self.args.proxy}
        context_args = dict(viewport={"width": width, "height": height}, device_scale_factor=1, service_workers="block")
        profile = getattr(self.args, "profile", None)
        if profile:
            # Dedicated project profile: never attach to the user's personal Chrome.
            self.context = await self.playwright.chromium.launch_persistent_context(
                str(profile), **options, **context_args)
        else:
            self.browser = await self.playwright.chromium.launch(**options)
            if self.args.storage_state:
                context_args["storage_state"] = self.args.storage_state
            self.context = await self.browser.new_context(**context_args)
        await self.configure_context()
        self.page = self.context.pages[0] if self.context.pages else await self.context.new_page()
        if on_key is not None:
            await self.install_key_listener(on_key)
        response = await self.page.goto(self.args.game_url, wait_until="domcontentloaded", timeout=60000)
        if response is None or not response.ok:
            raise RuntimeError(f"Game navigation failed: {response.status if response else 'no response'}")
        deadline = monotonic() + 180
        fullscreen = False
        while monotonic() < deadline:
            frames = [f for f in self.page.frames if self.args.canvas_url in f.url]
            if len(frames) == 1:
                canvas = frames[0].locator("canvas")
                try:
                    if await canvas.count() == 1:
                        box = await canvas.bounding_box(timeout=30000)
                        if box and all(abs(box[k] - self.clip[k]) < .5 for k in ("x", "y", "width", "height")):
                            self.canvas = canvas
                            break
                        if box and self.args.fullscreen_button and not fullscreen:
                            await self.page.get_by_role("button", name=self.args.fullscreen_button, exact=True).click(timeout=30000)
                            fullscreen = True
                except PlaywrightTimeout:
                    # The WebGL renderer and nested iframe can be busy during startup.
                    # Retry within the initialization deadline, never accept an uncalibrated box.
                    pass
            await asyncio.sleep(.2)
        else:
            raise RuntimeError("Game canvas not found at calibrated dimensions; inspect screenshot, do not send input")
        await self.start_stream()

    async def configure_context(self):
        """Hook used by the network-denied integration fixture before navigation."""

    async def start_stream(self):
        width, height = self.args.viewport
        self.cdp = await self.context.new_cdp_session(self.page)
        self.seq = 0
        self.cdp.on("Page.screencastFrame", self.on_screencast)
        await asyncio.wait_for(self.cdp.send("Page.startScreencast", {
            "format": "jpeg", "quality": 85, "maxWidth": width,
            "maxHeight": height, "everyNthFrame": 1}),10)

    async def install_key_listener(self, on_key):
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

    def on_screencast(self, payload):
        task = asyncio.create_task(self.accept_screencast(payload))
        self.pending.add(task)
        task.add_done_callback(self.pending.discard)

    async def acknowledge(self, session):
        try:
            await asyncio.wait_for(self.cdp.send("Page.screencastFrameAck", {"sessionId": session}), 2)
        except Exception as exc:
            self.latest.error = exc
            self.latest.event.set()

    async def accept_screencast(self, payload):
        received, wall = monotonic(), time()
        try:
            # ACK releases Chromium's flow control. Its reply is independent
            # of the already delivered JPEG and must not block publication.
            task = asyncio.create_task(self.acknowledge(payload["sessionId"]))
            self.pending.add(task)
            task.add_done_callback(self.pending.discard)
            await asyncio.sleep(0)
            metadata = payload["metadata"]
            stamp = received + float(metadata["timestamp"]) - wall
            # The timestamp is the browser's actual compositor time, not our receive time.
            if not np.isfinite(stamp) or stamp > received + .05:
                raise RuntimeError("Invalid compositor timestamp")
            if self.last_seen_stamp is not None and stamp <= self.last_seen_stamp:
                return
            self.last_seen_stamp = stamp
            width, height = self.args.viewport
            if (abs(metadata["deviceWidth"]-width) > .5 or
                    abs(metadata["deviceHeight"]-height) > .5 or
                    abs(metadata.get("pageScaleFactor", 1)-1) > .01 or
                    abs(metadata.get("offsetTop", 0)) > .5 or
                    abs(metadata.get("scrollOffsetX", 0)) > .5 or
                    abs(metadata.get("scrollOffsetY", 0)) > .5):
                self.reject_geometry(received, f"Screencast geometry changed: {metadata}")
                return
            validated = monotonic()
            raw = base64.b64decode(payload["data"])
            unpacked = monotonic()
            image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
            decoded = monotonic()
            if image is None:
                raise RuntimeError("Invalid screencast image")
            h, w = image.shape[:2]
            if abs(w/width-h/height) > .005:
                self.reject_geometry(received, f"Screencast aspect ratio changed: {w}x{h} vs {width}x{height}")
                return
            x1, y1 = round(self.clip["x"]*w/width), round(self.clip["y"]*h/height)
            x2 = round((self.clip["x"]+self.clip["width"])*w/width)
            y2 = round((self.clip["y"]+self.clip["height"])*h/height)
            image = np.ascontiguousarray(image[y1:y2,x1:x2])
            if not image.size or x2>w or y2>h:
                raise RuntimeError("Invalid screencast crop")
            self.invalid_geometry_since = None
            self.seq += 1
            cropped = monotonic()
            digest = sha256(memoryview(image)).digest()[:12]
            self.latest.publish(Frame(self.seq, stamp, monotonic(), image, digest,
                                      (received, validated, unpacked, decoded, cropped), len(raw)))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.latest.error = exc
            self.latest.event.set()

    def reject_geometry(self, received, reason):
        # Chromium can deliver a transient default-sized surface during a
        # fullscreen/compositor change. Never consume it or keep an old frame
        # available for input. Resume only on a newer calibrated observation.
        self.latest.frame = None
        self.latest.event.set()
        self.geometry_drops += 1
        if self.invalid_geometry_since is None:
            self.invalid_geometry_since = received
        elif received-self.invalid_geometry_since > 2.0:
            raise RuntimeError(reason)

    async def press(self, key):
        try:
            await asyncio.wait_for(self.page.keyboard.press(key), self.input_timeout)
        except asyncio.TimeoutError as exc:
            raise RuntimeError("Keyboard dispatch timed out") from exc

    async def click(self, point, still_valid=None):
        box = await self.canvas.bounding_box(timeout=30000)
        if box is None or not all(abs(box[k] - self.clip[k]) < .5 for k in ("x", "y", "width", "height")):
            raise RuntimeError("Canvas moved; input blocked")
        if still_valid is not None and not still_valid():
            return False
        try:
            await asyncio.wait_for(self.page.mouse.click(box["x"] + point["x"] * box["width"],
                box["y"] + point["y"] * box["height"]),self.input_timeout)
        except asyncio.TimeoutError as exc:
            raise RuntimeError("Mouse dispatch timed out") from exc

    async def close(self):
        if getattr(self, "cdp", None):
            with suppress(Exception):
                await asyncio.wait_for(self.cdp.send("Page.stopScreencast"), 2)
            for task in tuple(self.pending):
                task.cancel()
            if self.pending:
                await asyncio.gather(*tuple(self.pending), return_exceptions=True)
        try:
            if self.context:
                await asyncio.wait_for(self.context.close(),self.shutdown_timeout)
        finally:
            try:
                if self.browser:
                    await asyncio.wait_for(self.browser.close(),self.shutdown_timeout)
            finally:
                if self.playwright:
                    await asyncio.wait_for(self.playwright.stop(),self.shutdown_timeout)

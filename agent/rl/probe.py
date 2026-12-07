"""Bounded browser feasibility experiment; never produces training transitions."""

import asyncio
from collections import deque
import hashlib
import json
import math
from pathlib import Path
from time import monotonic, time_ns
from urllib.parse import urlsplit

import cv2
import numpy as np

from agent.capture import Frame


KEYS = ("ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown")


def chromium_options(args, timeout):
    headed = getattr(args, "headed", False)
    options = dict(headless=not headed, timeout=timeout)
    if args.browser_channel != "shell":
        options["channel"] = args.browser_channel
    elif headed:
        raise ValueError("The headless shell cannot launch a visible window")
    return options


def decode_frame(data, started, captured, number):
    if not data:
        raise RuntimeError("Browser returned an undecodable screenshot")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or not image.size:
        raise RuntimeError("Browser returned an undecodable screenshot")
    return Frame(image, started, captured, (captured - started) * 1000,
                 f"browser/{number}", "capture_start_bound")


def distribution(values):
    if not values:
        return None
    return dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)))


def validate_game_url(value):
    if not value.strip():
        raise ValueError("--game-url is empty; omit it to use the default or pass a full HTTP(S) URL")
    try:
        url = urlsplit(value)
        valid = url.scheme in ("http", "https") and bool(url.hostname)
    except ValueError:
        valid = False
    if not valid:
        raise ValueError("--game-url must be an absolute HTTP(S) URL")


def validate(args):
    validate_game_url(args.game_url)
    if any(type(value) is not int or not 1 <= value <= 8192 for value in args.viewport):
        raise ValueError("Viewport dimensions must be integers in [1, 8192]")
    for name in ("probe_seconds", "load_seconds"):
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 < value <= 120:
            raise ValueError(f"--{name.replace('_', '-')} must be in (0, 120]")
    for point in args.probe_click or []:
        if any(not math.isfinite(value) or not 0 <= value < 1 for value in point):
            raise ValueError("Probe click coordinates must be fractions in [0, 1)")
    if (args.probe_click or args.probe_actions) and not args.canvas_url:
        raise ValueError("Browser input requires --canvas-url identifying the inspected game iframe")


async def inspect_page(page):
    frames = []
    for frame in page.frames:
        info = await frame.evaluate("""() => ({
          visibility: document.visibilityState,
          canvases: [...document.querySelectorAll('canvas')].map(c => ({
            width: c.width, height: c.height,
            rect: c.getBoundingClientRect().toJSON()
          })),
          scripts: [...document.scripts].map(s => s.src).filter(Boolean)
        })""")
        # Strip queries containing host session identifiers from recorded URLs.
        info["url"] = frame.url.split("?")[0]
        frames.append(info)
    return frames


async def experiment(args, report, output):
    from playwright.async_api import async_playwright

    errors = deque(maxlen=50)
    requests = deque(maxlen=50)
    browser = None
    async with async_playwright() as playwright:
        try:
            browser = await playwright.chromium.launch(**chromium_options(args, 20000))
            report["browser_version"] = browser.version
            context = await browser.new_context(
                viewport=dict(zip(("width", "height"), args.viewport)),
                device_scale_factor=1,
            )
            page = await context.new_page()
            page.set_default_timeout(10000)
            page.on("console", lambda msg: errors.append(msg.text[:1000]) if msg.type == "error" else None)
            page.on("pageerror", lambda error: errors.append(str(error)[:1000]))
            page.on("requestfailed", lambda req: requests.append(dict(
                url=req.url.split("?")[0], failure=req.failure)))
            response = await page.goto(args.game_url, wait_until="domcontentloaded", timeout=60000)
            report["http_status"] = response.status if response else None
            await page.wait_for_timeout(args.load_seconds * 1000)
            report["title"] = await page.title()
            report["frames"] = await inspect_page(page)
            session = await browser.new_browser_cdp_session()
            gpu = (await session.send("SystemInfo.getInfo"))["gpu"]
            report["gpu"] = {key: gpu.get(key) for key in ("devices", "featureStatus", "auxAttributes")}
            renderer = gpu.get("auxAttributes", {}).get("glRenderer", "")
            report["renderer"] = renderer
            renderer_name = renderer.lower()
            software = any(name in renderer_name for name in ("swiftshader", "llvmpipe", "softpipe"))
            hardware = "metal renderer:" in renderer_name
            report["software_renderer"] = True if software else False if hardware else None
            canvas = None
            if args.canvas_url:
                matches = [frame for frame in page.frames if args.canvas_url in frame.url]
                if len(matches) != 1:
                    raise RuntimeError("--canvas-url must identify exactly one game iframe")
                canvas = matches[0].locator("canvas")
                if await canvas.count() != 1:
                    raise RuntimeError("Expected exactly one canvas in the inspected game iframe")
            await page.screenshot(path=str(output / "initial.png"), animations="allow")
            for x, y in args.probe_click or []:
                box = await canvas.bounding_box()
                if box is None:
                    raise RuntimeError("Game canvas is not visible")
                await canvas.click(position=dict(x=x * box["width"], y=y * box["height"]))
                await page.wait_for_timeout(1000)
            if args.probe_actions:
                # Focus is local to this page. Never use OS keyboard/mouse APIs.
                await canvas.focus()
                for key in KEYS:
                    issued = monotonic()
                    await page.keyboard.press(key, delay=40)
                    completed = monotonic()
                    report["inputs"].append(dict(key=key, issued_at=issued, completed_at=completed,
                                                 visible_movement_verified=False))
                    await page.wait_for_timeout(150)
                    await page.screenshot(path=str(output / f"{key}.png"), animations="allow")
            target = canvas if args.capture_method == "canvas" else page
            if target is None:
                raise ValueError("Canvas capture requires --canvas-url")
            cdp = (await context.new_cdp_session(page)
                   if args.capture_method in {"cdp", "cdp-jpeg"} else None)
            capture_ms, decode_ms, fingerprints = [], [], []
            began = monotonic()
            deadline = began + args.probe_seconds
            previous = None
            changed = 0
            while not capture_ms or monotonic() < deadline:
                started = monotonic()
                if cdp is not None:
                    import base64
                    options = dict(format="png", captureBeyondViewport=False)
                    if args.capture_method == "cdp-jpeg":
                        options.update(format="jpeg", quality=95)
                    result = await cdp.send("Page.captureScreenshot", options)
                    data = base64.b64decode(result["data"])
                else:
                    data = await target.screenshot(type="png", animations="allow")
                captured = monotonic()
                frame = decode_frame(data, started, captured, len(capture_ms))
                decoded = monotonic()
                digest = hashlib.sha256(frame.image.tobytes()).hexdigest()
                changed += previous is not None and digest != previous
                previous = digest
                fingerprints.append(digest)
                capture_ms.append(frame.capture_ms)
                decode_ms.append((decoded - captured) * 1000)
            elapsed = monotonic() - began
            report["capture"] = dict(
                method=args.capture_method, frames=len(capture_ms), elapsed_seconds=elapsed,
                capture_fps=len(capture_ms) / elapsed, changed_frame_intervals=changed,
                changed_frame_intervals_per_second=changed / elapsed,
                repeated_intervals=max(0, len(capture_ms) - 1 - changed),
                unique_pixel_hashes=len(set(fingerprints)),
                capture_ms=distribution(capture_ms), decode_ms=distribution(decode_ms),
                image_shape=list(frame.image.shape),
                caveat="Pixel changes can be menu animation or ads; these are not verified gameplay FPS.",
            )
            await page.screenshot(path=str(output / "final.png"), animations="allow")
            report["status"] = "captured"
        finally:
            report["console_errors"] = list(errors)
            report["failed_requests"] = list(requests)
            if browser is not None:
                try:
                    await asyncio.wait_for(browser.close(), timeout=10)
                except Exception as error:
                    report["cleanup_error"] = str(error)


def probe(args):
    """Save partial evidence even on timeout, interruption or browser failure."""
    validate(args)
    output = args.output or Path("models/evaluation") / f"headless_probe_{time_ns()}"
    output.mkdir(parents=True, exist_ok=False)
    report = dict(status="failed", game_url=args.game_url, browser_channel=args.browser_channel,
                  headed=getattr(args, "headed", False),
                  viewport=args.viewport, inputs=[], gameplay_verified=False,
                  controls_verified=False, reset_verified=False, isolation_verified=False)

    async def bounded():
        async with asyncio.timeout(100 + args.load_seconds + args.probe_seconds):
            await experiment(args, report, output)

    try:
        asyncio.run(bounded())
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (output / "probe.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(f"Headless feasibility evidence: {output}. Gameplay/reset/isolation require verification.", flush=True)
    return report

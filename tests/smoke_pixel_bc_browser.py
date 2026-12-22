"""Offline browser integration test; no external page or imitation of a game."""
import argparse
import asyncio
import json
from pathlib import Path
from statistics import median
from time import monotonic
from types import SimpleNamespace
from urllib.parse import quote

from playwright.async_api import async_playwright
from pixel_bc.browser import Browser


async def smoke(executable):
    options = {"headless": True,
               "args": ["--disable-background-networking", "--disable-sync", "--no-first-run"]}
    if executable:
        options["executable_path"] = executable
    else:
        options["channel"] = "chromium"
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(**options)
        context = await browser.new_context(viewport={"width": 1428, "height": 886},
                                            service_workers="block", device_scale_factor=1)
        # All routed network requests are denied. The fixture is local data HTML.
        await context.route("**/*", lambda route: route.abort())
        page = await context.new_page()
        a = SimpleNamespace(viewport=(1428, 886), canvas_url="about:srcdoc")
        transport = Browser(a, {"region": {"left": 0, "top": 0, "width": 1428, "height": 822}})
        transport.context, transport.page = context, page
        keys = []
        fixture = """<style>body{margin:0}canvas{display:block}</style>
        <canvas width=1428 height=822 tabindex=0></canvas>
        <script>
        const c=document.querySelector('canvas'), ctx=c.getContext('2d');
        let i=0;
        function frame(){ctx.fillStyle='hsl('+i++%360+',100%,50%)';
        ctx.fillRect(0,0,c.width,c.height);requestAnimationFrame(frame)}frame();
        </script>"""
        html = '<body style="margin:0"><iframe width="1428" height="822" style="border:0" srcdoc="' + fixture.replace('"','&quot;') + '"></iframe></body>'
        try:
            await transport.install_key_listener(lambda t, k: keys.append((t,k)))
            await page.goto("data:text/html,"+quote(html))
            canvas = page.frame_locator("iframe").locator("canvas")
            await canvas.click()
            transport.canvas = canvas
            await transport.start_stream()
            seq, ages, dispatches = 0, [], []
            for i in range(30):
                frame = await transport.latest.get(seq, timeout=5)
                seq = frame.seq
                assert frame.image.shape == (822,1428,3)
                assert frame.stamp <= monotonic() + .05
                ages.append((monotonic()-frame.stamp)*1000)
                if i in (5, 10, 15, 20):
                    key = ["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"][i//5-1]
                    t0 = monotonic()
                    await transport.press(key)
                    dispatches.append((monotonic()-t0)*1000)
            assert [k for _, k in keys] == ["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"], keys
            print(json.dumps({"frames": len(ages), "median_age_ms": median(ages),
                              "p95_age_ms": sorted(ages)[round(.95*(len(ages)-1))],
                              "median_dispatch_ms": median(dispatches),
                              "trusted_keys": [k for _,k in keys],
                              "note": "Local synthetic animation, not game performance"},indent=2))
        finally:
            await transport.close()
            await browser.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--executable")
    asyncio.run(smoke(p.parse_args().executable))

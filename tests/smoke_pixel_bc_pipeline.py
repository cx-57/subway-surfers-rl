"""Real Chromium + production record/train/play loop, using a network-denied
synthetic UI fixture. No game content, expert data, or gameplay claim."""
import argparse
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

from pixel_bc.__main__ import run
from pixel_bc.browser import Browser
from pixel_bc.train import train

ROOT_URL = "https://bc-fixture.invalid/"
WIDTH, HEIGHT = 512, 288
MARKERS = {
    "start_ui": (20, 20),
    "gameplay_ui": (104, 20),
    "game_over": (188, 20),
    "restart_ui": (272, 20),
    "restart_continue_ui": (356, 20),
    "terminal_0": (440, 20),
}


def make_config(root):
    config = {"region": {"left": 0, "top": 0, "width": WIDTH, "height": HEIGHT},
              "reset_commands": [{"type": "click", "x": .5, "y": .5}],
              "revive_dismiss": {"x": .5, "y": .5}}
    for name, (x, y) in MARKERS.items():
        # Each marker contains a checker pattern; absent markers have a flat dark ROI.
        image = np.tile(np.repeat(np.array([32, 224], np.uint8), 8), 3)
        image = np.tile(image, (32, 1))
        path = root/f"{name}.png"
        cv2.imwrite(str(path), image)
        spec = {"template": path.name,
                "roi": [x/WIDTH,y/HEIGHT,(x+48)/WIDTH,(y+32)/HEIGHT],
                "threshold": .97}
        if name == "terminal_0":
            config["terminal_alternatives"] = [{**spec, "await_continue": True}]
        else:
            config[name] = spec
    config["restart_ui"]["click"] = {"x": .5, "y": .5}
    path = root/"fixture.json"
    path.write_text(json.dumps(config))
    return path


def fixture(mode, slow=False, stall_record=False):
    marker_json = json.dumps(MARKERS)
    start = "gameplay_ui" if mode == "record" else "start_ui"
    # Generic moving-color fixture with state markers, no game or game assets.
    return f"""<!doctype html><style>body{{margin:0}}canvas{{display:block}}</style>
    <canvas width="{WIDTH}" height="{HEIGHT}" tabindex="0"></canvas><script>
    const c=document.querySelector('canvas'), ctx=c.getContext('2d'),
    markers={marker_json}; let state='{start}', time=performance.now(), i=0;
    function transition(next){{state=next; time=performance.now()}}
    c.onclick=()=>{{if(state==='start_ui'||state==='restart_ui')transition('gameplay_ui')}};
    window.addEventListener('keydown',e=>{{if(e.code==='Space'&&state==='restart_continue_ui')transition('restart_ui')}});
    function tick(){{
      const age=performance.now()-time;
      if('{mode}'==='play'&&state==='gameplay_ui'&&age>1600)transition('terminal_0');
      else if(state==='terminal_0'&&age>300)transition('restart_continue_ui');
      ctx.fillStyle='#101010';ctx.fillRect(0,0,c.width,c.height);
      ctx.fillStyle='hsl('+(i++%360)+',100%,50%)';ctx.fillRect(0,80,c.width,c.height-80);
      const [x,y]=markers[state];
      for(let a=0;a<6;a++){{ctx.fillStyle=a%2?'#e0e0e0':'#202020';ctx.fillRect(x+a*8,y,8,32)}}
      {"setTimeout(tick, 500)" if slow else "age>1800 ? setTimeout(tick, 500) : requestAnimationFrame(tick)" if stall_record else "requestAnimationFrame(tick)"};
    }} tick();</script>"""


class FixtureBrowser(Browser):
    async def configure_context(self):
        # Fulfill ONLY the fabricated test documents. Every other request denied,
        # so no real external host can be contacted by this integration test.
        async def route(r):
            if r.request.url == ROOT_URL:
                await r.fulfill(status=200, content_type="text/html", body=f'<body style="margin:0"><iframe style="border:0;display:block" width="{WIDTH}" height="{HEIGHT}" src="{ROOT_URL}fixture"></iframe></body>')
            elif r.request.url == ROOT_URL+"fixture":
                await r.fulfill(status=200, content_type="text/html", body=fixture(self.args.mode,getattr(self.args,"slow",False),getattr(self.args,"stall_record",False)))
            else:
                await r.abort()
        await self.context.route("**/*", route)

    async def open(self, on_key=None):
        await super().open(on_key)
        if self.args.mode == "record":
            if self.args.profile:
                frame = next(f for f in self.page.frames if self.args.canvas_url in f.url)
                previous = await frame.evaluate("localStorage.getItem('bc_fixture_profile')")
                assert previous == self.args.expected_profile, (previous,self.args.expected_profile)
                await frame.evaluate("localStorage.setItem('bc_fixture_profile', 'persisted')")
            # Produce explicitly synthetic test inputs via the same trusted
            # browser event path as a person. Never ship these as expert data.
            await self.click({"x": .5, "y": .5})
            async def taps():
                # Give the compositor time to settle; multiple examples/class
                # keep a legitimate dropped frame from making the fixture flaky.
                await asyncio.sleep(.5)
                for key in ("ArrowLeft","ArrowRight","ArrowUp","ArrowDown")*2:
                    await asyncio.sleep(.35)
                    await self.press(key)
            self.taps = asyncio.create_task(taps())
        elif self.args.mode == "probe" and getattr(self.args,"simulate_probe_input",False):
            await self.click({"x":.5,"y":.5})
            async def probe_taps():
                await asyncio.sleep(.6)
                await self.press("ArrowLeft")
                await asyncio.sleep(.6)
                await self.press("ArrowUp")
            self.taps = asyncio.create_task(probe_taps())

    async def close(self):
        if hasattr(self, "taps"):
            await self.taps
        await super().close()


async def smoke(executable):
    with TemporaryDirectory() as directory:
        root=Path(directory)
        config=make_config(root)
        args=dict(config=config, headed=False, manual_start=False, executable=executable,
                  proxy=None, viewport=(WIDTH,HEIGHT+(64 if HEIGHT==822 else 32)), storage_state=None, profile=None,
                  canvas_url="/fixture", game_url=ROOT_URL, fullscreen_button="",
                  seed=42, device="cpu", hz=15., lead=.1, episodes=2, greedy=False,
                  min_fps=8., model=None)
        async def call(mode,path,seconds,**overrides):
            a=SimpleNamespace(**{**args,"mode":mode,"output":path,"seconds":seconds,**overrides})
            await run(a,browser_factory=FixtureBrowser)
            result=json.loads((path/"summary.json").read_text())
            assert result["status"]=="finished",result
            return result

        probe=await call("probe",root/"probe",2.)
        assert probe["distinct_fresh_fps"]>=8
        # A healthy-looking but slow stream must not report preflight success.
        slow_args=SimpleNamespace(**{**args,"mode":"probe","output":root/"slow",
                                     "seconds":2.5,"slow":True})
        try:
            await run(slow_args,browser_factory=FixtureBrowser)
        except SystemExit as exc:
            assert exc.code==1
        else:
            raise AssertionError("Slow capture incorrectly passed")
        slow_result=json.loads((root/"slow"/"summary.json").read_text())
        assert slow_result["status"]=="failed" and "Capture too slow" in slow_result["error"],slow_result
        # Menu animation alone cannot satisfy the live workflow's stricter gate.
        menu_args=SimpleNamespace(**{**args,"mode":"probe","output":root/"menu_only",
                                     "seconds":2.,"require_gameplay":True,"min_fps":12.})
        try:
            await run(menu_args,browser_factory=FixtureBrowser)
        except SystemExit as exc:
            assert exc.code==1
        else:
            raise AssertionError("Menu-only capture incorrectly passed gameplay preflight")
        assert not json.loads((root/"menu_only"/"summary.json").read_text())["gameplay_probe"]["passed"]
        gameplay=await call("probe",root/"active_probe",6.5,require_gameplay=True,
                            simulate_probe_input=True,min_fps=12.)
        assert gameplay["gameplay_probe"]["passed"],gameplay
        # Preflight does not guarantee later recording quality. A session that
        # begins healthy and then stalls must be excluded even with some labels.
        stall_args=SimpleNamespace(**{**args,"mode":"record","output":root/"stalled_record",
                 "seconds":5.5,"manual_start":True,"stall_record":True})
        try:
            await run(stall_args,browser_factory=FixtureBrowser)
        except SystemExit as exc:
            assert exc.code==1
        else:
            raise AssertionError("Mid-record capture stall incorrectly accepted")
        stalled=json.loads((root/"stalled_record"/"summary.json").read_text())
        assert stalled["demonstration"]["mapped"]>0,stalled
        assert not stalled["recording_quality"]["passed"],stalled
        from pixel_bc.dataset import read_sessions
        assert not read_sessions([root/"stalled_record"])
        data=root/"data"
        for name in ("a","b"):
            r=await call("record",data/name,4.5,manual_start=True,profile=root/"profile",
                         expected_profile=None if name=="a" else "persisted")
            if not all(n>0 for n in r["demonstration"]["class_counts"]):
                with np.load(data/name/"demo.npz",allow_pickle=False) as d:
                    ts=d["stamps"]; origin=ts[0]
                    print("ALIGNMENT DIAGNOSTIC", {"stamps":(ts-origin).round(3).tolist(),
                          "events":[(round(float(t)-origin,3),k) for t,k in d["events"]],
                          "labels":d["labels"].tolist(),"episodes":d["episodes"].tolist()})
                raise AssertionError(r)
        train(SimpleNamespace(data=data,output=root/"trained",seed=42,lead=None,
                              minimum_per_class=1,device="cpu",batch=16,epochs=2,balance=True))
        result=await call("play",root/"play",12.,model=root/"trained"/"policy.pt")
        assert len(result["completed_episode_observed_seconds"])==2,result
        assert result["verified_keys"]>0,result
        print("PIPELINE PASS:", json.dumps({"probe_fps":probe["distinct_fresh_fps"],
              "active_probe_fps":gameplay["gameplay_probe"]["distinct_fresh_fps"],
              "recorded":2,"completed":len(result["completed_episode_observed_seconds"]),
              "verified_keys":result["verified_keys"],"inference_ms":result["inference_ms"],
              "note":"synthetic fixture only; not gameplay skill"}))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--executable")
    p.add_argument("--full-resolution",action="store_true")
    args=p.parse_args()
    if args.full_resolution:
        WIDTH, HEIGHT=1428,822
    asyncio.run(smoke(args.executable))

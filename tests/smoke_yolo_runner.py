"""Real compositor + controller + verified input/restarts using abstract cues.

A stub detector maps fabricated colored rectangles into known boxes. It does not
claim to test YOLO accuracy or game survival; run runner.check/replay separately.
No external page requests are allowed.
"""
import argparse
import asyncio
from pathlib import Path
import json
from time import monotonic
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import cv2
import numpy as np

from runner.__main__ import run
from runner.policy import Box
from runner.browser import Browser

W,H=1428,822
URL="https://yolo-fixture.invalid/"
MARKERS={"start_ui":20,"gameplay_ui":250,"game_over":480,"restart_ui":710}


def config(root):
    c={"region":{"left":0,"top":0,"width":W,"height":H},
       "reset_commands":[{"type":"click","x":.5,"y":.5}],"revive_dismiss":{"x":.5,"y":.5}}
    pattern=np.tile(np.repeat(np.array([32,224],np.uint8),8),3)
    for name,x in MARKERS.items():
        image=np.tile(pattern,(32,1))
        path=root/f"{name}.png"
        cv2.imwrite(str(path),image)
        c[name]={"template":path.name,"roi":[x/W,20/H,(x+48)/W,52/H],"threshold":.97}
    c["restart_ui"]["click"]={"x":.5,"y":.5}
    path=root/"fixture.json"
    path.write_text(json.dumps(c))
    return path


def fixture(slow):
    return f"""<!doctype html><style>body{{margin:0}}canvas{{display:block}}</style>
    <canvas width="{W}" height="{H}" tabindex="0"></canvas><script>
    const c=document.querySelector('canvas'),ctx=c.getContext('2d');
    const markers={json.dumps(MARKERS)}, wanted=['ArrowRight','ArrowLeft','ArrowUp','ArrowDown'];
    let state='start_ui', round=0, t=performance.now(), answered=false, i=0;
    function setState(s){{state=s;t=performance.now()}}
    c.onclick=()=>{{if(state==='start_ui'||state==='restart_ui'){{answered=false;setState('gameplay_ui')}}}};
    window.keys=[];
    for(const kind of ['keydown','keyup'])window.addEventListener(kind,e=>{{
      if(e.key.startsWith('Arrow'))window.keys.push([kind,e.key,e.isTrusted,e.repeat,e.keyCode]);
    }});
    window.addEventListener('keydown',e=>{{
      if(state==='gameplay_ui'&&e.key===wanted[round%4])answered=true;
    }});
    function tick(){{
      const age=performance.now()-t;
      if(state==='gameplay_ui'&&age>(answered?1500:720))setState('fade');
      else if(state==='fade'&&age>420)setState('game_over');
      else if(state==='game_over'&&age>230){{round++;setState('restart_ui')}}
      ctx.fillStyle='#101010';ctx.fillRect(0,0,c.width,c.height);
      ctx.fillStyle='hsl('+(i++%360)+',100%,50%)';ctx.fillRect(0,540,c.width,250);
      const x=markers[state]??-100;
      for(let a=0;a<6;a++){{ctx.fillStyle=a%2?'#e0e0e0':'#202020';ctx.fillRect(x+a*8,20,8,32)}}
      if(state==='gameplay_ui'){{
        ctx.fillStyle=['#fa1414','#14fa14','#1414fa','#fafa14'][round%4];
        if(answered)ctx.fillStyle='#808080';
        ctx.fillRect(400,300,100,80);
      }}
      {"setTimeout(tick,340)" if slow else "requestAnimationFrame(tick)"};
    }}tick();</script>"""


class FixtureBrowser(Browser):
    async def close(self):
        try:
            if self.page:
                for frame in self.page.frames:
                    if frame.url == URL+"fixture":
                        self.args.keys=await frame.evaluate("window.keys")
        finally:
            await super().close()

    async def configure_context(self):
        async def route(r):
            if r.request.url==URL:
                await r.fulfill(status=200,content_type="text/html",body=f'<body style="margin:0"><iframe style="border:0;display:block" width="{W}" height="{H}" src="{URL}fixture"></iframe></body>')
            elif r.request.url==URL+"fixture":
                await r.fulfill(status=200,content_type="text/html",body=fixture(getattr(self.args,"slow",False)))
            else:
                await r.abort()
        await self.context.route("**/*",route)


def box(kind,x=.50,y=.68,width=.13):
    return Box(kind,.95,(x-width/2,y-.2,x+width/2,y))


class FixtureVision:
    device="fixture"
    imgsz=512
    def __init__(self,*_): pass
    def close(self): pass
    def infer(self,image):
        self.box_start=monotonic()
        self.box_unpack_ms=0.
        b,g,r=image[340,450].astype(int)
        player=Box("player",.95,(.483,.65,.523,.82))
        if r>180 and g<100 and b<100:
            return player,[box("blocking_train"),box("blocking_train",.33)]
        if g>180 and r<100 and b<100:
            return player,[box("blocking_train"),box("blocking_train",.67)]
        if b>180 and r<100 and g<100:
            return player,[box("ground_barrier"),box("blocking_train",.33),box("blocking_train",.67)]
        if r>180 and g>180 and b<100:
            return player,[box("overhead_barrier"),box("blocking_train",.33),box("blocking_train",.67)]
        return player,[]


async def smoke(executable, dqn=False):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        cfg=config(root)
        base=dict(config=cfg,viewport=(W,H+64),headed=False,manual_start=False,executable=executable,
                  proxy=None,storage_state=None,profile=None,game_url=URL,canvas_url="/fixture",
                  fullscreen_button="",device="cpu",imgsz=512,hz=15,min_hz=8,episodes=4,seconds=18)
        async def trial(policy,**kw):
            args=SimpleNamespace(**{**base,"policy":policy,"output":root/(policy+str(len(list(root.iterdir())))),**kw})
            code=await run(args,browser_factory=FixtureBrowser,vision_factory=FixtureVision)
            report=json.loads((args.output/"summary.json").read_text())
            if report["quality"]["issued_actions"]:
                from runner.browser import CODES
                keys=args.keys
                assert len(keys)==2*report["quality"]["issued_actions"],keys
                for down,up in zip(keys[::2],keys[1::2]):
                    assert down==["keydown",down[1],True,False,CODES[down[1]]],down
                    assert up==["keyup",*down[1:]],up
            return code,report
        code,b=await trial("noop")
        assert code==0 and b["confirmed_fades"]==4,b
        code,r=await trial("reactive")
        assert code==0 and r["confirmed_fades"]==4,r
        assert r["median_completed_seconds"]>b["median_completed_seconds"]+.3,(r,b)
        assert all(r["counts"].get(a,0)>=1 for a in ("left","right","jump","roll")),r
        assert r["quality"]["verified_actions"]==r["quality"]["issued_actions"],r
        assert len(r["completed_episode_observed_seconds"])==4,r
        if dqn:
            # Exercise the live adapter with actual gradient updates and a
            # disposable checkpoint. Never mix fixture data with real runs.
            code,t=await trial("train-dqn",episodes=12,seconds=40,model=None,replay=None,seed=7)
            assert code==0 and t["dqn"]["updates"]>0 and t["dqn"]["terminal_transitions"]>0,t
            assert t["box_to_dqn_ms"]["n"]==t["dqn_policy_ms"]["n"]>0,t
            assert t["box_to_dqn_ms"]["p95"]>=0,t
            timing=t["latency"]
            assert timing["matched"]==t["quality"]["verified_actions"]>0,timing
            assert timing["ms"]["optimizer"]["n"]==t["dqn"]["updates"],timing
            for name in ("jpeg","frame_to_keydown","press_round_trip","tracking","encoding","q_network"):
                assert timing["ms"][name]["n"]>0,timing
            # Replay the learned policy unmodified, even if it learned only
            # noop. In that case the runner must report a missed target.
            code,learned=await trial("dqn",episodes=1,model=Path(t["model"]),replay=None,seed=0)
            assert learned["quality"]["passed"] and learned["dqn"]["updates"]==0,learned
            assert learned["dqn"]["steps"]==t["dqn"]["steps"],learned
            assert len(learned["completed_episode_observed_seconds"])==1,learned
            if learned["quality"]["verified_actions"]:
                assert code==0 and learned["status"]=="finished",learned
            else:
                assert code==2 and learned["status"]=="target_not_met",learned
            from runner.dqn import DQNController
            import torch
            policy=DQNController(False,Path(t["model"]))
            # Force a known key through the evaluation transport independently
            # of which action the brief fixture training happened to favor.
            with torch.no_grad():
                head=policy.model.q_net.q_net[-1]
                head.weight.zero_()
                head.bias.zero_()
                head.bias[2]=1.
            fixed=root/"forced"
            fixed.mkdir()
            from agent.rl.learning import save_model
            save_model(policy.model,fixed/"dqn",include_replay=False)
            code,e=await trial("dqn",episodes=1,model=fixed/"dqn.zip",replay=None,seed=0)
            assert code==0 and e["counts"]["right"]>0 and e["quality"]["verified_actions"]>0,e
            assert e["dqn"]["updates"]==0,e
        code,s=await trial("reactive",slow=True,episodes=1,seconds=3.5)
        assert code==1 and not s["quality"]["passed"],s
        print("YOLO_CONTROL_SMOKE_PASS",json.dumps({"noop_median":b["median_completed_seconds"],
              "controller_median":r["median_completed_seconds"],"verified":r["quality"]["verified_actions"],
              "decision_hz":r["quality"]["decision_hz"],"rejected_stall":True,
              "note":"Abstract fixture only; not real game survival"}))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--executable")
    p.add_argument("--dqn",action="store_true")
    args=p.parse_args()
    asyncio.run(smoke(args.executable,args.dqn))

"""Live YOLO perception -> reactive or Double DQN control on the authorized game."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
from statistics import median
from time import monotonic

import cv2
import numpy as np

from .browser import Browser, effect_time
from pixel_bc.lifecycle import EpisodeClock, FrameSampler, menu_command, verified_dispatches
from .policy import Controller, KEYS
from .latency import Latency
from .rounds import RoundProbe, RunnerUI, Tutorial

ROOT = Path(__file__).resolve().parents[1]
MAX_AGE = .20


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--game-url", default="https://poki.com/en/g/subway-surfers")
    p.add_argument("--canvas-url", default=".gdn.poki.com/")
    p.add_argument("--config", type=Path, default=ROOT/"config/rl.headless.json")
    p.add_argument("--viewport", type=int, nargs=2, default=(1428,886))
    p.add_argument("--fullscreen-button", default="Fullscreen")
    p.add_argument("--headed", action="store_true")
    p.add_argument("--executable")
    p.add_argument("--proxy")
    session = p.add_mutually_exclusive_group()
    session.add_argument("--storage-state")
    session.add_argument("--profile", type=Path)
    session.add_argument("--ephemeral", action="store_true")
    p.add_argument("--device", choices=["auto","cpu","mps","cuda"], default="auto")
    p.add_argument("--imgsz", type=int, default=0, help="0: 640 accelerator, 512 CPU")
    p.add_argument("--policy", choices=["reactive","noop","observe","train-dqn","dqn"], default="reactive")
    p.add_argument("--model", type=Path, help="Trusted DQN zip with matching schema sidecar")
    p.add_argument("--replay", type=Path, help="Trusted prioritized replay for train-dqn")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--seconds", type=float, default=300)
    p.add_argument("--hz", type=float, default=15)
    p.add_argument("--min-hz", type=float, default=8)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--prepare-tutorial", action="store_true",
                   help="In baseline setup only, follow tutorial prompts then exit for a clean restart")
    p.add_argument("--manual-start", action="store_true")
    a = p.parse_args(argv)
    if a.prepare_tutorial and (a.policy!="noop" or a.manual_start or a.ephemeral or a.storage_state):
        p.error("Tutorial setup requires an automatic noop trial with a persistent profile")
    if a.policy=="dqn" and not a.model:
        p.error("--policy dqn requires --model")
    if a.model and a.policy not in ("dqn","train-dqn"):
        p.error("--model requires a DQN policy")
    if a.replay and (not a.model or a.policy!="train-dqn"):
        p.error("--replay requires --policy train-dqn and --model")
    if a.seed < 0:
        p.error("--seed must be nonnegative")
    if a.policy=="observe":
        a.manual_start = a.headed = True
    if a.manual_start and not a.headed:
        p.error("--manual-start requires --headed")
    if not a.profile and not a.storage_state and not a.ephemeral:
        a.profile = Path.home()/".subway-surfers-rl"/"pixel-bc-profile"
    if not (a.episodes>=1 and math.isfinite(a.seconds) and a.seconds>0
            and 1<=a.min_hz<=a.hz<=25 and (a.imgsz==0 or a.imgsz>=320 and a.imgsz%32==0)):
        p.error("Invalid run budget or resolution (imgsz must be a multiple of 32)")
    if not a.game_url.startswith("https://"):
        p.error("An authorized HTTPS game URL is required")
    return a


def stats(values):
    return {"n":len(values),"median":median(values) if values else None,
            "p95":sorted(values)[round((len(values)-1)*.95)] if values else None}


def quality(probe, now, ages, inference, verified, issued, events, minimum, action_ages=()):
    probe._end(now)
    duration = sum(max(0.,end-start) for start,end in probe.spans)
    hz = len(ages)/max(duration,.001)
    fresh_fraction = probe.fresh/max(probe.total,1)
    accurate = verified==issued and len(events)==issued
    fresh_decision_fraction=len(ages)/max(len(inference),1) if inference else 1.
    action_p95=stats(action_ages)["p95"]
    errors = []
    if hz<minimum:
        errors.append(f"usable decision rate {hz:.1f} Hz < {minimum:g} Hz")
    if fresh_fraction<.9:
        errors.append(f"fresh HUD fraction {fresh_fraction:.0%} < 90%")
    if fresh_decision_fraction<.9:
        errors.append(f"only {fresh_decision_fraction:.0%} decisions completed within 200 ms")
    if action_p95 is not None and action_p95>250:
        errors.append(f"p95 action completion age {action_p95:.0f} ms > 250 ms")
    if not accurate:
        errors.append(f"iframe received {len(events)} arrow events; matched {verified}/{issued}")
    return {"active_span_seconds":duration,"decision_hz":hz,"capture_fps":probe.distinct/max(duration,.001),
            "fresh_hud_fraction":fresh_fraction,"fresh_decision_fraction":fresh_decision_fraction,
            "p95_action_completion_age_ms":action_p95,"verified_actions":verified,"issued_actions":issued,
            "input_integrity":accurate,"passed":not errors,"errors":errors}


async def run(a, browser_factory=Browser, vision_factory=None):
    if vision_factory is None:
        from .vision import Vision
        vision_factory=Vision
    a.output.mkdir(parents=True,exist_ok=False)
    browser=vision=None
    worker=ThreadPoolExecutor(max_workers=1)
    loop=asyncio.get_running_loop()
    controller=Controller()
    dqn=None
    counts=Counter()
    ages, inference, capture, dispatch, action_ages=[],[],[],[],[]
    unpack, handoff, policy=[],[],[]
    events, sent=[],[]
    latency=Latency()
    def on_key(t,key):
        latency.callbacks.append(monotonic())
        events.append((t,key))
    clock=EpisodeClock()
    probe=RoundProbe(0.)
    tutorial_keys=[]
    sampler=FrameSampler(a.hz)
    status,error="running",None
    start=None
    seq=0
    last_menu=-100.
    last_menu_state=None
    was_active=False
    with (a.output/"frames.jsonl").open("w",buffering=1) as log:
        try:
            if a.policy in ("dqn","train-dqn"):
                from .dqn import DQNController
                dqn=DQNController(a.policy=="train-dqn",a.model,a.replay,a.seed)
                controller=dqn
            ui=RunnerUI(a.config)
            probe.grace=ui.config.get("terminal_grace_seconds", 8.)
            tutorial=Tutorial(ui.config,a.config) if a.policy!="observe" else None
            browser=browser_factory(a,ui.config)
            vision=await loop.run_in_executor(worker,vision_factory,ROOT,a.device,a.imgsz)
            region=ui.config["region"]
            blank=np.zeros((region["height"],region["width"],3),np.uint8)
            await loop.run_in_executor(worker,vision.infer,blank)
            print(f"Both YOLO models warmed on {vision.device} at {vision.imgsz}px.",flush=True)
            await browser.open(on_key)
            start=monotonic()
            deadline=start+a.seconds
            print("Canvas ready. "+("Play manually; suggestions only." if a.policy=="observe" else
                  "Autonomous: leave the keyboard alone."),flush=True)
            while monotonic()<deadline and len(clock.completed)<a.episodes:
                try:
                    f=await browser.latest.get(seq,timeout=min(3,max(.01,deadline-monotonic())))
                except asyncio.TimeoutError:
                    if monotonic()>=deadline:
                        break
                    counts["capture_timeout"]+=1
                    now=monotonic()
                    probe.frame("stale_capture",None,now,now)
                    clock.gap()
                    sampler.reset()
                    controller.reset()
                    was_active=False
                    continue
                seq=f.seq
                if f.stamp<start:
                    continue
                now=monotonic()
                latency.observe(f,now)
                capture.append((f.captured-f.stamp)*1000)
                if now-f.stamp>MAX_AGE:
                    counts["stale_capture"]+=1
                    probe.frame("stale_capture",f.digest,f.stamp,now)
                    clock.gap()
                    controller.reset()
                    sampler.reset()
                    was_active=False
                    continue
                state,scores=ui.classify(f.image)
                classified=monotonic()
                counts[state]+=1
                if (state=="gameplay_ui" and tutorial and not clock.completed
                        and tutorial.match(f.image) in KEYS):
                    if not getattr(a,"prepare_tutorial",False) or events:
                        raise RuntimeError("Tutorial detected. Finish it in --policy observe before collecting data.")
                    print("First-run tutorial detected. Excluding this session from evaluation.",flush=True)
                    tutorial_keys=await tutorial.complete(browser,ui,f,events)
                    break
                terminal_stamp=probe.frame(state,f.digest,f.stamp,now)
                ended=clock.update(state,f.stamp)
                row={"seq":seq,"timestamp":f.stamp,"state":state,"scores":scores,"capture_ms":capture[-1]}
                if state!="gameplay_ui":
                    if dqn and ended:
                        matched=verified_dispatches(sent,events)
                        train_start=monotonic()
                        await loop.run_in_executor(worker,dqn.end_round,terminal_stamp,
                                                   matched==len(sent)==len(events))
                        latency.training.append((monotonic()-train_start)*1000)
                        if dqn.training:
                            print("DQN",dqn.report(),flush=True)
                    elif dqn and state=="start_ui":
                        dqn.interrupt()
                    elif dqn and state=="unknown":
                        # A fade may precede the terminal. Never connect two
                        # gameplay observations across an unknown screen.
                        dqn.uncertain=True
                    elif was_active:
                        controller.reset()
                    if was_active:
                        sampler.reset()
                        was_active=False
                    if ended:
                        row["terminal_stamp"]=terminal_stamp
                        number=len(clock.completed)
                        cv2.imwrite(str(a.output/f"end-{number:02}.jpg"),f.image)
                        print(f"Round {number}: {clock.completed[-1]:.2f}s observed",flush=True)
                    if not a.manual_start and len(clock.completed)<a.episodes and (state!=last_menu_state or now-last_menu>1):
                        cmd=menu_command(state,ui.config)
                        latest=browser.latest.frame
                        if cmd and latest and monotonic()-latest.stamp<=MAX_AGE and ui.classify(latest.image)[0]==state:
                            if cmd["type"]=="click":
                                def same_menu():
                                    current=browser.latest.frame
                                    return (current is not None and ui.classify(current.image)[0]==state
                                            and monotonic()-current.stamp<=MAX_AGE)
                                if await browser.click(cmd,same_menu) is False:
                                    counts["menu_changed_during_lookup"]+=1
                                    log.write(json.dumps(row)+"\n")
                                    continue
                            else:
                                await browser.press(cmd["key"])
                            last_menu,last_menu_state=monotonic(),state
                            row["menu"]=cmd
                    log.write(json.dumps(row)+"\n")
                    continue
                last_menu_state=None
                was_active=True
                if dqn and dqn.waiting(f.stamp):
                    counts["pre_action_frame"]+=1
                    continue
                if not sampler.accept(f.stamp,f.digest):
                    counts["sampler_skipped"]+=1
                    continue
                tick=monotonic()
                player,boxes=await loop.run_in_executor(worker,vision.infer,f.image)
                ready=monotonic()
                times=latency.sample(f,now,classified,tick)
                latency.detected(times,tick,vision,ready)
                inference.append((ready-tick)*1000)
                if hasattr(vision, "box_unpack_ms"):
                    unpack.append(vision.box_unpack_ms)
                    row["box_unpack_ms"]=unpack[-1]
                latest=browser.latest.frame
                if (dqn and latest and latest.seq>seq and ready-f.stamp<=MAX_AGE
                        and ui.classify(latest.image)[0]!="gameplay_ui"):
                    # A crash during inference must not turn the previous
                    # pending action into a rewarded non-terminal transition.
                    counts["hud_changed_during_inference"]+=1
                    row.update(veto="HUD changed", inference_ms=inference[-1])
                    log.write(json.dumps(row)+"\n")
                    continue
                begin=monotonic()
                decision=controller.decide(f.stamp,begin,player,boxes)
                decided=monotonic()
                latency.decision(times,ready,begin,dqn,decided)
                age=decided-f.stamp
                if dqn and dqn.input_ready is not None:
                    if hasattr(vision, "box_start"):
                        handoff.append((dqn.input_ready-vision.box_start)*1000)
                        row["box_to_dqn_ms"]=handoff[-1]
                    policy.append((decided-dqn.input_ready)*1000)
                    row["dqn_policy_ms"]=policy[-1]
                if age<=MAX_AGE:
                    ages.append(age*1000)
                else:
                    counts["stale_decision"]+=1
                counts["player_detected"]+=player is not None
                counts["lane_known"]+=decision.lane is not None
                counts["decisions"]+=1
                action=decision.action if dqn or a.policy=="reactive" else "noop"
                completed=f.stamp
                if action!="noop":
                    latest=browser.latest.frame
                    # A newer menu/crash frame always vetoes a decision. A stale
                    # detector result cannot be rescued by a fresher unrelated frame.
                    if (monotonic()-f.stamp>MAX_AGE or not latest
                            or monotonic()-latest.stamp>MAX_AGE
                            or ui.classify(latest.image)[0]!="gameplay_ui"
                            or monotonic()-f.stamp>MAX_AGE):
                        action="noop"
                        counts["vetoed_action"]+=1
                    else:
                        key=KEYS[action]
                        before=len(events)
                        issued=monotonic()
                        await browser.tap(key)
                        done=monotonic()
                        latency.pressed(times,decided,issued,done)
                        sent.append((issued,done,key))
                        dispatch.append((done-issued)*1000)
                        action_ages.append((done-f.stamp)*1000)
                        completed=effect_time(key,f.stamp,issued,done,events,before)
                        row["effect_timestamp"]=completed
                        if not dqn:
                            controller.issued(decision,done)
                if dqn:
                    if age>MAX_AGE:
                        dqn.reset()
                    else:
                        dqn.applied(action,completed)
                counts[action]+=1
                log_start=monotonic()
                row.update(action=action,decision=asdict(decision),
                           player=asdict(player) if player else None,obstacles=[asdict(b) for b in boxes],
                           inference_ms=inference[-1],decision_age_ms=age*1000)
                log.write(json.dumps(row)+"\n")
                times["log_write"]=(monotonic()-log_start)*1000
            status="tutorial_completed" if tutorial_keys else "finished"
        except (Exception,asyncio.CancelledError) as exc:
            status,error="failed",f"{type(exc).__name__}: {exc}"
            if browser and browser.page:
                try:
                    await browser.page.screenshot(path=str(a.output/"failure.png"),timeout=2500)
                except Exception:
                    pass
        finally:
            stopped=monotonic()
            if browser:
                try:
                    # Preserve the latest calibrated observation even for a
                    # quality-gate failure or an unrecognized restart screen.
                    if browser.latest.frame is not None:
                        if not cv2.imwrite(str(a.output/"last.jpg"),browser.latest.frame.image):
                            counts["snapshot_error"]+=1
                except Exception:
                    counts["snapshot_error"]+=1
                try:
                    await browser.close()
                except Exception as exc:
                    status,error="failed",error or f"Browser shutdown: {exc}"
            if vision:
                try:
                    await loop.run_in_executor(worker,vision.close)
                except Exception as exc:
                    status,error="failed",error or f"Detector shutdown: {exc}"
            worker.shutdown(wait=True)
            verified=verified_dispatches(sent,events)
            check=quality(probe,stopped,ages,inference,verified,len(sent),events if a.policy!="observe" else [],a.min_hz,action_ages)
            if status=="finished" and not check["passed"]:
                status,error="failed","Quality gate: "+"; ".join(check["errors"])
            if status=="finished" and a.policy in ("reactive","dqn","train-dqn") and not verified:
                status,error="target_not_met","No verified non-noop gameplay input"
            if status=="finished" and a.policy!="observe" and len(clock.completed)<a.episodes:
                status,error="incomplete","Round/time budget ended; partial rounds are not deaths"
            summary={"status":status,"error":error,"policy":a.policy,"device":getattr(vision,"device",None),
                     "imgsz":getattr(vision,"imgsz",None),"counts":dict(counts),
                     "completed_episode_observed_seconds":clock.completed,
                     "median_completed_seconds":median(clock.completed) if clock.completed else None,
                     "partial_observed_seconds":clock.observed,"interrupted_seconds":clock.interrupted,
                     "episode_target":a.episodes,"quality":check,"capture_ms":stats(capture),
                     "inference_ms":stats(inference),"decision_age_ms":stats(ages),"dispatch_ms":stats(dispatch),
                     "action_completion_age_ms":stats(action_ages),"overwrites":browser.latest.dropped if browser else 0,
                     "geometry_drops":getattr(browser,"geometry_drops",0)}
            summary["latency"]=latency.finish(a.output,sent,events,dqn.training_ms if dqn else {})
            summary["box_unpack_ms"]=stats(unpack)
            if dqn:
                summary["box_to_dqn_ms"]=stats(handoff)
                summary["dqn_policy_ms"]=stats(policy)
            summary["confirmed_fades"]=probe.confirmed_fades
            if tutorial_keys:
                summary={"status":status,"error":error,"policy":"tutorial","verified_keys":tutorial_keys}
            if dqn:
                summary["dqn"]=dqn.report()
                if dqn.training and status=="finished":
                    try:
                        dqn.publish(a.output)
                        summary["model"]=str(a.output/"dqn.zip")
                    except Exception as exc:
                        status=summary["status"]="failed"
                        summary["error"]=f"DQN checkpoint: {exc}"
            (a.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
            print(json.dumps(summary,indent=2),flush=True)
    return 0 if status in ("finished","tutorial_completed") else 2 if status in ("incomplete","target_not_met") else 1


if __name__=="__main__":
    raise SystemExit(asyncio.run(run(arguments())))

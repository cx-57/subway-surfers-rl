"""Collect demonstrations or run the learned pixel policy in the actual browser game."""
import argparse
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import median
from time import monotonic
import cv2
import numpy as np
import torch

from .browser import Browser
from .dataset import save_session
from .model import ACTIONS, KEYS, device_for, load_policy, preprocess, probabilities
from .ui import UI

ROOT = Path(__file__).resolve().parents[1]


def args_for():
    p = argparse.ArgumentParser(description="Paper-based pixel behavioral cloning")
    p.add_argument("mode", choices=["record","play","probe"])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--seconds", type=float, default=300.)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--hz", type=float, default=15.)
    p.add_argument("--lead", type=float, default=.10)
    p.add_argument("--game-url", default="https://poki.com/en/g/subway-surfers")
    p.add_argument("--canvas-url", default=".gdn.poki.com/")
    p.add_argument("--config", type=Path, default=ROOT/"config/rl.headless.json")
    p.add_argument("--viewport", nargs=2, type=int, default=(1428,886))
    p.add_argument("--fullscreen-button", default="Fullscreen")
    p.add_argument("--headed", action="store_true")
    p.add_argument("--manual-start", action="store_true")
    p.add_argument("--executable")
    p.add_argument("--proxy")
    p.add_argument("--storage-state")
    p.add_argument("--device", default="auto")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.mode == "record":
        a.headed = True
        a.manual_start = True
    if a.manual_start and not a.headed:
        p.error("--manual-start requires --headed")
    if a.mode == "play" and not a.model:
        p.error("play requires a trained --model")
    if a.seconds <= 0 or not 1 <= a.hz <= 25 or a.episodes < 1 or not 0 <= a.lead <= .5:
        p.error("invalid run budget, frame rate or alignment offset")
    if not a.game_url.startswith("https://"):
        p.error("an authorized HTTPS game URL is required")
    return a


def stats(values):
    return {"n": len(values), "median": median(values) if values else None,
            "p95": sorted(values)[round((len(values)-1)*.95)] if values else None}


async def run(a):
    a.output.mkdir(parents=True, exist_ok=False)
    ui = UI(a.config)
    browser = Browser(a, ui.config)
    worker = ThreadPoolExecutor(max_workers=1)
    loop = asyncio.get_running_loop()
    model = None
    device = None
    rng = np.random.default_rng(a.seed)
    if a.mode == "play":
        device = device_for(a.device)
        model = load_policy(a.model, device)
        # Warm before navigating so cold inference cannot cause the first crash.
        await loop.run_in_executor(worker, probabilities, model, np.zeros((822,1428,3), np.uint8), device)
    frames, stamps, episode_ids, events = [], [], [], []
    def on_key(t, key):
        events.append((t,key))
    counts = Counter()
    capture, infer, age_samples, dispatch, survival = [], [], [], [], []
    seq, episode = 0, 0
    previous_ui, streak, last_image = None, 0, None
    active, observed, last_good = False, 0., None
    next_tick = 0.
    last_input, last_menu = -100., -100.
    last_action = 0
    status, error = "running", None
    with (a.output/"frames.jsonl").open("w",buffering=1) as log:
        try:
            await browser.open(on_key if a.mode == "record" else None)
            print("Canvas ready. "+("Play with arrow keys; manually start and restart rounds." if a.mode=="record"
                                    else "Capturing calibrated canvas."), flush=True)
            deadline = monotonic()+a.seconds
            while monotonic()<deadline and (a.mode!="play" or len(survival)<a.episodes):
                try:
                    f = await browser.latest.get(seq,timeout=3)
                except asyncio.TimeoutError:
                    counts["capture_timeout"] += 1
                    continue
                seq = f.seq
                capture.append((f.captured-f.stamp)*1000)
                now = monotonic()
                if now-f.stamp > .25:
                    counts["stale_capture"] += 1
                    if a.mode=="probe":
                        if not (a.output/"probe.jpg").exists():
                            cv2.imwrite(str(a.output/"probe.jpg"),f.image)
                        log.write(json.dumps({"seq":seq,"capture_ms":capture[-1],"ui":"stale_capture"})+"\n")
                    continue
                state, scores=ui.classify(f.image)
                counts[state]+=1
                streak = streak+1 if state==previous_ui else 1
                previous_ui=state
                row={"seq":seq,"capture_ms":capture[-1],"ui":state,"scores":scores}
                if a.mode=="probe":
                    if not (a.output/"probe.jpg").exists() or seq%25==0:
                        cv2.imwrite(str(a.output/"probe.jpg"),f.image)
                    log.write(json.dumps(row)+"\n")
                    continue
                if state!="gameplay_ui":
                    last_good=None
                    last_action=0
                    # Any HUD loss creates a new data segment; never align a key across it.
                    if active:
                        episode += 1
                        active=False
                    if a.mode=="play" and observed>0 and streak>=2 and state not in ("unknown","start_ui"):
                        survival.append(observed)
                        cv2.imwrite(str(a.output/f"end-{len(survival)}.jpg"),f.image)
                        print(f"Episode {len(survival)}: {observed:.2f} observed gameplay seconds", flush=True)
                        observed=0.
                    if a.mode=="play" and not a.manual_start and streak>=2 and now-last_menu>1.:
                        cfg=ui.config
                        if state=="start_ui":
                            await browser.click(next(c for c in cfg["reset_commands"] if c["type"]=="click"))
                            last_menu=now
                        elif state=="restart_ui":
                            await browser.click(cfg["restart_ui"]["click"])
                            last_menu=now
                        elif state=="game_over" and "revive_dismiss" in cfg:
                            await browser.click(cfg["revive_dismiss"])
                            last_menu=now
                        elif state=="restart_continue_ui":
                            await browser.press("Space")
                            last_menu=now
                    log.write(json.dumps(row)+"\n")
                    continue
                active=True
                if last_good is not None:
                    observed+=min(.40,max(0.,f.stamp-last_good))
                last_good=f.stamp
                if f.digest==last_image or now<next_tick:
                    continue
                last_image=f.digest
                next_tick=now+1/a.hz
                if a.mode=="record":
                    frames.append(preprocess(f.image))
                    stamps.append(f.stamp)
                    episode_ids.append(episode)
                    counts["recorded"]+=1
                    row.update(recorded=True, timestamp=stamps[-1], episode=episode)
                    log.write(json.dumps(row)+"\n")
                    if len(frames)%500==0:
                        print(f"Recorded {len(frames)} frames, {len(events)} arrow events",flush=True)
                    continue
                t0=monotonic()
                p=await loop.run_in_executor(worker,probabilities,model,f.image,device)
                ready=monotonic()
                infer.append((ready-t0)*1000)
                age_samples.append((ready-f.stamp)*1000)
                proposed=int(p.argmax() if a.greedy else rng.choice(len(p),p=p.astype("float64")/p.sum(dtype="float64")))
                action=proposed
                # Timing/lifecycle interlocks only; no object or lane-based action override.
                if ready-f.stamp>.25:
                    action=0
                    counts["stale_inference"]+=1
                newest=browser.latest.frame
                if action and newest.seq>seq and (monotonic()-newest.stamp>.25 or ui.classify(newest.image)[0]!="gameplay_ui"):
                    action=0
                    counts["hud_rejection"]+=1
                if action and (monotonic()-last_input<.08 or (action==last_action and monotonic()-last_input<.22)):
                    action=0
                    counts["debounced"]+=1
                if action and monotonic()-f.stamp<=.25:
                    sent=monotonic()
                    await browser.press(KEYS[action])
                    last_input=monotonic()
                    dispatch.append((last_input-sent)*1000)
                    last_action=action
                elif action:
                    action=0
                    counts["stale_dispatch"]+=1
                elif proposed==0:
                    last_action=0
                counts[ACTIONS[action]]+=1
                row.update(proposed=ACTIONS[proposed], action=ACTIONS[action],
                           probabilities=p.tolist(), inference_ms=infer[-1], age_ms=age_samples[-1])
                log.write(json.dumps(row)+"\n")
            status="finished"
        except Exception as exc:
            error=f"{type(exc).__name__}: {exc}"
            status="failed"
            if browser.page:
                try:
                    await browser.page.screenshot(path=str(a.output/"failure.png"),timeout=3000)
                except Exception:
                    pass
        finally:
            await browser.close()
            worker.shutdown(wait=True)
            demo=None
            if a.mode=="record" and frames:
                try:
                    demo=save_session(a.output,frames,stamps,episode_ids,events,a.lead)
                except Exception as exc:
                    status="failed"
                    error=error or f"Could not save demonstration: {exc}"
                if demo and not any(demo["class_counts"][1:]):
                    status="failed"
                    error=error or "No aligned action labels; inspect focus, capture latency and key logging"
            if a.mode=="record" and not frames:
                status="failed"
                error=error or "No recognized gameplay frames were recorded"
            if a.mode=="probe":
                fresh = sum(counts[k] for k in (*ui.markers, "unknown"))
                if not fresh:
                    status="failed"
                    error=error or "No fresh canvas frames were processed"
                elif not sum(counts[k] for k in ui.markers):
                    status="failed"
                    error=error or "Fresh frames arrived, but no calibrated game UI was recognized"
            if a.mode=="play" and not infer:
                status="failed"
                error=error or "No gameplay policy inferences; inspect HUD and capture latency"
            result={"status":status,"error":error,"mode":a.mode,"counts":dict(counts),
                    "completed_episode_observed_seconds":survival,
                    "partial_observed_seconds":observed,
                    "capture_ms":stats(capture),"inference_ms":stats(infer),
                    "observation_age_ms":stats(age_samples),"dispatch_ms":stats(dispatch),
                    "overwrites":browser.latest.dropped,"demonstration":demo}
            (a.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
            print(json.dumps(result,indent=2),flush=True)
    if error:
        raise SystemExit(1)


if __name__=="__main__":
    asyncio.run(run(args_for()))

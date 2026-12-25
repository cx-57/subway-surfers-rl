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
from .lifecycle import EpisodeClock, FrameSampler, GameplayProbe, menu_command, verified_dispatches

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
    profile = p.add_mutually_exclusive_group()
    profile.add_argument("--storage-state")
    profile.add_argument("--profile", type=Path, help="Dedicated persistent game profile")
    profile.add_argument("--ephemeral", action="store_true", help="Use a fresh browser session")
    p.add_argument("--min-fps", type=float, default=8., help="Minimum distinct fresh FPS for probe")
    p.add_argument("--require-gameplay", action="store_true", help="Probe actual gameplay and trusted human input, not only an animated menu")
    p.add_argument("--device", default="auto")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.profile is None and not a.ephemeral and not a.storage_state:
        a.profile = Path.home()/".subway-surfers-rl"/"pixel-bc-profile"
    if a.mode == "record":
        a.headed = True
        a.manual_start = True
    if a.require_gameplay and (a.mode != "probe" or not a.headed):
        p.error("--require-gameplay requires a headed probe")
    if a.manual_start and not a.headed:
        p.error("--manual-start requires --headed")
    if a.mode == "play" and not a.model:
        p.error("play requires a trained --model")
    if a.seconds <= 0 or not 1 <= a.hz <= 25 or a.episodes < 1 or not 0 <= a.lead <= .5 or not 0 < a.min_fps <= 60:
        p.error("invalid run budget, frame rate or alignment offset")
    if not a.game_url.startswith("https://"):
        p.error("an authorized HTTPS game URL is required")
    return a


def stats(values):
    return {"n": len(values), "median": median(values) if values else None,
            "p95": sorted(values)[round((len(values)-1)*.95)] if values else None}


async def run(a, browser_factory=Browser):
    a.output.mkdir(parents=True, exist_ok=False)
    ui = browser = None
    worker = ThreadPoolExecutor(max_workers=1)
    loop = asyncio.get_running_loop()
    model = device = None
    rng = np.random.default_rng(a.seed)
    frames, stamps, episode_ids, events = [], [], [], []
    def on_key(t, key):
        events.append((t,key))
    counts = Counter()
    capture, infer, age_samples, dispatch = [], [], [], []
    clock = EpisodeClock()
    gameplay_probe = GameplayProbe() if a.mode=="record" or getattr(a,"require_gameplay",False) else None
    sent_keys = Counter()
    sent_windows = []
    seq, episode = 0, 0
    last_probe_digest = None
    active = False
    sampler = FrameSampler(a.hz)
    started = elapsed = None
    last_input, last_menu = -100., -100.
    last_menu_state = None
    last_action = 0
    status, error = "running", None
    with (a.output/"frames.jsonl").open("w",buffering=1) as log:
        try:
            ui = UI(a.config)
            browser = browser_factory(a, ui.config)
            if a.mode == "play":
                device = device_for("cpu" if a.device=="auto" else a.device)
                model = load_policy(a.model, device)
                # Warm before navigation so cold inference cannot cause the first crash.
                await loop.run_in_executor(worker, probabilities, model, np.zeros((822,1428,3), np.uint8), device)
            await browser.open(on_key if a.mode in ("record", "play") or gameplay_probe else None)
            print("Canvas ready. "+("Play with arrow keys; manually start and restart rounds." if a.mode=="record"
                                    else "Capturing calibrated canvas."), flush=True)
            started = monotonic()
            deadline = started+a.seconds
            while monotonic()<deadline and (a.mode!="play" or len(clock.completed)<a.episodes):
                try:
                    f = await browser.latest.get(seq,timeout=min(3, max(.01, deadline-monotonic())))
                except asyncio.TimeoutError:
                    if monotonic()>=deadline:
                        break
                    counts["capture_timeout"] += 1
                    if gameplay_probe:
                        gameplay_probe.observe("stale_capture",None,monotonic())
                    clock.gap()
                    sampler.reset()
                    if active:
                        episode += 1
                        active = False
                    continue
                seq = f.seq
                if f.stamp < started:
                    continue
                capture.append((f.captured-f.stamp)*1000)
                now = monotonic()
                if now-f.stamp > .25:
                    counts["stale_capture"] += 1
                    clock.gap()
                    sampler.reset()
                    if active:
                        episode += 1
                        active = False
                    if gameplay_probe:
                        gameplay_probe.observe("stale_capture", f.digest, now)
                    if a.mode=="probe":
                        if not (a.output/"probe.jpg").exists():
                            cv2.imwrite(str(a.output/"probe.jpg"),f.image)
                        log.write(json.dumps({"seq":seq,"capture_ms":capture[-1],"ui":"stale_capture"})+"\n")
                    continue
                state, scores=ui.classify(f.image)
                counts[state]+=1
                ended = clock.update(state, f.stamp)
                row={"seq":seq,"capture_ms":capture[-1],"ui":state,"scores":scores}
                if gameplay_probe:
                    gameplay_probe.observe(state,f.digest,now)
                if a.mode=="probe":
                    if f.digest != last_probe_digest:
                        counts["distinct_fresh"] += 1
                        last_probe_digest = f.digest
                    if not (a.output/"probe.jpg").exists() or seq%25==0:
                        cv2.imwrite(str(a.output/"probe.jpg"),f.image)
                    log.write(json.dumps(row)+"\n")
                    continue
                if state!="gameplay_ui":
                    last_action=0
                    sampler.reset()
                    # Any HUD loss creates a new label segment; no key may cross it.
                    if active:
                        episode += 1
                        active=False
                    if a.mode=="play" and ended:
                        number=len(clock.completed)
                        cv2.imwrite(str(a.output/f"end-{number}.jpg"),f.image)
                        print(f"Episode {number}: {clock.completed[-1]:.2f} observed gameplay seconds", flush=True)
                    if a.mode=="play" and not a.manual_start and (state!=last_menu_state or now-last_menu>1.) and len(clock.completed)<a.episodes:
                        command=menu_command(state,ui.config)
                        # Static compositor screens may produce only one frame. Recheck
                        # latest visual state, rather than waiting indefinitely for a duplicate.
                        latest=browser.latest.frame
                        if command and latest and monotonic()-latest.stamp<=.25 and ui.classify(latest.image)[0]==state:
                            if command["type"]=="click":
                                await browser.click(command)
                            elif command["type"]=="key":
                                await browser.press(command["key"])
                            row["menu_command"]=command["type"]
                            last_menu=monotonic()
                            last_menu_state=state
                    log.write(json.dumps(row)+"\n")
                    continue
                active=True
                last_menu_state=None
                if not sampler.accept(f.stamp,f.digest):
                    continue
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
                if action and (browser.latest.error or newest is None or (newest.seq>seq and (monotonic()-newest.stamp>.25 or ui.classify(newest.image)[0]!="gameplay_ui"))):
                    action=0
                    counts["hud_rejection"]+=1
                if action and (monotonic()-last_input<.08 or (action==last_action and monotonic()-last_input<.22)):
                    action=0
                    counts["debounced"]+=1
                if action and monotonic()-f.stamp<=.25:
                    sent=monotonic()
                    await browser.press(KEYS[action])
                    sent_keys[KEYS[action]] += 1
                    last_input=monotonic()
                    sent_windows.append((sent,last_input,KEYS[action]))
                    dispatch.append((last_input-sent)*1000)
                    if last_input-f.stamp>.25:
                        counts["late_dispatch"]+=1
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
        except asyncio.CancelledError:
            status="interrupted"
            error="Interrupted; any valid recorded data was preserved"
        except Exception as exc:
            error=f"{type(exc).__name__}: {exc}"
            status="failed"
            if browser and browser.page:
                try:
                    await browser.page.screenshot(path=str(a.output/"failure.png"),timeout=3000)
                except Exception:
                    pass
        finally:
            stopped=monotonic()
            elapsed=stopped-started if started is not None else 0.
            if browser:
                try:
                    await browser.close()
                except Exception as exc:
                    status="failed"
                    error=error or f"Browser shutdown failed: {exc}"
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
            fps = counts["distinct_fresh"]/max(elapsed, .001)
            fresh_fraction = (len(capture)-counts["stale_capture"])/max(1,len(capture))
            active_probe_result = recording_quality = None
            if a.mode=="record" and gameplay_probe:
                recording_quality=gameplay_probe.recording_quality(stopped,events,demo,a.hz)
                if not recording_quality["passed"]:
                    status="failed"
                    error=error or "Recording quality: "+"; ".join(recording_quality["errors"])
            elif gameplay_probe:
                active_probe_result=gameplay_probe.finish(stopped,events,
                    sum(clock.completed)+sum(clock.interrupted)+clock.observed,a.min_fps)
                if not active_probe_result["passed"]:
                    status="failed"
                    error=error or "Gameplay preflight: "+"; ".join(active_probe_result["errors"])
            elif a.mode=="probe" and ui:
                fresh = sum(counts[k] for k in (*ui.markers, "unknown"))
                if not fresh:
                    status="failed"
                    error=error or "No fresh canvas frames were processed"
                elif not sum(counts[k] for k in ui.markers):
                    status="failed"
                    error=error or "Fresh frames arrived, but no calibrated game UI was recognized"
                elif fps < a.min_fps or fresh_fraction < .9:
                    status="failed"
                    error=error or f"Capture too slow: {fps:.1f} distinct fresh FPS, {fresh_fraction:.0%} fresh (require {a.min_fps:.1f} FPS and 90%)"
            received_keys=Counter(k for _, k in events)
            verified_keys=verified_dispatches(sent_windows,events)
            if a.mode=="play" and sent_keys and verified_keys/sum(sent_keys.values())<.9:
                status="failed"
                error=error or "Gameplay inputs were not reliably received inside the game iframe"
            if a.mode=="play" and dispatch and counts["late_dispatch"]/len(dispatch)>.1:
                status="failed"
                error=error or "More than 10% of input dispatches exceeded the 250 ms age limit"
            if a.mode=="play" and not infer:
                status="failed"
                error=error or "No gameplay policy inferences; inspect HUD and capture latency"
            elif a.mode=="play" and not sent_keys:
                status="failed"
                error=error or "No non-noop gameplay input was dispatched; check checkpoint and timing"
            result={"status":status,"error":error,"mode":a.mode,"counts":dict(counts),
                    "completed_episode_observed_seconds":clock.completed,
                    "interrupted_episode_observed_seconds":clock.interrupted,
                    "partial_observed_seconds":clock.observed,
                    "requested_episodes":a.episodes if a.mode=="play" else None,
                    "episode_target_met":len(clock.completed)>=a.episodes if a.mode=="play" else None,
                    "elapsed_seconds":elapsed,"distinct_fresh_fps":fps if a.mode=="probe" else None,
                    "fresh_frame_fraction":fresh_fraction,
                    "gameplay_probe":active_probe_result,
                    "recording_quality":recording_quality,
                    "keys_dispatched":dict(sent_keys),"keys_received":dict(received_keys),
                    "verified_keys":verified_keys,
                    "capture_ms":stats(capture),"inference_ms":stats(infer),
                    "observation_age_ms":stats(age_samples),"dispatch_ms":stats(dispatch),
                    "overwrites":browser.latest.dropped if browser else 0,"demonstration":demo}
            (a.output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
            print(json.dumps(result,indent=2),flush=True)
    if error:
        raise SystemExit(1)


if __name__=="__main__":
    asyncio.run(run(args_for()))

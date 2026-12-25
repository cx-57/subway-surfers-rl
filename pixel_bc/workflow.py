"""One-command supervised demonstration -> trained policy -> real evaluation.

No demo generation, hidden fallback controller, or synthetic performance claim.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path
from statistics import median
import subprocess
import sys
import os
import math

import numpy as np
from .model import ACTIONS, VERSION
from .dataset import split_sessions


def read_json(path):
    return json.loads(Path(path).read_text())


def data_coverage(data, seed, minimum, min_sessions):
    """Use the exact trainer's session split and action-label coverage.

    Inspect only the label arrays (not hundreds of MB of frame arrays).
    The trainer subsequently validates frame shape and dataset integrity.
    """
    sessions = []
    if data.is_dir():
        for path in sorted(data.iterdir()):
            if not (path / "demo.npz").is_file():
                continue
            summary = path / "summary.json"
            if summary.exists() and read_json(summary).get("status") == "failed":
                continue
            with np.load(path / "demo.npz", allow_pickle=False) as demo:
                labels = demo["labels"]
                if (demo["version"].item() != VERSION or labels.ndim != 1
                        or not np.issubdtype(labels.dtype, np.integer)
                        or np.any((labels < -1) | (labels >= len(ACTIONS)))):
                    raise ValueError(f"Invalid demonstration labels: {path}")
                usable = labels[labels >= 0]
                if not np.any(usable > 0):
                    continue
                sessions.append((str(path), None, usable))
    result = {"sessions": len(sessions), "ready": False}
    if len(sessions) >= 2:
        training, validation = split_sessions(sessions, seed)
        train_counts = np.bincount(np.concatenate([item[2] for item in training]), minlength=5)
        val_counts = np.bincount(np.concatenate([item[2] for item in validation]), minlength=5)
        result.update(train=dict(zip(ACTIONS, train_counts.tolist())),
                      validation=dict(zip(ACTIONS, val_counts.tolist())),
                      ready=bool(len(sessions) >= min_sessions and
                                 (train_counts >= minimum).all() and
                                 (val_counts > 0).all()))
    return result


def evaluate_summary(summary, min_survival, episodes):
    """Report a real measured result, distinguishing censored runs and failures."""
    completed = summary["completed_episode_observed_seconds"]
    partial = summary["partial_observed_seconds"]
    observed = completed + ([partial] if partial > 0 else [])
    med = median(completed) if completed else None
    enough = len(completed) >= episodes
    meets = bool(summary.get("status") == "finished"
                 and summary.get("verified_keys", 0) > 0 and enough
                 and med is not None and med >= min_survival)
    return {"completed": len(completed), "episode_target": episodes,
            "median_completed_seconds": med, "best_observed_seconds": max(observed, default=0.),
            "unfinished_observed_seconds": partial,
            "verified_actions": summary.get("verified_keys", 0),
            "median_target_seconds": min_survival,
            "target_met": meets,
            "note": "HUD-positive observed time; unfinished runs are lower bounds."}


def command_runner(command):
    print("\n$ " + " ".join(str(part) for part in command), flush=True)
    subprocess.run([str(part) for part in command], check=True)


def workflow(a, runner=command_runner):
    a.output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "stage": "probe", "output": str(a.output),
              "recordings_added": [], "rejected_recordings": [], "evaluation": None}
    result_path = a.output / "workflow.json"

    def save():
        tmp = result_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report, indent=2) + "\n")
        tmp.replace(result_path)

    def stage(name):
        report["stage"] = name
        save()

    def browser_command(mode, path, seconds, *args):
        cmd = [sys.executable, "-m", "pixel_bc", mode, "--seconds", str(seconds),
               "--output", path, "--seed", str(a.seed)]
        if a.executable:
            cmd.extend(["--executable", a.executable])
        if a.profile:
            cmd.extend(["--profile", a.profile])
        cmd.extend(args)
        runner(cmd)

    record_path = None
    try:
        stage("probe")
        print("\nLive preflight: complete any tutorial, then start a real round and play normally. "
              "Use at least two distinct arrow directions. No demonstration is retained from this step.", flush=True)
        browser_command("probe", a.output/"probe", a.probe_seconds, "--headed",
                        "--require-gameplay", "--min-fps", "12")
        probe = read_json(a.output/"probe"/"summary.json")
        if probe.get("status") != "finished" or not (probe.get("gameplay_probe") or {}).get("passed"):
            raise RuntimeError("Active gameplay capture/input preflight did not pass")
        report["probe"] = probe["gameplay_probe"]
        stage("record")
        coverage = data_coverage(a.data, a.seed, a.minimum_per_class, a.min_sessions)
        created = 0
        while not coverage["ready"] and created < a.max_new_sessions:
            print("Demonstration coverage:", json.dumps(coverage), flush=True)
            created += 1
            record_path = a.data / f"{a.output.name}-demo-{created:02d}"
            print(f"\nRecording {created}: play normally for {a.record_seconds:g} seconds. "
                  "Use left/right/jump/roll when appropriate; manually restart rounds. "
                  "Do not spam keys to increase class counts.", flush=True)
            try:
                browser_command("record", record_path, a.record_seconds)
            except subprocess.CalledProcessError:
                # A data-quality rejection is recoverable within the attempt
                # budget. Do not retry crashes, browser setup, or input failures.
                summary_path=record_path/"summary.json"
                summary=read_json(summary_path) if summary_path.exists() else {}
                reason=str(summary.get("error") or "")
                if (summary.get("status")!="failed" or
                        not (reason.startswith("Recording quality:") or
                             reason.startswith("No aligned action labels") or
                             reason.startswith("No recognized gameplay frames"))):
                    raise
                report["rejected_recordings"].append({"path":str(record_path),"error":reason})
                print(f"Recording rejected (not used in training): {reason}",flush=True)
                save()
                continue
            report["recordings_added"].append(str(record_path))
            coverage = data_coverage(a.data, a.seed, a.minimum_per_class, a.min_sessions)
            report["coverage"] = coverage
            save()
        report["coverage"] = coverage
        if not coverage["ready"]:
            raise RuntimeError("Not enough valid expert actions for a session-level split. "
                               "Existing demonstrations were preserved; see workflow.json.")
        stage("train")
        train_dir = a.output/"train"
        runner([sys.executable, "-m", "pixel_bc.train", "--data", a.data,
                "--output", train_dir, "--seed", str(a.seed), "--epochs", str(a.epochs),
                "--minimum-per-class", str(a.minimum_per_class), "--balance"])
        model = train_dir/"policy.pt"
        train_report = read_json(train_dir/"report.json")
        if not model.is_file():
            raise RuntimeError("Training did not produce the expected policy.pt")
        report["model"] = str(model)
        report["training_best_epoch"] = train_report.get("best_epoch")
        stage("evaluate")
        browser_command("play", a.output/"evaluation", a.eval_seconds, "--headed",
                        "--model", model, "--episodes", str(a.episodes))
        evaluation = read_json(a.output/"evaluation"/"summary.json")
        report["evaluation"] = evaluate_summary(evaluation, a.min_survival, a.episodes)
        report["status"] = ("passed" if report["evaluation"]["target_met"] else
                            "evaluation_incomplete" if report["evaluation"]["completed"] < a.episodes
                            else "target_not_met")
        stage("complete")
        print(json.dumps(report, indent=2), flush=True)
        return 0 if report["status"] == "passed" else 2
    except (Exception, KeyboardInterrupt) as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        path = {"probe": a.output/"probe", "evaluate": a.output/"evaluation"}.get(report["stage"])
        if report["stage"] == "record":
            path = record_path
        if path and (path/"summary.json").exists():
            report["stage_summary"] = str(path/"summary.json")
            report["stage_error"] = read_json(path/"summary.json").get("error")
        save()
        print(json.dumps(report, indent=2), flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


def args_for(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/bc"))
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--probe-seconds", type=float, default=90)
    p.add_argument("--record-seconds", type=float, default=300)
    p.add_argument("--min-sessions", type=int, default=3)
    p.add_argument("--max-new-sessions", type=int, default=6)
    p.add_argument("--minimum-per-class", type=int, default=50)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--eval-seconds", type=float, default=300)
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--min-survival", type=float, default=10.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--profile", type=Path)
    p.add_argument("--executable")
    a = p.parse_args(argv)
    if a.output is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        a.output = Path(f"results/bc-workflow-{stamp}-{os.getpid()}")
    timing = (a.probe_seconds, a.record_seconds, a.eval_seconds, a.min_survival)
    if (not all(math.isfinite(t) and t>0 for t in timing)
            or a.min_sessions < 2 or a.max_new_sessions < 0
            or min(a.epochs, a.episodes, a.minimum_per_class) < 1):
        p.error("Invalid stage budget")
    return a


if __name__ == "__main__":
    raise SystemExit(workflow(args_for()))

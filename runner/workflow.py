"""Real-game comparison with optional Double DQN training."""
import argparse
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
import subprocess
import sys
from os import getpid


def evaluate(baseline, player, minimum):
    if (baseline["status"]!="finished" or not baseline["quality"]["passed"] or
            player["status"]=="failed" or not player["quality"]["passed"]):
        return "failed","Capture/input failure or incomplete no-input baseline"
    if player["status"]!="finished":
        return "incomplete","Controller did not complete the requested rounds with verified inputs"
    if (player["quality"]["verified_actions"]<=0 or player["median_completed_seconds"] is None
            or baseline["median_completed_seconds"] is None):
        return "failed","Missing real completed-round or verified-input evidence"
    med=player["median_completed_seconds"]
    if med<minimum or med<=baseline["median_completed_seconds"]:
        return "target_not_met","Controller must beat no-input survival and the requested duration"
    return "passed","Completed real rounds with verified controls; exceeded no-input median"


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy",choices=["reactive","dqn"],default="reactive")
    p.add_argument("--train-episodes",type=int,default=30)
    p.add_argument("--train-seconds",type=float,default=900)
    p.add_argument("--model",type=Path,help="Evaluate an existing trusted DQN instead of training")
    p.add_argument("--resume",type=Path,help="Continue a trusted DQN with its replay and schema")
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--episodes",type=int,default=10)
    p.add_argument("--baseline-episodes",type=int,default=5)
    p.add_argument("--seconds",type=float,default=300)
    p.add_argument("--min-survival",type=float,default=10.)
    p.add_argument("--device",choices=["auto","cpu","mps","cuda"],default="auto")
    p.add_argument("--imgsz",type=int,default=0)
    p.add_argument("--executable")
    p.add_argument("--profile",type=Path)
    p.add_argument("--headless",action="store_true")
    p.add_argument("--output",type=Path)
    a=p.parse_args(argv)
    if not (min(a.episodes,a.baseline_episodes)>0 and isfinite(a.seconds) and a.seconds>0 and
            isfinite(a.min_survival) and a.min_survival>0):
        p.error("Invalid trial budget")
    if (a.model or a.resume) and a.policy!="dqn":
        p.error("--model and --resume require --policy dqn")
    if a.model and a.resume:
        p.error("Choose one of --model or --resume")
    if not (a.train_episodes>0 and isfinite(a.train_seconds) and a.train_seconds>0 and a.seed>=0):
        p.error("Invalid training budget or seed")
    for checkpoint in (a.model,a.resume):
        if checkpoint:
            files=[checkpoint,checkpoint.with_suffix(".schema.json")]
            if a.resume:
                files.append(checkpoint.with_suffix(".replay.pkl"))
            if checkpoint.suffix!=".zip" or not all(f.is_file() for f in files):
                p.error("Expected a DQN .zip, .schema.json and, for resume, .replay.pkl")
    output=a.output or Path(f"results/yolo-{datetime.now():%Y%m%d-%H%M%S}-{getpid()}")
    output.mkdir(parents=True,exist_ok=False)
    report={"status":"running","stage":"baseline","minimum_seconds":a.min_survival}
    def save():
        path=output/"workflow.json"
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2)+"\n")
        tmp.replace(path)
    save()
    def trial(policy,count,model=None,prepare=False):
        seconds=a.train_seconds if policy=="train-dqn" else a.seconds
        dest=output/policy
        cmd=[sys.executable,"-m","runner","--policy",policy,"--episodes",str(count),
             "--seconds",str(seconds),"--device",a.device,"--imgsz",str(a.imgsz),"--output",str(dest)]
        if prepare:
            cmd.append("--prepare-tutorial")
        if model:
            cmd.extend(["--model",str(model)])
        if policy=="train-dqn":
            cmd.extend(["--seed",str(a.seed)])
            if a.resume:
                cmd.extend(["--replay",str(a.resume.with_suffix(".replay.pkl"))])
        if not a.headless:
            cmd.append("--headed")
        if a.profile:
            cmd.extend(["--profile",str(a.profile)])
        if a.executable:
            cmd.extend(["--executable",a.executable])
        print("Running",policy,"with",count,"real-game rounds. Leave arrows alone.",flush=True)
        result=subprocess.run(cmd,check=False)
        path=dest/"summary.json"
        if not path.is_file():
            raise RuntimeError(f"{policy} exited {result.returncode} without summary")
        summary=json.loads(path.read_text())
        if result.returncode and summary["status"]=="finished":
            raise RuntimeError(f"{policy} exited {result.returncode} despite finished summary")
        return summary
    try:
        baseline=trial("noop",a.baseline_episodes,prepare=True)
        if baseline["status"]=="tutorial_completed":
            report["tutorial"]=baseline
            (output/"noop").rename(output/"tutorial")
            save()
            print("Tutorial complete. Starting a clean no-input baseline.",flush=True)
            baseline=trial("noop",a.baseline_episodes)
        report["baseline"]=baseline
        save()
        if report["baseline"]["status"]!="finished" or not report["baseline"]["quality"]["passed"]:
            raise RuntimeError(baseline.get("error") or "No-input baseline failed; inspect noop/summary.json")
        model=a.model
        if a.policy=="dqn" and model is None:
            report["stage"]="train-dqn"
            save()
            training=report["training"]=trial("train-dqn",a.train_episodes,a.resume)
            if training["status"]!="finished" or not training["quality"]["passed"] or not training.get("model"):
                raise RuntimeError(training.get("error") or "Training failed to produce a valid checkpoint")
            model=Path(training["model"])
        if model:
            report["model"]=str(model)
        report["stage"]=a.policy
        save()
        report[a.policy]=trial(a.policy,a.episodes,model)
        report["status"],report["reason"]=evaluate(report["baseline"],report[a.policy],a.min_survival)
        report["stage"]="complete"
    except (Exception,KeyboardInterrupt) as exc:
        report["status"]="failed"
        report["reason"]=f"{type(exc).__name__}: {exc}"
    save()
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report["status"]=="passed" else 1 if report["status"]=="failed" else 2


if __name__=="__main__":
    raise SystemExit(main())

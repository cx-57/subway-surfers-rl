"""Single-command real-game comparison. No training or synthetic survival results."""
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
    output=a.output or Path(f"results/yolo-{datetime.now():%Y%m%d-%H%M%S}-{getpid()}")
    output.mkdir(parents=True,exist_ok=False)
    report={"status":"running","stage":"baseline","minimum_seconds":a.min_survival}
    def save():
        path=output/"workflow.json"
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report,indent=2)+"\n")
        tmp.replace(path)
    save()
    def trial(policy,count):
        dest=output/policy
        cmd=[sys.executable,"-m","runner","--policy",policy,"--episodes",str(count),
             "--seconds",str(a.seconds),"--device",a.device,"--imgsz",str(a.imgsz),"--output",str(dest)]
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
        return json.loads(path.read_text())
    try:
        report["baseline"]=trial("noop",a.baseline_episodes)
        save()
        if report["baseline"]["status"]!="finished" or not report["baseline"]["quality"]["passed"]:
            raise RuntimeError("No-input baseline failed; inspect noop/summary.json and the dedicated game profile.")
        report["stage"]="reactive"
        save()
        report["reactive"]=trial("reactive",a.episodes)
        report["status"],report["reason"]=evaluate(report["baseline"],report["reactive"],a.min_survival)
        report["stage"]="complete"
    except (Exception,KeyboardInterrupt) as exc:
        report["status"]="failed"
        report["reason"]=f"{type(exc).__name__}: {exc}"
    save()
    print(json.dumps(report,indent=2),flush=True)
    return 0 if report["status"]=="passed" else 1 if report["status"]=="failed" else 2


if __name__=="__main__":
    raise SystemExit(main())

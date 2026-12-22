"""Measure only policy compute on a real saved gameplay recording."""
import argparse
import json
from statistics import median
from time import perf_counter
from pathlib import Path
import cv2
import numpy as np
from .model import Policy, device_for, load_policy, probabilities


def main():
    p=argparse.ArgumentParser()
    p.add_argument("video",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--device",default="auto")
    p.add_argument("--frames",type=int,default=60)
    a=p.parse_args()
    if a.frames<1:
        p.error("frames must be positive")
    device=device_for(a.device)
    net=load_policy(a.model,device) if a.model else Policy().to(device).eval()
    cap=cv2.VideoCapture(str(a.video))
    elapsed=[]
    try:
        for i in range(a.frames+1):
            ok,image=cap.read()
            if not ok:
                break
            start=perf_counter()
            p=probabilities(net,image,device)
            if len(p)!=5 or not np.isfinite(p).all():
                raise ValueError("Invalid policy probabilities")
            if i:
                elapsed.append((perf_counter()-start)*1000)
    finally:
        cap.release()
    if not elapsed:
        raise RuntimeError("No measurable video frames")
    print(json.dumps({"source":str(a.video),"device":str(device),"trained_checkpoint":bool(a.model),
                      "frames":len(elapsed),"median_ms":median(elapsed),
                      "p95_ms":sorted(elapsed)[round((len(elapsed)-1)*.95)],
                      "parameters":sum(x.numel() for x in net.parameters()),
                      "note":"Offline real video compute only; not browser latency or survival."},indent=2))


if __name__=="__main__":
    main()

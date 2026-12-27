"""Warm and exercise the real local YOLO checkpoints, without loading the game."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import monotonic

import numpy as np
from .vision import Vision


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",default="auto")
    p.add_argument("--imgsz",type=int,default=0)
    a=p.parse_args()
    import torch
    v=Vision(Path(__file__).resolve().parents[1],a.device,a.imgsz)
    try:
        image=np.zeros((822,1428,3),np.uint8)
        v.infer(image)
        if torch.get_num_threads() != v.threads:
            raise RuntimeError("YOLO changed the configured CPU thread budget")
        samples=[]
        for _ in range(5):
            t=monotonic()
            v.infer(image)
            samples.append((monotonic()-t)*1000)
        print(json.dumps({"status":"checkpoint smoke passed","device":v.device,"imgsz":v.imgsz,
                          "cpu_threads":torch.get_num_threads(),"class_names":v.obstacles.names,"player_names":v.player.names,
                          "blank_input_median_ms":median(samples),
                          "note":"Checkpoint loading and inference only, not detection accuracy or game performance"}))
    finally:
        v.close()


if __name__=="__main__":
    main()

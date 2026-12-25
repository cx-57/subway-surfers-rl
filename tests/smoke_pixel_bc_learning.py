"""Independent synthetic classification experiment; no game or expert data."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import json, subprocess, sys, numpy as np, torch
from pixel_bc.dataset import save_session, read_sessions
from pixel_bc.model import ACTIONS, KEYS, load_policy, device_for

def make_session(path, seed):
    rng=np.random.default_rng(seed)
    n=600
    t=np.arange(n)/15
    frames=rng.integers(0,35,(n,3,84,84),dtype=np.uint8)
    events=[]
    expected=np.zeros(n,dtype=np.int64)
    # An independent visual cue task; left/right are mirror images.
    # Sparse cue labels (~10% total non-noop), not gameplay imitation.
    actions=np.repeat(np.arange(1,5),15)
    rng.shuffle(actions)
    for i,action in zip(range(5,595,9),actions):
        cy,cx={1:(42,18),2:(42,65),3:(16,42),4:(67,42)}[int(action)]
        cy+=int(rng.integers(-3,4));cx+=int(rng.integers(-3,4))
        frames[i,:,cy-7:cy+8,cx-7:cx+8]=rng.integers(180,256)
        expected[i]=action
        events.append((float(t[i]+.11),KEYS[action]))
    path.mkdir(parents=True)
    summary=save_session(path,frames,t,np.zeros(n,int),events,.10)
    with np.load(path/"demo.npz",allow_pickle=False) as demo:
        assert np.array_equal(demo["labels"],expected),summary
    print("SESSION",path.name,summary["class_counts"],flush=True)

def main():
    with TemporaryDirectory() as temp:
        root=Path(temp)
        for i in range(5):
            make_session(root/"data"/str(i),100+i)
        start=monotonic()
        cmd=[sys.executable,"-m","pixel_bc.train","--data",str(root/"data"),
             "--output",str(root/"trained"),"--device","cpu","--epochs","12",
             "--minimum-per-class","20","--balance"]
        subprocess.run(cmd,check=True)
        report=json.loads((root/"trained/report.json").read_text())
        # An entirely untouched test session, not the validation split used
        # to select a checkpoint. Never add it to the training directory.
        make_session(root/"test", 999)
        holdout=read_sessions([root/"test"])
        model=load_policy(root/"trained/policy.pt",device_for("cpu"))
        _,x,y=holdout[0]
        pred=[]
        with torch.inference_mode():
            for i in range(0,len(x),64):
                pred.extend(model(torch.from_numpy(x[i:i+64])).argmax(-1).tolist())
        pred=np.asarray(pred)
        recalls={name:float((pred[y==i]==i).mean()) for i,name in enumerate(ACTIONS)}
        result={"samples":len(x),"test_noop_baseline":float((y==0).mean()),
                "holdout_accuracy":float((pred==y).mean()),"per_class_recall":recalls,
                "action_macro_recall":float(np.mean(list(recalls.values())[1:])),
                "best_epoch":report["best_epoch"],"elapsed_seconds":monotonic()-start,
                "note":"synthetic visual cue task, not Subway Surfers performance"}
        print("LEARNABILITY_RESULT",json.dumps(result),flush=True)
        assert result["action_macro_recall"]>=.95 and result["holdout_accuracy"]>=.95,result

if __name__=="__main__":
    main()

"""Cross-entropy training with the paper's optimizer and session-level holdout."""
import argparse
from pathlib import Path
import json
import bisect
import math
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from .model import Policy, ACTIONS, VERSION, device_for
from .dataset import read_sessions, split_sessions, mirror


class Frames(Dataset):
    def __init__(self, sessions, augment=False):
        self.groups = [s[1] for s in sessions]
        self.ends = np.cumsum([len(group) for group in self.groups]).tolist()
        self.y = np.concatenate([s[2] for s in sessions])
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        group = bisect.bisect_right(self.ends, index)
        offset = self.ends[group-1] if group else 0
        x, y = self.groups[group][index-offset], int(self.y[index])
        if self.augment and torch.rand(()).item() < .5:
            x, y = mirror(x, y)
        return torch.from_numpy(x), y


def train(args):
    torch.manual_seed(args.seed)
    paths = [p for p in sorted(args.data.iterdir()) if (p/"demo.npz").is_file()]
    sessions = read_sessions(paths, args.lead)
    train_groups, val_groups = split_sessions(sessions, args.seed)
    train_data, val_data = Frames(train_groups, augment=True), Frames(val_groups)
    counts = np.bincount(train_data.y, minlength=5)
    if any(counts < args.minimum_per_class):
        raise ValueError(f"Insufficient expert actions per class: {dict(zip(ACTIONS, counts.tolist()))}. Record more demonstrations.")
    val_counts = np.bincount(val_data.y, minlength=5)
    if any(val_counts == 0):
        raise ValueError(f"Holdout lacks action classes: {dict(zip(ACTIONS, val_counts.tolist()))}. Record more diverse independent sessions.")
    args.output.mkdir(parents=True, exist_ok=False)
    device = device_for(args.device)
    net = Policy().to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=.001, weight_decay=1e-5)
    # Default exact paper cross-entropy; optional balancing is explicitly separate.
    weights = None if not args.balance else torch.tensor(np.sqrt(counts.max()/counts), dtype=torch.float32, device=device)
    objective = torch.nn.CrossEntropyLoss(weight=weights)
    train_loader = DataLoader(train_data, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch)
    best, patience, best_epoch = float("inf"), 0, None
    history = []
    for epoch in range(args.epochs):
        net.train()
        total_loss = 0.
        for x,y in train_loader:
            x,y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = objective(net(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()*len(y)
        net.eval()
        val_loss = 0.
        cm = torch.zeros(5,5,dtype=torch.int64)
        with torch.inference_mode():
            for x,y in val_loader:
                z = net(x.to(device))
                val_loss += torch.nn.functional.cross_entropy(z,y.to(device),reduction="sum").item()
                pred = z.argmax(-1).cpu()
                cm += torch.bincount(5*y+pred,minlength=25).reshape(5,5)
        recalls = [float(cm[i,i]/cm[i].sum()) if cm[i].sum() else None for i in range(5)]
        row = {"epoch": epoch+1, "train_loss": total_loss/len(train_data),
               "val_loss": val_loss/len(val_data), "accuracy": cm.diag().sum().item()/len(val_data),
               "per_class_recall": dict(zip(ACTIONS, recalls)), "confusion": cm.tolist(),
               "macro_recall": float(np.mean(recalls)),
               "action_macro_recall": float(np.mean(recalls[1:]))}
        history.append(row)
        print(json.dumps(row), flush=True)
        if not math.isfinite(row["val_loss"]) or not math.isfinite(row["train_loss"]):
            raise RuntimeError("Training produced nonfinite loss; no invalid checkpoint was selected")
        if row["val_loss"] < best:
            best, patience, best_epoch = row["val_loss"], 0, epoch+1
            torch.save({"version": VERSION, "actions": ACTIONS,
                        "model": {k:v.detach().cpu() for k,v in net.state_dict().items()}},
                       args.output/"policy.tmp")
            (args.output/"policy.tmp").replace(args.output/"policy.pt")
        else:
            patience += 1
            if patience >= 5:
                break
    (args.output/"report.json").write_text(json.dumps({
        "train_sessions": [s[0] for s in train_groups], "validation_sessions": [s[0] for s in val_groups],
        "train_counts": counts.tolist(), "validation_counts": np.bincount(val_data.y,minlength=5).tolist(),
        "action_order": ACTIONS, "history": history, "best_epoch": best_epoch,
        "validation_noop_baseline": float(val_counts[0]/val_counts.sum()),
        "device": str(device), "balanced": args.balance,
        "note": "Validation classification, not autonomous gameplay performance."},indent=2)+"\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/bc"))
    p.add_argument("--output", type=Path, default=Path("results/bc-train"))
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lead", type=float, default=None)
    p.add_argument("--balance", action="store_true")
    p.add_argument("--minimum-per-class", type=int, default=50)
    args=p.parse_args()
    if min(args.epochs,args.batch,args.minimum_per_class)<1:
        p.error("epochs, batch and minimum-per-class must be positive")
    train(args)


if __name__=="__main__":
    main()

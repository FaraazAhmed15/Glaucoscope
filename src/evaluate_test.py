# src/evaluate_test.py
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import GlaucomaDataset
from src.models.cnn import GlaucoCNN

OUT = Path("outputs")


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ids, ps, ys = [], [], []
    for b in loader:
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(b["image"].to(device))
        ps += torch.sigmoid(logits.float()).cpu().tolist()
        ys += b["label"].tolist()
        ids += list(b["patient_id"])
    return ids, np.array(ps), np.array(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    result_path = OUT / "test_results.json"
    if result_path.exists() and not args.force:
        raise SystemExit("Test set already evaluated. Refusing to run again (use --force "
                         "only to reproduce, never to tune).")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = GlaucomaDataset("test")
    assert len(ds) == 80 and sum(ds.labels()) == 8
    dl = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)

    all_p, ids, y = [], None, None
    for fold in range(5):
        model = GlaucoCNN().to(device)
        model.load_state_dict(torch.load(OUT / "checkpoints" / f"fold{fold}.pt", map_location=device))
        ids, p, y = predict(model, dl, device)
        all_p.append(p)
        print(f"Model {fold} test AUC (for reference only): {roc_auc_score(y, p):.3f}")

    p = np.mean(all_p, axis=0)
    auc = roc_auc_score(y, p)
    pred = p >= args.threshold
    tp, fn = int((pred & (y == 1)).sum()), int((~pred & (y == 1)).sum())
    tn, fp = int((~pred & (y == 0)).sum()), int((pred & (y == 0)).sum())
    sens, spec = tp / (tp + fn), tn / (tn + fp)

    # Stratified bootstrap (resample positives and negatives separately)
    rng = np.random.default_rng(0)
    pos, neg = p[y == 1], p[y == 0]
    boot = {"auc": [], "sens": [], "spec": []}
    for _ in range(2000):
        bp, bn = rng.choice(pos, len(pos)), rng.choice(neg, len(neg))
        boot["auc"].append(roc_auc_score(np.r_[np.ones(len(bp)), np.zeros(len(bn))], np.r_[bp, bn]))
        boot["sens"].append((bp >= args.threshold).mean())
        boot["spec"].append((bn < args.threshold).mean())
    ci = {k: np.percentile(v, [2.5, 97.5]).round(3).tolist() for k, v in boot.items()}

    print(f"\nTEST (ensemble of 5, threshold {args.threshold})")
    print(f"AUC  {auc:.3f}  95% CI {ci['auc']}")
    print(f"Sens {sens:.3f}  95% CI {ci['sens']}   (TP={tp}, FN={fn})")
    print(f"Spec {spec:.3f}  95% CI {ci['spec']}   (TN={tn}, FP={fp})")

    OUT.mkdir(exist_ok=True)
    pd.DataFrame({"patient_id": ids, "prob": p, "label": y}).to_csv(OUT / "test_predictions.csv", index=False)
    with open(result_path, "w") as f:
        json.dump({"threshold": args.threshold, "auc": auc, "sens": sens, "spec": spec,
                   "ci": ci, "tp": tp, "fn": fn, "tn": tn, "fp": fp}, f, indent=2)


if __name__ == "__main__":
    main()
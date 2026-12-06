
# src/train.py

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import GlaucomaDataset
from src.models.cnn import GlaucoCNN


OUT = Path("outputs")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()

    probs, ys, total = [], [], 0.0

    for b in loader:
        x = b["image"].to(device)
        y = b["label"].to(device)

        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(x)

        total += loss_fn(logits.float(), y).item() * len(y)

        probs.append(torch.sigmoid(logits.float()).cpu())
        ys.append(y.cpu())

    p = torch.cat(probs).numpy()
    y = torch.cat(ys).numpy()

    pred = p >= 0.5

    tp = ((pred == 1) & (y == 1)).sum()
    fn = ((pred == 0) & (y == 1)).sum()

    tn = ((pred == 0) & (y == 0)).sum()
    fp = ((pred == 1) & (y == 0)).sum()

    auc = (
        float(roc_auc_score(y, p))
        if len(np.unique(y)) == 2
        else float("nan")
    )

    return {
        "loss": total / len(y),
        "auc": auc,
        "sens": float(tp / max(tp + fn, 1)),
        "spec": float(tn / max(tn + fp, 1)),
    }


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

    return ids, ps, ys


def run_fold(fold, args, device):

    set_seed(args.seed + fold)

    train_ds = GlaucomaDataset("train", val_fold=fold)
    val_ds = GlaucomaDataset("val", val_fold=fold)

    g = torch.Generator().manual_seed(args.seed + fold)

    train_dl = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        generator=g,
        drop_last=True
    )

    val_dl = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers
    )

    n_pos = sum(train_ds.labels())
    n_neg = len(train_ds) - n_pos

    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            f"Fold {fold} training data must contain both classes. "
            f"Positive={n_pos}, Negative={n_neg}"
        )

    pos_weight = torch.tensor(
        [n_neg / n_pos],
        device=device
    )

    print(
        f"\n=== Fold {fold}: train={len(train_ds)} "
        f"(pos={n_pos}) "
        f"val={len(val_ds)} "
        f"(pos={sum(val_ds.labels())}) "
        f"pos_weight={pos_weight.item():.1f}"
    )

    model = GlaucoCNN().to(device)

    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    val_loss_fn = nn.BCEWithLogitsLoss()

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-2
    )

    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=args.epochs
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda"
    )

    ckpt_dir = OUT / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best = None
    best_epoch = -1
    history = []

    for epoch in range(1, args.epochs + 1):

        t0 = time.time()

        model.train()

        run = 0.0
        samples_seen = 0

        for b in train_dl:

            x = b["image"].to(device)
            y = b["label"].to(device)

            opt.zero_grad(set_to_none=True)

            with torch.autocast(
                "cuda",
                enabled=device.type == "cuda"
            ):
                logits = model(x)

            loss = loss_fn(logits.float(), y)

            scaler.scale(loss).backward()

            scaler.step(opt)
            scaler.update()

            run += loss.item() * len(y)
            samples_seen += len(y)

        sched.step()

        if samples_seen == 0:
            raise ValueError(
                f"Fold {fold} has no training batches. "
                "Check batch size and drop_last settings."
            )

        m = evaluate(
            model,
            val_dl,
            val_loss_fn,
            device
        )

        m.update(
            epoch=epoch,
            train_loss=run / samples_seen
        )

        history.append(m)

        print(
            f"ep {epoch:02d} | "
            f"train {m['train_loss']:.3f} | "
            f"val loss {m['loss']:.3f} "
            f"AUC {m['auc']:.3f} "
            f"sens {m['sens']:.2f} "
            f"spec {m['spec']:.2f} "
            f"| {time.time() - t0:.0f}s"
        )

        # Checkpoint selection: best or last

        if best is None or (
            np.isfinite(m["auc"])
            and (
                not np.isfinite(best["auc"])
                or m["auc"] > best["auc"]
            )
        ):
            best, best_epoch = m, epoch

            if args.select == "best":
                torch.save(
                    model.state_dict(),
                    ckpt_dir / f"fold{fold}.pt"
                )

        elif epoch - best_epoch >= args.patience:
            print(
                f"Early stop at epoch {epoch} "
                f"(best epoch {best_epoch})"
            )
            break

    # Save last epoch checkpoint if select=last

    if args.select == "last":
        torch.save(
            model.state_dict(),
            ckpt_dir / f"fold{fold}.pt"
        )

        best, best_epoch = history[-1], history[-1]["epoch"]

    # Load selected model checkpoint

    model.load_state_dict(
        torch.load(
            ckpt_dir / f"fold{fold}.pt",
            map_location=device
        )
    )

    # Generate out-of-fold predictions

    ids, ps, ys = predict(
        model,
        val_dl,
        device
    )

    oof = [
        {
            "patient_id": i,
            "fold": fold,
            "prob": p,
            "label": y
        }
        for i, p, y in zip(ids, ps, ys)
    ]

    print(
        f"Fold {fold} selected: "
        f"epoch {best_epoch} "
        f"AUC {best['auc']:.3f} "
        f"sens {best['sens']:.2f} "
        f"spec {best['spec']:.2f}"
    )

    return {
        "fold": fold,
        "best_epoch": best_epoch,
        **{
            k: best[k]
            for k in ("auc", "sens", "spec")
        },
        "history": history,
        "oof": oof
    }


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4]
    )

    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="run")

    # NEW: Checkpoint selection argument

    ap.add_argument(
        "--select",
        choices=["best", "last"],
        default="best"
    )

    args = ap.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    OUT.mkdir(parents=True, exist_ok=True)

    results = [
        run_fold(f, args, device)
        for f in args.folds
    ]

    print(
        "\n=== Cross-validation summary "
        "(validation folds, NOT the test set) ==="
    )

    for k in ("auc", "sens", "spec"):

        v = np.array(
            [r[k] for r in results],
            dtype=float
        )

        print(
            f"{k:5s}: "
            f"{np.nanmean(v):.3f} ± "
            f"{np.nanstd(v):.3f} "
            f"per fold: {np.round(v, 3).tolist()}"
        )

    # Save cross-validation results

    with open(
        OUT / f"cv_{args.tag}.json",
        "w"
    ) as f:

        json.dump(
            {
                "args": vars(args),
                "folds": [
                    {
                        key: value
                        for key, value in result.items()
                        if key != "oof"
                    }
                    for result in results
                ]
            },
            f,
            indent=2
        )

    print(
        f"Saved outputs/cv_{args.tag}.json"
    )

    # Save out-of-fold predictions

    oof_df = pd.DataFrame(
        [
            r
            for res in results
            for r in res["oof"]
        ]
    )

    oof_df.to_csv(
        OUT / f"oof_{args.tag}.csv",
        index=False
    )

    print(
        f"Saved outputs/oof_{args.tag}.csv"
    )


if __name__ == "__main__":
    main()

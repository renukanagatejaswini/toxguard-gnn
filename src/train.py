"""
Training driver for ToxGuard-GNN and every graph baseline.

Design notes that matter for reproducing the paper:

* Checkpoint/resume. State is written every epoch to
  `<ckpt_dir>/<run_name>_last.pt` and the best-validation model to
  `<run_name>_best.pt`. A run that dies (Kaggle's session limit) is resumed
  with exactly the same command plus `--resume`: on Kaggle, attach the
  previous notebook's "Notebook Output Files", copy the checkpoints into
  `--ckpt_dir`, and rerun.

* Stateless cosine LR. The schedule is recomputed from the global step, so a
  resumed run - even one whose `--epochs` was raised - gets the correct LR.

* Class weighting is on by default (`--no_class_weight` disables it) because
  Tox21 endpoints run 3-16% active.

* Early stopping on macro validation ROC-AUC with `--patience` epochs.

Usage
-----
    python -m src.train --model toxguard --dataset tox21 --epochs 100
    python -m src.train --model gin      --dataset tox21 --epochs 100
    python -m src.train --model toxguard --dataset tox21 --epochs 100 --resume
    python -m src.train --model toxguard --dataset tox21 --ablation no_tar
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

from .data import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    load_dataset,
    make_loaders,
    positive_weights,
    random_split,
    scaffold_split,
)
from .evaluate import evaluate_all, macro_average, per_task_auc, save_results, tune_thresholds
from .losses import compute_loss, cosine_lr
from .models.baselines import build_baseline
from .models.toxguard import build_toxguard

ABLATIONS = {
    "full":        dict(use_tar=True,  use_ctgf=True,  use_evidential=True),
    "no_tar":      dict(use_tar=False, use_ctgf=True,  use_evidential=True),
    "no_ctgf":     dict(use_tar=True,  use_ctgf=False, use_evidential=True),
    "no_evidence": dict(use_tar=True,  use_ctgf=True,  use_evidential=False),
    "encoder_only": dict(use_tar=False, use_ctgf=False, use_evidential=False),
}


# --------------------------------------------------------------------------- #
# Model construction
# --------------------------------------------------------------------------- #

def build_model(args, num_tasks: int) -> torch.nn.Module:
    if args.model == "toxguard":
        flags = ABLATIONS[args.ablation]
        return build_toxguard(
            in_dim=ATOM_FEAT_DIM,
            edge_dim=BOND_FEAT_DIM,
            num_tasks=num_tasks,
            hidden=args.hidden,
            num_layers=args.num_layers,
            readout_dim=args.readout_dim,
            num_prototypes=args.num_prototypes,
            heads=args.heads,
            dropout=args.dropout,
            **flags,
        )
    return build_baseline(
        args.model,
        in_dim=ATOM_FEAT_DIM,
        edge_dim=BOND_FEAT_DIM,
        num_tasks=num_tasks,
        hidden=args.hidden,
        dropout=args.dropout,
    )


# --------------------------------------------------------------------------- #
# Epoch loops
# --------------------------------------------------------------------------- #

def train_one_epoch(
    model, loader, optimizer, device, pos_weight, global_step: int,
    total_steps: int, args, anneal_coef: float,
) -> Tuple[float, int]:
    model.train()
    running, n_batches = 0.0, 0

    for batch in tqdm(loader, desc="train", leave=False):
        batch = batch.to(device)
        lr = cosine_lr(global_step, total_steps, args.lr,
                       warmup_steps=args.warmup_steps)
        for group in optimizer.param_groups:
            group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        out = model(batch)
        target = batch.y.view(-1, model.num_tasks if hasattr(model, "num_tasks")
                              else out["prob"].shape[1])
        mask = batch.y_mask.view(target.shape)
        loss = compute_loss(
            out, target, mask,
            pos_weight=pos_weight if args.class_weight else None,
            anneal_coef=anneal_coef, lambda_kl=args.lambda_kl,
        )
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

        running += float(loss.item())
        n_batches += 1
        global_step += 1

    return running / max(1, n_batches), global_step


@torch.no_grad()
def predict(model, loader, device, num_tasks: int):
    """Return (y_true, y_prob, mask, uncertainty) as numpy arrays."""
    model.eval()
    Y, P, M, U = [], [], [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch)
        Y.append(batch.y.view(-1, num_tasks).cpu().numpy())
        M.append(batch.y_mask.view(-1, num_tasks).cpu().numpy())
        P.append(out["prob"].detach().cpu().numpy())
        U.append(out["uncertainty"].detach().cpu().numpy())
    return (
        np.concatenate(Y), np.concatenate(P),
        np.concatenate(M).astype(bool), np.concatenate(U),
    )


# --------------------------------------------------------------------------- #
# Checkpointing
# --------------------------------------------------------------------------- #

def save_ckpt(path: str, model, optimizer, epoch: int, global_step: int,
              best_auc: float, args, bad_epochs: int) -> None:
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_auc": best_auc,
        "bad_epochs": bad_epochs,
        "args": vars(args),
    }, path)


def load_ckpt(path: str, model, optimizer, device) -> Dict:
    ck = torch.load(path, map_location=device)
    model.load_state_dict(ck["model"])
    if optimizer is not None and "optimizer" in ck:
        optimizer.load_state_dict(ck["optimizer"])
    print(f"[ckpt] resumed {path} at epoch {ck['epoch']} "
          f"(best val ROC-AUC {ck['best_auc']:.4f})")
    return ck


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description="Train ToxGuard-GNN or a baseline")
    ap.add_argument("--model", default="toxguard",
                    choices=["toxguard", "gcn", "gat", "gin", "mpnn", "attentivefp"])
    ap.add_argument("--ablation", default="full", choices=list(ABLATIONS))
    ap.add_argument("--dataset", default="tox21",
                    choices=["tox21", "clintox", "sider", "toxcast", "bbbp"])
    ap.add_argument("--split", default="scaffold", choices=["scaffold", "random"])
    ap.add_argument("--max_tasks", type=int, default=None,
                    help="cap the number of endpoints (useful for ToxCast)")

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--grad_clip", type=float, default=5.0)
    ap.add_argument("--patience", type=int, default=20)

    ap.add_argument("--hidden", type=int, default=300)
    ap.add_argument("--num_layers", type=int, default=5)
    ap.add_argument("--readout_dim", type=int, default=256)
    ap.add_argument("--num_prototypes", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lambda_kl", type=float, default=0.1)
    ap.add_argument("--anneal_epochs", type=int, default=20)

    ap.add_argument("--class_weight", dest="class_weight", action="store_true",
                    default=True)
    ap.add_argument("--no_class_weight", dest="class_weight", action="store_false")

    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--run_name", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--num_workers", type=int, default=2)
    args = ap.parse_args()

    run = args.run_name or f"{args.model}_{args.ablation}_{args.dataset}_s{args.seed}"
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.results_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[setup] run={run} device={device}")

    # ----- data -----
    ds = load_dataset(args.dataset, root=args.data_root, max_tasks=args.max_tasks)
    if args.split == "scaffold":
        tr, va, te = scaffold_split(ds, seed=args.seed)
    else:
        tr, va, te = random_split(ds, seed=args.seed)
    train_loader, valid_loader, test_loader = make_loaders(
        tr, va, te, batch_size=args.batch_size, num_workers=args.num_workers
    )
    pos_weight = positive_weights(tr, ds.num_tasks).to(device)

    # ----- model -----
    model = build_model(args, ds.num_tasks).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[setup] {args.model}/{args.ablation}: {n_params:,} trainable parameters")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    start_epoch, global_step, best_auc, bad_epochs = 0, 0, -np.inf, 0
    last_path = os.path.join(args.ckpt_dir, f"{run}_last.pt")
    best_path = os.path.join(args.ckpt_dir, f"{run}_best.pt")
    if args.resume and os.path.exists(last_path):
        ck = load_ckpt(last_path, model, optimizer, device)
        start_epoch = ck["epoch"] + 1
        global_step = ck["global_step"]
        best_auc = ck["best_auc"]
        bad_epochs = ck.get("bad_epochs", 0)

    total_steps = max(1, args.epochs * len(train_loader))
    history = []

    # ----- training -----
    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        anneal = min(1.0, (epoch + 1) / max(1, args.anneal_epochs))
        loss, global_step = train_one_epoch(
            model, train_loader, optimizer, device, pos_weight,
            global_step, total_steps, args, anneal,
        )

        yv, pv, mv, _ = predict(model, valid_loader, device, ds.num_tasks)
        val_auc = macro_average(per_task_auc(yv, pv, mv, "roc"))
        history.append({"epoch": epoch, "train_loss": loss, "val_roc_auc": val_auc})
        print(f"[epoch {epoch + 1}/{args.epochs}] loss={loss:.4f} "
              f"val ROC-AUC={val_auc:.4f} ({time.time() - t0:.1f}s)")

        save_ckpt(last_path, model, optimizer, epoch, global_step, best_auc,
                  args, bad_epochs)
        if val_auc > best_auc:
            best_auc, bad_epochs = val_auc, 0
            save_ckpt(best_path, model, optimizer, epoch, global_step, best_auc,
                      args, bad_epochs)
            print(f"[epoch {epoch + 1}] new best, checkpoint saved")
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[early stop] no improvement for {args.patience} epochs")
                break

    # ----- final evaluation on the best checkpoint -----
    if os.path.exists(best_path):
        load_ckpt(best_path, model, None, device)

    yv, pv, mv, uv = predict(model, valid_loader, device, ds.num_tasks)
    thresholds = tune_thresholds(yv, pv, mv)          # tuned on validation only
    yt, pt, mt, ut = predict(model, test_loader, device, ds.num_tasks)

    results = evaluate_all(yt, pt, mt, uncertainty=ut,
                           task_names=ds.task_names, thresholds=thresholds)
    results.update({
        "run": run, "model": args.model, "ablation": args.ablation,
        "dataset": args.dataset, "split": args.split, "seed": args.seed,
        "n_parameters": int(n_params), "best_val_roc_auc": float(best_auc),
        "history": history, "config": vars(args),
    })

    save_results(results, os.path.join(args.results_dir, f"{run}.json"))
    np.savez_compressed(
        os.path.join(args.results_dir, f"{run}_preds.npz"),
        y_true=yt, y_prob=pt, mask=mt, uncertainty=ut,
        task_names=np.array(ds.task_names, dtype=object),
    )

    print(json.dumps({k: v for k, v in results.items()
                      if k in ("roc_auc", "prc_auc", "balanced_accuracy",
                               "mcc", "ece", "brier")}, indent=2))


if __name__ == "__main__":
    main()

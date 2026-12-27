"""
One-command reproduction of every number in the paper.

What it does, in order:

  1. Trains the proposed model and all five graph baselines on the chosen
     dataset, over `--seeds` scaffold splits.
  2. Fits the two fingerprint baselines (ECFP4+RF, ECFP4+SVM) on the same
     splits.
  3. Runs the four ablations of the proposed model.
  4. Computes the paired bootstrap of Ours against every baseline.
  5. Runs the toxicophore attribution analysis.
  6. Writes `results/summary_<dataset>.json` plus LaTeX tabular bodies for
     Tables III-VII of the manuscript.

On Kaggle this is ~6-9 h for Tox21 with 3 seeds on a P100; use
`--seeds 1 --epochs 60` for a first pass, then the full grid. Everything is
checkpointed per epoch, so a session that times out can be resumed.

    python run_all.py --dataset tox21 --seeds 3 --epochs 100
    python run_all.py --dataset tox21 --stage bootstrap   # re-run just step 4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from typing import Dict, List

import numpy as np

from src.data import load_dataset, make_loaders, scaffold_split
from src.evaluate import comparison_table, paired_bootstrap, save_results

GRAPH_MODELS = ["toxguard", "gin", "gcn", "gat", "mpnn", "attentivefp"]
ABLATION_RUNS = ["no_tar", "no_ctgf", "no_evidence", "encoder_only"]

# set from the command line in main(); every path below is built from these so
# a test run can be pointed at scratch directories
PATHS = {"data": "data", "results": "results", "ckpt": "checkpoints"}


def run_training(model: str, dataset: str, seed: int, epochs: int,
                 ablation: str = "full", extra: List[str] | None = None) -> str:
    run = f"{model}_{ablation}_{dataset}_s{seed}"
    path = f"{PATHS['results']}/{run}.json"
    if os.path.exists(path):
        print(f"[skip] {run} already has results")
        return path
    cmd = [
        sys.executable, "-m", "src.train",
        "--model", model, "--ablation", ablation, "--dataset", dataset,
        "--seed", str(seed), "--epochs", str(epochs), "--resume",
        "--data_root", PATHS["data"], "--results_dir", PATHS["results"],
        "--ckpt_dir", PATHS["ckpt"],
    ] + (extra or []) + (["--batch_size", "32"] if model == "mpnn" and dataset != "tox21" else [])
    print(f"[run ] {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    return path


def run_fingerprint_baselines(dataset: str, seed: int) -> Dict[str, str]:
    """Fit ECFP4+RF and ECFP4+SVM and store predictions in the same format."""
    from src.evaluate import evaluate_all
    from src.models.baselines_fp import (
        fit_predict_rf, fit_predict_svm, labels_and_mask,
    )

    out_paths = {}
    ds = load_dataset(dataset, root=PATHS["data"])
    tr, va, te = scaffold_split(ds, seed=seed)
    y_true, mask = labels_and_mask(te)

    for name, fn in (("ecfp_rf", fit_predict_rf), ("ecfp_svm", fit_predict_svm)):
        run = f"{name}_{dataset}_s{seed}"
        path = f"{PATHS['results']}/{run}.json"
        if os.path.exists(path):
            print(f"[skip] {run}")
            out_paths[name] = path
            continue
        print(f"[run ] {run}")
        prob = fn(tr, te, ds.num_tasks, seed=seed)
        res = evaluate_all(y_true, prob, mask, task_names=ds.task_names)
        res.update({"run": run, "model": name, "dataset": dataset, "seed": seed})
        save_results(res, path)
        np.savez_compressed(
            f"{PATHS['results']}/{run}_preds.npz",
            y_true=y_true, y_prob=prob, mask=mask,
            uncertainty=np.zeros_like(prob),
        )
        out_paths[name] = path
    return out_paths


def aggregate_seeds(dataset: str, models: List[str], seeds: List[int],
                    ablation: str = "full") -> Dict[str, Dict]:
    """Mean +/- std over seeds for each model, which is what the tables report."""
    agg: Dict[str, Dict] = {}
    keys = ["roc_auc", "prc_auc", "balanced_accuracy", "mcc", "ece", "brier"]
    for m in models:
        rows = []
        for s in seeds:
            tag = f"{m}_{ablation}_{dataset}_s{s}" if m in GRAPH_MODELS \
                else f"{m}_{dataset}_s{s}"
            p = f"{PATHS['results']}/{tag}.json"
            if os.path.exists(p):
                rows.append(json.load(open(p)))
        if not rows:
            continue
        entry = {}
        for k in keys:
            vals = [r[k] for r in rows if k in r and r[k] == r[k]]
            entry[k] = float(np.mean(vals)) if vals else float("nan")
            entry[f"{k}_std"] = float(np.std(vals)) if vals else float("nan")
        aurcs = [
            r["selective_prediction"]["aurc"] for r in rows
            if isinstance(r.get("selective_prediction"), dict)
        ]
        if aurcs:
            entry["aurc"] = float(np.mean(aurcs))
        entry["n_seeds"] = len(rows)
        entry["n_parameters"] = rows[0].get("n_parameters")
        agg[m] = entry
    return agg


def run_bootstrap(dataset: str, seed: int, ours: str = "toxguard") -> Dict:
    """Paired bootstrap of Ours vs each baseline on the test split."""
    def load(tag):
        p = f"{PATHS['results']}/{tag}_preds.npz"
        return np.load(p, allow_pickle=True) if os.path.exists(p) else None

    a = load(f"{ours}_full_{dataset}_s{seed}")
    if a is None:
        raise SystemExit(f"no predictions for {ours}; train it first")

    comparisons = {}
    for m in GRAPH_MODELS[1:]:
        b = load(f"{m}_full_{dataset}_s{seed}")
        if b is None:
            continue
        comparisons[m] = paired_bootstrap(
            a["y_true"], a["mask"].astype(bool), a["y_prob"], b["y_prob"], seed=seed
        )
    for m in ("ecfp_rf", "ecfp_svm"):
        b = load(f"{m}_{dataset}_s{seed}")
        if b is None:
            continue
        comparisons[m] = paired_bootstrap(
            a["y_true"], a["mask"].astype(bool), a["y_prob"], b["y_prob"], seed=seed
        )
    for abl in ABLATION_RUNS:
        b = load(f"toxguard_{abl}_{dataset}_s{seed}")
        if b is None:
            continue
        comparisons[f"ablation:{abl}"] = paired_bootstrap(
            a["y_true"], a["mask"].astype(bool), a["y_prob"], b["y_prob"], seed=seed
        )
    return comparisons


def run_attribution(dataset: str, seed: int, epochs: int) -> Dict:
    """Load the best ToxGuard checkpoint and run the toxicophore analysis."""
    import torch

    from src.attribution import (
        alert_enrichment, attention_for_batch, prototype_specialisation,
        split_by_molecule,
    )
    from src.models.toxguard import build_toxguard
    from src.data import ATOM_FEAT_DIM, BOND_FEAT_DIM

    ckpt = f"{PATHS['ckpt']}/toxguard_full_{dataset}_s{seed}_best.pt"
    if not os.path.exists(ckpt):
        print(f"[attr] no checkpoint at {ckpt}, skipping")
        return {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = load_dataset(dataset, root=PATHS["data"])
    _, _, te = scaffold_split(ds, seed=seed)
    # build the test loader directly: make_loaders expects three non-empty
    # partitions and its shuffled train sampler rejects an empty list
    from torch_geometric.loader import DataLoader
    test_loader = DataLoader(te, batch_size=128, shuffle=False, num_workers=0)

    state = torch.load(ckpt, map_location=device)
    cfg = state.get("args", {})
    model = build_toxguard(
        ATOM_FEAT_DIM, BOND_FEAT_DIM, ds.num_tasks,
        hidden=cfg.get("hidden", 300), num_layers=cfg.get("num_layers", 5),
        readout_dim=cfg.get("readout_dim", 256),
        num_prototypes=cfg.get("num_prototypes", 8), heads=cfg.get("heads", 4),
    ).to(device)
    model.load_state_dict(state["model"])

    all_smiles, all_attn = [], []
    for batch in test_loader:
        alpha, gid, smiles = attention_for_batch(model, batch, device)
        all_attn += split_by_molecule(alpha, gid)
        all_smiles += smiles

    out = {
        "alert_enrichment": alert_enrichment(all_smiles, all_attn),
        "prototype_labels": prototype_specialisation(all_smiles, all_attn),
    }
    save_results(out, f"{PATHS['results']}/attribution_{dataset}_s{seed}.json")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tox21",
                    choices=["tox21", "clintox", "sider", "toxcast", "bbbp"])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--data_root", default="data")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--stage", default="all",
                    choices=["all", "train", "fp", "ablation", "bootstrap",
                             "attribution", "summary"])
    args = ap.parse_args()

    PATHS.update({"data": args.data_root, "results": args.results_dir,
                  "ckpt": args.ckpt_dir})
    os.makedirs(PATHS["results"], exist_ok=True)
    os.makedirs(PATHS["ckpt"], exist_ok=True)
    seeds = list(range(args.seeds))

    if args.stage in ("all", "train"):
        for seed in seeds:
            for m in GRAPH_MODELS:
                run_training(m, args.dataset, seed, args.epochs)

    if args.stage in ("all", "fp"):
        for seed in seeds:
            run_fingerprint_baselines(args.dataset, seed)

    if args.stage in ("all", "ablation"):
        for abl in ABLATION_RUNS:
            run_training("toxguard", args.dataset, 0, args.epochs, ablation=abl)

    summary: Dict[str, object] = {}

    if args.stage in ("all", "bootstrap", "summary"):
        try:
            summary["bootstrap"] = run_bootstrap(args.dataset, 0)
        except SystemExit as exc:
            print(exc)

    if args.stage in ("all", "attribution"):
        summary["attribution"] = run_attribution(args.dataset, 0, args.epochs)

    main_models = GRAPH_MODELS + ["ecfp_rf", "ecfp_svm"]
    summary["main_comparison"] = aggregate_seeds(args.dataset, main_models, seeds)
    summary["ablation"] = {
        abl: aggregate_seeds(args.dataset, ["toxguard"], [0], ablation=abl)
        .get("toxguard", {})
        for abl in ["full"] + ABLATION_RUNS
    }

    save_results(summary, f"{PATHS['results']}/summary_{args.dataset}.json")

    print("\n% ---- LaTeX body, Table: main comparison ----")
    print(comparison_table({
        k: v for k, v in summary["main_comparison"].items()
        if "roc_auc" in v
    }))


if __name__ == "__main__":
    main()

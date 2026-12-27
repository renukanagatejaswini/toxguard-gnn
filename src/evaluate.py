"""
Metrics for ToxGuard-GNN.

Everything is masked to observed labels and averaged over tasks (the
MoleculeNet convention), and every function returns plain Python types so the
results can be dumped to JSON and pasted straight into the paper tables.

    roc_auc / prc_auc        per-task and macro-averaged
    balanced_accuracy, mcc   threshold metrics at a validation-tuned cutoff
    expected_calibration_error (ECE) and Brier score
    coverage_risk_curve      selective prediction: AUC of risk vs coverage
    paired_bootstrap         significance test of Ours vs each baseline
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    matthews_corrcoef,
    roc_auc_score,
)


# --------------------------------------------------------------------------- #
# Core discrimination metrics
# --------------------------------------------------------------------------- #

def _valid_task(y: np.ndarray, m: np.ndarray) -> bool:
    """A task is scoreable only if it has both classes among observed labels."""
    yy = y[m]
    return yy.size > 0 and 0 < yy.sum() < yy.size


def per_task_auc(
    y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray, kind: str = "roc"
) -> List[Optional[float]]:
    """ROC-AUC or PRC-AUC for each task; None for tasks that are not scoreable."""
    out: List[Optional[float]] = []
    for t in range(y_true.shape[1]):
        y, p, m = y_true[:, t], y_prob[:, t], mask[:, t]
        if not _valid_task(y, m):
            out.append(None)
            continue
        fn = roc_auc_score if kind == "roc" else average_precision_score
        out.append(float(fn(y[m], p[m])))
    return out


def macro_average(values: Sequence[Optional[float]]) -> float:
    v = [x for x in values if x is not None]
    return float(np.mean(v)) if v else float("nan")


def tune_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray,
    objective: str = "balanced_accuracy",
) -> np.ndarray:
    """Per-task decision threshold chosen on the *validation* split only."""
    T = y_true.shape[1]
    thresholds = np.full(T, 0.5)
    grid = np.linspace(0.02, 0.98, 49)
    for t in range(T):
        y, p, m = y_true[:, t], y_prob[:, t], mask[:, t]
        if not _valid_task(y, m):
            continue
        best, best_thr = -np.inf, 0.5
        for thr in grid:
            pred = (p[m] >= thr).astype(int)
            if objective == "mcc":
                score = matthews_corrcoef(y[m], pred)
            else:
                score = balanced_accuracy_score(y[m], pred)
            if score > best:
                best, best_thr = score, thr
        thresholds[t] = best_thr
    return thresholds


def threshold_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    T = y_true.shape[1]
    thr = np.full(T, 0.5) if thresholds is None else thresholds
    bal, mcc = [], []
    for t in range(T):
        y, p, m = y_true[:, t], y_prob[:, t], mask[:, t]
        if not _valid_task(y, m):
            continue
        pred = (p[m] >= thr[t]).astype(int)
        bal.append(balanced_accuracy_score(y[m], pred))
        mcc.append(matthews_corrcoef(y[m], pred))
    return {
        "balanced_accuracy": float(np.mean(bal)) if bal else float("nan"),
        "mcc": float(np.mean(mcc)) if mcc else float("nan"),
    }


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #

def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray, n_bins: int = 15
) -> float:
    """Macro ECE: equal-width binning of the predicted probability, per task."""
    eces = []
    for t in range(y_true.shape[1]):
        y, p, m = y_true[:, t], y_prob[:, t], mask[:, t]
        if not _valid_task(y, m):
            continue
        y, p = y[m], p[m]
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        idx = np.digitize(p, bins[1:-1], right=False)
        ece = 0.0
        for b in range(n_bins):
            sel = idx == b
            if sel.sum() == 0:
                continue
            conf = p[sel].mean()
            acc = y[sel].mean()
            ece += (sel.sum() / p.size) * abs(acc - conf)
        eces.append(ece)
    return float(np.mean(eces)) if eces else float("nan")


def macro_brier(y_true: np.ndarray, y_prob: np.ndarray, mask: np.ndarray) -> float:
    scores = []
    for t in range(y_true.shape[1]):
        y, p, m = y_true[:, t], y_prob[:, t], mask[:, t]
        if not _valid_task(y, m):
            continue
        scores.append(brier_score_loss(y[m], np.clip(p[m], 0.0, 1.0)))
    return float(np.mean(scores)) if scores else float("nan")


# --------------------------------------------------------------------------- #
# Selective prediction
# --------------------------------------------------------------------------- #

def coverage_risk_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    uncertainty: np.ndarray,
    coverages: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5),
) -> Dict[str, object]:
    """Risk (1 - ROC-AUC) as a function of retained coverage.

    Predictions are ranked by the model's own uncertainty; at coverage c the
    most uncertain (1 - c) fraction is abstained on. A model whose uncertainty
    is informative shows monotonically falling risk. Reported as the table in
    Section V and summarised by the area under the curve (lower is better).
    """
    rows = []
    flat_u = uncertainty[mask]
    for c in coverages:
        if c >= 1.0:
            keep = mask.copy()
        else:
            cutoff = np.quantile(flat_u, c)
            keep = mask & (uncertainty <= cutoff)
        aucs = per_task_auc(y_true, y_prob, keep, kind="roc")
        auc = macro_average(aucs)
        rows.append({
            "coverage": float(c),
            "n_retained": int(keep.sum()),
            "roc_auc": auc,
            "risk": float(1.0 - auc) if auc == auc else float("nan"),
        })
    risks = [r["risk"] for r in rows if r["risk"] == r["risk"]]
    covs = [r["coverage"] for r in rows if r["risk"] == r["risk"]]
    # np.trapz was removed in NumPy 2.0 and renamed np.trapezoid
    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    aurc = float(_trap(risks[::-1], covs[::-1])) if len(risks) > 1 else float("nan")
    return {"curve": rows, "aurc": aurc}


# --------------------------------------------------------------------------- #
# Significance testing
# --------------------------------------------------------------------------- #

def fast_roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based ROC-AUC (Mann-Whitney U), tie-corrected.

    Equivalent to sklearn's roc_auc_score but without the per-call validation
    overhead, which matters because the paired bootstrap evaluates this
    O(n_boot * n_tasks * n_models) times.
    """
    n = y.size
    if n == 0:
        return float("nan")
    n_pos = float(y.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    # average ranks within tied groups so tied scores contribute 0.5
    ps = p[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and ps[j] == ps[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _macro_fast_auc(y_true: np.ndarray, prob: np.ndarray, mask: np.ndarray) -> float:
    vals = []
    for t in range(y_true.shape[1]):
        m = mask[:, t]
        if not m.any():
            continue
        a = fast_roc_auc(y_true[m, t], prob[m, t])
        if a == a:
            vals.append(a)
    return float(np.mean(vals)) if vals else float("nan")


def paired_bootstrap(
    y_true: np.ndarray,
    mask: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    metric: str = "roc",
) -> Dict[str, float]:
    """Paired bootstrap over molecules: is model A better than model B?

    Resamples molecules (not label entries) with replacement, so the two models
    are always compared on the same resample. Returns the observed difference,
    a 95% percentile interval, and a two-sided p-value.
    """
    rng = np.random.RandomState(seed)
    n = y_true.shape[0]

    if metric == "roc":
        def score(p, idx):
            return _macro_fast_auc(y_true[idx], p[idx], mask[idx])
    else:
        def score(p, idx):
            return macro_average(
                per_task_auc(y_true[idx], p[idx], mask[idx], kind=metric)
            )

    obs = score(prob_a, np.arange(n)) - score(prob_b, np.arange(n))

    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n, size=n)
        diffs[b] = score(prob_a, idx) - score(prob_b, idx)

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # two-sided p-value by the proportion of resamples on the other side of 0
    p = 2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "delta": float(obs),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": float(min(1.0, p)),
        "n_boot": int(n_boot),
    }


# --------------------------------------------------------------------------- #
# One-call evaluation + JSON persistence
# --------------------------------------------------------------------------- #

def evaluate_all(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mask: np.ndarray,
    uncertainty: Optional[np.ndarray] = None,
    task_names: Optional[List[str]] = None,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    roc = per_task_auc(y_true, y_prob, mask, "roc")
    prc = per_task_auc(y_true, y_prob, mask, "prc")
    res: Dict[str, object] = {
        "roc_auc": macro_average(roc),
        "prc_auc": macro_average(prc),
        "ece": expected_calibration_error(y_true, y_prob, mask),
        "brier": macro_brier(y_true, y_prob, mask),
        "per_task_roc_auc": {
            (task_names[i] if task_names else f"task_{i}"): roc[i]
            for i in range(len(roc))
        },
        "per_task_prc_auc": {
            (task_names[i] if task_names else f"task_{i}"): prc[i]
            for i in range(len(prc))
        },
        "n_molecules": int(y_true.shape[0]),
        "n_observed_labels": int(mask.sum()),
    }
    res.update(threshold_metrics(y_true, y_prob, mask, thresholds))
    if uncertainty is not None and np.isfinite(uncertainty).all() and uncertainty.std() > 0:
        res["selective_prediction"] = coverage_risk_curve(
            y_true, y_prob, mask, uncertainty
        )
    return res


def save_results(results: Dict, path: str) -> None:
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2, default=float)
    print(f"[eval] wrote {path}")


def load_results(path: str) -> Dict:
    with open(path) as fh:
        return json.load(fh)


def comparison_table(results_by_model: Dict[str, Dict]) -> str:
    """Render the main comparison as a LaTeX tabular body for the manuscript."""
    lines = []
    for name, r in results_by_model.items():
        # accept either a single run's nested block or an aggregated entry
        if "aurc" in r:
            aurc = r["aurc"]
        else:
            sel = r.get("selective_prediction", {})
            aurc = sel.get("aurc", float("nan")) if isinstance(sel, dict) \
                else float("nan")
        lines.append(
            f"{name} & {r['roc_auc']:.4f} & {r['prc_auc']:.4f} & "
            f"{r['balanced_accuracy']:.4f} & {r['mcc']:.4f} & "
            f"{r['ece']:.4f} & {aurc:.4f} \\\\"
        )
    return "\n".join(lines)

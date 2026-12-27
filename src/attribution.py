"""
Substructure attribution for ToxGuard-GNN.

The Toxicophore Attention Readout gives, for every molecule, an attention map
alpha in R^{K x n_atoms}. This module turns that map into the two artefacts the
paper reports:

  1. Per-atom attribution scores, exportable as an annotated SMILES / SVG so a
     medicinal chemist can see which atoms drove a prediction.

  2. A quantitative check against curated structural alerts. Each learnable
     prototype is matched against a SMARTS library of known toxicophores
     (nitroaromatic, aromatic amine, Michael acceptor, epoxide, quinone, ...).
     The reported metric is *alert enrichment*: the mean attention mass that a
     prototype places on atoms belonging to a matched alert, divided by the
     mass expected if attention were uniform over the molecule. A value above
     1 means the prototype has learned to look at the alert.

The SMARTS set below is a compact, widely used subset of the structural-alert
literature (Kazius/Bruijne mutagenicity alerts, Brenk filters and the PAINS
families). It is intended as evidence that the attention is chemically
meaningful, not as a complete alert system.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem.Draw import rdMolDraw2D

RDLogger.DisableLog("rdApp.*")


TOXICOPHORE_SMARTS: Dict[str, str] = {
    "nitroaromatic":        "[a][N+](=O)[O-]",
    "aromatic_nitro":       "c[N+](=O)[O-]",
    "aromatic_amine":       "[NX3;H2,H1;!$(NC=O)]c",
    "aromatic_azo":         "c[N]=[N]c",
    "nitroso":              "[NX2]=O",
    "epoxide":              "C1OC1",
    "aziridine":            "C1NC1",
    "michael_acceptor":     "[CX3]=[CX3][CX3]=O",
    "quinone":              "O=C1C=CC(=O)C=C1",
    "aldehyde":             "[CX3H1](=O)[#6]",
    "acyl_halide":          "[CX3](=O)[F,Cl,Br,I]",
    "alkyl_halide":         "[CX4][Cl,Br,I]",
    "hydrazine":            "[NX3][NX3]",
    "thiocarbonyl":         "[#6]=[SX1]",
    "isocyanate":           "[NX2]=[CX2]=[OX1]",
    "polyhalogenated_ring": "c1c([F,Cl,Br,I])c([F,Cl,Br,I])ccc1",
    "sulfonate_ester":      "[#6]S(=O)(=O)O[#6]",
    "beta_lactam":          "C1C(=O)NC1",
    "anilide":              "c[NX3][CX3]=O",
    "phenol":               "c[OX2H1]",
}

_COMPILED = {name: Chem.MolFromSmarts(sma) for name, sma in TOXICOPHORE_SMARTS.items()}
_COMPILED = {k: v for k, v in _COMPILED.items() if v is not None}


# --------------------------------------------------------------------------- #
# Extracting attention
# --------------------------------------------------------------------------- #

@torch.no_grad()
def attention_for_batch(model, batch, device) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Run the model with attention export.

    Returns
    -------
    alpha      : (N_atoms_total, K) attention weights
    graph_id   : (N_atoms_total,)   which molecule each atom belongs to
    smiles     : list of SMILES, one per molecule in the batch
    """
    model.eval()
    batch = batch.to(device)
    out = model(batch, return_attention=True)
    alpha = out.get("atom_attention")
    if alpha is None:
        raise RuntimeError("model has no toxicophore attention (use_tar=False?)")
    smiles = batch.smiles if isinstance(batch.smiles, list) else [batch.smiles]
    return (
        alpha.detach().cpu().numpy(),
        batch.batch.detach().cpu().numpy(),
        list(smiles),
    )


def split_by_molecule(alpha: np.ndarray, graph_id: np.ndarray) -> List[np.ndarray]:
    """Split a packed (N, K) attention array into one (n_atoms_i, K) per molecule."""
    return [alpha[graph_id == g] for g in np.unique(graph_id)]


# --------------------------------------------------------------------------- #
# Alert enrichment
# --------------------------------------------------------------------------- #

def match_alerts(smiles: str) -> Dict[str, List[int]]:
    """Atom indices covered by each structural alert present in the molecule."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    hits: Dict[str, List[int]] = {}
    for name, patt in _COMPILED.items():
        matches = mol.GetSubstructMatches(patt)
        if matches:
            idx = sorted({a for m in matches for a in m})
            hits[name] = idx
    return hits


def alert_enrichment(
    smiles_list: List[str],
    attn_per_mol: List[np.ndarray],
) -> Dict[str, object]:
    """Attention mass on alert atoms, normalised by the uniform expectation.

    enrichment = (mass on alert atoms / n_alert_atoms) /
                 (total mass / n_atoms)              -> 1.0 means uninformative
    """
    per_alert: Dict[str, List[float]] = defaultdict(list)
    per_prototype: Dict[int, List[float]] = defaultdict(list)
    n_matched = 0

    for smi, attn in zip(smiles_list, attn_per_mol):
        hits = match_alerts(smi)
        if not hits or attn.size == 0:
            continue
        n_matched += 1
        n_atoms, K = attn.shape
        for name, idx in hits.items():
            idx = [i for i in idx if i < n_atoms]
            if not idx:
                continue
            for k in range(K):
                a = attn[:, k]
                total = a.sum()
                if total <= 0:
                    continue
                mass = a[idx].sum()
                enr = (mass / len(idx)) / (total / n_atoms)
                per_alert[name].append(float(enr))
                per_prototype[k].append(float(enr))

    return {
        "n_molecules_with_alerts": n_matched,
        "per_alert_mean_enrichment": {
            k: float(np.mean(v)) for k, v in sorted(per_alert.items())
        },
        "per_prototype_mean_enrichment": {
            int(k): float(np.mean(v)) for k, v in sorted(per_prototype.items())
        },
        "overall_mean_enrichment": float(
            np.mean([x for v in per_alert.values() for x in v])
        ) if per_alert else float("nan"),
    }


def prototype_specialisation(
    smiles_list: List[str], attn_per_mol: List[np.ndarray]
) -> Dict[int, str]:
    """Label each prototype with the alert it attends to most strongly.

    This is what Table (prototype interpretation) in Section V reports: it
    turns the K learned queries into named chemical concepts.
    """
    scores: Dict[int, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for smi, attn in zip(smiles_list, attn_per_mol):
        hits = match_alerts(smi)
        if not hits or attn.size == 0:
            continue
        n_atoms, K = attn.shape
        for name, idx in hits.items():
            idx = [i for i in idx if i < n_atoms]
            if not idx:
                continue
            for k in range(K):
                a = attn[:, k]
                tot = a.sum()
                if tot > 0:
                    scores[k][name].append(
                        float((a[idx].sum() / len(idx)) / (tot / n_atoms))
                    )
    labels = {}
    for k, d in scores.items():
        means = {name: float(np.mean(v)) for name, v in d.items() if len(v) >= 5}
        if means:
            best = max(means, key=means.get)
            labels[int(k)] = f"{best} (enrichment {means[best]:.2f})"
    return dict(sorted(labels.items()))


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #

def draw_attribution(
    smiles: str,
    atom_scores: np.ndarray,
    out_path: str,
    size: Tuple[int, int] = (500, 400),
    legend: str = "",
) -> Optional[str]:
    """Render a molecule with per-atom attention as a colour overlay (SVG)."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    s = np.asarray(atom_scores, dtype=float)
    if s.size != mol.GetNumAtoms():
        s = np.resize(s, mol.GetNumAtoms())
    if s.max() > s.min():
        s = (s - s.min()) / (s.max() - s.min())
    else:
        s = np.zeros_like(s)

    colors = {i: (1.0, 1.0 - float(v), 1.0 - float(v)) for i, v in enumerate(s)}
    drawer = rdMolDraw2D.MolDraw2DSVG(*size)
    rdMolDraw2D.PrepareAndDrawMolecule(
        drawer, mol,
        highlightAtoms=list(range(mol.GetNumAtoms())),
        highlightAtomColors=colors,
        legend=legend,
    )
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    with open(out_path, "w") as fh:
        fh.write(svg)
    return out_path


def export_case_studies(
    model, loader, device, task_index: int, out_dir: str = "figures",
    top_n: int = 6, task_name: str = "",
) -> List[dict]:
    """Pick the highest-confidence actives and draw their attribution maps.

    These become the qualitative figure in Section V and the worked examples in
    Section VI (clinical implications).
    """
    import os
    os.makedirs(out_dir, exist_ok=True)

    records = []
    for batch in loader:
        alpha, gid, smiles = attention_for_batch(model, batch, device)
        per_mol = split_by_molecule(alpha, gid)
        with torch.no_grad():
            out = model(batch.to(device))
        prob = out["prob"][:, task_index].detach().cpu().numpy()
        unc = out["uncertainty"][:, task_index].detach().cpu().numpy()
        y = batch.y.view(prob.shape[0], -1)[:, task_index].cpu().numpy()
        m = batch.y_mask.view(prob.shape[0], -1)[:, task_index].cpu().numpy()
        for i, smi in enumerate(smiles):
            if not m[i]:
                continue
            records.append({
                "smiles": smi, "prob": float(prob[i]),
                "uncertainty": float(unc[i]), "label": float(y[i]),
                "attn": per_mol[i],
            })

    actives = [r for r in records if r["label"] == 1.0]
    actives.sort(key=lambda r: -r["prob"])
    chosen = actives[:top_n]

    summary = []
    for j, r in enumerate(chosen):
        scores = r["attn"].max(axis=1)      # strongest prototype per atom
        path = f"{out_dir}/case_{task_name or task_index}_{j + 1}.svg"
        draw_attribution(
            r["smiles"], scores, path,
            legend=f"p(active)={r['prob']:.2f}  u={r['uncertainty']:.3f}",
        )
        summary.append({
            "rank": j + 1, "smiles": r["smiles"], "prob": r["prob"],
            "uncertainty": r["uncertainty"], "svg": path,
            "alerts": list(match_alerts(r["smiles"]).keys()),
        })
        print(f"[attr] case {j + 1}: {r['smiles']} -> {path}")
    return summary

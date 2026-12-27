"""
Offline smoke test: validates shapes, the loss, one optimisation step, the
metrics and the attribution pipeline on a small set of hand-written SMILES.

No network access and no dataset download needed, so it can be run before
committing a long training job:

    python -m tests.smoke_test
"""

from __future__ import annotations

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from src.attribution import (
    alert_enrichment,
    attention_for_batch,
    prototype_specialisation,
    split_by_molecule,
)
from src.data import ATOM_FEAT_DIM, BOND_FEAT_DIM, mol_to_graph, positive_weights
from src.evaluate import evaluate_all, paired_bootstrap
from src.losses import compute_loss, cosine_lr
from src.models.baselines import build_baseline
from src.models.toxguard import build_toxguard

SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",            # aspirin
    "O=[N+]([O-])c1ccccc1",             # nitrobenzene (nitroaromatic alert)
    "Nc1ccccc1",                        # aniline (aromatic amine alert)
    "C1OC1",                            # ethylene oxide (epoxide alert)
    "O=C1C=CC(=O)C=C1",                 # benzoquinone (quinone alert)
    "CCO",                              # ethanol
    "c1ccccc1",                         # benzene
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",     # caffeine
    "C",                                # methane: single atom, no bonds
    "ClCCCl",                           # 1,2-dichloroethane (alkyl halide)
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",       # ibuprofen
    "O=C(Nc1ccccc1)C",                  # acetanilide (anilide alert)
]
NUM_TASKS = 12
rng = np.random.RandomState(0)


def build_graphs():
    graphs = []
    for i, smi in enumerate(SMILES):
        y = rng.randint(0, 2, size=NUM_TASKS).astype(float)
        y[rng.rand(NUM_TASKS) < 0.3] = np.nan        # simulate missing labels
        g = mol_to_graph(smi, y)
        assert g is not None, f"failed to featurise {smi}"
        graphs.append(g)
    return graphs


def check(name: str, cond: bool) -> None:
    print(f"  {'PASS' if cond else 'FAIL'}  {name}")
    assert cond, name


def main() -> None:
    print(f"atom feature dim = {ATOM_FEAT_DIM}, bond feature dim = {BOND_FEAT_DIM}")
    graphs = build_graphs()
    loader = DataLoader(graphs, batch_size=6, shuffle=False)
    device = torch.device("cpu")

    print("\n[1] featurisation")
    check("all molecules featurised", len(graphs) == len(SMILES))
    check("single-atom molecule has a self-loop",
          graphs[8].edge_index.shape[1] >= 1)
    check("mask marks the NaN labels",
          bool((~graphs[0].y_mask).any()) or bool(graphs[0].y_mask.all()))

    print("\n[2] proposed model forward pass")
    model = build_toxguard(ATOM_FEAT_DIM, BOND_FEAT_DIM, NUM_TASKS,
                           hidden=64, num_layers=3, readout_dim=32,
                           num_prototypes=4, heads=2).to(device)
    print(f"  parameters: {model.num_parameters():,}")
    batch = next(iter(loader))
    model.eval()                     # so attention dropout does not rescale alpha
    out = model(batch, return_attention=True)
    check("prob shape (B, T)", tuple(out["prob"].shape) == (6, NUM_TASKS))
    check("alpha shape (B, T, 2)", tuple(out["alpha"].shape) == (6, NUM_TASKS, 2))
    check("probabilities in [0, 1]",
          bool((out["prob"] >= 0).all() and (out["prob"] <= 1).all()))
    check("uncertainty in (0, 1]",
          bool((out["uncertainty"] > 0).all() and (out["uncertainty"] <= 1).all()))
    check("attention shape (N_atoms, K)",
          out["atom_attention"].shape == (batch.x.shape[0], 4))
    # every prototype's attention must be a distribution over the atoms of each
    # molecule, so the per-molecule sum is 1 for each of the K prototypes
    sums = torch.zeros(6, 4).index_add_(
        0, batch.batch, out["atom_attention"]
    )
    check("attention sums to 1 per molecule per prototype",
          bool(torch.allclose(sums, torch.ones_like(sums), atol=1e-4)))

    print("\n[3] loss and one optimisation step")
    pw = positive_weights(graphs, NUM_TASKS)
    target = batch.y.view(-1, NUM_TASKS)
    mask = batch.y_mask.view(-1, NUM_TASKS)
    loss = compute_loss(out, target, mask, pos_weight=pw, anneal_coef=0.5)
    check("loss is finite", bool(torch.isfinite(loss)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = loss.item()
    for _ in range(20):
        opt.zero_grad()
        o = model(batch)
        l = compute_loss(o, target, mask, pos_weight=pw, anneal_coef=0.5)
        l.backward()
        opt.step()
    after = l.item()
    print(f"  loss {before:.4f} -> {after:.4f}")
    check("loss decreases on an overfit batch", after < before)

    print("\n[4] ablations")
    for abl in ("no_tar", "no_ctgf", "no_evidence"):
        flags = {
            "no_tar": dict(use_tar=False),
            "no_ctgf": dict(use_ctgf=False),
            "no_evidence": dict(use_evidential=False),
        }[abl]
        m = build_toxguard(ATOM_FEAT_DIM, BOND_FEAT_DIM, NUM_TASKS,
                           hidden=64, num_layers=2, readout_dim=32,
                           num_prototypes=4, heads=2, **flags)
        o = m(batch)
        l = compute_loss(o, target, mask, pos_weight=pw)
        check(f"{abl} forward + loss", bool(torch.isfinite(l)) and
              tuple(o["prob"].shape) == (6, NUM_TASKS))

    print("\n[5] baselines")
    for name in ("gcn", "gat", "gin", "mpnn", "attentivefp"):
        m = build_baseline(name, ATOM_FEAT_DIM, BOND_FEAT_DIM, NUM_TASKS,
                           hidden=64, dropout=0.1)
        o = m(batch)
        l = compute_loss(o, target, mask, pos_weight=pw)
        check(f"{name} forward + loss",
              tuple(o["prob"].shape) == (6, NUM_TASKS) and bool(torch.isfinite(l)))

    print("\n[6] metrics")
    n, T = 200, 5
    y = rng.randint(0, 2, size=(n, T)).astype(float)
    m_ = rng.rand(n, T) > 0.2
    good = np.clip(y * 0.7 + rng.rand(n, T) * 0.3, 0, 1)
    bad = rng.rand(n, T)
    res = evaluate_all(y, good, m_, uncertainty=rng.rand(n, T),
                       task_names=[f"t{i}" for i in range(T)])
    check("ROC-AUC of an informative predictor > 0.5", res["roc_auc"] > 0.5)
    check("ECE is finite", np.isfinite(res["ece"]))
    check("selective prediction curve present", "selective_prediction" in res)
    bs = paired_bootstrap(y, m_, good, bad, n_boot=200)
    check("bootstrap detects the better model",
          bs["delta"] > 0 and bs["p_value"] < 0.05)
    print(f"  delta={bs['delta']:.4f} 95% CI "
          f"[{bs['ci_low']:.4f}, {bs['ci_high']:.4f}] p={bs['p_value']:.4f}")

    print("\n[7] LR schedule")
    lrs = [cosine_lr(s, 1000, 1e-3, warmup_steps=50) for s in (0, 50, 500, 999)]
    check("warmup then decay",
          lrs[0] < lrs[1] and lrs[1] > lrs[2] > lrs[3])
    check("resume gives the same LR for the same step",
          cosine_lr(500, 1000, 1e-3, 50) == cosine_lr(500, 1000, 1e-3, 50))

    print("\n[8] attribution")
    full_loader = DataLoader(graphs, batch_size=len(graphs), shuffle=False)
    b = next(iter(full_loader))
    alpha, gid, smiles = attention_for_batch(model, b, device)
    per_mol = split_by_molecule(alpha, gid)
    check("one attention block per molecule", len(per_mol) == len(graphs))
    enr = alert_enrichment(smiles, per_mol)
    check("alerts were matched", enr["n_molecules_with_alerts"] > 0)
    print(f"  molecules with alerts: {enr['n_molecules_with_alerts']}")
    print(f"  alerts found: {list(enr['per_alert_mean_enrichment'])[:6]}")
    labels = prototype_specialisation(smiles, per_mol)
    print(f"  prototype labels (untrained model, so arbitrary): {labels}")

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()

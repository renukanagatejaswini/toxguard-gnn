# ToxGuard-GNN

Multi-task, uncertainty-aware graph neural network with substructure-level
attribution for molecular toxicity and drug-safety prediction.

This repository contains the full implementation behind the IEEE manuscript in
`paper/`. Every number in Section V of the paper is produced by this code; no
result is estimated or assumed.

---

## 1. What the model is

Four components, each an explicit contribution of the paper:

| Component | File | What it does |
|---|---|---|
| **EGINE encoder** | `src/models/toxguard.py` | Graph isomorphism message passing with bond features projected into the message, residual connections, jumping-knowledge concatenation |
| **Toxicophore Attention Readout (TAR)** | `src/models/toxguard.py` | `K` learnable prototype queries cross-attend over atom embeddings; emits a structured graph representation **and** a per-atom attribution map at no extra cost |
| **Cross-Task Gated Fusion (CTGF)** | `src/models/toxguard.py` | Each endpoint gets a learned query plus a sigmoid gate over the prototypes, so parameter sharing is selective rather than uniform |
| **Evidential heads** | `src/models/toxguard.py` | Per-endpoint Beta posterior giving a probability `p = α₁/S` and an epistemic uncertainty `u = 2/S` in one forward pass — no ensembling, no sampling |

Trained with a masked, class-weighted evidential objective (`src/losses.py`)
so that an unmeasured label contributes neither gradient nor denominator.

---

## 2. Install

Works as-is on Kaggle and Colab. Torch is already present there, so install
only the two extras:

```bash
pip install -q torch-geometric rdkit
```

Local install from scratch:

```bash
pip install -r requirements.txt
```

`torch-scatter` / `torch-sparse` are **not** needed — the code uses only
PyG message passing with native torch scatter ops.

Verify the environment before committing a long job (no download required,
runs in about 30 seconds on CPU):

```bash
python -m tests.smoke_test
```

It checks tensor shapes, loss finiteness, that the loss actually decreases,
every ablation, every baseline, metric correctness against scikit-learn, the
resume-safe LR schedule, and the attribution pipeline.

---

## 3. Reproduce the paper

```bash
# everything: 6 graph models + 2 fingerprint baselines + 4 ablations
# + bootstrap significance + attribution, over 3 scaffold splits
python run_all.py --dataset tox21 --seeds 3 --epochs 100

# the other two panels
python run_all.py --dataset clintox --seeds 3 --epochs 100
python run_all.py --dataset sider   --seeds 3 --epochs 100
```

A first pass to confirm the pipeline end to end:

```bash
python run_all.py --dataset tox21 --seeds 1 --epochs 30
```

Individual stages can be re-run without redoing training:

```bash
python run_all.py --dataset tox21 --stage bootstrap
python run_all.py --dataset tox21 --stage attribution
python run_all.py --dataset tox21 --stage summary
```

Single model:

```bash
python -m src.train --model toxguard --dataset tox21 --epochs 100
python -m src.train --model gin      --dataset tox21 --epochs 100
python -m src.train --model toxguard --dataset tox21 --ablation no_tar
```

Outputs land in `results/`:
- `<run>.json` — all metrics, per-task AUCs, selective-prediction curve, config, history
- `<run>_preds.npz` — raw test predictions, for the bootstrap
- `summary_<dataset>.json` — aggregated comparison, ablation, bootstrap, attribution
- the LaTeX tabular body for the main comparison table, printed to stdout

### Resuming after a Kaggle timeout

Every epoch writes `checkpoints/<run>_last.pt` (and `_best.pt`). To resume:

1. In the new notebook, attach the previous notebook's **Notebook Output Files**.
2. Copy the checkpoints into place: `cp -r /kaggle/input/<prev>/checkpoints .`
3. Re-run the identical command. `run_all.py` already passes `--resume`.

The LR schedule is a stateless function of the global step, so a resumed run —
even one whose `--epochs` was raised afterwards — picks up the correct learning
rate without restoring scheduler state.

---

## 4. Datasets

Downloaded automatically from the public DeepChem/MoleculeNet mirrors and
cached in `data/`. Nothing to prepare by hand.

| Key | Compounds | Endpoints | Notes |
|---|---|---|---|
| `tox21` | 7,831 | 12 | Primary benchmark: nuclear-receptor + stress-response assays |
| `clintox` | 1,478 | 2 | FDA approval / clinical-trial toxicity failure |
| `sider` | 1,427 | 27 | Adverse reactions by MedDRA system-organ class |
| `toxcast` | 8,575 | 617 | Supported; use `--max_tasks` to subset |
| `bbbp` | 2,039 | 1 | Blood–brain barrier, single-task sanity check |

Splits are balanced Bemis–Murcko scaffold splits (80/10/10) by default, so no
molecular framework appears in more than one partition. `--split random` gives
the optimistic reference point.

Print the per-endpoint label statistics for the paper's Table IV:

```bash
python -m src.data
```

---

## 5. Layout

```
toxguard/
├── requirements.txt
├── run_all.py                  one-command reproduction of every table
├── README.md
├── src/
│   ├── data.py                 download, featurisation, scaffold split, class weights
│   ├── losses.py               masked BCE, masked evidential loss, stateless cosine LR
│   ├── train.py                training driver with checkpoint/resume
│   ├── evaluate.py             ROC/PRC-AUC, ECE, Brier, coverage–risk, paired bootstrap
│   ├── attribution.py          toxicophore SMARTS matching, alert enrichment, SVG export
│   └── models/
│       ├── toxguard.py         the proposed model + the four ablation switches
│       ├── baselines.py        GCN, GAT, GIN, MPNN, AttentiveFP
│       └── baselines_fp.py     ECFP4 + RandomForest, ECFP4 + SVM
├── tests/smoke_test.py         offline validation, no download needed
├── notebooks/
│   └── toxguard_kaggle.ipynb   end-to-end Kaggle/Colab notebook
└── paper/
    ├── toxguard_ieee.tex       submission version (needs IEEEtran.cls)
    ├── toxguard_standalone.tex builds anywhere, no extra class
    ├── common_preamble.tex
    ├── sections/*.tex
    └── toxguard_standalone.pdf
```

---

## 6. Filling in the paper

Section V of the manuscript is scaffolded: every number still to be filled is
marked `\PH` and renders in red. Find them all with:

```bash
grep -n 'PH\b\|PHs' paper/sections/*.tex
```

Each table is followed by an italic `fillinbox` note stating which claim that
table does and does not license. **Delete every `fillinbox` block before
submission** — or comment out the `\newmdenv` in `common_preamble.tex` and
uncomment the two `environ` lines there to hide them all at once.

---

## 7. Notes on honesty of results

- Baselines are retrained in this pipeline rather than quoted from published
  papers, so differences are attributable to architecture rather than to
  undocumented preprocessing differences.
- Scaffold splits are the primary protocol. Do not compare these numbers
  against published random-split numbers without saying so.
- `paired_bootstrap` reports a 95% interval; if it includes zero, the
  difference is not significant and the paper should say so.
- Alert enrichment is correlational: it shows attention coincides with a known
  toxicophore, not that the model depends on it causally.

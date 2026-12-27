"""
Dataset acquisition, molecular graph featurization and scaffold splitting
for ToxGuard-GNN.

Datasets (all public and free, from the MoleculeNet collection hosted by
DeepChem):
    tox21    7,831 compounds  x 12 nuclear-receptor / stress-response assays
    clintox  1,478 compounds  x  2 tasks (FDA approval, clinical trial failure)
    sider    1,427 compounds  x 27 MedDRA system-organ-class ADR tasks
    toxcast  8,575 compounds  x 617 in-vitro assay endpoints (optional, large)
    bbbp     2,039 compounds  x  1 task (blood-brain barrier penetration)

All labels are binary with missing entries; missing entries are masked out of
the loss and of every metric (see losses.py / evaluate.py).
"""

from __future__ import annotations

import gzip
import io
import os
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.loader import DataLoader

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

_S3 = "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets"

DATASET_INFO: Dict[str, dict] = {
    "tox21": {
        "url": f"{_S3}/tox21.csv.gz",
        "gz": True,
        "smiles_col": "smiles",
        "drop_cols": ["mol_id", "smiles"],
    },
    "clintox": {
        "url": f"{_S3}/clintox.csv.gz",
        "gz": True,
        "smiles_col": "smiles",
        "drop_cols": ["smiles"],
    },
    "sider": {
        "url": f"{_S3}/sider.csv.gz",
        "gz": True,
        "smiles_col": "smiles",
        "drop_cols": ["smiles"],
    },
    "toxcast": {
        "url": f"{_S3}/toxcast_data.csv.gz",
        "gz": True,
        "smiles_col": "smiles",
        "drop_cols": ["smiles"],
    },
    "bbbp": {
        "url": f"{_S3}/BBBP.csv",
        "gz": False,
        "smiles_col": "smiles",
        "drop_cols": ["num", "name", "smiles"],
    },
}


# --------------------------------------------------------------------------- #
# Atom / bond featurisation
# --------------------------------------------------------------------------- #

ATOM_LIST = [
    "C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe",
    "As", "Al", "I", "B", "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co",
    "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au", "Ni", "Cd", "In", "Mn",
    "Zr", "Cr", "Pt", "Hg", "Pb",
]
DEGREES = [0, 1, 2, 3, 4, 5]
NUM_HS = [0, 1, 2, 3, 4]
VALENCES = [0, 1, 2, 3, 4, 5, 6]
CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
CHIRALITIES = [
    Chem.rdchem.ChiralType.CHI_UNSPECIFIED,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CW,
    Chem.rdchem.ChiralType.CHI_TETRAHEDRAL_CCW,
    Chem.rdchem.ChiralType.CHI_OTHER,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
BOND_STEREO = [
    Chem.rdchem.BondStereo.STEREONONE,
    Chem.rdchem.BondStereo.STEREOANY,
    Chem.rdchem.BondStereo.STEREOZ,
    Chem.rdchem.BondStereo.STEREOE,
]


def _one_hot(value, allowable: Sequence, allow_other: bool = True) -> List[int]:
    """One-hot encode `value`; unknown values fall into a trailing 'other' bin."""
    vec = [0] * (len(allowable) + (1 if allow_other else 0))
    try:
        vec[allowable.index(value)] = 1
    except ValueError:
        if allow_other:
            vec[-1] = 1
    return vec


def atom_features(atom: Chem.Atom) -> List[float]:
    """74-dimensional atom descriptor."""
    return (
        _one_hot(atom.GetSymbol(), ATOM_LIST)             # 44
        + _one_hot(atom.GetDegree(), DEGREES)             # 7
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)          # 6
        + _one_hot(atom.GetImplicitValence(), VALENCES)   # 8
        + _one_hot(atom.GetFormalCharge(), CHARGES)       # 6
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)  # 6
        + _one_hot(atom.GetChiralTag(), CHIRALITIES, allow_other=False)  # 4
        + [
            float(atom.GetIsAromatic()),
            float(atom.IsInRing()),
            float(atom.GetMass() * 0.01),
        ]                                                 # 3
    )


def bond_features(bond: Chem.Bond) -> List[float]:
    """14-dimensional bond descriptor."""
    return (
        _one_hot(bond.GetBondType(), BOND_TYPES)                    # 5
        + _one_hot(bond.GetStereo(), BOND_STEREO, allow_other=True) # 5
        + [
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
            float(bond.GetIsAromatic()),
            1.0,  # bias / edge-exists channel
        ]                                                           # 4
    )


ATOM_FEAT_DIM = len(atom_features(Chem.MolFromSmiles("CC").GetAtomWithIdx(0)))
BOND_FEAT_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def mol_to_graph(smiles: str, y: np.ndarray) -> Data | None:
    """Convert one SMILES string into a PyG `Data` object, or None if invalid.

    `y` holds binary labels with NaN for missing; the NaNs are converted into a
    boolean mask so downstream code never sees them.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor([atom_features(a) for a in mol.GetAtoms()], dtype=torch.float)

    src, dst, edge_attr = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = bond_features(bond)
        src += [i, j]
        dst += [j, i]
        edge_attr += [feat, feat]

    if len(src) == 0:  # single-atom molecules: add a self-loop so MP is defined
        src, dst = [0], [0]
        edge_attr = [[0.0] * BOND_FEAT_DIM]

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(edge_attr, dtype=torch.float)

    y_arr = np.asarray(y, dtype=np.float64)
    mask = ~np.isnan(y_arr)
    y_arr = np.nan_to_num(y_arr, nan=0.0)

    return Data(
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.tensor(y_arr, dtype=torch.float).view(1, -1),
        y_mask=torch.tensor(mask, dtype=torch.bool).view(1, -1),
        smiles=smiles,
    )


# --------------------------------------------------------------------------- #
# Download + parse
# --------------------------------------------------------------------------- #

def download_csv(name: str, root: str = "data") -> pd.DataFrame:
    """Fetch a MoleculeNet CSV (cached on disk) and return it as a DataFrame."""
    if name not in DATASET_INFO:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASET_INFO)}")
    info = DATASET_INFO[name]
    os.makedirs(root, exist_ok=True)
    local = os.path.join(root, f"{name}.csv")

    if not os.path.exists(local):
        print(f"[data] downloading {name} from {info['url']}")
        with urllib.request.urlopen(info["url"]) as resp:
            raw = resp.read()
        if info["gz"]:
            raw = gzip.decompress(raw)
        with open(local, "wb") as fh:
            fh.write(raw)
    else:
        print(f"[data] using cached {local}")

    return pd.read_csv(local)


@dataclass
class MolDataset:
    """A featurised dataset plus its task names."""
    graphs: List[Data]
    task_names: List[str]
    name: str

    def __len__(self) -> int:
        return len(self.graphs)

    @property
    def num_tasks(self) -> int:
        return len(self.task_names)


def load_dataset(name: str, root: str = "data", max_tasks: int | None = None) -> MolDataset:
    """Download, featurise and return a MoleculeNet dataset."""
    df = download_csv(name, root)
    info = DATASET_INFO[name]
    smiles_col = info["smiles_col"]
    if smiles_col not in df.columns:  # BBBP ships with a capitalised header
        smiles_col = [c for c in df.columns if c.lower() == "smiles"][0]

    drop = [c for c in info["drop_cols"] if c in df.columns] + [smiles_col]
    task_names = [c for c in df.columns if c not in drop]
    if max_tasks is not None:
        task_names = task_names[:max_tasks]

    labels = df[task_names].to_numpy(dtype=np.float64)
    smiles_list = df[smiles_col].astype(str).tolist()

    graphs, n_bad = [], 0
    for smi, y in zip(smiles_list, labels):
        g = mol_to_graph(smi, y)
        if g is None:
            n_bad += 1
            continue
        graphs.append(g)

    print(
        f"[data] {name}: {len(graphs)} valid molecules "
        f"({n_bad} unparsable dropped), {len(task_names)} tasks"
    )
    return MolDataset(graphs=graphs, task_names=task_names, name=name)


# --------------------------------------------------------------------------- #
# Scaffold split
# --------------------------------------------------------------------------- #

def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Bemis-Murcko scaffold of a molecule, as a canonical SMILES string."""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(
            smiles=smiles, includeChirality=include_chirality
        )
    except Exception:
        return ""


def scaffold_split(
    dataset: MolDataset,
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
    frac_test: float = 0.1,
    seed: int = 0,
    balanced: bool = True,
) -> Tuple[List[Data], List[Data], List[Data]]:
    """Deterministic Bemis-Murcko scaffold split.

    This is the split protocol used by MoleculeNet for Tox21/ClinTox/SIDER: no
    scaffold appears in more than one partition, so the test set measures
    out-of-distribution generalisation to unseen chemical series rather than
    interpolation. `balanced=True` uses the DeepChem "balanced" variant, which
    shuffles scaffold sets of equal size with a fixed seed so that large
    scaffold groups do not all land in the training partition.
    """
    assert abs(frac_train + frac_valid + frac_test - 1.0) < 1e-6

    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, g in enumerate(dataset.graphs):
        groups[murcko_scaffold(g.smiles)].append(idx)

    sets = list(groups.values())
    if balanced:
        rng = np.random.RandomState(seed)
        big = [s for s in sets if len(s) > len(dataset) * frac_valid / 2]
        small = [s for s in sets if len(s) <= len(dataset) * frac_valid / 2]
        rng.shuffle(big)
        rng.shuffle(small)
        sets = big + small
    else:
        sets = sorted(sets, key=lambda s: (-len(s), s[0]))

    n = len(dataset)
    n_train, n_valid = frac_train * n, frac_valid * n
    train_idx, valid_idx, test_idx = [], [], []
    for s in sets:
        if len(train_idx) + len(s) <= n_train:
            train_idx += s
        elif len(valid_idx) + len(s) <= n_valid:
            valid_idx += s
        else:
            test_idx += s

    gs = dataset.graphs
    train = [gs[i] for i in train_idx]
    valid = [gs[i] for i in valid_idx]
    test = [gs[i] for i in test_idx]

    print(
        f"[split] scaffold split seed={seed}: "
        f"train={len(train)} valid={len(valid)} test={len(test)} "
        f"({len(groups)} distinct scaffolds)"
    )
    return train, valid, test


def random_split(
    dataset: MolDataset,
    frac_train: float = 0.8,
    frac_valid: float = 0.1,
    seed: int = 0,
) -> Tuple[List[Data], List[Data], List[Data]]:
    """Random split, reported alongside the scaffold split as an upper bound."""
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(dataset))
    n_train = int(frac_train * len(dataset))
    n_valid = int(frac_valid * len(dataset))
    gs = dataset.graphs
    return (
        [gs[i] for i in idx[:n_train]],
        [gs[i] for i in idx[n_train:n_train + n_valid]],
        [gs[i] for i in idx[n_train + n_valid:]],
    )


def make_loaders(
    train: List[Data],
    valid: List[Data],
    test: List[Data],
    batch_size: int = 128,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Wrap the three partitions in PyG DataLoaders."""
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available())
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=False, **kw),
        DataLoader(valid, batch_size=batch_size * 2, shuffle=False, **kw),
        DataLoader(test, batch_size=batch_size * 2, shuffle=False, **kw),
    )


def positive_weights(graphs: List[Data], num_tasks: int) -> torch.Tensor:
    """Per-task pos_weight = #negatives / #positives over observed labels.

    Tox21 endpoints are heavily imbalanced (3-16% actives), so this is applied
    in the masked BCE and in the evidential loss.
    """
    pos = np.zeros(num_tasks)
    neg = np.zeros(num_tasks)
    for g in graphs:
        y = g.y.view(-1).numpy()
        m = g.y_mask.view(-1).numpy()
        pos += (y == 1) & m
        neg += (y == 0) & m
    w = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    return torch.tensor(np.clip(w, 0.5, 20.0), dtype=torch.float)


def label_statistics(graphs: List[Data], task_names: List[str]) -> pd.DataFrame:
    """Per-task active/inactive/missing counts, for the dataset table in the paper."""
    rows = []
    for t, name in enumerate(task_names):
        pos = neg = miss = 0
        for g in graphs:
            if not bool(g.y_mask.view(-1)[t]):
                miss += 1
            elif float(g.y.view(-1)[t]) == 1.0:
                pos += 1
            else:
                neg += 1
        total = pos + neg
        rows.append({
            "task": name,
            "actives": pos,
            "inactives": neg,
            "missing": miss,
            "active_rate_%": round(100.0 * pos / total, 2) if total else float("nan"),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ds = load_dataset("tox21")
    tr, va, te = scaffold_split(ds, seed=0)
    print(label_statistics(ds.graphs, ds.task_names).to_string(index=False))
    print(f"atom dim={ATOM_FEAT_DIM} bond dim={BOND_FEAT_DIM}")

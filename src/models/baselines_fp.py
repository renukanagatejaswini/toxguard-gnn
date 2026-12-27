"""
Fingerprint baselines: ECFP4 + Random Forest and ECFP4 + SVM.

These are the descriptor-based reference points every toxicity paper is
expected to report. They are fitted per task (one classifier per endpoint,
trained only on that endpoint's observed labels) on exactly the same scaffold
split as the graph models.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

RDLogger.DisableLog("rdApp.*")


def ecfp(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """ECFP4 (Morgan, radius 2) bit vector."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.int8)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    return arr


RDKIT_DESCRIPTORS = [
    "MolWt", "MolLogP", "TPSA", "NumHDonors", "NumHAcceptors",
    "NumRotatableBonds", "RingCount", "FractionCSP3", "HeavyAtomCount",
    "NumAromaticRings", "NHOHCount", "NOCount",
]


def physchem(smiles: str) -> np.ndarray:
    """Twelve interpretable physicochemical descriptors, appended to the ECFP."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(len(RDKIT_DESCRIPTORS), dtype=np.float32)
    vals = []
    for name in RDKIT_DESCRIPTORS:
        fn = getattr(Descriptors, name, None)
        try:
            vals.append(float(fn(mol)) if fn is not None else 0.0)
        except Exception:
            vals.append(0.0)
    return np.asarray(vals, dtype=np.float32)


def featurize(graphs, use_physchem: bool = True, n_bits: int = 2048
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn a list of PyG graphs into (X, Y, M) arrays for scikit-learn."""
    X, Y, M = [], [], []
    for g in graphs:
        f = ecfp(g.smiles, n_bits=n_bits).astype(np.float32)
        if use_physchem:
            f = np.concatenate([f, physchem(g.smiles)])
        X.append(f)
        Y.append(g.y.view(-1).numpy())
        M.append(g.y_mask.view(-1).numpy())
    return np.stack(X), np.stack(Y), np.stack(M)


def fit_predict_rf(
    train_graphs, test_graphs, num_tasks: int, seed: int = 0,
    n_estimators: int = 500, n_jobs: int = -1,
) -> np.ndarray:
    """Per-task Random Forest; returns (n_test, num_tasks) probabilities."""
    Xtr, Ytr, Mtr = featurize(train_graphs)
    Xte, _, _ = featurize(test_graphs)
    prob = np.full((Xte.shape[0], num_tasks), 0.5, dtype=np.float64)

    for t in range(num_tasks):
        m = Mtr[:, t]
        y = Ytr[m, t]
        if y.size == 0 or len(np.unique(y)) < 2:
            continue
        clf = RandomForestClassifier(
            n_estimators=n_estimators, class_weight="balanced",
            min_samples_leaf=2, random_state=seed, n_jobs=n_jobs,
        )
        clf.fit(Xtr[m], y)
        prob[:, t] = clf.predict_proba(Xte)[:, 1]
        print(f"[rf] task {t + 1}/{num_tasks} fitted on {int(m.sum())} labels")
    return prob


def fit_predict_svm(
    train_graphs, test_graphs, num_tasks: int, seed: int = 0, C: float = 1.0,
) -> np.ndarray:
    """Per-task RBF SVM with probability calibration."""
    Xtr, Ytr, Mtr = featurize(train_graphs)
    Xte, _, _ = featurize(test_graphs)
    prob = np.full((Xte.shape[0], num_tasks), 0.5, dtype=np.float64)

    for t in range(num_tasks):
        m = Mtr[:, t]
        y = Ytr[m, t]
        if y.size == 0 or len(np.unique(y)) < 2:
            continue
        clf = SVC(C=C, kernel="rbf", gamma="scale", class_weight="balanced",
                  probability=True, random_state=seed)
        clf.fit(Xtr[m], y)
        prob[:, t] = clf.predict_proba(Xte)[:, 1]
        print(f"[svm] task {t + 1}/{num_tasks} fitted on {int(m.sum())} labels")
    return prob


def labels_and_mask(graphs) -> Tuple[np.ndarray, np.ndarray]:
    Y = np.stack([g.y.view(-1).numpy() for g in graphs])
    M = np.stack([g.y_mask.view(-1).numpy() for g in graphs])
    return Y, M.astype(bool)

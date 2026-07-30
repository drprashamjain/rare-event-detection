"""Data loading for rare-event detection.

Generates a highly imbalanced synthetic dataset by default (fully offline and
reproducible), mirroring the "needle in a haystack" regime of rare-event
detection. Optionally loads a CSV with a binary label column.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class Dataset:
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray

    @property
    def n_features(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def pos_weight(self) -> float:
        """Ratio of negatives to positives in the training set."""
        pos = float(self.y_train.sum())
        neg = float(len(self.y_train) - pos)
        return neg / max(pos, 1.0)


def _split_and_scale(X: np.ndarray, y: np.ndarray, seed: int) -> Dataset:
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.3, random_state=seed, stratify=y
    )
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, random_state=seed, stratify=y_tmp
    )
    scaler = StandardScaler().fit(X_tr)
    return Dataset(
        scaler.transform(X_tr).astype("float32"), y_tr.astype("float32"),
        scaler.transform(X_val).astype("float32"), y_val.astype("float32"),
        scaler.transform(X_te).astype("float32"), y_te.astype("float32"),
    )


def make_synthetic(
    n_samples: int = 200_000,
    n_features: int = 30,
    positive_rate: float = 1e-3,
    class_sep: float = 1.2,
    seed: int = 42,
) -> Dataset:
    """Create an imbalanced binary classification dataset.

    Parameters
    ----------
    positive_rate:
        Fraction of samples belonging to the rare positive class (default 0.1%).
    """
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=max(2, n_features // 3),
        n_redundant=max(2, n_features // 6),
        n_clusters_per_class=2,
        weights=[1.0 - positive_rate, positive_rate],
        flip_y=0.0,
        class_sep=class_sep,
        random_state=seed,
    )
    return _split_and_scale(X, y, seed)


def load_csv(path: str, label_col: str = "label", seed: int = 42) -> Dataset:
    """Load a CSV with feature columns and a binary ``label_col``."""
    import pandas as pd

    df = pd.read_csv(path)
    y = df[label_col].to_numpy()
    X = df.drop(columns=[label_col]).to_numpy()
    return _split_and_scale(X, y, seed)

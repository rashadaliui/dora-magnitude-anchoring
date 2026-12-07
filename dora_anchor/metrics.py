"""Evaluation metrics (Part 1, Section 3.2): macro-F1 (primary), accuracy, per-class P/R, confusion matrix."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def classification_metrics(y_true, p_pos, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(p_pos) >= threshold).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_neg": float(p[0]), "recall_neg": float(r[0]), "f1_neg": float(f[0]),
        "precision_pos": float(p[1]), "recall_pos": float(r[1]), "f1_pos": float(f[1]),
        "confusion": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        # Expected calibration error (10 bins) - reported as a supplementary signal only.
        "ece": expected_calibration_error(y_true, p_pos),
    }


def expected_calibration_error(y_true, p_pos, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true)
    p_pos = np.asarray(p_pos)
    conf = np.maximum(p_pos, 1 - p_pos)
    pred = (p_pos >= 0.5).astype(int)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs((pred[m] == y_true[m]).mean() - conf[m].mean())
    return float(ece)


def paired_bootstrap(y_true, p_a, p_b, n_boot: int = 5000, seed: int = 0) -> dict:
    """Bootstrap over held-out examples of macro-F1(a) - macro-F1(b)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    ya, yb = (np.asarray(p_a) >= 0.5).astype(int), (np.asarray(p_b) >= 0.5).astype(int)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = (f1_score(y[idx], ya[idx], average="macro", zero_division=0)
                    - f1_score(y[idx], yb[idx], average="macro", zero_division=0))
    obs = f1_score(y, ya, average="macro") - f1_score(y, yb, average="macro")
    return {"diff": float(obs), "ci_low": float(np.percentile(diffs, 2.5)),
            "ci_high": float(np.percentile(diffs, 97.5)), "p_le_0": float((diffs <= 0).mean())}

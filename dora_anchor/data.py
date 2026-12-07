"""
SST-2 data pipeline (Part 1, Section 3.1).

Partitions
----------
* held-out : the official labelled SST-2 *validation* split (872 sentences). Used ONLY for the
             final evaluation, never for diagnostics, tuning or checkpoint selection.
* dev      : 1,000 stratified examples reserved from the SST-2 training split, used for
             checkpoint and hyper-parameter selection.
* pool     : the remaining training examples, from which nested stratified subsets of
             500 <= 1,000 <= 2,000 examples are drawn (500 is a subset of 1,000, etc.).

Leakage control: text is normalised (lower-case, collapsed whitespace); any pool or dev text
that also appears in the held-out set is removed, dev/pool exact duplicates are removed, and
the number of pool phrases that are *substrings* of held-out sentences is reported
(SST-2's training split contains sub-sentence phrases, so this overlap is disclosed, not hidden).

Subsets are fixed by ``DATA_SEED`` and are identical for every method and every training seed.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_SEED = 42
DEV_SIZE = 1000
SUBSET_SIZES = (500, 1000, 2000)
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


@dataclass
class Splits:
    subsets: dict          # size -> DataFrame(sentence, label)
    dev: pd.DataFrame
    heldout: pd.DataFrame
    report: dict           # leakage / size statistics


def _load_raw() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load SST-2 from the Hugging Face hub (cached as parquet in ./data for reproducibility)."""
    os.makedirs(DATA_DIR, exist_ok=True)
    tr_p, va_p = os.path.join(DATA_DIR, "sst2_train.parquet"), os.path.join(DATA_DIR, "sst2_validation.parquet")
    if not (os.path.exists(tr_p) and os.path.exists(va_p)):
        from datasets import load_dataset
        ds = load_dataset("stanfordnlp/sst2")
        ds["train"].to_pandas()[["sentence", "label"]].to_parquet(tr_p)
        ds["validation"].to_pandas()[["sentence", "label"]].to_parquet(va_p)
    return pd.read_parquet(tr_p), pd.read_parquet(va_p)


def build_splits(save: bool = True) -> Splits:
    train, heldout = _load_raw()
    train = train.copy()
    heldout = heldout.copy().reset_index(drop=True)
    train["norm"] = train.sentence.map(_norm)
    heldout["norm"] = heldout.sentence.map(_norm)
    held_set = set(heldout.norm)

    n0 = len(train)
    train = train[~train.norm.isin(held_set)]                 # exact cross-partition duplicates
    n_cross = n0 - len(train)
    train = train[train.norm.str.len() > 0]
    train = train.drop_duplicates("norm").reset_index(drop=True)  # within-train duplicates
    n_dupe = n0 - n_cross - len(train)

    # Stratified dev partition (reserved from the training split).
    pool, dev = train_test_split(train, test_size=DEV_SIZE, stratify=train.label, random_state=DATA_SEED)
    # Nested stratified subsets: 2000 -> 1000 -> 500.
    subsets = {}
    cur = pool
    for size in sorted(SUBSET_SIZES, reverse=True):
        _, cur = train_test_split(cur, test_size=size, stratify=cur.label, random_state=DATA_SEED)
        subsets[size] = cur.reset_index(drop=True)
    dev = dev.reset_index(drop=True)

    # Disclose sub-phrase overlap (pool phrase occurs verbatim inside a held-out sentence).
    held_text = "\n".join(heldout.norm)
    overlap = {s: int(sum(1 for t in df.norm if len(t.split()) >= 3 and t in held_text))
               for s, df in subsets.items()}

    report = {
        "train_raw": n0, "removed_exact_overlap_with_heldout": n_cross,
        "removed_within_train_duplicates": n_dupe, "dev_size": len(dev),
        "heldout_size": len(heldout),
        "subset_sizes": {s: len(df) for s, df in subsets.items()},
        "subset_positive_rate": {s: float(df.label.mean()) for s, df in subsets.items()},
        "dev_positive_rate": float(dev.label.mean()), "heldout_positive_rate": float(heldout.label.mean()),
        "subset_mean_words": {s: float(df.sentence.str.split().str.len().mean()) for s, df in subsets.items()},
        "heldout_mean_words": float(heldout.sentence.str.split().str.len().mean()),
        "subphrase_overlap_with_heldout_(>=3 words)": overlap,
        "nested": all(set(subsets[a].norm) <= set(subsets[b].norm)
                      for a, b in [(500, 1000), (1000, 2000)]),
    }
    if save:
        with open(os.path.join(DATA_DIR, "split_report.json"), "w") as f:
            json.dump(report, f, indent=2)
        for s, df in subsets.items():   # save split identities for reproducibility
            df[["sentence", "label"]].to_csv(os.path.join(DATA_DIR, f"train_{s}.csv"), index=False)
        dev[["sentence", "label"]].to_csv(os.path.join(DATA_DIR, "dev_1000.csv"), index=False)
        heldout[["sentence", "label"]].to_csv(os.path.join(DATA_DIR, "heldout_872.csv"), index=False)
    return Splits(subsets, dev, heldout, report)


class Encoded:
    """Pre-tokenised examples; batches are padded dynamically to the longest item."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_len: int = 128):
        enc = tokenizer(list(df.sentence), truncation=True, max_length=max_len)
        self.ids = enc["input_ids"]
        self.labels = np.asarray(df.label, dtype=np.int64)

    def __len__(self):
        return len(self.labels)

    def batches(self, batch_size: int, shuffle: bool, rng: np.random.Generator | None = None, pad_id: int = 0):
        import torch
        order = rng.permutation(len(self)) if shuffle else np.arange(len(self))
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            L = max(len(self.ids[j]) for j in idx)
            ids = torch.full((len(idx), L), pad_id, dtype=torch.long)
            mask = torch.zeros((len(idx), L), dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, :len(self.ids[j])] = torch.tensor(self.ids[j])
                mask[r, :len(self.ids[j])] = 1
            yield ids, mask, torch.from_numpy(self.labels[idx])

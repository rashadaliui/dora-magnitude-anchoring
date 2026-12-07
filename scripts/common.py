"""Shared helpers for the experiment scripts: load splits + tokenised data once, append results as JSON lines."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
# Online access is left on so a fresh machine can download SST-2 and DistilBERT on first use
# (both are cached afterwards). Hub "kernels" are disabled in model.py (use_kernels=False), so
# training itself makes no Hub requests.

from transformers import AutoTokenizer  # noqa: E402

from dora_anchor.data import Encoded, build_splits  # noqa: E402
from dora_anchor.model import MODEL_NAME  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)


def load_data(max_len=128):
    splits = build_splits()
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    train = {s: Encoded(df, tok, max_len) for s, df in splits.subsets.items()}
    return splits, train, Encoded(splits.dev, tok, max_len), Encoded(splits.heldout, tok, max_len)


def done_keys(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)["key"] for line in f if line.strip()}


def append(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def read(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

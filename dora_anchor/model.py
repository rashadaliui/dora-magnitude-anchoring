"""Build a DistilBERT sentence classifier with LoRA / DoRA adapters on the query and value projections."""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, logging as hf_logging

from .adapters import DoRALinear, LoRALinear

MODEL_NAME = "distilbert-base-uncased"
TARGET_MODULES = ("q_lin", "v_lin")          # query and value projections (Part 1, Section 3.4)
METHODS = ("frozen", "lora", "dora", "dora_anchor", "dora_zero")

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()


def build_model(method: str, seed: int, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
                device: str = "cuda"):
    """Return (model, adapter_modules).

    * The classification head (pre_classifier + classifier) is created under ``torch.manual_seed(seed)``
      *before* any adapter is attached, so every method trained with the same seed starts from an
      identical head.
    * Adapter A-matrices are drawn from a separate generator (seed + 1) so the head is unaffected.
    * All pretrained backbone weights are frozen; only adapters (+ head) are trained.
    """
    if method not in METHODS:
        raise ValueError(method)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2, attn_implementation="eager", use_kernels=False)  # eager attention = deterministic; no hub kernels
    for p in model.distilbert.parameters():
        p.requires_grad_(False)

    adapters = []
    if method != "frozen":
        gen = torch.Generator().manual_seed(seed + 1)
        cls = LoRALinear if method == "lora" else DoRALinear
        for layer in model.distilbert.transformer.layer:
            for name in TARGET_MODULES:
                base = getattr(layer.attention, name)
                ad = cls(base, r=r, alpha=alpha, dropout=dropout, generator=gen)
                setattr(layer.attention, name, ad)
                adapters.append(ad)
    model.to(device)
    return model, adapters


def count_trainable(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

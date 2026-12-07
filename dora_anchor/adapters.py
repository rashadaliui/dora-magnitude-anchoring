"""
Parameter-efficient adapters implemented from scratch in PyTorch.

* ``LoRALinear``  - Low-Rank Adaptation (Hu et al., 2021):
      y = x W0^T + (alpha / r) * dropout(x) A^T B^T + b
* ``DoRALinear``  - Weight-Decomposed Low-Rank Adaptation (Liu et al., 2024):
      V = W0 + (alpha / r) B A                   (direction, row-wise)
      W' = diag(m / ||V||_row) V                  (magnitude m rescales each output row)

Convention: an ``nn.Linear`` stores its weight with shape (out_features, in_features) = (d, k),
so "row j" is output unit j. The DoRA magnitude vector m therefore has length d and is
initialised to m0_j = ||W0[j, :]||_2, exactly as in Part 1, equation (2).

The magnitude-regularisers of Part 1, equations (3)-(4), are implemented in
``magnitude_penalty`` at the bottom of this file.
"""
from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Frozen linear layer plus a trainable low-rank update B A."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
                 generator: torch.Generator | None = None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():          # W0 and bias stay frozen
            p.requires_grad_(False)
        d, k = base.weight.shape
        self.r, self.alpha, self.scaling = r, alpha, alpha / r
        # A: (r, k) Kaiming-uniform, B: (d, r) zeros  ->  B A = 0 at initialisation,
        # so the adapted model starts identical to the pretrained model.
        self.lora_A = nn.Parameter(torch.empty(r, k, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(d, r, device=base.weight.device))
        bound = 1.0 / math.sqrt(k)  # == kaiming_uniform_(a=sqrt(5)) bound used by nn.Linear / peft
        with torch.no_grad():
            self.lora_A.uniform_(-bound, bound, generator=generator)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def delta_weight(self) -> torch.Tensor:
        """(alpha/r) * B A, shape (d, k)."""
        return self.scaling * (self.lora_B @ self.lora_A)

    def lora_path(self, x: torch.Tensor) -> torch.Tensor:
        return self.scaling * F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_path(x)


class DoRALinear(LoRALinear):
    """DoRA: learn a per-row magnitude m and a LoRA-updated direction V/||V||.

    Following Section 4.3 of the DoRA paper (and the reference ``peft`` implementation),
    ||V|| is treated as a constant in back-propagation (``detach_norm=True``). This saves
    activation memory and does not change the forward computation.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0, dropout: float = 0.0,
                 generator: torch.Generator | None = None, detach_norm: bool = True):
        super().__init__(base, r, alpha, dropout, generator)
        self.detach_norm = detach_norm
        with torch.no_grad():
            m0 = base.weight.norm(p=2, dim=1)           # ||W0[j,:]||_2 for every output row j
        self.magnitude = nn.Parameter(m0.clone())        # trainable m
        # m0 is a *buffer*: detached, never updated by the optimiser, saved with the model.
        self.register_buffer("magnitude_init", m0.clone())

    def weight_norm(self) -> torch.Tensor:
        v = self.base.weight + self.delta_weight()
        n = v.norm(p=2, dim=1)
        return n.detach() if self.detach_norm else n

    def effective_weight(self) -> torch.Tensor:
        """W' = (m / ||V||) * V  (used by tests and analysis, not in the fast forward path)."""
        v = self.base.weight + self.delta_weight()
        return (self.magnitude / v.norm(p=2, dim=1)).unsqueeze(1) * v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # y = (m/||V||) * (x W0^T + s * drop(x) A^T B^T) + b
        # Equivalent to F.linear(x, effective_weight(), b) when dropout = 0, but avoids
        # materialising W' and lets adapter dropout act only on the low-rank path (as in peft).
        scale = self.magnitude / self.weight_norm()
        base_out = F.linear(x, self.base.weight)
        out = scale * (base_out + self.lora_path(x))
        if self.base.bias is not None:
            out = out + self.base.bias
        return out


# --------------------------------------------------------------------------------------
# Magnitude regularisers (Part 1, equations 3-5)
# --------------------------------------------------------------------------------------
EPS = 1e-8


def magnitude_penalty(modules: Iterable[DoRALinear], kind: str) -> torch.Tensor:
    """Normalised magnitude penalty averaged over L adapted modules.

    kind = "anchor":  R = 1/L sum_l ||m_l - m_l^0||^2 / (||m_l^0||^2 + eps)   (eq. 3)
    kind = "zero":    R = 1/L sum_l ||m_l||^2        / (||m_l^0||^2 + eps)   (eq. 4)

    The denominator uses the *fixed, detached* initial magnitudes, so both penalties weight
    modules identically and differ only in their target (m0 versus 0).
    """
    modules = list(modules)
    if kind not in {"anchor", "zero"}:
        raise ValueError(kind)
    terms = []
    for mod in modules:
        m, m0 = mod.magnitude, mod.magnitude_init
        num = (m - m0).pow(2).sum() if kind == "anchor" else m.pow(2).sum()
        terms.append(num / (m0.pow(2).sum() + EPS))
    return torch.stack(terms).mean()


@torch.no_grad()
def magnitude_drift_stats(modules: Iterable[DoRALinear]) -> dict:
    """Diagnostics: normalised drift (eq. 3 value) and per-module relative drift ||m-m0||/||m0||."""
    modules = list(modules)
    if not modules:
        return {}
    rel = torch.stack([(m.magnitude - m.magnitude_init).norm() / m.magnitude_init.norm()
                       for m in modules])
    return {
        "anchor_R": float(magnitude_penalty(modules, "anchor")),
        "rel_drift_median": float(rel.median()),
        "rel_drift_max": float(rel.max()),
        "rel_drift_per_module": [float(v) for v in rel],
    }


@torch.no_grad()
def direction_change_stats(modules: Iterable[LoRALinear]) -> dict:
    """Relative size of the low-rank update ||s B A||_F / ||W0||_F (direction change)."""
    vals = [float(m.delta_weight().norm() / m.base.weight.norm()) for m in modules]
    if not vals:
        return {}
    vals_t = torch.tensor(vals)
    return {"delta_rel_median": float(vals_t.median()), "delta_rel_max": float(vals_t.max())}

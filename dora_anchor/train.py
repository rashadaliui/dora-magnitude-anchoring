"""
Training / evaluation loop shared by every neural condition.

Objective (Part 1, eq. 5):  L = CE + lambda * R,  R in {R_anchor, R_zero}
Optimiser: Adam (``AdamW`` with weight_decay = 0, i.e. *no* decoupled decay, so magnitude
regularisation comes only from the explicit penalty), linear warm-up (6 %) then linear decay,
gradient clipping at norm 1.0, batch size 16, max sequence length 128, 5 epochs.
The checkpoint with the best development macro-F1 is retained (ties -> earlier epoch).
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from .adapters import DoRALinear, direction_change_stats, magnitude_drift_stats, magnitude_penalty
from .metrics import classification_metrics
from .model import build_model, count_trainable

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


@dataclass
class RunConfig:
    method: str                 # frozen | lora | dora | dora_anchor | dora_zero
    size: int                   # 500 | 1000 | 2000 training examples
    lr: float = 2e-4
    dropout: float = 0.0        # adapter dropout (searched for LoRA / DoRA)
    lam: float = 0.0            # penalty coefficient (searched for anchored / zero-centred DoRA)
    seed: int = 42
    epochs: int = 5
    batch_size: int = 16
    max_len: int = 128
    r: int = 8
    alpha: float = 16.0
    warmup_ratio: float = 0.06
    clip: float = 1.0
    phase: str = "search"       # diagnostic | search | final  (held-out only evaluated in "final")
    tag: str = field(default="")
    # Per-step diagnostic (penalty-to-CE gradient ratio on m). It costs extra compute, so it can be
    # switched off when timing the penalty itself (scripts/bench_overhead.py). All logged experiments used True.
    log_grad_ratio: bool = True

    def key(self) -> str:
        return f"{self.phase}|{self.method}|n{self.size}|lr{self.lr:g}|do{self.dropout:g}|lam{self.lam:g}|s{self.seed}"


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    # TF32 tensor-core matmuls (Ampere+): fp32 storage, reduced-precision products; large speed-up on RTX GPUs.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


@torch.no_grad()
def predict(model, data, batch_size=64, device="cuda"):
    model.eval()
    probs, losses = [], []
    for ids, mask, y in data.batches(batch_size, shuffle=False):
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.float()
        losses.append(F.cross_entropy(logits, y.to(device), reduction="sum").item())
        probs.append(torch.softmax(logits, -1)[:, 1].cpu())
    p = torch.cat(probs).numpy()
    return p, sum(losses) / len(data)


def _penalty_kind(method: str):
    return {"dora_anchor": "anchor", "dora_zero": "zero"}.get(method)


def train_one(cfg: RunConfig, train_data, dev_data, heldout_data=None, device="cuda", verbose=False) -> dict:
    """Train one configuration and return a JSON-serialisable record."""
    set_seed(cfg.seed)
    model, adapters = build_model(cfg.method, cfg.seed, cfg.r, cfg.alpha, cfg.dropout, device)
    dora_mods = [a for a in adapters if isinstance(a, DoRALinear)]
    kind = _penalty_kind(cfg.method)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)   # no automatic weight decay
    steps_per_epoch = int(np.ceil(len(train_data) / cfg.batch_size))
    total = steps_per_epoch * cfg.epochs
    warm = max(1, int(cfg.warmup_ratio * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))

    rng = np.random.default_rng(cfg.seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()

    history = []
    init_drift = magnitude_drift_stats(dora_mods)
    with torch.no_grad():   # a logged value only: no gradient needed (avoids a PyTorch UserWarning)
        init_pen = float(magnitude_penalty(dora_mods, kind)) if kind else None
    best = {"f1": -1.0, "epoch": -1, "state": None}
    trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        ce_sum, pen_sum, n_seen, ratio_acc, nonfinite = 0.0, 0.0, 0, [], 0
        for ids, mask, y in train_data.batches(cfg.batch_size, shuffle=True, rng=rng):
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            logits = model(input_ids=ids, attention_mask=mask).logits
            ce = F.cross_entropy(logits, y)
            loss = ce
            pen = None
            if kind is not None and cfg.lam > 0:
                pen = magnitude_penalty(dora_mods, kind)
                loss = ce + cfg.lam * pen
            if not torch.isfinite(loss):
                # Skip the update but keep the learning-rate schedule aligned with the step count.
                nonfinite += 1
                opt.zero_grad(set_to_none=True)
                sched.step()
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            # Diagnostic: how strong is the penalty gradient relative to the CE gradient on m?
            if pen is not None and cfg.log_grad_ratio:
                mags = [m.magnitude for m in dora_mods]
                g_pen = torch.autograd.grad(cfg.lam * magnitude_penalty(dora_mods, kind), mags)
                g_tot = torch.cat([m.grad.flatten() for m in mags])
                g_pen = torch.cat([g.flatten() for g in g_pen])
                g_ce = g_tot - g_pen
                ratio_acc.append(float(g_pen.norm() / (g_ce.norm() + 1e-12)))
            torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            opt.step()
            sched.step()
            ce_sum += ce.item() * len(y)
            pen_sum += (pen.item() if pen is not None else 0.0) * len(y)
            n_seen += len(y)

        p_dev, dev_loss = predict(model, dev_data, device=device)
        dev_m = classification_metrics(dev_data.labels, p_dev)
        rec = {"epoch": epoch, "train_ce": ce_sum / max(1, n_seen), "train_penalty": pen_sum / max(1, n_seen),
               "dev_loss": dev_loss, "dev_macro_f1": dev_m["macro_f1"], "dev_acc": dev_m["accuracy"],
               "pen_grad_ratio": float(np.mean(ratio_acc)) if ratio_acc else None,
               "nonfinite_steps": nonfinite}
        rec.update({f"drift_{k}": v for k, v in magnitude_drift_stats(dora_mods).items()})
        rec.update(direction_change_stats(adapters))
        history.append(rec)
        if verbose:
            print(f"  ep{epoch} ce={rec['train_ce']:.4f} devF1={rec['dev_macro_f1']:.4f} "
                  f"R={rec.get('drift_anchor_R', 0):.2e} ratio={rec['pen_grad_ratio']}")
        if dev_m["macro_f1"] > best["f1"]:      # strict ">" -> ties keep the earlier epoch
            sd = model.state_dict()
            best = {"f1": dev_m["macro_f1"], "epoch": epoch,
                    "state": {n: sd[n].detach().cpu().clone() for n in trainable_names}}

    runtime = time.time() - t0
    out = {"config": asdict(cfg), "key": cfg.key(), "history": history,
           "best_epoch": best["epoch"], "best_dev_macro_f1": best["f1"],
           "init_drift": init_drift, "init_penalty": init_pen,
           "trainable_params": count_trainable(model), "runtime_s": runtime,
           "peak_gpu_mem_mb": (torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None}

    if heldout_data is not None:
        # Restore the best-dev checkpoint, then evaluate ONCE on the held-out split.
        model.load_state_dict(best["state"], strict=False)
        p_dev, _ = predict(model, dev_data, device=device)
        p_ho, ho_loss = predict(model, heldout_data, device=device)
        out["dev_best"] = classification_metrics(dev_data.labels, p_dev)
        out["heldout"] = classification_metrics(heldout_data.labels, p_ho)
        out["heldout"]["loss"] = ho_loss
        out["heldout_probs"] = [round(float(x), 5) for x in p_ho]
        out["final_drift"] = magnitude_drift_stats(dora_mods)
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return out

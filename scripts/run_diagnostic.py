"""
Initial diagnostic (Part 1, Section 3.3): one shared 500-example subset, seed 42, 3 epochs,
lr 2e-4, r 8, alpha 16, adapter dropout 0, lambda 0.1 for the penalised conditions, plus a
frozen-backbone reference. Checks finite losses, learning progress, magnitude drift, penalty
activity (penalty/CE gradient ratio on m), memory and runtime. Held-out data is NOT touched.

Usage: python scripts/run_diagnostic.py [--lam 0.1] [--out results/diagnostic.jsonl]
"""
import argparse

from common import RESULTS, append, load_data
from dora_anchor.train import RunConfig, train_one

ap = argparse.ArgumentParser()
ap.add_argument("--lam", type=float, nargs="+", default=[0.1])
ap.add_argument("--out", default=f"{RESULTS}/diagnostic.jsonl")
args = ap.parse_args()

splits, train, dev, _ = load_data()
cfgs = [RunConfig(m, 500, lr=2e-4, epochs=3, seed=42, phase="diagnostic") for m in ("frozen", "lora", "dora")]
cfgs += [RunConfig(m, 500, lr=2e-4, lam=l, epochs=3, seed=42, phase="diagnostic")
         for l in args.lam for m in ("dora_anchor", "dora_zero")]
for c in cfgs:
    print(f"== {c.key()}")
    r = train_one(c, train[500], dev, verbose=True)
    append(args.out, r)
    print(f"   init_penalty={r['init_penalty']}  best_dev_f1={r['best_dev_macro_f1']:.4f}  "
          f"runtime={r['runtime_s']:.1f}s  mem={r['peak_gpu_mem_mb']:.0f}MB  params={r['trainable_params']}")

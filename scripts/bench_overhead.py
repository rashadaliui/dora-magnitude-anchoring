"""
Runtime overhead of the magnitude penalty, separated from the per-step gradient-ratio diagnostic.

The logged experiments compute a diagnostic (penalty-to-CE gradient ratio) on every step for the
penalised methods only, so their recorded runtimes include that extra work. This script times, on the
same data and seed:
  * standard DoRA (no penalty)
  * anchored DoRA, lambda = 10, with the diagnostic   (as in the logged experiments)
  * anchored DoRA, lambda = 10, without the diagnostic (cost of the penalty alone)
Each condition is repeated and the fastest repeat is reported (least affected by background load).

Usage: python scripts/bench_overhead.py [--size 2000] [--epochs 3] [--reps 3]
Output: results/overhead_benchmark.json
"""
import argparse
import json

from common import RESULTS, load_data
from dora_anchor.train import RunConfig, train_one

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=2000)
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--reps", type=int, default=3)
args = ap.parse_args()

_, train, dev, _ = load_data()
conditions = {
    "dora_no_penalty": dict(method="dora", lam=0.0, log_grad_ratio=True),
    "anchored_with_diagnostic": dict(method="dora_anchor", lam=10.0, log_grad_ratio=True),
    "anchored_without_diagnostic": dict(method="dora_anchor", lam=10.0, log_grad_ratio=False),
}
out = {"size": args.size, "epochs": args.epochs, "reps": args.reps, "runtimes_s": {}, "fastest_s": {}}
for name, kw in conditions.items():
    times = []
    for _ in range(args.reps):
        cfg = RunConfig(size=args.size, lr=5e-4, epochs=args.epochs, seed=1, phase="bench", **kw)
        times.append(round(train_one(cfg, train[args.size], dev)["runtime_s"], 2))
    out["runtimes_s"][name] = times
    out["fastest_s"][name] = min(times)
    print(f"{name:30s} fastest {min(times):6.1f} s   all {times}", flush=True)

base = out["fastest_s"]["dora_no_penalty"]
out["overhead_vs_dora_pct"] = {k: round(100 * (v / base - 1), 1) for k, v in out["fastest_s"].items()}
print("overhead vs DoRA (%):", out["overhead_vs_dora_pct"])
with open(f"{RESULTS}/overhead_benchmark.json", "w") as f:
    json.dump(out, f, indent=1)

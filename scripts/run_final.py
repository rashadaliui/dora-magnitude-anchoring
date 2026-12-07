"""
Final evaluation (Part 1, Section 3.4).

1. For each (method, size) select the configuration with the highest *mean development macro-F1*
   over the two tuning seeds. Ties -> lower learning rate, then lower dropout / lambda.
2. Retrain each selected configuration with fresh paired seeds 101, 202, 303 (36 fits), restore the
   best-development checkpoint and evaluate ONCE on the held-out SST-2 validation split.
3. Also train the untuned frozen-backbone reference (head only, lr 2e-4) with the same seeds.

Usage: python scripts/run_final.py
"""
import json
from collections import defaultdict

import numpy as np

from common import RESULTS, append, done_keys, load_data, read
from dora_anchor.train import RunConfig, train_one

FINAL_SEEDS = (101, 202, 303)
METHODS = ("lora", "dora", "dora_anchor", "dora_zero")


def select(search):
    groups = defaultdict(list)
    for r in search:
        c = r["config"]
        groups[(c["method"], c["size"], c["lr"], c["dropout"], c["lam"])].append(r["best_dev_macro_f1"])
    chosen = {}
    for (m, s, lr, do, lam), f1s in groups.items():
        score = (round(float(np.mean(f1s)), 10), -lr, -do, -lam)   # max F1, then smaller lr, dropout, lambda
        if (m, s) not in chosen or score > chosen[(m, s)]["score"]:
            chosen[(m, s)] = {"score": score, "method": m, "size": s, "lr": lr, "dropout": do, "lam": lam,
                              "mean_dev_f1": float(np.mean(f1s)), "n_seeds": len(f1s)}
    for v in chosen.values():
        v.pop("score")
    return chosen


if __name__ == "__main__":
    chosen = select(read(f"{RESULTS}/search.jsonl"))
    with open(f"{RESULTS}/selected_configs.json", "w") as f:
        json.dump(sorted(chosen.values(), key=lambda d: (d["size"], d["method"])), f, indent=1)
    for v in sorted(chosen.values(), key=lambda d: (d["size"], d["method"])):
        print(v)

    out = f"{RESULTS}/final.jsonl"
    done = done_keys(out)
    splits, train, dev, heldout = load_data()
    jobs = []
    for size in (500, 1000, 2000):
        for seed in FINAL_SEEDS:
            jobs.append(RunConfig("frozen", size, lr=2e-4, seed=seed, phase="final"))
            for m in METHODS:
                c = chosen[(m, size)]
                jobs.append(RunConfig(m, size, lr=c["lr"], dropout=c["dropout"], lam=c["lam"], seed=seed, phase="final"))
    for c in jobs:
        if c.key() in done:
            continue
        r = train_one(c, train[c.size], dev, heldout_data=heldout)
        append(out, r)
        print(f"{c.key()}  dev={r['best_dev_macro_f1']:.4f}  held-out F1={r['heldout']['macro_f1']:.4f}", flush=True)

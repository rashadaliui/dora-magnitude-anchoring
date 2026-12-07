"""
Primary hyper-parameter search (Part 1, Section 3.4, Table 1; lambda grid revised - see PROTOCOL_DEVIATIONS.md).

4 methods x 3 data sizes x 12 configurations x 2 tuning seeds (11, 23) = 288 fits.
Only the development set is used. Results are appended to results/search.jsonl; the script is
resumable (already-completed keys are skipped).

Usage: python scripts/run_search.py [--sizes 500 1000 2000]
"""
import argparse
import itertools
import time

from common import RESULTS, append, done_keys, load_data
from dora_anchor.train import RunConfig, train_one

LRS = (1e-4, 2e-4, 5e-4)
DROPOUTS = (0.0, 0.05, 0.10, 0.20)          # searched for LoRA and DoRA
LAMBDAS = (0.0, 10.0, 100.0, 1000.0)        # revised grid, searched for anchored / zero-centred DoRA
TUNING_SEEDS = (11, 23)


def grid(method, size):
    if method in ("lora", "dora"):
        return [dict(lr=lr, dropout=d) for lr, d in itertools.product(LRS, DROPOUTS)]
    return [dict(lr=lr, lam=l) for lr, l in itertools.product(LRS, LAMBDAS)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 1000, 2000])
    args = ap.parse_args()
    out = f"{RESULTS}/search.jsonl"
    done = done_keys(out)
    splits, train, dev, _ = load_data()
    jobs = [RunConfig(m, s, seed=seed, phase="search", **g)
            for s in args.sizes for m in ("lora", "dora", "dora_anchor", "dora_zero")
            for g in grid(m, s) for seed in TUNING_SEEDS]
    todo = [c for c in jobs if c.key() not in done]
    print(f"{len(jobs)} fits in grid, {len(todo)} remaining", flush=True)
    t0 = time.time()
    for i, c in enumerate(todo, 1):
        r = train_one(c, train[c.size], dev)
        append(out, r)
        el = time.time() - t0
        print(f"[{i}/{len(todo)}] {c.key()} devF1={r['best_dev_macro_f1']:.4f} ep={r['best_epoch']} "
              f"{r['runtime_s']:.0f}s  eta={el / i * (len(todo) - i) / 60:.0f}min", flush=True)

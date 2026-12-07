# Magnitude-Anchored DoRA for Low-Resource Sentiment Classification

**Module:** CMP030L043 Deep Learning and Generative AI — Part 2 (Artefact)
**Builds on:** the Part 1 proposal *"Magnitude Anchoring for Low-Resource Sentiment Classification"* (extension of DoRA [1]).

This repository implements, from scratch in PyTorch, LoRA [2] and DoRA [1] adapters for DistilBERT [4] and the
Part 1 extension: a **magnitude-anchoring penalty** that keeps DoRA's learned magnitude vectors close to their
pretrained values, compared against a **zero-centred shrinkage control** with identical normalisation.
Everything is evaluated on SST-2 [5] with 500 / 1,000 / 2,000 labelled training examples.

```
R_anchor = 1/L Σ_l ||m_l − m_l⁰||² / (||m_l⁰||² + ε)        (Part 1, eq. 3 — proposed)
R_zero   = 1/L Σ_l ||m_l||²        / (||m_l⁰||² + ε)        (Part 1, eq. 4 — control)
L        = CE + λ R                                          (Part 1, eq. 5)
```

---

## 1. Repository structure

```
dora_anchor/            core library
  adapters.py           LoRALinear, DoRALinear, magnitude penalties, drift diagnostics
  model.py              DistilBERT + adapters on q_lin / v_lin (12 modules), frozen backbone
  data.py               SST-2 loading, de-duplication, stratified dev split, nested subsets
  train.py              training loop (Adam, warm-up/decay, clipping, best-dev checkpoint)
  metrics.py            macro-F1, accuracy, per-class P/R, confusion, ECE, paired bootstrap
scripts/
  run_diagnostic.py     Part 1 §3.3 diagnostic (500 examples, seed 42)
  run_diagnostic2.py    follow-up diagnostic after the pre-registered pause
  run_search.py         288-fit hyper-parameter search (dev set only)
  run_final.py          selection + 3 fresh seeds per method/size, single held-out evaluation
  run_classical.py      naive Bayes / logistic regression baselines
  analyse.py            all tables (results/tables) and figures (figures/)
  bench_overhead.py     runtime cost of the penalty with/without the per-step diagnostic
  build_notebook.py     regenerates the walkthrough notebook
tests/test_adapters.py  implementation checks (identity at init, finite-difference gradients, λ=0 ≡ DoRA, …)
notebooks/Part2_walkthrough.ipynb   executed notebook showing every result without retraining
results/                raw JSON-lines logs of every run + derived tables
figures/                report figures
data/                   saved split identities (CSV) and split report
PROTOCOL_DEVIATIONS.md  revisions made after the diagnostic, before any held-out evaluation
```

## 2. Setup

Python ≥ 3.10. A CUDA GPU is recommended (developed on an RTX 3050 Laptop, 4 GB; peak use < 1 GB).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU wheel
pip install -r requirements.txt
```

An internet connection is needed on first use: the code downloads `distilbert-base-uncased` (~270 MB) and
`stanfordnlp/sst2` from the Hugging Face Hub, caching the model in the Hugging Face cache and SST-2 in `data/`.
Later runs reuse the cache. Training itself makes no Hub requests (Hub kernels are disabled in `model.py`).

## 3. How to run

All commands are run from the repository root.

| Step | Command | Time (RTX 3050) |
|---|---|---|
| Implementation checks | `python -m tests.test_adapters` | ~30 s |
| Diagnostic (Part 1 §3.3) | `python scripts/run_diagnostic.py --lam 0.1 1 10 100` then `python scripts/run_diagnostic2.py` | ~3 min |
| Classical baselines | `python scripts/run_classical.py` | ~10 s |
| Hyper-parameter search (288 fits) | `python scripts/run_search.py` | ~2 h |
| Final evaluation (45 fits) | `python scripts/run_final.py` | ~25 min |
| Tables + figures | `python scripts/analyse.py` | ~10 min (bootstrap tests) |
| Penalty overhead benchmark | `python scripts/bench_overhead.py` | ~3 min |
| Notebook | `jupyter nbconvert --to notebook --execute --inplace notebooks/Part2_walkthrough.ipynb` | ~1 min |

`run_search.py` and `run_final.py` are **resumable**: completed runs are skipped on restart.
To reproduce a single configuration quickly:

```python
import sys; sys.path.insert(0, "scripts")
from common import load_data
from dora_anchor.train import RunConfig, train_one
_, train, dev, heldout = load_data()
r = train_one(RunConfig("dora_anchor", 500, lr=5e-4, lam=1000, seed=101, phase="final"), train[500], dev, heldout)
print(r["heldout"]["macro_f1"])
```

## 4. Experimental protocol (summary)

* **Backbone:** `distilbert-base-uncased`, frozen; adapters on query and value projections of all 6 layers
  (rank 8, α = 16); classification head trainable and identically initialised per seed across methods.
* **Data:** dev = 1,000 stratified examples reserved from SST-2 train; nested stratified training subsets
  500 ⊂ 1,000 ⊂ 2,000 from the remainder; **held-out = official SST-2 validation split (872)**, used only once per
  final run. Exact duplicates removed; sub-phrase overlap disclosed in `data/split_report.json`.
* **Training:** Adam (no weight decay), linear warm-up 6 % + linear decay, batch 16, max length 128, gradient
  clipping 1.0, 5 epochs, best-dev-macro-F1 checkpoint (ties → earlier epoch).
* **Search:** LoRA/DoRA: lr ∈ {1e-4, 2e-4, 5e-4} × adapter dropout ∈ {0, .05, .1, .2};
  anchored/zero DoRA: lr × λ ∈ {0, 10, 100, 1000}; tuning seeds 11, 23 → 288 fits.
* **Final:** selected configs retrained with seeds 101, 202, 303 → mean ± SD, seed-paired differences and an
  example-level bootstrap CI.
* **Deviations:** the Part 1 diagnostic paused the search (negligible drift, inactive penalty); the λ grid was
  rescaled *before* any held-out evaluation — see `PROTOCOL_DEVIATIONS.md`.

## 5. Results

Held-out SST-2 macro-F1 (mean ± SD over seeds 101/202/303; classical models are deterministic):

| Method | n = 500 | n = 1,000 | n = 2,000 |
|---|---|---|---|
| Naive Bayes | 0.674 | 0.711 | 0.702 |
| Logistic regression | 0.647 | 0.707 | 0.724 |
| Frozen backbone | 0.805 ± 0.012 | 0.822 ± 0.003 | 0.818 ± 0.001 |
| LoRA | 0.848 ± 0.002 | 0.867 ± 0.006 | 0.869 ± 0.002 |
| DoRA | 0.850 ± 0.003 | 0.867 ± 0.005 | 0.867 ± 0.004 |
| Anchored DoRA (proposed) | 0.855 ± 0.002 | 0.863 ± 0.005 | 0.865 ± 0.004 |
| Zero-centred DoRA (control) | 0.857 ± 0.002 | 0.857 ± 0.004 | 0.864 ± 0.006 |

Anchoring works mechanically (it cuts magnitude drift by up to ~100×, Fig. 5), but no adapter variant beats
another beyond seed noise: every anchored-vs-DoRA bootstrap 95 % CI includes 0. Full tables are in
`results/tables/`, figures in `figures/`, and everything is shown in `notebooks/Part2_walkthrough.ipynb`.

## 6. Reproducibility notes

* Seeds fixed for Python, NumPy and PyTorch; deterministic cuDNN; eager attention (memory-efficient SDPA
  backward is non-deterministic). TF32 matrix multiplication is enabled for speed; on a different GPU, results
  may differ in the 3rd–4th decimal.
* Every run's configuration, per-epoch history, drift diagnostics, runtime, peak GPU memory and (for final
  runs) held-out probabilities are logged in `results/*.jsonl`, including λ = 0 and unsuccessful settings.

## 7. Licences and ethics

DistilBERT is released under Apache-2.0; SST-2 is distributed via the Hugging Face Hub (`stanfordnlp/sst2`)
for research use. The classifier is a research prototype trained on English movie-review snippets and is not
suitable for consequential decisions.

## 8. Use of AI tools

AI assistance (Claude, Anthropic) was used to write and debug the code in this repository. All code was
run, tested and checked by the author.

## References

[1] S.-Y. Liu et al., "DoRA: Weight-Decomposed Low-Rank Adaptation," ICML, 2024.
[2] E. J. Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models," arXiv:2106.09685, 2021.
[3] T. Salimans and D. P. Kingma, "Weight Normalization," arXiv:1602.07868, 2016.
[4] V. Sanh et al., "DistilBERT, a distilled version of BERT," arXiv:1910.01108, 2019.
[5] R. Socher et al., "Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank," EMNLP, 2013.

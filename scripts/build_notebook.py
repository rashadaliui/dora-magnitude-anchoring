"""Generate notebooks/Part2_walkthrough.ipynb (executed afterwards with nbconvert so all outputs are visible)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

nb.cells = [
    md("""# Magnitude-Anchored DoRA for Low-Resource Sentiment Classification — Part 2 artefact walkthrough

This notebook runs **top-to-bottom without retraining**: it verifies the implementation, shows the data
splits, and loads the saved experiment logs in `results/` to display every table and figure used in the report.
Training itself is done by the scripts in `scripts/` (see `README.md`); set `RUN_SMOKE_TRAINING = True`
below to also run one short training job live.

**Research question (Part 1):** does anchoring DoRA magnitude vectors to their pretrained values
(`R_anchor = mean_l ||m_l − m_l⁰||² / ||m_l⁰||²`) improve generalisation over standard DoRA and over a
zero-centred shrinkage control (`R_zero = mean_l ||m_l||² / ||m_l⁰||²`) with 500–2,000 SST-2 labels?"""),
    code("""import os, sys, json
ROOT = os.path.abspath('..') if os.path.basename(os.getcwd()) == 'notebooks' else os.getcwd()
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, 'scripts'))
os.chdir(ROOT)
import pandas as pd, torch
from IPython.display import Image, Markdown, display
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())
RUN_SMOKE_TRAINING = False"""),
    md("## 1. Implementation checks (Part 1, Sections 3.3 and 3.5)\n"
       "Identity at initialisation, penalty values at initialisation, fast forward path = explicit effective weight, "
       "finite-difference gradient check of both penalties, frozen `m⁰`, frozen backbone, and λ = 0 reproducing DoRA."),
    code("""import tests.test_adapters as T
for name in [n for n in dir(T) if n.startswith('test_')]:
    getattr(T, name)(); print('PASS', name)"""),
    md("## 2. Data splits and leakage control"),
    code("""from dora_anchor.data import build_splits
splits = build_splits(save=False)
print(json.dumps(splits.report, indent=1))
display(splits.subsets[500].head())"""),
    md("## 3. Model: DistilBERT + DoRA on query/value projections"),
    code("""from dora_anchor.model import build_model, count_trainable
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
for m in ['frozen', 'lora', 'dora', 'dora_anchor']:
    model, ads = build_model(m, seed=0, device=dev)
    print(f'{m:12s} trainable params = {count_trainable(model):,}  adapted modules = {len(ads)}')
print(model.distilbert.transformer.layer[0].attention)
del model"""),
]


def fig(path, caption):
    nb.cells.append(code(f"display(Markdown('**{caption}**')); display(Image('{path}', width=750))"))


nb.cells += [
    md("## 4. Fig. 1 — Method overview"),
]
fig("figures/fig1_architecture.png", "Figure 1. DoRA with magnitude anchoring (proposed) and zero-centred control.")
nb.cells += [
    md("## 5. Diagnostic and pre-registered pause (development data only)\n"
       "The Part 1 diagnostic triggered both pause conditions (negligible drift, inactive penalty). "
       "The documented revision is shown below."),
    code("display(pd.read_csv('results/tables/diagnostic.csv'))\n"
         "display(Markdown(open('PROTOCOL_DEVIATIONS.md').read()))"),
    md("## 6. Hyper-parameter search (288 fits, development macro-F1)"),
    code("""s = pd.read_csv('results/tables/search_all_fits.csv')
print(len(s), 'search fits'); display(pd.read_csv('results/tables/search_cost_minutes.csv'))
display(pd.DataFrame(json.load(open('results/selected_configs.json'))))"""),
    md("## 7. Held-out results (3 fresh seeds per selected configuration)"),
    code("""h = pd.read_csv('results/tables/heldout_summary.csv')
display(h[['size','method','f1_mean','f1_sd','acc_mean','ece_mean','recall_neg','recall_pos','drift_R','runtime_s','peak_mem_mb','params']].round(4))"""),
]
fig("figures/fig2_heldout_f1_vs_size.png", "Figure 2. Held-out macro-F1 versus labelled training size.")
fig("figures/fig3_adapter_comparison_bars.png", "Figure 3. Adapter methods at each data size (mean ± SD, 3 seeds).")
nb.cells += [
    md("### Paired comparisons (seed-paired differences and example-level bootstrap 95 % CI)"),
    code("display(pd.read_csv('results/tables/paired_comparisons.csv').round(4))"),
    md("## 8. Training dynamics and mechanism analysis"),
]
fig("figures/fig4_learning_curves.png", "Figure 4. Learning curves of the selected configurations (final seeds).")
fig("figures/fig5_magnitude_drift.png", "Figure 5. Magnitude drift per epoch (eq. 3) by penalty strength.")
fig("figures/fig6_lambda_sensitivity.png", "Figure 6. Development macro-F1 versus λ: anchoring vs zero-centred shrinkage.")
fig("figures/fig7_module_drift_heatmap.png", "Figure 7. Per-module relative magnitude drift (n = 2000).")
nb.cells += [code("display(pd.read_csv('results/tables/mechanism_dev.csv').round(6))"),
             md("## 9. Error analysis")]
fig("figures/fig8_confusion_matrices.png", "Figure 8. Held-out confusion matrices (n = 2000, mean of 3 seeds).")
fig("figures/fig9_error_subsets.png", "Figure 9. Accuracy on negation / contrast / length subsets.")
nb.cells += [
    code("""display(pd.read_csv('results/tables/error_subsets_n2000.csv').round(4))
ex = pd.read_csv('results/error_examples.csv')
display(ex.groupby('kind').head(8))"""),
    md("## 10. Classical baselines"),
    code("""cl = json.load(open('results/classical.json'))
display(pd.DataFrame([{'method': r['method'], 'size': r['size'], 'ngram': r['ngram'], 'hp': r['hp'],
                       'dev_f1': r['dev']['macro_f1'], 'heldout_f1': r['heldout']['macro_f1']} for r in cl]).round(4))"""),
    md("## 11. Optional: live smoke training run (≈15 s on GPU)"),
    code("""if RUN_SMOKE_TRAINING:
    from common import load_data
    from dora_anchor.train import RunConfig, train_one
    _, train, devd, _ = load_data()
    r = train_one(RunConfig('dora_anchor', 500, lr=5e-4, lam=1000, epochs=2, seed=1, phase='smoke'), train[500], devd, verbose=True)
    print('best dev macro-F1', r['best_dev_macro_f1'])
else:
    print('Skipped (set RUN_SMOKE_TRAINING = True to run).')"""),
]
os.makedirs(os.path.join(ROOT, "notebooks"), exist_ok=True)
nbf.write(nb, os.path.join(ROOT, "notebooks", "Part2_walkthrough.ipynb"))
print("notebook written")

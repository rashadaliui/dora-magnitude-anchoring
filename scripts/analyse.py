"""
Produce every table and figure used in the report from results/*.jsonl.

Outputs
-------
results/tables/*.csv        summary tables (held-out, paired tests, mechanism, costs, error subsets)
results/error_examples.csv  qualitative examples for error analysis
figures/*.png               figures referenced in the report
"""
import json
import os
from collections import defaultdict

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from common import RESULTS, ROOT, read  # noqa: E402
from dora_anchor.data import build_splits  # noqa: E402

FIG = os.path.join(ROOT, "figures")
TAB = os.path.join(RESULTS, "tables")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

NAMES = {"frozen": "Frozen backbone", "lora": "LoRA", "dora": "DoRA", "dora_anchor": "Anchored DoRA",
         "dora_zero": "Zero-centred DoRA", "naive_bayes": "Naive Bayes", "logistic_regression": "Logistic reg."}
COLORS = {"frozen": "#9e9e9e", "lora": "#4c78a8", "dora": "#f58518", "dora_anchor": "#54a24b",
          "dora_zero": "#e45756", "naive_bayes": "#b279a2", "logistic_regression": "#9d755d"}
NEURAL = ("frozen", "lora", "dora", "dora_anchor", "dora_zero")
SIZES = (500, 1000, 2000)
plt.rcParams.update({"figure.dpi": 150, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    """Tighten the layout and write a figure to figures/<name> (PNG, 150 dpi)."""
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)


def msd(x):
    """Return (mean, sample standard deviation) of a list; SD is 0 for a single value."""
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) if len(x) > 1 else 0.0)


# ------------------------------------------------------------------------------------------------
def load():
    """Read every experiment log: final runs, search runs, diagnostics and classical baselines."""
    final = read(f"{RESULTS}/final.jsonl")
    search = read(f"{RESULTS}/search.jsonl")
    diag = read(f"{RESULTS}/diagnostic.jsonl")
    with open(f"{RESULTS}/classical.json") as f:
        classical = json.load(f)
    return final, search, diag, classical


def table_final(final, classical):
    """Held-out results per run (final_runs.csv) and per method/size (heldout_summary.csv),
    aggregated over the three final seeds and merged with the classical baselines."""
    rows = []
    for r in final:
        c, h = r["config"], r["heldout"]
        rows.append({"method": c["method"], "size": c["size"], "seed": c["seed"], "lr": c["lr"],
                     "dropout": c["dropout"], "lam": c["lam"], "heldout_macro_f1": h["macro_f1"],
                     "heldout_acc": h["accuracy"], "heldout_ece": h["ece"], "recall_neg": h["recall_neg"],
                     "recall_pos": h["recall_pos"], "dev_macro_f1": r["best_dev_macro_f1"],
                     "best_epoch": r["best_epoch"], "runtime_s": r["runtime_s"], "peak_mem_mb": r["peak_gpu_mem_mb"],
                     "trainable_params": r["trainable_params"],
                     "final_drift_R": r.get("final_drift", {}).get("anchor_R", np.nan)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{TAB}/final_runs.csv", index=False)
    agg = df.groupby(["size", "method"]).agg(
        f1_mean=("heldout_macro_f1", "mean"), f1_sd=("heldout_macro_f1", "std"),
        acc_mean=("heldout_acc", "mean"), acc_sd=("heldout_acc", "std"),
        ece_mean=("heldout_ece", "mean"), dev_f1_mean=("dev_macro_f1", "mean"),
        recall_neg=("recall_neg", "mean"), recall_pos=("recall_pos", "mean"),
        drift_R=("final_drift_R", "mean"), runtime_s=("runtime_s", "mean"),
        peak_mem_mb=("peak_mem_mb", "mean"), params=("trainable_params", "first"),
        lr=("lr", "first"), dropout=("dropout", "first"), lam=("lam", "first")).reset_index()
    cl = pd.DataFrame([{"size": r["size"], "method": r["method"], "f1_mean": r["heldout"]["macro_f1"],
                        "f1_sd": np.nan, "acc_mean": r["heldout"]["accuracy"], "ece_mean": r["heldout"]["ece"],
                        "dev_f1_mean": r["dev"]["macro_f1"], "recall_neg": r["heldout"]["recall_neg"],
                        "recall_pos": r["heldout"]["recall_pos"]} for r in classical])
    agg = pd.concat([agg, cl], ignore_index=True).sort_values(["size", "method"])
    agg.to_csv(f"{TAB}/heldout_summary.csv", index=False, float_format="%.4f")
    return df, agg


def paired_tests(final, heldout_labels, n_boot=2000):
    """Paired comparisons over the 3 final seeds + example-level bootstrap of the seed-mean F1 difference."""
    probs = defaultdict(dict)
    for r in final:
        c = r["config"]
        probs[(c["method"], c["size"])][c["seed"]] = (np.asarray(r["heldout_probs"]) >= 0.5).astype(int)
    y = np.asarray(heldout_labels)
    pairs = [("dora_anchor", "dora"), ("dora_anchor", "dora_zero"), ("dora_zero", "dora"),
             ("dora", "lora"), ("dora_anchor", "lora"), ("lora", "frozen")]
    rng = np.random.default_rng(0)
    rows = []
    for s in SIZES:
        # The same bootstrap resamples of held-out examples are reused for every comparison at this size.
        idx_all = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
        for a, b in pairs:
            if (a, s) not in probs or (b, s) not in probs:
                continue
            seeds = sorted(set(probs[(a, s)]) & set(probs[(b, s)]))
            d = [f1_score(y, probs[(a, s)][k], average="macro") - f1_score(y, probs[(b, s)][k], average="macro")
                 for k in seeds]
            # Each resample: macro-F1 difference per seed, averaged over seeds (keeps the seed pairing).
            boots = []
            for idx in idx_all:
                boots.append(np.mean([f1_score(y[idx], probs[(a, s)][k][idx], average="macro")
                                      - f1_score(y[idx], probs[(b, s)][k][idx], average="macro") for k in seeds]))
            boots = np.asarray(boots)
            # prediction disagreement rate between the two methods (same seed)
            disagree = np.mean([np.mean(probs[(a, s)][k] != probs[(b, s)][k]) for k in seeds])
            rows.append({"size": s, "comparison": f"{NAMES[a]} - {NAMES[b]}", "seed_diffs": [round(v, 4) for v in d],
                         "mean_diff": np.mean(d), "sd_diff": np.std(d, ddof=1),
                         "boot_ci_low": np.percentile(boots, 2.5), "boot_ci_high": np.percentile(boots, 97.5),
                         "p_boot_le_0": float((boots <= 0).mean()), "prediction_disagreement": disagree})
    df = pd.DataFrame(rows)
    df.to_csv(f"{TAB}/paired_comparisons.csv", index=False, float_format="%.4f")
    return df


def mechanism(search):
    """Anchored vs zero-centred at matching (lr, lambda), vs DoRA with dropout 0 (development data, tuning seeds)."""
    rows = []
    for r in search:
        c = r["config"]
        if c["method"] in ("dora_anchor", "dora_zero") or (c["method"] == "dora" and c["dropout"] == 0):
            best = r["history"][r["best_epoch"] - 1]
            last = r["history"][-1]
            rows.append({"method": c["method"], "size": c["size"], "lr": c["lr"], "lam": c["lam"], "seed": c["seed"],
                         "dev_f1": r["best_dev_macro_f1"], "final_train_ce": last["train_ce"],
                         "drift_R": last.get("drift_anchor_R", np.nan),
                         "rel_drift_median": last.get("drift_rel_drift_median", np.nan),
                         "delta_rel_median": last.get("delta_rel_median", np.nan),
                         "pen_grad_ratio": last.get("pen_grad_ratio"), "best_epoch": r["best_epoch"],
                         "best_dev_loss": best["dev_loss"]})
    df = pd.DataFrame(rows)
    agg = df.groupby(["size", "method", "lr", "lam"]).mean(numeric_only=True).drop(columns="seed").reset_index()
    agg.to_csv(f"{TAB}/mechanism_dev.csv", index=False, float_format="%.6g")
    return df, agg


def search_summary(search):
    """One row per search fit (search_all_fits.csv) and total GPU-minutes per method."""
    rows = [{"method": r["config"]["method"], "size": r["config"]["size"], "lr": r["config"]["lr"],
             "dropout": r["config"]["dropout"], "lam": r["config"]["lam"], "seed": r["config"]["seed"],
             "dev_f1": r["best_dev_macro_f1"], "runtime_s": r["runtime_s"]} for r in search]
    df = pd.DataFrame(rows)
    df.to_csv(f"{TAB}/search_all_fits.csv", index=False)
    tot = df.groupby("method").runtime_s.sum() / 60
    tot.rename("total_search_minutes").to_csv(f"{TAB}/search_cost_minutes.csv", float_format="%.1f")
    return df


# ------------------------------------------------------------------------------------------------ figures
def fig_architecture():
    """Figure 1: schematic of DoRA with the anchoring penalty and the zero-centred control."""
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)

    def box(x, y, w, h, txt, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=fc, ec="#333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=0.8))

    box(0.1, 2.6, 1.8, 0.9, "Frozen $W_0$\n(q_lin / v_lin)", "#dde6f0")
    box(0.1, 1.2, 1.8, 0.9, "Trainable $BA$\n(rank 8, $\\alpha$=16)", "#fde3c8")
    box(2.6, 1.9, 1.9, 0.9, "$V=W_0+\\frac{\\alpha}{r}BA$\ndirection $V/\\|V\\|$", "#eeeeee")
    box(2.6, 0.3, 1.9, 0.9, "Magnitude $m$\n(init $m^0=\\|W_0\\|_{row}$)", "#d8ecd3")
    box(5.2, 1.2, 1.9, 0.9, "$W'=m\\cdot V/\\|V\\|$", "#eeeeee")
    box(7.6, 2.4, 2.3, 1.1, "Classifier loss\n$\\mathcal{L}_{CE}$", "#dde6f0")
    box(7.6, 0.2, 2.3, 1.5, "Anchor: $\\lambda\\frac{\\|m-m^0\\|^2}{\\|m^0\\|^2}$\nControl: $\\lambda\\frac{\\|m\\|^2}{\\|m^0\\|^2}$",
        "#d8ecd3")
    arrow(1.9, 3.0, 2.6, 2.4)
    arrow(1.9, 1.6, 2.6, 2.2)
    arrow(4.5, 2.3, 5.2, 1.8)
    arrow(4.5, 0.75, 5.2, 1.5)
    arrow(7.1, 1.65, 7.6, 2.8)
    arrow(4.5, 0.6, 7.6, 0.8)
    ax.text(5.0, 3.75, "DistilBERT: 6 layers x {query, value} = 12 adapted modules; backbone frozen; head trainable",
            ha="center", fontsize=8, style="italic")
    save(fig, "fig1_architecture.png")


def fig_heldout_vs_size(agg):
    """Held-out macro-F1 (mean +/- SD over seeds) against training-set size for every method."""
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for m in ("logistic_regression", "naive_bayes") + NEURAL:
        d = agg[agg.method == m].sort_values("size")
        if d.empty:
            continue
        ls = "--" if m in ("naive_bayes", "logistic_regression") else "-"
        ax.errorbar(d["size"], d.f1_mean, yerr=d.f1_sd.fillna(0), label=NAMES[m], color=COLORS[m], ls=ls,
                    marker="o", ms=3.5, capsize=3, lw=1.2)
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [str(s) for s in SIZES])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("Labelled training examples")
    ax.set_ylabel("Held-out macro-F1 (mean ± SD, 3 seeds)")
    ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.grid(alpha=0.3)
    save(fig, "fig2_heldout_f1_vs_size.png")


def fig_zoom_bars(agg):
    """Zoomed bar chart comparing only the four adapter methods at each data size."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6), sharey=True)
    meths = ("lora", "dora", "dora_anchor", "dora_zero")
    for ax, s in zip(axes, SIZES):
        d = agg[(agg["size"] == s) & agg.method.isin(meths)].set_index("method").loc[list(meths)]
        ax.bar(range(4), d.f1_mean, yerr=d.f1_sd, color=[COLORS[m] for m in meths], capsize=3)
        ax.set_xticks(range(4), ["LoRA", "DoRA", "Anch.", "Zero"], fontsize=8)
        ax.set_title(f"n = {s}")
        lo = (agg[agg.method.isin(meths)].f1_mean - agg[agg.method.isin(meths)].f1_sd.fillna(0)).min()
        hi = (agg[agg.method.isin(meths)].f1_mean + agg[agg.method.isin(meths)].f1_sd.fillna(0)).max()
        ax.set_ylim(lo - 0.01, hi + 0.01)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Held-out macro-F1")
    save(fig, "fig3_adapter_comparison_bars.png")


def fig_learning_curves(final):
    """Train/dev cross-entropy and dev macro-F1 per epoch for the selected configurations
    (mean over final seeds; the shaded band shows the min-max range of dev F1)."""
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.4), sharex=True)
    for j, s in enumerate(SIZES):
        for m in NEURAL:
            runs = [r for r in final if r["config"]["method"] == m and r["config"]["size"] == s]
            if not runs:
                continue
            tr = np.array([[h["train_ce"] for h in r["history"]] for r in runs])
            dv = np.array([[h["dev_loss"] for h in r["history"]] for r in runs])
            f1 = np.array([[h["dev_macro_f1"] for h in r["history"]] for r in runs])
            ep = np.arange(1, tr.shape[1] + 1)
            axes[0, j].plot(ep, tr.mean(0), color=COLORS[m], ls="-", lw=1.1, label=NAMES[m])
            axes[0, j].plot(ep, dv.mean(0), color=COLORS[m], ls=":", lw=1.1)
            axes[1, j].plot(ep, f1.mean(0), color=COLORS[m], lw=1.1)
            axes[1, j].fill_between(ep, f1.min(0), f1.max(0), color=COLORS[m], alpha=0.12)
        axes[0, j].set_title(f"n = {s}")
        axes[1, j].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("CE loss (solid=train, dotted=dev)")
    axes[1, 0].set_ylabel("Dev macro-F1")
    axes[0, 0].legend(fontsize=6.5, frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
    save(fig, "fig4_learning_curves.png")


def fig_drift(search, size=2000):
    """Magnitude drift per epoch (tuning-seed mean, lr 2e-4): DoRA vs anchored / zero at each lambda."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, meth in zip(axes, ("dora_anchor", "dora_zero")):
        base = [r for r in search if r["config"]["method"] == "dora" and r["config"]["size"] == size
                and r["config"]["lr"] == 2e-4 and r["config"]["dropout"] == 0]
        if base:
            h = np.array([[e["drift_anchor_R"] for e in r["history"]] for r in base]).mean(0)
            ax.plot(range(1, len(h) + 1), h, color="k", lw=1.6, label="DoRA (no penalty)")
        cmap = plt.get_cmap("viridis")
        for i, lam in enumerate((10.0, 100.0, 1000.0)):
            runs = [r for r in search if r["config"]["method"] == meth and r["config"]["size"] == size
                    and r["config"]["lr"] == 2e-4 and r["config"]["lam"] == lam]
            if runs:
                h = np.array([[e["drift_anchor_R"] for e in r["history"]] for r in runs]).mean(0)
                ax.plot(range(1, len(h) + 1), h, color=cmap(i / 3), lw=1.2, label=f"λ = {lam:g}")
        ax.axhline(1e-4, color="grey", ls="--", lw=0.8)
        ax.text(1, 1.15e-4, "Part 1 drift threshold 1e-4", fontsize=6.5, color="grey")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch")
        ax.set_title(NAMES[meth] + f" (n = {size}, lr 2e-4)")
        ax.legend(fontsize=6.5, frameon=False)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(r"Normalised drift $R_{anchor}$ (eq. 3)")
    save(fig, "fig5_magnitude_drift.png")


def fig_mechanism(mech_agg):
    """Dev macro-F1 against lambda for anchored and zero-centred DoRA at each learning rate
    (lambda = 0 is drawn at x = 1 so it fits on the log axis)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.7), sharey=False)
    for ax, s in zip(axes, SIZES):
        for meth, mk in (("dora_anchor", "o"), ("dora_zero", "s")):
            for lr, ls in ((1e-4, ":"), (2e-4, "--"), (5e-4, "-")):
                d = mech_agg[(mech_agg["size"] == s) & (mech_agg.method == meth) & (mech_agg.lr == lr)].sort_values("lam")
                if d.empty:
                    continue
                x = np.where(d.lam == 0, 1, d.lam)
                ax.plot(x, d.dev_f1, ls=ls, marker=mk, ms=3, color=COLORS[meth], lw=1,
                        label=f"{'Anch.' if meth == 'dora_anchor' else 'Zero'} lr {lr:g}")
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 1000], ["0", "10", "100", "1000"])
        ax.set_xlabel("λ")
        ax.set_title(f"n = {s}")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Dev macro-F1 (mean of 2 tuning seeds)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.06))
    save(fig, "fig6_lambda_sensitivity.png")


def fig_module_drift(final, size=2000):
    """Heatmap of relative magnitude drift ||m - m0|| / ||m0|| per layer and projection (n = 2000)."""
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    mats = {}
    for m in ("dora", "dora_anchor", "dora_zero"):
        runs = [r for r in final if r["config"]["method"] == m and r["config"]["size"] == size and "final_drift" in r]
        if runs:
            mats[m] = np.array([r["final_drift"]["rel_drift_per_module"] for r in runs]).mean(0)
    vmax = max((v.max() for v in mats.values()), default=1)
    for ax, m in zip(axes, ("dora", "dora_anchor", "dora_zero")):
        if m not in mats:
            continue
        im = ax.imshow(mats[m].reshape(6, 2), cmap="magma", vmin=0, vmax=vmax, aspect="auto")
        ax.set_xticks([0, 1], ["query", "value"])
        ax.set_yticks(range(6), [f"layer {i}" for i in range(6)], fontsize=7)
        ax.set_title(NAMES[m], fontsize=8)
    fig.colorbar(im, ax=axes, shrink=0.8, label=r"$\|m-m^0\|/\|m^0\|$")
    fig.savefig(os.path.join(FIG, "fig7_module_drift_heatmap.png"), bbox_inches="tight")
    plt.close(fig)


def fig_confusions(final, labels, size=2000):
    """Held-out confusion matrices for the adapter methods (n = 2000, averaged over seeds)."""
    from sklearn.metrics import confusion_matrix
    meths = ("lora", "dora", "dora_anchor", "dora_zero")
    fig, axes = plt.subplots(1, 4, figsize=(7.6, 2.1))
    for ax, m in zip(axes, meths):
        runs = [r for r in final if r["config"]["method"] == m and r["config"]["size"] == size]
        if not runs:
            continue
        cm = np.mean([confusion_matrix(labels, (np.asarray(r["heldout_probs"]) >= 0.5).astype(int), labels=[0, 1])
                      for r in runs], axis=0)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["neg", "pos"])
        ax.set_yticks([0, 1], ["neg", "pos"])
        ax.set_xlabel("Predicted")
        ax.set_title(NAMES[m], fontsize=8)
    axes[0].set_ylabel("True")
    save(fig, "fig8_confusion_matrices.png")


def error_analysis(final, heldout, classical, size=2000):
    """Held-out accuracy on linguistic subsets (negation, contrast, length) for n = 2000, and a
    CSV of qualitative examples: sentences every adapter got wrong, and where DoRA and anchored DoRA disagree."""
    text = heldout.sentence.str.lower()
    subsets = {
        "all": np.ones(len(text), bool),
        "negation": text.str.contains(r"\b(?:not|no|never|nothing|nobody|neither|nor|without|n't)\b|n't", regex=True).values,
        "contrast (but/however/although/yet)": text.str.contains(r"\b(?:but|however|although|though|yet)\b", regex=True).values,
        "long (> 25 words)": (heldout.sentence.str.split().str.len() > 25).values,
        "short (<= 10 words)": (heldout.sentence.str.split().str.len() <= 10).values,
    }
    y = heldout.label.values
    rows = []
    preds = {}
    for m in NEURAL:
        runs = [r for r in final if r["config"]["method"] == m and r["config"]["size"] == size]
        if runs:
            preds[m] = [(np.asarray(r["heldout_probs"]) >= 0.5).astype(int) for r in runs]
    for r in classical:
        if r["size"] == size:
            preds[r["method"]] = [(np.asarray(r["heldout_probs"]) >= 0.5).astype(int)]
    for name, mask in subsets.items():
        row = {"subset": name, "n": int(mask.sum())}
        for m, ps in preds.items():
            row[NAMES[m]] = np.mean([(p[mask] == y[mask]).mean() for p in ps])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f"{TAB}/error_subsets_n{size}.csv", index=False, float_format="%.4f")

    # qualitative examples: majority-vote (3 seeds) predictions for DoRA vs anchored DoRA
    if "dora" in preds and "dora_anchor" in preds:
        vote = {m: (np.mean(preds[m], axis=0) >= 0.5).astype(int) for m in preds}
        ex = heldout[["sentence", "label"]].copy()
        for m in ("lora", "dora", "dora_anchor", "dora_zero", "logistic_regression"):
            if m in vote:
                ex[NAMES[m]] = vote[m]
        ex["neg"] = subsets["negation"]
        ex["contrast"] = subsets["contrast (but/however/although/yet)"]
        all_wrong = ex[(vote["dora"] != y) & (vote["dora_anchor"] != y) & (vote["lora"] != y)]
        differ = ex[vote["dora"] != vote["dora_anchor"]]
        pd.concat([all_wrong.assign(kind="all adapters wrong"), differ.assign(kind="DoRA vs anchored differ")]) \
            .to_csv(f"{RESULTS}/error_examples.csv", index=False)
    return df


def fig_error_subsets(df):
    """Grouped bar chart of the subset accuracies produced by error_analysis()."""
    cols = [c for c in ("Logistic reg.", "Frozen backbone", "LoRA", "DoRA", "Anchored DoRA", "Zero-centred DoRA") if c in df]
    inv = {v: k for k, v in NAMES.items()}
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w = 0.8 / len(cols)
    for i, c in enumerate(cols):
        ax.bar(np.arange(len(df)) + i * w, df[c], width=w, label=c, color=COLORS[inv[c]])
    ax.set_xticks(np.arange(len(df)) + 0.4 - w / 2, [f"{s}\n(n={n})" for s, n in zip(df.subset, df.n)], fontsize=7)
    ax.set_ylabel("Held-out accuracy (n = 2000)")
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=6.5, ncol=3, frameon=False)
    ax.grid(axis="y", alpha=0.3)
    save(fig, "fig9_error_subsets.png")


def diagnostic_table(diag):
    """Summary of the Part 1 diagnostic runs: final drift, penalty/CE gradient ratio, dev F1 and cost."""
    rows = []
    for r in diag:
        c, h = r["config"], r["history"][-1]
        rows.append({"phase": c["phase"], "method": c["method"], "lr": c["lr"], "lam": c["lam"],
                     "final_drift_R": h.get("drift_anchor_R"), "pen_grad_ratio_last_epoch": h.get("pen_grad_ratio"),
                     "best_dev_f1": r["best_dev_macro_f1"], "runtime_s": r["runtime_s"],
                     "peak_mem_mb": r["peak_gpu_mem_mb"], "params": r["trainable_params"],
                     "init_penalty": r["init_penalty"]})
    pd.DataFrame(rows).to_csv(f"{TAB}/diagnostic.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    final, search, diag, classical = load()
    splits = build_splits(save=False)
    labels = splits.heldout.label.values
    diagnostic_table(diag)
    search_summary(search)
    _, mech_agg = mechanism(search)
    df, agg = table_final(final, classical)
    pt = paired_tests(final, labels)
    err = error_analysis(final, splits.heldout, classical)
    fig_architecture()
    fig_heldout_vs_size(agg)
    fig_zoom_bars(agg)
    fig_learning_curves(final)
    fig_drift(search)
    fig_mechanism(mech_agg)
    fig_module_drift(final)
    fig_confusions(final, labels)
    fig_error_subsets(err)
    pd.set_option("display.width", 200)
    print(agg[["size", "method", "f1_mean", "f1_sd", "acc_mean", "drift_R", "lr", "dropout", "lam"]].to_string(index=False))
    print(pt[["size", "comparison", "mean_diff", "sd_diff", "boot_ci_low", "boot_ci_high"]].to_string(index=False))
    print(err.to_string(index=False))

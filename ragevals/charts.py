"""All matplotlib figures used by the report, the README and the dashboard."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = ["#2563eb", "#16a34a", "#f59e0b", "#dc2626", "#7c3aed", "#0891b2", "#db2777"]
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 140, "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "axes.titleweight": "bold",
})
LABELS = {"hit@5": "Hit@5", "mrr": "MRR", "ndcg@5": "nDCG@5", "recall@5": "Recall@5",
          "precision@5": "Precision@5", "faithfulness": "Faithfulness", "answer_relevancy": "Answer\nrelevancy",
          "context_precision": "Context\nprecision", "context_recall": "Context\nrecall",
          "answer_correctness": "Answer\ncorrectness", "ragas_score": "RAGAS\nscore"}


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def grouped_bars(ax, groups: list[str], series: dict[str, list[float]], title: str, ylim=(0, 1.05)):
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(groups))
    for i, (name, vals) in enumerate(series.items()):
        bars = ax.bar(x + (i - (n - 1) / 2) * width, vals, width, label=name, color=PALETTE[i % len(PALETTE)])
        if n <= 4:  # value labels only when they fit
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", va="bottom",
                        fontsize=7 if n > 2 else 8)
    ax.set_xticks(x, [LABELS.get(g, g) for g in groups])
    ax.set_ylim(*ylim)
    ax.set_title(title)


def retriever_comparison(bench: dict, path: Path) -> Path:
    metrics = ["hit@5", "mrr", "ndcg@5", "context_precision", "context_recall", "ragas_score"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), sharey=True)
    for ax, (set_name, runs) in zip(axes, bench["retriever_runs"].items()):
        series = {r: [runs[r]["aggregate"][m] for m in metrics] for r in runs}
        grouped_bars(ax, metrics, series, f"Retriever comparison — {set_name} set (k=5)")
    axes[0].set_ylabel("score (higher is better)")
    axes[1].legend(loc="upper right", fontsize=8, ncol=2)
    return _save(fig, path)


def ragas_overview(bench: dict, path: Path) -> Path:
    best = bench["best_config"]["retriever"]
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
    series = {s: [bench["retriever_runs"][s][best]["aggregate"][m] for m in metrics] for s in bench["retriever_runs"]}
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    grouped_bars(ax, metrics, series, f"RAGAS metrics — best retriever ({best}), k=5")
    ax.axhline(0.7, ls="--", c="grey", lw=1)
    ax.text(4.45, 0.71, "target 0.70", fontsize=8, color="grey", ha="right")
    ax.legend()
    return _save(fig, path)


def hit_at_k_curves(bench: dict, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, (set_name, curves) in zip(axes, bench["recall_curves"].items()):
        for i, (r, c) in enumerate(curves.items()):
            ax.plot(c["k"], c["hit"], marker="o", ms=3.5, label=f"{r} (MRR@10 {c['mrr']:.2f})", color=PALETTE[i % 7])
        ax.set_title(f"Hit rate @ k — {set_name} set")
        ax.set_xlabel("k (documents retrieved)")
        ax.set_xticks(range(1, 11))
        ax.set_ylim(0, 1.03)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("share of questions with a relevant doc in top-k")
    return _save(fig, path)


def chunk_sweep(bench: dict, path: Path) -> Path:
    sweep = bench["chunk_sweep"]
    labels = [s["label"] for s in sweep]
    metrics = ["context_precision", "context_recall", "answer_correctness", "ragas_score"]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, m in enumerate(metrics):
        ax.plot(labels, [s["aggregate"][m] for s in sweep], marker="o", label=LABELS[m].replace("\n", " "),
                color=PALETTE[i])
    ax2 = ax.twinx()
    ax2.bar(labels, [s["avg_chunk_tokens"] for s in sweep], alpha=0.12, color="black")
    ax2.set_ylabel("avg chunk length (tokens)", color="grey")
    ax2.grid(False)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_ylim(0, 1.02)
    ax.set_title(f"Chunking strategy sweep — {bench['sweep_set']} set, {bench['best_config']['retriever']}, k=5")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, path)


def by_question_type(run: dict, path: Path, title: str) -> Path:
    types = list(run["by_type"])
    metrics = ["hit@5", "context_recall", "faithfulness", "answer_relevancy", "answer_correctness"]
    series = {LABELS[m].replace("\n", " "): [run["by_type"][t][m] for t in types] for m in metrics}
    fig, ax = plt.subplots(figsize=(11, 4.2))
    grouped_bars(ax, [f"{t}\n(n={run['by_type'][t]['n']})" for t in types], series, title)
    ax.legend(fontsize=8, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    return _save(fig, path)


def per_question_heatmap(run: dict, path: Path, title: str) -> Path:
    metrics = ["hit@5", "mrr", "context_precision", "context_recall", "faithfulness",
               "answer_relevancy", "answer_correctness"]
    recs = run["records"]
    m = np.array([[r["scores"][k] for k in metrics] for r in recs])
    fig, ax = plt.subplots(figsize=(8, 0.24 * len(recs) + 1.6))
    im = ax.imshow(m, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)
    ax.set_xticks(range(len(metrics)), [LABELS[k].replace("\n", " ") for k in metrics], rotation=30, ha="right")
    ax.set_yticks(range(len(recs)), [f"{r['qid']} {r['question'][:46]}" for r in recs], fontsize=7)
    ax.grid(False)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, fraction=0.03)
    ax.set_title(title)
    return _save(fig, path)


def metric_validation(val: dict, path: Path) -> Path:
    metrics = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]
    series = {k.replace("_", " "): [val[k][m] for m in metrics] for k in val}
    fig, ax = plt.subplots(figsize=(11, 4.3))
    grouped_bars(ax, metrics, series, "Metric sanity check — scores must drop when we corrupt the pipeline")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    return _save(fig, path)


def reranker_training(history: dict, summary: dict, path: Path) -> Path:
    ep = history["epoch"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].plot(ep, history["train_loss"], label="train", color=PALETTE[0])
    axes[0].plot(ep, history["val_loss"], label="validation (unseen docs)", color=PALETTE[3])
    axes[0].set_title("Log-loss per epoch")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(ep, history["train_auc"], label="train", color=PALETTE[0])
    axes[1].plot(ep, history["val_auc"], label="validation", color=PALETTE[3])
    axes[1].set_title("ROC-AUC per epoch")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[2].plot(ep, history["val_mrr"], color=PALETTE[1], label="reranked")
    axes[2].axhline(summary["val_mrr_first_stage"], ls="--", c="grey", label="first stage (hybrid)")
    axes[2].axvline(summary["best_epoch"], ls=":", c=PALETTE[4], label=f"best epoch {summary['best_epoch']}")
    axes[2].set_title("Validation MRR (ranking quality)")
    axes[2].set_xlabel("epoch")
    axes[2].legend(fontsize=8)
    fig.suptitle("Reranker training — MLP (32-16) on synthetic queries", fontweight="bold")
    return _save(fig, path)


def reranker_diagnostics(bundle: dict, path: Path) -> Path:
    from sklearn.metrics import roc_curve
    imp = bundle["summary"]["feature_importance"]
    y, p = np.array(bundle["val"]["y"]), np.array(bundle["val"]["p"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names = sorted(imp, key=imp.get)
    axes[0].barh(names, [imp[n] for n in names], color=PALETTE[0])
    axes[0].set_title("Permutation importance (drop in val MRR)")
    fpr, tpr, _ = roc_curve(y, p)
    axes[1].plot(fpr, tpr, color=PALETTE[3], label=f"AUC = {bundle['summary']['val_auc']:.3f}")
    axes[1].plot([0, 1], [0, 1], ls="--", c="grey")
    axes[1].set_title("ROC curve — validation pairs")
    axes[1].set_xlabel("false positive rate")
    axes[1].set_ylabel("true positive rate")
    axes[1].legend()
    return _save(fig, path)


def score_distributions(run: dict, path: Path, title: str) -> Path:
    metrics = ["context_precision", "context_recall", "faithfulness", "answer_relevancy", "answer_correctness"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(15, 3), sharey=True)
    for ax, m, c in zip(axes, metrics, PALETTE):
        ax.hist([r["scores"][m] for r in run["records"]], bins=np.linspace(0, 1, 11), color=c, edgecolor="white")
        ax.set_title(LABELS[m].replace("\n", " "), fontsize=9)
        ax.set_xlim(0, 1)
    axes[0].set_ylabel("questions")
    fig.suptitle(title, fontweight="bold")
    return _save(fig, path)


def single_run_summary(run: dict, path: Path) -> Path:
    """Compact chart for one run (used by the dashboard after an ad-hoc evaluation)."""
    k = run["config"]["k"]
    metrics = [f"hit@{k}", "mrr", f"ndcg@{k}", "context_precision", "context_recall", "faithfulness",
               "answer_relevancy", "answer_correctness"]
    vals = [run["aggregate"][m] for m in metrics]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    colors = [PALETTE[0]] * 3 + [PALETTE[1]] * 2 + [PALETTE[2]] * 3
    bars = ax.bar([LABELS.get(m, m.replace("@", "@")) for m in metrics], vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_title("Retrieval (blue) · Context (green) · Answer (orange)")
    return _save(fig, path)

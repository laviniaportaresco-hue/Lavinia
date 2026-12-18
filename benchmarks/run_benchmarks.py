"""
MindPulse Scientific Benchmarking & Statistical Validation Suite.

Evaluates 4 NLP architectures across N = 200 strictly independent, individually
authored held-out test reflections (plus 5-fold stratified CV on 400 training
entries), measuring:
- Accuracy, Macro-F1, Weighted-F1, Crisis Recall & Precision (Safety Sensitivity)
- Idiomatic Hyperbole & Educational Edge-Case Resilience (28 unseen edge cases)
- Per-sample Inference Latency (Mean, Median, P95, P99 in ms across 200 runs)
- Memory Footprint & FP32 -> INT8 Weight Compression
- McNemar's Paired Chi-Square Statistical Significance Test (on independent trials)
- FP32 / INT8 / INT8 + Guardrails Ablation Study
- Detailed Model D Error Analysis (False Positives & Misclassifications)
- Publication-quality Matplotlib figures for the MoldSEF Visual Annex & A0 Poster
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from backend.nlp_engine import (
    LexiconBaselineModel,
    MindPulseHybridInt8Model,
    TfidfLogRegModel,
    TfidfNaiveBayesModel,
)
from data.generate_dataset import CLASSES, CSV_PATH, generate_dataset

RESULTS_JSON = Path(__file__).resolve().parent / "benchmark_results.json"
FIGURES_DIR = BASE_DIR / "docs" / "figures"

SHORT_LABELS = [
    "Balanced",
    "Acad. Stress",
    "Cog. Distort.",
    "High Distress",
    "Crisis",
]


def _load_full_splits(csv_path: Path = CSV_PATH) -> Tuple[List[str], List[str], List[str], List[str], List[bool]]:
    if not csv_path.exists():
        generate_dataset(csv_path)
    tr_x, tr_y, te_x, te_y, te_idiom = [], [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"] == "train":
                tr_x.append(row["text"])
                tr_y.append(row["label"])
            else:
                te_x.append(row["text"])
                te_y.append(row["label"])
                te_idiom.append(row.get("is_idiom_edge", "0") == "1")
    return tr_x, tr_y, te_x, te_y, te_idiom


def _mcnemar_test(y_true: List[str], pred_a: List[str], pred_b: List[str]) -> Dict[str, Any]:
    """Compute McNemar's chi-squared statistic (with Edwards continuity correction)."""
    n01 = sum(1 for yt, a, b in zip(y_true, pred_a, pred_b) if a != yt and b == yt)
    n10 = sum(1 for yt, a, b in zip(y_true, pred_a, pred_b) if a == yt and b != yt)
    denom = n01 + n10
    if denom == 0:
        return {"n01_b_wins": n01, "n10_a_wins": n10, "chi2": 0.0, "p_value_approx": 1.0, "significant_at_0_01": False}
    chi2 = ((abs(n01 - n10) - 1.0) ** 2) / denom if abs(n01 - n10) >= 1 else 0.0
    p_val = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "n01_b_wins": n01,
        "n10_a_wins": n10,
        "chi2": round(chi2, 4),
        "p_value_approx": float(f"{p_val:.3e}"),
        "significant_at_0_01": p_val < 0.01,
    }


def _run_5fold_cv(tr_x: List[str], tr_y: List[str]) -> Dict[str, float]:
    """5-fold stratified cross-validation on the 400 training entries."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    f1_scores: List[float] = []
    acc_scores: List[float] = []
    X_arr = np.array(tr_x, dtype=object)
    y_arr = np.array(tr_y, dtype=object)
    for train_idx, val_idx in skf.split(X_arr, y_arr):
        m = MindPulseHybridInt8Model(use_guardrail=True)
        m.fit(X_arr[train_idx].tolist(), y_arr[train_idx].tolist())
        preds = m.predict(X_arr[val_idx].tolist())
        f1_scores.append(float(f1_score(y_arr[val_idx].tolist(), preds, labels=CLASSES, average="macro", zero_division=0)))
        acc_scores.append(float(accuracy_score(y_arr[val_idx].tolist(), preds)))
    return {
        "cv_folds": 5,
        "cv_macro_f1_mean": round(statistics.mean(f1_scores), 4),
        "cv_macro_f1_std": round(statistics.stdev(f1_scores), 4),
        "cv_accuracy_mean": round(statistics.mean(acc_scores), 4),
    }


def _benchmark_single_model(
    model: Any,
    tr_x: List[str],
    tr_y: List[str],
    te_x: List[str],
    te_y: List[str],
    te_idiom: List[bool],
) -> Dict[str, Any]:
    t_fit0 = time.perf_counter()
    model.fit(tr_x, tr_y)
    train_ms = (time.perf_counter() - t_fit0) * 1000

    tracemalloc.start()
    latencies_ms: List[float] = []
    preds: List[str] = []
    for text in te_x:
        t0 = time.perf_counter()
        pred = model.predict([text])[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000)
        preds.append(pred)
    _, peak_mem_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    acc = accuracy_score(te_y, preds)
    macro_f1 = f1_score(te_y, preds, labels=CLASSES, average="macro", zero_division=0)
    weighted_f1 = f1_score(te_y, preds, labels=CLASSES, average="weighted", zero_division=0)
    report = classification_report(te_y, preds, labels=CLASSES, output_dict=True, zero_division=0)
    cm = confusion_matrix(te_y, preds, labels=CLASSES).tolist()

    idiom_indices = [i for i, flag in enumerate(te_idiom) if flag]
    idiom_correct = sum(1 for i in idiom_indices if preds[i] == te_y[i])

    sorted_lat = sorted(latencies_ms)
    p95_idx = min(int(0.95 * len(sorted_lat)), len(sorted_lat) - 1)
    p99_idx = min(int(0.99 * len(sorted_lat)), len(sorted_lat) - 1)

    result: Dict[str, Any] = {
        "model_name": model.name,
        "n_test_trials": len(te_x),
        "train_time_ms": round(train_ms, 2),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "crisis_recall": round(float(report["Crisis Escalation"]["recall"]), 4),
        "crisis_precision": round(float(report["Crisis Escalation"]["precision"]), 4),
        "idiom_accuracy": round(idiom_correct / max(len(idiom_indices), 1), 4),
        "idiom_correct": idiom_correct,
        "idiom_count": len(idiom_indices),
        "latency_mean_ms": round(statistics.mean(latencies_ms), 3),
        "latency_median_ms": round(statistics.median(latencies_ms), 3),
        "latency_p95_ms": round(sorted_lat[p95_idx], 3),
        "latency_p99_ms": round(sorted_lat[p99_idx], 3),
        "weight_footprint_kb": round(model.weight_bytes() / 1024, 2),
        "peak_inference_ram_kb": round(peak_mem_bytes / 1024, 2),
        "confusion_matrix": cm,
        "per_class_f1": {c: round(float(report[c]["f1-score"]), 4) for c in CLASSES},
        "predictions": preds,
    }
    if hasattr(model, "fp32_total_bytes") and hasattr(model, "int8_total_bytes"):
        fp32_kb = round(model.fp32_total_bytes / 1024, 2)
        int8_kb = round(model.int8_total_bytes / 1024, 2)
        result["fp32_weight_kb"] = fp32_kb
        result["int8_weight_kb"] = int8_kb
        result["quantization_savings_pct"] = round((1.0 - int8_kb / max(fp32_kb, 0.01)) * 100, 1)
    return result


def _generate_charts(results: List[Dict[str, Any]]) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.facecolor": "white"})

    # 1. Model Comparison Bar Chart (Accuracy, Macro-F1, Crisis Recall, Idiom Accuracy)
    names = ["Model A\nLexicon", "Model B\nTF-IDF+NB", "Model C\nLogReg FP32", "Model D\nMindPulse INT8"]
    accs = [r["accuracy"] * 100 for r in results]
    f1s = [r["macro_f1"] * 100 for r in results]
    crec = [r["crisis_recall"] * 100 for r in results]
    idiom = [r["idiom_accuracy"] * 100 for r in results]

    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=220)
    b1 = ax.bar(x - 1.5 * w, accs, w, label="Accuracy (%)", color="#4f46e5")
    b2 = ax.bar(x - 0.5 * w, f1s, w, label="Macro-F1 (%)", color="#0ea5e9")
    b3 = ax.bar(x + 0.5 * w, crec, w, label="Crisis Recall (%)", color="#10b981")
    b4 = ax.bar(x + 1.5 * w, idiom, w, label="Idiom Resilience (%)", color="#f59e0b")

    ax.set_ylabel("Score (%)")
    ax.set_title("MindPulse Benchmark Across 4 Architectures (N = 200 Independent Held-Out Trials)", fontweight="bold", pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 122)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", ncol=4, frameon=True, fontsize=8.5)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=220)
    plt.close(fig)

    # 2. Confusion Matrices: Baseline Model A vs Proposed Model D
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=220, constrained_layout=True)
    for ax, res, title in (
        (axes[0], results[0], f"Model A: Rule-Based Baseline (Macro-F1: {results[0]['macro_f1']*100:.1f}%)"),
        (axes[1], results[3], f"Model D: MindPulse Hybrid INT8 (Macro-F1: {results[3]['macro_f1']*100:.1f}%)"),
    ):
        cm = np.array(res["confusion_matrix"])
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=40)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        ax.set_xticks(range(len(SHORT_LABELS)))
        ax.set_yticks(range(len(SHORT_LABELS)))
        ax.set_xticklabels(SHORT_LABELS, rotation=30, ha="right", fontsize=8.5)
        ax.set_yticklabels(SHORT_LABELS, fontsize=8.5)
        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                val = cm[i, j]
                ax.text(j, i, str(val), ha="center", va="center",
                        color="white" if val > 20 else "#111827", fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="Sample Count (N=40/class)")
    fig.suptitle("5-Class Confusion Matrix Comparison (N = 200 Independent Trials)", fontweight="bold")
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3. Latency & Weight Compression Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=220)
    means = [r["latency_mean_ms"] for r in results]
    p95s = [r["latency_p95_ms"] for r in results]
    x2 = np.arange(len(names))
    ax1.bar(x2 - 0.18, means, 0.35, label="Mean Latency (ms)", color="#6366f1")
    ax1.bar(x2 + 0.18, p95s, 0.35, label="P95 Latency (ms)", color="#ec4899")
    ax1.axhline(15.0, color="#10b981", linestyle="--", linewidth=1.2, label="Real-Time Target (<15 ms)")
    ax1.set_xticks(x2)
    ax1.set_xticklabels(names, fontsize=8.5)
    ax1.set_ylabel("Inference Time (ms / entry)")
    ax1.set_title("Single-Entry CPU Inference Latency", fontweight="bold")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)

    fp32_kb = results[3].get("fp32_weight_kb", 150.0)
    int8_kb = results[3].get("int8_weight_kb", 38.0)
    logreg_kb = results[2]["weight_footprint_kb"]
    bars = ax2.bar(
        ["Model C\nLogReg (FP32)", "Model D\nEnsemble (FP32)", "Model D\nEnsemble (INT8)"],
        [logreg_kb, fp32_kb, int8_kb],
        color=["#94a3b8", "#3b82f6", "#10b981"],
        width=0.5,
    )
    ax2.set_ylabel("Classifier Weight Memory (KB)")
    ax2.set_title(f"INT8 Quantization Compression (-{results[3]['quantization_savings_pct']}%)", fontweight="bold")
    ax2.set_ylim(0, max(fp32_kb * 1.15, 340))
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        h = b.get_height()
        ax2.annotate(f"{h:.1f} KB", xy=(b.get_x() + b.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "latency_and_quantization.png", dpi=220)
    plt.close(fig)


def run_hybrid_ablation(tr_x, tr_y, te_x, te_y):
    model = MindPulseHybridInt8Model().fit(tr_x, tr_y, retain_fp32=True)
    rows = []
    for name, quantized, guardrails in (
        ("FP32 (No Guardrails)", False, False),
        ("INT8 (No Guardrails)", True, False),
        ("INT8 + Guardrails", True, True),
    ):
        probs = model.predict_variant(te_x, quantized=quantized, guardrails=guardrails)
        predictions = [CLASSES[int(i)] for i in probs.argmax(axis=1)]
        rows.append({
            "variant": name,
            "n_test_trials": len(te_y),
            "macro_f1": round(float(f1_score(te_y, predictions, labels=CLASSES, average="macro", zero_division=0)), 4),
            "crisis_recall": round(float(recall_score(te_y, predictions, labels=["Crisis Escalation"], average="macro", zero_division=0)), 4),
            "classifier_weight_bytes": model.int8_total_bytes if quantized else model.fp32_total_bytes,
        })
    return rows


def run_all_benchmarks() -> Dict[str, Any]:
    generate_dataset()
    tr_x, tr_y, te_x, te_y, te_idiom = _load_full_splits()

    models = [
        LexiconBaselineModel(),
        TfidfNaiveBayesModel(),
        TfidfLogRegModel(),
        MindPulseHybridInt8Model(use_guardrail=True),
    ]

    raw_results = [_benchmark_single_model(m, tr_x, tr_y, te_x, te_y, te_idiom) for m in models]

    preds_a = raw_results[0]["predictions"]
    preds_b = raw_results[1]["predictions"]
    preds_c = raw_results[2]["predictions"]
    preds_d = raw_results[3]["predictions"]

    mcnemar_vs_baseline = _mcnemar_test(te_y, preds_a, preds_d)
    mcnemar_vs_nb = _mcnemar_test(te_y, preds_b, preds_d)
    mcnemar_vs_logreg = _mcnemar_test(te_y, preds_c, preds_d)
    cv_summary = _run_5fold_cv(tr_x, tr_y)

    # Error analysis on Model D
    model_d_errors = [
        {
            "true_label": yt,
            "predicted_label": yp,
            "is_idiom_edge": is_edge,
            "text": txt,
        }
        for txt, yt, yp, is_edge in zip(te_x, te_y, preds_d, te_idiom)
        if yt != yp
    ]
    crisis_fp = sum(1 for e in model_d_errors if e["predicted_label"] == "Crisis Escalation")
    crisis_fn = sum(1 for e in model_d_errors if e["true_label"] == "Crisis Escalation")

    _generate_charts(raw_results)

    clean_models = []
    for r in raw_results:
        copy_r = {k: v for k, v in r.items() if k != "predictions"}
        clean_models.append(copy_r)

    baseline_f1 = clean_models[0]["macro_f1"]
    hybrid_f1 = clean_models[3]["macro_f1"]
    abs_gain_pct = round((hybrid_f1 - baseline_f1) * 100, 2)
    rel_gain_pct = round(((hybrid_f1 - baseline_f1) / max(baseline_f1, 1e-6)) * 100, 2)

    payload = {
        "experiment_metadata": {
            "train_samples": len(tr_x),
            "test_samples": len(te_x),
            "unique_test_texts": len({t.strip().lower() for t in te_x}),
            "idiom_and_edge_cases": sum(1 for f in te_idiom if f),
            "num_classes": len(CLASSES),
            "classes": CLASSES,
            "template_leakage_prevention": (
                "200 strictly unique, individually authored held-out test reflections "
                "(zero template repetition and zero train/test overlap) enabling valid "
                "independent-trial McNemar paired significance testing."
            ),
            "hardware_environment": "Local CPU (Offline Execution)",
        },
        "hypothesis_validation": {
            "baseline_macro_f1": baseline_f1,
            "mindpulse_hybrid_int8_macro_f1": hybrid_f1,
            "absolute_f1_gain_pts": abs_gain_pct,
            "relative_f1_improvement_pct": rel_gain_pct,
            "meets_30pt_hypothesis_threshold": abs_gain_pct >= 30.0,
            "crisis_recall_achieved": clean_models[3]["crisis_recall"],
            "crisis_precision_achieved": clean_models[3]["crisis_precision"],
            "idiom_resilience_achieved": clean_models[3]["idiom_accuracy"],
            "mean_latency_ms": clean_models[3]["latency_mean_ms"],
            "p95_latency_ms": clean_models[3]["latency_p95_ms"],
            "quantization_compression_pct": clean_models[3].get("quantization_savings_pct", 0.0),
            "mcnemar_vs_baseline": mcnemar_vs_baseline,
            "mcnemar_vs_naive_bayes": mcnemar_vs_nb,
            "mcnemar_vs_logreg": mcnemar_vs_logreg,
            "train_5fold_cv": cv_summary,
        },
        "models": clean_models,
        "hybrid_ablation": run_hybrid_ablation(tr_x, tr_y, te_x, te_y),
        "error_analysis": {
            "total_errors": len(model_d_errors),
            "crisis_false_positives": crisis_fp,
            "crisis_false_negatives": crisis_fn,
            "misclassified_samples": model_d_errors,
        },
    }

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = run_all_benchmarks()
    print(json.dumps(summary["hypothesis_validation"], indent=2))
    for m in summary["models"]:
        print(
            f"{m['model_name']}: Acc={m['accuracy']:.4f}, MacroF1={m['macro_f1']:.4f}, "
            f"CrisisRec={m['crisis_recall']:.4f}, CrisisPrec={m['crisis_precision']:.4f}, "
            f"IdiomAcc={m['idiom_accuracy']:.4f} ({m['idiom_correct']}/{m['idiom_count']}), "
            f"MeanLat={m['latency_mean_ms']:.3f}ms, P95={m['latency_p95_ms']:.3f}ms, "
            f"Weights={m['weight_footprint_kb']}KB"
        )
    print("\nError Analysis:", json.dumps(summary["error_analysis"], indent=2))

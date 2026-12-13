"""
model_evaluation_comparison_v3.py
=================================
Unified evaluation for the triage-acuity classification project
(Logistic Regression, Decision Tree, Random Forest, KNN, SVM, Gradient Boosting).

Backward compatible with v2: `evaluate_models(...)` and `print_model_details(...)`
keep the same signatures and still return (summary_df, details).

What is new in v3
-----------------
* Same test set for every model (one place, one set of metrics).
* Accuracy, Balanced Accuracy, Macro + Weighted Precision/Recall/F1,
  Cohen's Kappa (quadratic-weighted, suits ordinal 1-5 acuity), MCC.
* Optional Train accuracy and Train-Test gap (overfitting check).
* Optional training time (pass `train_times`).
* ROC-AUC (one-vs-rest, macro) when the model has predict_proba.
* Clinical safety metrics for triage:
    - Under-triage rate : patient predicted LESS urgent than reality (dangerous)
    - Over-triage rate  : patient predicted MORE urgent than reality
    - Within-1 accuracy : prediction is off by at most one acuity level
    - Critical recall   : recall on the most urgent class (acuity 1, configurable)
* Per-class precision/recall/F1 table for all models side by side.
* Plots: metric bar chart, grid of confusion matrices (counts + row-normalised),
  per-class F1 heatmap.
* Export: CSV / Excel (several sheets) / PNG figures, in one call.

Convention: lower acuity number = more urgent (ESI: 1 = resuscitation, 5 = non-urgent).
If your labels are the opposite, pass `most_urgent_label=` / `lower_is_more_urgent=False`.
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

__all__ = [
    "evaluate_models",
    "print_model_details",
    "plot_metric_comparison",
    "plot_confusion_matrices",
    "plot_per_class_f1",
    "plot_train_test_gap",
    "export_results",
    "run_full_evaluation",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _safe_roc_auc(model, X, y_true, labels):
    """Macro one-vs-rest ROC-AUC, or NaN if the model has no usable probabilities."""
    if not hasattr(model, "predict_proba"):
        return np.nan
    try:
        proba = model.predict_proba(X)
        classes = list(getattr(model, "classes_", labels))
        if len(classes) != proba.shape[1]:
            return np.nan
        return roc_auc_score(
            y_true, proba, multi_class="ovr", average="macro", labels=classes
        )
    except Exception:
        return np.nan


def _triage_errors(y_true, y_pred, lower_is_more_urgent=True):
    """Under-/over-triage rates and within-one-level accuracy (ordinal labels)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    try:
        diff = y_pred.astype(float) - y_true.astype(float)
    except (TypeError, ValueError):
        return np.nan, np.nan, np.nan
    if not lower_is_more_urgent:
        diff = -diff
    # diff > 0 -> predicted a higher number -> LESS urgent than reality
    under = float(np.mean(diff > 0))
    over = float(np.mean(diff < 0))
    within1 = float(np.mean(np.abs(diff) <= 1))
    return under, over, within1


def _round(x, nd=4):
    return round(float(x), nd) if x is not None and not pd.isna(x) else np.nan


# --------------------------------------------------------------------------- #
# Core evaluation
# --------------------------------------------------------------------------- #
def evaluate_models(
    models_dict,
    X_test,
    y_test,
    average="weighted",
    save_csv_path=None,
    X_train=None,
    y_train=None,
    train_times=None,
    sort_by=None,
    most_urgent_label=None,
    lower_is_more_urgent=True,
):
    """
    Evaluate several fitted classifiers on the SAME test set.

    Parameters
    ----------
    models_dict : dict[str, estimator]
        {name: fitted estimator or Pipeline}.
    X_test, y_test : test features / true labels.
    average : {"weighted", "macro"}
        Which average is used for the "headline" Precision/Recall/F1 columns
        (both macro and weighted F1 are always reported as well).
    save_csv_path : str or None
        Save summary table as CSV (kept for v2 compatibility).
    X_train, y_train : optional
        If given, adds Train Accuracy and Train-Test Gap columns.
    train_times : dict[str, float] or None
        Optional {name: seconds}; adds a "Train Time (s)" column.
    sort_by : str or None
        Column to sort by. Defaults to f"F1 ({average})".
    most_urgent_label : label or None
        Class used for "Critical Recall". Defaults to the min label if
        lower_is_more_urgent else the max label.
    lower_is_more_urgent : bool
        True for ESI style acuity (1 = most urgent).

    Returns
    -------
    summary_df : pd.DataFrame
    details : dict[name -> dict] with keys:
        confusion_matrix, confusion_matrix_norm, classification_report,
        per_class (DataFrame), y_pred
    """
    if not models_dict:
        raise ValueError("models_dict cannot be empty. Provide at least one trained model.")
    if average not in {"weighted", "macro"}:
        raise ValueError("average must be 'weighted' or 'macro'.")

    y_test = np.asarray(y_test)
    labels = np.unique(y_test)
    if most_urgent_label is None:
        most_urgent_label = labels.min() if lower_is_more_urgent else labels.max()

    rows, details = [], {}

    for name, model in models_dict.items():
        y_pred = model.predict(X_test)

        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
            f"Precision ({average})": precision_score(y_test, y_pred, average=average, zero_division=0),
            f"Recall ({average})": recall_score(y_test, y_pred, average=average, zero_division=0),
            f"F1 ({average})": f1_score(y_test, y_pred, average=average, zero_division=0),
            "F1 (macro)": f1_score(y_test, y_pred, average="macro", zero_division=0),
            "F1 (weighted)": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "MCC": matthews_corrcoef(y_test, y_pred),
        }

        try:
            row["Kappa (quadratic)"] = cohen_kappa_score(y_test, y_pred, weights="quadratic")
        except Exception:
            row["Kappa (quadratic)"] = np.nan

        row["ROC-AUC (ovr)"] = _safe_roc_auc(model, X_test, y_test, labels)

        under, over, within1 = _triage_errors(y_test, y_pred, lower_is_more_urgent)
        row["Under-triage %"] = under * 100 if not pd.isna(under) else np.nan
        row["Over-triage %"] = over * 100 if not pd.isna(over) else np.nan
        row["Within-1 Acc"] = within1

        crit_mask = y_test == most_urgent_label
        row[f"Critical Recall (class {most_urgent_label})"] = (
            float(np.mean(y_pred[crit_mask] == most_urgent_label)) if crit_mask.any() else np.nan
        )

        if X_train is not None and y_train is not None:
            tr_acc = accuracy_score(y_train, model.predict(X_train))
            row["Train Accuracy"] = tr_acc
            row["Train-Test Gap"] = tr_acc - row["Accuracy"]

        if train_times and name in train_times:
            row["Train Time (s)"] = train_times[name]

        rows.append(row)

        # ---- detailed per-model artefacts ----
        cm = confusion_matrix(y_test, y_pred, labels=labels)
        cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        idx = [f"Actual_{l}" for l in labels]
        cols = [f"Pred_{l}" for l in labels]

        p, r, f, s = precision_recall_fscore_support(
            y_test, y_pred, labels=labels, zero_division=0
        )
        per_class = pd.DataFrame(
            {"Precision": p, "Recall": r, "F1": f, "Support": s},
            index=[f"Class_{l}" for l in labels],
        ).round(4)

        details[name] = {
            "confusion_matrix": pd.DataFrame(cm, index=idx, columns=cols),
            "confusion_matrix_norm": pd.DataFrame(cm_norm.round(4), index=idx, columns=cols),
            "classification_report": classification_report(
                y_test, y_pred, labels=labels, zero_division=0
            ),
            "per_class": per_class,
            "y_pred": y_pred,
        }

    summary_df = pd.DataFrame(rows)
    sort_col = sort_by or f"F1 ({average})"
    ascending = sort_col in {"Under-triage %", "Over-triage %", "Train-Test Gap", "Train Time (s)"}
    summary_df = summary_df.sort_values(sort_col, ascending=ascending).reset_index(drop=True)
    summary_df.insert(0, "Rank", np.arange(1, len(summary_df) + 1))

    num_cols = summary_df.select_dtypes("number").columns.difference(["Rank"])
    summary_df[num_cols] = summary_df[num_cols].round(4)

    if save_csv_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_csv_path)), exist_ok=True)
        summary_df.to_csv(save_csv_path, index=False)

    return summary_df, details


def print_model_details(summary_df, details):
    """Print the comparison table, then per-model confusion matrices and reports."""
    print("=== Unified Model Comparison ===")
    print(summary_df.to_string(index=False))
    print("\n" + "=" * 70 + "\n")

    for name, info in details.items():
        print(f"--- {name} ---")
        print("Confusion Matrix (counts):")
        print(info["confusion_matrix"].to_string())
        print("\nConfusion Matrix (row-normalised = recall per class):")
        print(info["confusion_matrix_norm"].to_string())
        print("\nClassification Report:")
        print(info["classification_report"])
        print("-" * 70)


def best_model(summary_df, by=None):
    """Name of the top row of the summary (or best by a given column)."""
    if by is None:
        return summary_df.iloc[0]["Model"]
    asc = by in {"Under-triage %", "Over-triage %", "Train-Test Gap", "Train Time (s)"}
    return summary_df.sort_values(by, ascending=asc).iloc[0]["Model"]


# --------------------------------------------------------------------------- #
# Plots (matplotlib only; imported lazily so the module works headless)
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib.pyplot as plt

    return plt


def plot_metric_comparison(
    summary_df,
    metrics=("Accuracy", "F1 (macro)", "Balanced Accuracy", "Kappa (quadratic)"),
    save_path=None,
    show=True,
):
    """Grouped bar chart comparing chosen metrics across models."""
    plt = _plt()
    metrics = [m for m in metrics if m in summary_df.columns]
    data = summary_df.set_index("Model")[metrics]
    ax = data.plot(kind="bar", figsize=(max(9, 1.8 * len(data)), 5.5), width=0.8)
    lo = max(0.0, float(np.nanmin(data.values)) - 0.05)
    ax.set_ylim(lo, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison")
    ax.grid(axis="y", alpha=0.3)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.2f", fontsize=7, padding=2)
    plt.xticks(rotation=30, ha="right")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return ax


def plot_confusion_matrices(details, normalize=False, ncols=3, save_path=None, show=True):
    """Grid of confusion matrices, one per model (counts or row-normalised)."""
    plt = _plt()
    names = list(details)
    n = len(names)
    ncols = min(ncols, n)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows))
    axes = np.atleast_1d(axes).ravel()

    key = "confusion_matrix_norm" if normalize else "confusion_matrix"
    for ax, name in zip(axes, names):
        cm = details[name][key]
        im = ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=1 if normalize else None)
        ax.set_title(name, fontsize=11)
        ticks = range(cm.shape[0])
        lab = [c.replace("Pred_", "") for c in cm.columns]
        ax.set_xticks(ticks, lab)
        ax.set_yticks(ticks, lab)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        thr = cm.values.max() / 2
        for i in ticks:
            for j in ticks:
                v = cm.values[i, j]
                ax.text(
                    j, i, f"{v:.2f}" if normalize else f"{int(v)}",
                    ha="center", va="center", fontsize=8,
                    color="white" if v > thr else "black",
                )
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle(
        "Confusion Matrices (row-normalised)" if normalize else "Confusion Matrices (counts)",
        fontsize=14,
    )
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_per_class_f1(details, save_path=None, show=True):
    """Heatmap: F1 of every class for every model (spot weak classes fast)."""
    plt = _plt()
    f1 = pd.DataFrame({n: d["per_class"]["F1"] for n, d in details.items()}).T
    fig, ax = plt.subplots(figsize=(1.4 * f1.shape[1] + 3, 0.7 * len(f1) + 2))
    im = ax.imshow(f1.values, cmap="YlGn", vmin=max(0, f1.values.min() - 0.05), vmax=1)
    ax.set_xticks(range(f1.shape[1]), [c.replace("Class_", "Class ") for c in f1.columns])
    ax.set_yticks(range(len(f1)), f1.index)
    for i in range(f1.shape[0]):
        for j in range(f1.shape[1]):
            ax.text(j, i, f"{f1.values[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Per-class F1 by model")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return fig


def plot_train_test_gap(summary_df, save_path=None, show=True):
    """Train vs Test accuracy (needs X_train/y_train in evaluate_models)."""
    if "Train Accuracy" not in summary_df.columns:
        raise ValueError("Call evaluate_models with X_train and y_train to use this plot.")
    plt = _plt()
    d = summary_df.set_index("Model")[["Train Accuracy", "Accuracy"]].rename(
        columns={"Accuracy": "Test Accuracy"}
    )
    ax = d.plot(kind="bar", figsize=(max(9, 1.6 * len(d)), 5), width=0.75)
    ax.set_ylim(max(0, d.values.min() - 0.05), 1.0)
    ax.set_title("Overfitting check: Train vs Test accuracy")
    ax.grid(axis="y", alpha=0.3)
    for cont in ax.containers:
        ax.bar_label(cont, fmt="%.3f", fontsize=7, padding=2)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=160, bbox_inches="tight")
    if show:
        plt.show()
    return ax


# --------------------------------------------------------------------------- #
# Export + one-call runner
# --------------------------------------------------------------------------- #
def export_results(summary_df, details, out_dir="results"):
    """Write CSV, multi-sheet Excel and a Markdown summary into `out_dir`."""
    os.makedirs(out_dir, exist_ok=True)
    summary_df.to_csv(os.path.join(out_dir, "model_comparison.csv"), index=False)

    per_class_all = pd.concat(
        {n: d["per_class"] for n, d in details.items()}, names=["Model", "Class"]
    ).reset_index()
    per_class_all.to_csv(os.path.join(out_dir, "per_class_metrics.csv"), index=False)

    try:
        with pd.ExcelWriter(os.path.join(out_dir, "model_evaluation.xlsx")) as xw:
            summary_df.to_excel(xw, sheet_name="Summary", index=False)
            per_class_all.to_excel(xw, sheet_name="Per-class", index=False)
            for n, d in details.items():
                sheet = n[:24].replace("/", "-")
                d["confusion_matrix"].to_excel(xw, sheet_name=f"CM {sheet}"[:31])
                d["confusion_matrix_norm"].to_excel(xw, sheet_name=f"CMn {sheet}"[:31])
    except ImportError:
        print("openpyxl not installed -> skipped Excel export (CSV files were written).")

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# Model comparison\n\n")
        try:
            f.write(summary_df.to_markdown(index=False))
        except ImportError:
            f.write(summary_df.to_string(index=False))
        f.write("\n")
    return out_dir


def run_full_evaluation(
    models_dict,
    X_test,
    y_test,
    X_train=None,
    y_train=None,
    train_times=None,
    average="weighted",
    out_dir="results",
    show_plots=True,
    **kwargs,
):
    """
    One call = metrics + tables + all plots + files on disk.

        summary, details = run_full_evaluation(
            pipes, X_test, y_test, X_train=X_train, y_train=y_train, out_dir="results")
    """
    summary, details = evaluate_models(
        models_dict, X_test, y_test, average=average,
        X_train=X_train, y_train=y_train, train_times=train_times, **kwargs,
    )
    os.makedirs(out_dir, exist_ok=True)
    print_model_details(summary, details)

    plot_metric_comparison(summary, save_path=os.path.join(out_dir, "metrics_comparison.png"), show=show_plots)
    plot_confusion_matrices(details, False, save_path=os.path.join(out_dir, "confusion_counts.png"), show=show_plots)
    plot_confusion_matrices(details, True, save_path=os.path.join(out_dir, "confusion_normalized.png"), show=show_plots)
    plot_per_class_f1(details, save_path=os.path.join(out_dir, "per_class_f1.png"), show=show_plots)
    if "Train Accuracy" in summary.columns:
        plot_train_test_gap(summary, save_path=os.path.join(out_dir, "train_vs_test.png"), show=show_plots)

    export_results(summary, details, out_dir)
    print(f"\nBest model by F1 ({average}): {best_model(summary)}   |   files saved in '{out_dir}/'")
    return summary, details

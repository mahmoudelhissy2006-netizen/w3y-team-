import pandas as pd
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)


def evaluate_models(models_dict, X_test, y_test, average="weighted", save_csv_path=None):
    """
    Evaluate multiple trained classification models on the real shared test set
    and return a unified comparison DataFrame along with detailed reports.

    Parameters
    ----------
    models_dict : dict
        Mapping of {model_name: fitted_estimator_or_pipeline}.
    X_test : array-like or pd.DataFrame
        Test features split from the real dataset (e.g., data.csv).
    y_test : array-like or pd.Series
        True target labels (e.g., triage_acuity).
    average : str, default="weighted"
        Averaging strategy for multi-class precision, recall, and F1-score.
    save_csv_path : str or None, default=None
        Optional file path to save the summary DataFrame as a CSV file.

    Returns
    -------
    summary_df : pd.DataFrame
        Sorted comparison table of metrics across all models.
    details : dict
        Per-model confusion matrix DataFrame and text classification report.
    """
    if not models_dict:
        raise ValueError("models_dict cannot be empty. Provide at least one trained model.")

    rows = []
    details = {}
    labels = np.unique(y_test)

    for name, model in models_dict.items():
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average=average, zero_division=0)
        rec = recall_score(y_test, y_pred, average=average, zero_division=0)
        f1 = f1_score(y_test, y_pred, average=average, zero_division=0)

        rows.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            f"Precision ({average})": round(prec, 4),
            f"Recall ({average})": round(rec, 4),
            f"F1-Score ({average})": round(f1, 4),
        })

        cm = confusion_matrix(y_test, y_pred, labels=labels)
        cm_df = pd.DataFrame(
            cm,
            index=[f"Actual_{lbl}" for lbl in labels],
            columns=[f"Pred_{lbl}" for lbl in labels],
        )

        details[name] = {
            "confusion_matrix": cm_df,
            "classification_report": classification_report(
                y_test, y_pred, labels=labels, zero_division=0
            ),
        }

    summary_df = (
        pd.DataFrame(rows)
        .sort_values(by=f"F1-Score ({average})", ascending=False)
        .reset_index(drop=True)
    )

    if save_csv_path:
        summary_df.to_csv(save_csv_path, index=False)

    return summary_df, details


def print_model_details(summary_df, details):
    """Print unified comparison table followed by labeled confusion matrices and reports."""
    print("=== Unified Model Comparison ===")
    print(summary_df.to_string(index=False))
    print("\n" + "=" * 65 + "\n")

    for name, info in details.items():
        print(f"--- {name} ---")
        print("Confusion Matrix:")
        print(info["confusion_matrix"].to_string())
        print("\nClassification Report:")
        print(info["classification_report"])
        print("-" * 65)

"""
evaluation.py
=============
Model evaluation module for TruthLens.
Computes classification metrics, confusion matrices, and exports reports.
"""

import os
import tempfile
os.environ["MPLCONFIGDIR"] = os.path.join(tempfile.gettempdir(), "matplotlib")
import json
from typing import Dict, Any, Tuple
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)

REPORTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "reports", "corrected_v5"
)


def evaluate_model(
    model,
    X_test,
    y_test,
    model_name: str = "model"
) -> Dict[str, Any]:
    """
    Perform complete evaluation of a trained model on test data.

    Args:
        model: Trained scikit-learn Pipeline or Classifier.
        X_test: Test features (raw text).
        y_test: Ground truth labels (0=Fake, 1=Real).
        model_name: Identifier for filenames and reports.

    Returns:
        Dictionary containing all evaluation metrics.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)

    y_pred = model.predict(X_test)
    
    # Calculate probabilities if supported
    if hasattr(model, "predict_proba"):
        classes = [int(class_id) for class_id in model.classes_]
        fake_column = classes.index(0)
        fake_probability = model.predict_proba(X_test)[:, fake_column]
        fake_truth = (np.asarray(y_test) == 0).astype(int)
        auc = float(roc_auc_score(fake_truth, fake_probability))
    else:
        fake_probability = None
        auc = None

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()
    clf_report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Fake", "Real"],
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model_name": model_name,
        "accuracy": acc,
        "roc_auc": auc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "precision_weighted": prec_weighted,
        "recall_weighted": rec_weighted,
        "f1_weighted": f1_weighted,
        "confusion_matrix": cm,
        "confusion_matrix_labels": ["Fake", "Real"],
        "classification_report": clf_report
    }

    # Save metrics JSON
    json_path = os.path.join(REPORTS_DIR, f"{model_name}_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Plot and save Confusion Matrix
    save_confusion_matrix_plot(cm, model_name)

    return metrics


def save_confusion_matrix_plot(cm: list, model_name: str):
    """Save confusion matrix as a high-resolution PNG figure using Seaborn."""
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_arr = np.array(cm)
    
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt=",d",
        cmap="Blues",
        cbar=True,
        xticklabels=["Fake", "Real"],
        yticklabels=["Fake", "Real"],
        ax=ax,
        annot_kws={"size": 13, "weight": "bold"}
    )

    ax.set_xlabel("Predicted Label", fontsize=12, labelpad=10)
    ax.set_ylabel("True Label", fontsize=12)
    ax.set_title(f"Confusion Matrix: {model_name}", fontsize=14, pad=15)
    plt.tight_layout()

    out_path = os.path.join(REPORTS_DIR, f"{model_name}_confusion_matrix.png")
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_model_metrics_comparison(
    models_metrics: Dict[str, Dict[str, float]],
    output_filename: str = "model_performance_comparison.png",
    title_suffix: str = "Validation Set"
):
    """
    Generate grouped bar chart comparing Accuracy, Precision, Recall, and F1-Score.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    model_names = list(models_metrics.keys())
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    metric_labels = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1"]

    x = np.arange(len(model_names))
    width = 0.18

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#2563EB", "#059669", "#D97706", "#7C3AED"]

    for i, (m_key, m_lbl, col) in enumerate(zip(metric_keys, metric_labels, colors)):
        values = [models_metrics[m][m_key] * 100 for m in model_names]
        bars = ax.bar(x + (i - 1.5) * width, values, width, label=m_lbl, color=col, alpha=0.9)
        # Add data labels on top of bars
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{height:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8, rotation=0
            )

    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_title(f"TruthLens: Model Performance Comparison ({title_suffix})", fontsize=14, weight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ").title() for m in model_names], fontsize=11, weight="bold")
    ax.set_ylim(85, 103)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    plt.tight_layout()

    out_path = os.path.join(REPORTS_DIR, output_filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved metric comparison chart to: {out_path}")


def plot_feature_ablation_comparison(
    ablation_metrics: Dict[str, Dict[str, float]],
    output_filename: str = "feature_ablation_comparison.png"
):
    """
    Generate bar chart comparing feature sets: Title only, Text only, Combined.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    feat_names = list(ablation_metrics.keys())
    x = np.arange(len(feat_names))
    width = 0.35

    acc_vals = [ablation_metrics[f]["accuracy"] * 100 for f in feat_names]
    f1_vals = [ablation_metrics[f]["f1_macro"] * 100 for f in feat_names]

    fig, ax = plt.subplots(figsize=(8, 5))
    b1 = ax.bar(x - width/2, acc_vals, width, label="Accuracy", color="#3B82F6", alpha=0.9)
    b2 = ax.bar(x + width/2, f1_vals, width, label="Macro F1", color="#10B981", alpha=0.9)

    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=9
            )

    ax.set_ylabel("Score (%)", fontsize=11)
    ax.set_title("TruthLens: Feature Option Ablation Comparison (Validation Set)", fontsize=13, weight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels([f.replace("_", " ").title() for f in feat_names], fontsize=11, weight="bold")
    ax.set_ylim(85, 103)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()

    out_path = os.path.join(REPORTS_DIR, output_filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved feature ablation chart to: {out_path}")


def plot_roc_comparison(
    trained_pipelines: Dict[str, Any],
    X_val,
    y_val,
    output_filename: str = "roc_curves_comparison.png"
):
    """
    Plot ROC Curves for all trained classifiers on the validation set.
    """
    os.makedirs(REPORTS_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = {"logistic_regression": "#2563EB", "multinomial_nb": "#059669", "linear_svm": "#DC2626"}

    for name, pipe in trained_pipelines.items():
        if hasattr(pipe, "predict_proba"):
            classes = [int(class_id) for class_id in pipe.classes_]
            fake_probability = pipe.predict_proba(X_val)[:, classes.index(0)]
            fake_truth = (np.asarray(y_val) == 0).astype(int)
            fpr, tpr, _ = roc_curve(fake_truth, fake_probability)
            auc_val = roc_auc_score(fake_truth, fake_probability)
            ax.plot(fpr, tpr, label=f"{name.replace('_', ' ').title()} (AUC = {auc_val:.4f})",
                    color=colors.get(name, "#4B5563"), linewidth=2)

    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Random Chance (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title("TruthLens: ROC Curves Comparison (Validation Set)", fontsize=13, weight="bold", pad=15)
    ax.grid(linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=10)
    plt.tight_layout()

    out_path = os.path.join(REPORTS_DIR, output_filename)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"Saved ROC comparison curve to: {out_path}")

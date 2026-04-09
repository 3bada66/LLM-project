from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any
import json

from src.config.loader import PROJECT_ROOT, load_config


CONFIG = load_config()
OUTPUTS_DIR = PROJECT_ROOT / CONFIG.get("paths", {}).get("outputs_dir", "outputs")


def _build_error_analysis(
    confusion_matrix: list[list[int]],
    class_report: dict[str, Any],
) -> dict[str, Any]:
    """
    Derive per-class error summary and top confused pairs from the confusion matrix.
    class_report must be the sklearn classification_report output_dict format.
    """
    # Collect label names in the order they appear in classification_report
    # (skip aggregate keys like 'accuracy', 'macro avg', 'weighted avg')
    skip_keys = {"accuracy", "macro avg", "weighted avg"}
    labels = [k for k in class_report if k not in skip_keys]
    n = len(labels)

    if n == 0 or len(confusion_matrix) != n:
        return {"error": "Could not compute error analysis — label count mismatch."}

    # Per-class: find the most common misclassification target
    per_class: list[dict[str, Any]] = []
    for i, true_label in enumerate(labels):
        row = confusion_matrix[i]
        total_true = sum(row)
        correct = row[i] if i < len(row) else 0
        errors = [(labels[j], row[j]) for j in range(n) if j != i and row[j] > 0]
        errors.sort(key=lambda x: x[1], reverse=True)
        top_error = errors[0] if errors else None

        per_class.append({
            "label": true_label,
            "total_samples": total_true,
            "correctly_classified": correct,
            "misclassified": total_true - correct,
            "precision": round(class_report.get(true_label, {}).get("precision", 0.0), 4),
            "recall": round(class_report.get(true_label, {}).get("recall", 0.0), 4),
            "f1": round(class_report.get(true_label, {}).get("f1-score", 0.0), 4),
            "most_confused_with": top_error[0] if top_error else None,
            "confusion_count": top_error[1] if top_error else 0,
            "top_confusions": [{"predicted_as": lbl, "count": cnt} for lbl, cnt in errors[:3]],
        })

    # Global: top confused pairs (true_label → predicted_label, sorted by count)
    confused_pairs: list[dict[str, Any]] = []
    for i in range(n):
        for j in range(n):
            if i != j and confusion_matrix[i][j] > 0:
                confused_pairs.append({
                    "true_label": labels[i],
                    "predicted_as": labels[j],
                    "count": confusion_matrix[i][j],
                })
    confused_pairs.sort(key=lambda x: x["count"], reverse=True)

    return {
        "per_class_summary": per_class,
        "top_confused_pairs": confused_pairs[:10],
    }


def write_evaluation_artifacts(
    model_name: str,
    run_id: str | None,
    split_summary: dict[str, Any],
    metrics_summary: dict[str, Any],
    classification_report_dict: dict[str, Any],
    confusion_matrix: list[list[int]],
    predictions: list[dict[str, Any]] | None = None,
) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_suffix = f"-{run_id}" if run_id else ""
    output_dir = OUTPUTS_DIR / "evaluations" / model_name / f"{timestamp}{run_suffix}"
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_payload = {
        "model": model_name,
        "timestamp": timestamp,
        "run_id": run_id,
        "split": split_summary,
        "metrics": metrics_summary,
    }

    (output_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (output_dir / "metrics.json").write_text(
        json.dumps(metrics_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (output_dir / "classification_report.json").write_text(
        json.dumps(classification_report_dict, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(confusion_matrix, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    if predictions:
        (output_dir / "predictions.json").write_text(
            json.dumps(predictions, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    error_analysis = _build_error_analysis(confusion_matrix, classification_report_dict)
    (output_dir / "error_analysis.json").write_text(
        json.dumps(error_analysis, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return output_dir

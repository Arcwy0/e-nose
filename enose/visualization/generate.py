"""Orchestrator: run every standard plot over a fitted classifier's last training batch.

Calling `generate_all_plots(clf, out_dir)` writes PNGs under `{out_dir}/plots/` and
returns a `{plot_name → relative_path}` dict. This is what the server's
`/smell/visualize_data` endpoint ultimately invokes via `clf.generate_visualizations`.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import pandas as pd

from .calibration import plot_reliability_bins
from .confusion import plot_confusion_counts
from .environmental import plot_environmental_by_class, plot_environmental_histograms
from .feature_plots import plot_class_count_totals, plot_feature_importances
from .per_class_importance import plot_per_class_feature_importance


def generate_all_plots(clf: Any, out_dir: str = "data") -> Dict[str, str]:
    """Render retained validation and descriptive training plots without refitting."""
    if not clf.is_fitted:
        return {}

    plots_dir = os.path.join(out_dir, "plots")
    dpi = clf.config.figure_dpi
    out: Dict[str, str] = {}

    validation_title = {
        "group_disjoint_holdout": "Group-disjoint holdout",
        "stratified_row_fallback": "Row-wise holdout",
    }.get(getattr(clf, "validation_strategy_", None))
    if validation_title:
        labels = getattr(clf, "confusion_labels_", ())
        counts = np.asarray(getattr(clf, "confusion_matrix_", None))
        if len(labels) and counts.shape == (len(labels), len(labels)) and counts.sum() > 0:
            cm_path = os.path.join(plots_dir, "confusion_matrix.png")
            plot_confusion_counts(counts, labels, cm_path, dpi=dpi,
                                  title=f"{validation_title} confusion matrix")
            out["confusion_matrix"] = os.path.relpath(cm_path, out_dir)

        reliability = getattr(clf, "validation_reliability_", None)
        if reliability:
            cal_path = os.path.join(plots_dir, "calibration.png")
            sample_count = sum(reliability["bin_count"])
            plot_reliability_bins(
                reliability, cal_path, dpi=dpi,
                title=f"{validation_title} reliability (ECE = {reliability['ece']:.3f}, N = {sample_count})",
            )
            out["calibration"] = os.path.relpath(cal_path, out_dir)

    training = clf.last_training_data
    counts = clf._class_distribution()
    if counts:
        cc_path = os.path.join(plots_dir, "class_counts.png")
        plot_class_count_totals(pd.Series(counts), cc_path, dpi=dpi)
        out["class_counts"] = os.path.relpath(cc_path, out_dir)

    features = clf._model_features
    importances = np.asarray(getattr(clf.model, "feature_importances_", None))
    if importances.shape == (len(features),):
        fi_path = os.path.join(plots_dir, "feature_importances.png")
        plot_feature_importances(importances, features, fi_path, dpi=dpi)
        out["feature_importances"] = os.path.relpath(fi_path, out_dir)

    if training is not None and not training.empty:
        y = training[clf._label_col]
        if y.nunique() > 1:
            pci_path = os.path.join(plots_dir, "per_class_feature_importance.png")
            try:
                plot_per_class_feature_importance(
                    training, y, features, pci_path, dpi=dpi,
                    title="Raw training features (one-vs-rest F-ratio, normalised)",
                )
                out["per_class_feature_importance"] = os.path.relpath(pci_path, out_dir)
            except ValueError as exc:
                print(f"[plots] per-class feature importance failed: {exc}")

        eh_path = os.path.join(plots_dir, "environmental_hist.png")
        plot_environmental_histograms(training, eh_path, env_sensors=clf.ENVIRONMENTAL_SENSORS,
                                      dpi=dpi)
        out["environmental_hist"] = os.path.relpath(eh_path, out_dir)

    return out


def generate_environmental_by_class(clf: Any, out_dir: str = "data") -> Dict[str, Any]:
    """Per-env-sensor boxplot grouped by class. Used by `/smell/environmental_analysis`."""
    if clf.last_training_data is None:
        return {"summary": "No training data available."}

    plots_dir = os.path.join(out_dir, "plots")
    paths = plot_environmental_by_class(
        clf.last_training_data,
        label_col=clf._label_col,
        out_dir=plots_dir,
        env_sensors=clf.ENVIRONMENTAL_SENSORS,
        dpi=clf.config.figure_dpi,
    )
    out: Dict[str, Any] = {
        f"{col}_by_class": os.path.relpath(p, out_dir) for col, p in paths.items()
    }
    out["summary"] = "Environmental sensor distributions saved."
    return out

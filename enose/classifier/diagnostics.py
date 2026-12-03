"""Per-sample diagnostics: feature z-scores, OOD score, nearest-centroid distances.

These don't affect predictions directly — they help answer "is this sample weird?"
and power the /smell/debug_input endpoint. Also used to damp confidence for
out-of-distribution inputs in predict_with_ood().
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from enose.config import ALL_SENSORS


def _resolve_features(features: Optional[Sequence[str]]) -> List[str]:
    return list(features) if features is not None else list(ALL_SENSORS)


def compute_z_scores(
    sample_row: pd.Series,
    feature_means: Dict[str, float],
    feature_stds: Dict[str, float],
    features: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """z = (x - train_mean) / max(train_std, eps) per feature."""
    zs = {}
    for f in _resolve_features(features):
        mu = feature_means.get(f, 0.0)
        sd = max(feature_stds.get(f, 1.0), 1e-9)
        zs[f] = float((sample_row[f] - mu) / sd)
    return zs


def compute_ood_score(
    z_scores: Dict[str, float],
    features: Optional[Sequence[str]] = None,
) -> float:
    """Global OOD score = mean absolute z across all features."""
    feats = [f for f in _resolve_features(features) if f in z_scores]
    if not feats:
        return 0.0
    return float(np.mean(np.abs([z_scores[f] for f in feats])))


def nearest_centroid_distances(
    sample_row: pd.Series,
    class_centroids: Optional[pd.DataFrame],
    top_k: int = 5,
    features: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """L2 distance from sample to each class centroid, sorted ascending, top-k only."""
    if class_centroids is None or len(class_centroids) == 0:
        return {}
    feats = [f for f in _resolve_features(features) if f in class_centroids.columns]
    v = sample_row[feats].values.reshape(1, -1)
    dists = {}
    for cls_name, row in class_centroids.iterrows():
        c = row[feats].values.reshape(1, -1)
        dists[str(cls_name)] = float(np.linalg.norm(v - c, ord=2))
    return dict(sorted(dists.items(), key=lambda kv: kv[1])[:top_k])


def diagnose(
    scaled_sample: pd.DataFrame,
    feature_means: Dict[str, float],
    feature_stds: Dict[str, float],
    class_centroids: Optional[pd.DataFrame],
    probs: np.ndarray,
    classes: np.ndarray,
    features: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Bundle z-scores + OOD + centroid distances + probs for one sample."""
    row = scaled_sample.iloc[0]
    zs = compute_z_scores(row, feature_means, feature_stds, features=features)
    return {
        "z_scores": zs,
        "ood_score": compute_ood_score(zs, features=features),
        "nearest_centroid_L2": nearest_centroid_distances(row, class_centroids, features=features),
        "classes": list(map(str, classes)),
        "probs": probs.tolist() if hasattr(probs, "tolist") else list(probs),
    }


def reliability_bins(
    y_true: Iterable,
    y_pred: Iterable,
    confidences: Iterable[float],
    n_bins: int = 10,
) -> Dict[str, Any]:
    """Bin (conf, correct) and return per-bin accuracy + mean-conf + support.

    Bins are equal-width over [0, 1]. Empty bins land as NaN so the plot
    can skip them without drawing a misleading zero.
    """
    y_true = np.asarray(list(y_true))
    y_pred = np.asarray(list(y_pred))
    conf = np.asarray(list(confidences), dtype=float)
    correct = (y_true == y_pred).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mids = 0.5 * (edges[:-1] + edges[1:])
    bin_acc = np.full(n_bins, np.nan)
    bin_conf = np.full(n_bins, np.nan)
    bin_n = np.zeros(n_bins, dtype=int)

    # Use searchsorted on the right so p=1.0 lands in the last bin.
    idx = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, n_bins - 1)
    for b in range(n_bins):
        mask = idx == b
        bin_n[b] = int(mask.sum())
        if bin_n[b] > 0:
            bin_acc[b] = correct[mask].mean()
            bin_conf[b] = conf[mask].mean()

    # ECE = sum_b (n_b / N) * |acc_b - conf_b|, skipping empty bins.
    total = bin_n.sum()
    if total > 0:
        valid = ~np.isnan(bin_acc)
        ece = float(
            ((bin_n[valid] / total) * np.abs(bin_acc[valid] - bin_conf[valid])).sum()
        )
    else:
        ece = float("nan")

    return {
        "edges": edges.tolist(),
        "midpoints": mids.tolist(),
        "bin_accuracy": bin_acc.tolist(),
        "bin_confidence": bin_conf.tolist(),
        "bin_count": bin_n.tolist(),
        "n_samples": int(total),
        "ece": ece,
    }

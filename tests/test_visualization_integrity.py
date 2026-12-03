import asyncio
from pathlib import Path
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("imblearn")

from fastapi.staticfiles import StaticFiles

from enose.classifier.balanced_rf import BalancedRFClassifier
from enose.classifier.config import SmellClassifierConfig
from enose.config import RESISTANCE_SENSORS
from enose.server.routes import analytics
from enose.visualization import generate


def test_visualizations_use_retained_group_validation_without_refitting(tmp_path, monkeypatch):
    rows, labels, groups = [], [], []
    for group in range(6):
        for label, level in (("air", 100), ("ethanol", 150)):
            for repeat in range(3):
                rows.append({s: level + i + group + repeat for i, s in enumerate(RESISTANCE_SENSORS)})
                labels.append(label)
                groups.append(group)
    sample = pd.DataFrame(rows)
    classifier = BalancedRFClassifier(config=SmellClassifierConfig(
        calibrated=False, use_env_sensors=False, use_augmentation=False,
        n_estimators=5, n_jobs=1, figure_dpi=72,
    ))
    classifier.train(sample, labels, groups=groups)
    reference = classifier.predict_proba(sample)
    matrix = classifier.confusion_matrix_
    assert classifier.validation_strategy_ == "group_disjoint_holdout"
    model_path = classifier.save_model(str(tmp_path / "model"))
    restored = BalancedRFClassifier.load_model(model_path)
    assert restored.last_training_data is None
    assert restored.validation_reliability_ == classifier.validation_reliability_
    assert sum(restored.validation_reliability_["bin_count"]) == classifier.last_test_size_
    payload = joblib.load(model_path)
    del payload["validation_reliability_"]
    legacy_path = tmp_path / "legacy.joblib"
    joblib.dump(payload, legacy_path)
    legacy = BalancedRFClassifier.load_model(str(legacy_path))

    confusion = Mock(wraps=generate.plot_confusion_counts)
    importances = Mock(wraps=generate.plot_feature_importances)
    monkeypatch.setattr(generate, "plot_confusion_counts", confusion)
    monkeypatch.setattr(generate, "plot_feature_importances", importances)

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    static = StaticFiles(directory="data")
    for fitted in (classifier, restored, legacy):
        fit = Mock(side_effect=AssertionError("Plotting called estimator.fit"))
        monkeypatch.setattr(fitted.model, "fit", fit)
        monkeypatch.setattr(analytics.state, "smell_classifier", fitted)
        payload = asyncio.run(analytics.visualize_data())
        assert {"confusion_matrix", "class_counts", "feature_importances"} <= set(payload["plots"])
        assert ("calibration" in payload["plots"]) == (fitted is not legacy)
        assert len(payload["full_urls"]) == len(payload["plots"])
        for url in payload["full_urls"]:
            assert url.startswith("/data/plots/")
            image = asyncio.run(static.get_response(url.removeprefix("/data/"), {"method": "GET", "headers": []}))
            assert image.status_code == 200 and Path(image.path).read_bytes().startswith(b"\x89PNG")
        np.testing.assert_array_equal(confusion.call_args.args[0], matrix)
        assert list(importances.call_args.args[1]) == list(RESISTANCE_SENSORS)
        np.testing.assert_array_equal(fitted.predict_proba(sample), reference)
        fit.assert_not_called()

    legacy.validation_strategy_ = "stratified_row_fallback"
    assert "confusion_matrix" in asyncio.run(analytics.visualize_data())["plots"]
    assert "Row-wise holdout" in confusion.call_args.kwargs["title"]
    legacy.validation_strategy_ = "unknown"
    assert "confusion_matrix" not in asyncio.run(analytics.visualize_data())["plots"]
    assert confusion.call_count == 4

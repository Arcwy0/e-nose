"""Manual diagnostic references must never borrow or alter live calibration."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

pytest.importorskip("imblearn")

from enose.classifier.balanced_rf import BalancedRFClassifier, GroupCalibratedEstimator
from enose.classifier.config import SmellClassifierConfig
from enose.config import RESISTANCE_SENSORS
from enose.server import state
from enose.server.routes import health, smell
from enose.server.schemas import ConsoleSensorData
from enose.utils.acquisition import bind_live_baseline


@pytest.fixture
def classifier(monkeypatch):
    frame, labels, groups = [], [], []
    for group in range(6):
        for label, level in (("air", 100.0), ("acetone", 30.0)):
            for _ in range(3):
                frame.append(dict.fromkeys(RESISTANCE_SENSORS, level))
                labels.append(label)
                groups.append(str(group))
    clf = BalancedRFClassifier(config=SmellClassifierConfig(
        n_estimators=4, n_jobs=1, calibrated=True, baseline_mode="logratio",
        use_augmentation=False, n_augmentations=0,
    ))
    clf.train(pd.DataFrame(frame), labels, groups=pd.Series(groups))
    clf.acquisition_resistance_unit_ = "ohm"
    assert isinstance(clf.model, GroupCalibratedEstimator)
    monkeypatch.setattr(state, "smell_classifier", clf)
    return clf


def _request(**kwargs):
    return ConsoleSensorData(values=",".join(["100"] * 17), resistance_unit="ohm", **kwargs)


def _acquisition():
    return {"backend": "pcb", "device_id": "board-A", "resistance_unit": "ohm", "segment_id": 1}


def _capture(clf, level=1000):
    clf.update_baseline([dict.fromkeys(RESISTANCE_SENSORS, level)], ema=False)
    bind_live_baseline(clf, _acquisition(), "session-A")


def _predict(**kwargs):
    return asyncio.run(smell.test_console_input(_request(**kwargs)))


def test_training_reference_is_invariant_and_does_not_mutate_concurrent_live_folds(classifier):
    original = _predict()
    _capture(classifier)
    workers = [worker for worker, _ in classifier.model.folds]
    before = [(deepcopy(obj.sensor_baseline_), obj.live_baseline_captured_,
               deepcopy(getattr(obj, "live_baseline_context_", None)))
              for obj in [classifier] + workers]
    view = smell._training_reference_view(classifier)
    assert view.model is not classifier.model
    for (worker, estimator), (active_worker, active_estimator) in zip(view.model.folds, classifier.model.folds):
        assert worker is not active_worker
        assert estimator is active_estimator
        assert worker.scaler_r is active_worker.scaler_r
    with ThreadPoolExecutor(max_workers=2) as executor:
        diagnostic = executor.submit(_predict)
        live = executor.submit(classifier.predict_proba, dict.fromkeys(RESISTANCE_SENSORS, 100))
        result = diagnostic.result()
        live.result()
    assert result["all_probabilities"] == original["all_probabilities"]
    assert result["baseline_reference"] == "training"
    assert "Offline diagnostic" in result["diagnostic_warning"]
    after = [(obj.sensor_baseline_, obj.live_baseline_captured_,
              getattr(obj, "live_baseline_context_", None)) for obj in [classifier] + workers]
    assert after == before
    _capture(classifier, level=3000)
    assert _predict()["all_probabilities"] == original["all_probabilities"]


@pytest.mark.parametrize("bad", ["missing", "session", "board", "invalid", "unit", "zero"])
def test_live_reference_requires_valid_same_session_context(classifier, bad):
    _capture(classifier)
    data = {"baseline_reference": "live", "acquisition": _acquisition(), "session_id": "session-A"}
    accepted = _predict(**data)
    assert accepted["baseline_reference"] == "live"
    assert accepted["diagnostic_warning"] is None
    assert accepted["predicted_smell"] == "acetone"
    if bad == "missing":
        data.pop("acquisition")
    elif bad == "session":
        data["session_id"] = "session-B"
    elif bad == "board":
        data["acquisition"]["device_id"] = "board-B"
    elif bad == "invalid":
        data["acquisition"]["valid"] = False
    elif bad == "unit":
        data["acquisition"]["resistance_unit"] = "kohm"
    request = _request(**data)
    if bad == "zero":
        request.values = ",".join(["0"] + ["100"] * 16)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(smell.test_console_input(request))
    assert caught.value.status_code in (400, 409)


def test_none_mode_needs_no_live_context_or_baseline(classifier):
    classifier.config.baseline_mode = "none"
    classifier.live_baseline_captured_ = False
    training = _predict()
    live = _predict(baseline_reference="live")
    assert training["all_probabilities"] == live["all_probabilities"]


def test_model_info_exposes_baseline_binding(classifier):
    _capture(classifier)
    response = asyncio.run(health.get_model_info())
    assert json.loads(response.body)["baseline_context"] == classifier.live_baseline_context_

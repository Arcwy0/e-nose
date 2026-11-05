"""Prediction mode, export and shutdown contracts that protect recorded data."""

import csv
import threading
from types import SimpleNamespace

import pytest

from enose.client import live
from enose.client.predictions import PredictionOutput


@pytest.mark.parametrize("mode,endpoint", [("row", None), ("fast-window", "classify_window"),
                                           ("stable-window", "classify_stable")])
def test_modes_use_raw_samples_and_pin_window_requests_to_session(monkeypatch, mode, endpoint):
    calls, now = [], [0.0]
    monkeypatch.setattr(live, "time", SimpleNamespace(monotonic=lambda: now[0], time=lambda: 1000.0))

    def post(url, **kwargs):
        calls.append((url, kwargs))
        response = ({"ok": True, "predicted": "air", "confidence": .9,
                     "probabilities": {"air": .9, "acetone": .1}}
                    if url.endswith("/push") else
                    {"predicted_smell": "air", "confidence": .9, "stable": True,
                     "all_probabilities": {"air": .9, "acetone": .1}})
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: response)

    monkeypatch.setattr(live.requests, "post", post)
    sensor = SimpleNamespace()
    pub = live.LivePublisher(sensor, "http://synthetic", classify=True, prediction_mode=mode,
                             prediction_window=10, prediction_interval=1, session_id="same-session")
    raw = {f"R{i}": float(1000 + i) for i in range(1, 18)}
    entry = {"t": 1000.0, "sample": raw, "acquired_monotonic": 0.0,
             "acquisition": {"backend": "pcb", "resistance_unit": "ohm", "valid": True,
                             "sample_age_seconds": 0.0, "stale_after_seconds": 1.0}}
    pub._push(entry["t"], raw, entry)
    assert calls[0][1]["json"]["sample"] == raw
    assert calls[0][1]["json"]["classify"] == (mode == "row")
    assert entry["predicted"] == "air" and entry["probabilities"] == {"air": .9, "acetone": .1}
    if endpoint:
        assert calls[1][0].endswith(endpoint)
        assert calls[1][1]["params"]["session_id"] == "same-session"
    now[0] = .2
    following = {"t": 1000.2, "sample": raw}
    pub._push(following["t"], raw, following)
    assert "predicted" not in following  # Never reuse a label for an unclassified row.
    assert calls[-1][0].endswith("/push") and calls[-1][1]["json"]["classify"] is False


def test_inference_error_resets_consecutive_label_confirmation():
    completed = []
    pub = live.LivePublisher(SimpleNamespace(), classify=True, prediction_confirmations=2,
                             on_complete=completed.append)
    for index in range(3):
        pub._network_queue = __import__("queue").Queue()
        pub._network_queue.put({"t": float(index), "sample": {}})
        pub._network_stop.set()
        pub._push = (lambda t, sample, entry, pose=None: entry.update(prediction_error="baseline required")) if index == 1 else (
            lambda t, sample, entry, pose=None: entry.update(predicted="air", confidence=.9))
        pub._network_loop()
    assert completed[-1]["predicted"] == "unknown"
    assert completed[-1]["decision_confirmed"] is False


def test_shutdown_marks_pending_predictions_cancelled_and_detaches_late_callbacks():
    started, release, completed = threading.Event(), threading.Event(), []
    pub = live.LivePublisher(SimpleNamespace(), "http://synthetic", classify=True,
                             http_timeout=.01, on_complete=completed.append)

    def delayed(t, sample, entry, pose=None):
        started.set()
        release.wait(4)
        entry["predicted"] = "late-result"

    pub._push = delayed
    pub._network_queue.put({"t": 1.0, "sample": {}})
    pub._network_thread = threading.Thread(target=pub._network_loop, daemon=True)
    pub._network_thread.start()
    assert started.wait(1)
    pub._network_queue.put({"t": 2.0, "sample": {}})
    try:
        pub.stop(join_timeout=.01)
        assert len(completed) == 2
        assert all("cancelled" in row["prediction_error"].lower() for row in completed)
        snapshot = list(completed)
    finally:
        release.set()
        pub._network_thread.join(timeout=2)
    assert completed == snapshot
    assert not pub._network_thread.is_alive()


def test_prediction_export_never_overwrites_and_records_provisional_status(tmp_path, capsys):
    path = tmp_path / "prediction.csv"
    output = PredictionOutput(path)
    output.complete({"t": 1000.0, "predicted": "air", "confidence": .9, "provisional": True,
                     "decision_confirmed": False, "prediction_mode": "fast-window",
                     "probabilities": {"air": .9, "acetone": .1}})
    output.close()
    with pytest.raises(FileExistsError):
        PredictionOutput(path)
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and rows[0]["provisional"] == "True"
    assert '"air": 0.9' in rows[0]["probabilities"]
    assert "provisional=True" in capsys.readouterr().out


def test_offline_csv_command_does_not_construct_hardware_or_camera(monkeypatch, tmp_path):
    from enose.client import main
    from enose.client.controls import ClientControls
    calls = []
    monkeypatch.setattr("sys.argv", ["enose-client", "--predict-csv", "synthetic.csv",
                                    "--prediction-output", str(tmp_path / "new.csv")])
    monkeypatch.setattr(ClientControls, "predict_csv", lambda *args, **kwargs: calls.append((args, kwargs)))
    monkeypatch.setattr(main, "create_sensor", lambda *args, **kwargs: pytest.fail("Hardware constructed"))
    monkeypatch.setattr(main, "WebcamHandler", lambda *args, **kwargs: pytest.fail("Camera constructed"))
    main.main()
    assert len(calls) == 1


def test_live_runner_connects_initially_empty_session_recorder(monkeypatch, tmp_path):
    import numpy as np
    from enose.config import ALL_SENSORS

    class Publisher:
        running = False
        n_pushed, n_push_failed, n_read_failed, n_waiting, n_network_dropped = 1, 0, 0, 0, 0
        last_error = None
        def __init__(self, sensor, **kwargs):
            self.kwargs, self.session_id = kwargs, kwargs["session_id"]
        def start(self):
            row = {"t": 1000.0, "sample": dict.fromkeys(ALL_SENSORS, 100.), "session_id": self.session_id,
                   "prediction_mode": "row", "acquisition": {"resistance_unit": "ohm"}}
            self.kwargs["on_sample"](row)
            self.kwargs["on_complete"]({**row, "predicted": "air", "confidence": .9})
        def stop(self):
            pass

    monkeypatch.setattr(live, "LivePublisher", Publisher)
    path = tmp_path / "new-session.npz"
    live.run_live_dashboard(SimpleNamespace(backend="replay"), record_path=str(path), headless=True)
    with np.load(path, allow_pickle=False) as recording:
        assert recording["samples"].shape == (1, 22)
        assert recording["predictions"].tolist() == ["air"]
        assert recording["prediction_mode"].tolist() == ["row"]


@pytest.mark.parametrize("sensor_names,expected_requests", [
    ([f"R{i}" for i in range(1, 18)], 2),
    ([f"R{i}" for i in range(1, 18)] + ["T", "H", "CO2", "H2S", "CH2O"], 2),
    ([f"R{i}" for i in range(1, 18)] + ["T"], 0),
    ([f"R{i}" for i in range(1, 17)], 0),
])
def test_npz_replay_uses_explicit_training_reference_not_live_baseline(monkeypatch, tmp_path, sensor_names, expected_requests):
    from enose.client.replay import replay_session
    from enose.client.session import SessionRecorder
    path = tmp_path / "session.npz"
    recorder = SessionRecorder(str(path), session_id="recorded-not-current")
    for index in range(2):
        recorder.submit({"t": float(index), "sample": dict.fromkeys(sensor_names, 100.0),
                         "acquisition": {"backend": "pcb", "resistance_unit": "ohm"}})
    recorder.save()
    calls = []

    def post(url, **kwargs):
        calls.append((url, kwargs["json"]))
        return SimpleNamespace(raise_for_status=lambda: None,
                               json=lambda: {"predicted_smell": "air", "confidence": .9})

    monkeypatch.setattr(live.requests, "post", post)
    summary = replay_session(str(path), server_url="http://synthetic", rate_hz=0, verbose=False)
    assert summary["n_total"] == 2 and summary["n"] == expected_requests
    assert summary["errors"] == 2 - expected_requests and len(calls) == expected_requests
    assert all(url.endswith("/smell/test_console") for url, _ in calls)
    assert all(body["baseline_reference"] == "training" and body["resistance_unit"] == "ohm"
               and "acquisition" not in body for _, body in calls)

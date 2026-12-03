import _thread
import csv
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from enose.client import main
from enose.client.camera_recording import CameraSource, FrameTime, recording_paths, write_pairs
from enose.client.live import LivePublisher
from enose.client.session import SessionRecorder


def test_pairing_keeps_npz_order_corrects_pcb_age_and_respects_max_skew(tmp_path):
    out = tmp_path / "pairs.csv"
    frames = [FrameTime(0, "frames/0.jpg", 100_000_000),
              FrameTime(1, "frames/1.jpg", 110_000_000)]
    summary = write_pairs(out, [(1, 125_000_000, 0.020), (2, 115_000_001, None),
                                (3, 109_000_000, None)], frames, 5_000_000)
    with out.open() as handle:
        rows = list(csv.DictReader(handle))
    assert summary == {"matched": 2, "unmatched": 1, "max_abs_matched_delta_ms": 5.0}
    assert [row["sensor_row"] for row in rows] == ["0", "1", "2"]
    assert rows[0]["sensor_match_monotonic_ns"] == "105000000"
    assert (rows[0]["frame_id"], float(rows[0]["delta_ms"])) == ("0", -5.0)
    assert rows[1]["status"] == "unmatched" and not rows[1]["frame_path"]
    assert (rows[2]["frame_id"], float(rows[2]["delta_ms"])) == ("1", 1.0)


@pytest.mark.parametrize("existing", ["test.npz", "test-rgb"])
def test_recording_does_not_reuse_old_output(tmp_path, existing):
    (tmp_path / existing).write_text("previous recording")
    with pytest.raises(ValueError, match="already exists"):
        recording_paths(str(tmp_path / "test.npz"))
    assert (tmp_path / existing).read_text() == "previous recording"


@pytest.mark.parametrize("address", ["rtsp://user:example-text@localhost/video1",
                                     "rtsp://localhost/video1?token=example-text",
                                     "rtsp://localhost:example-text/video1",
                                     "file:///example-text"])
def test_rtsp_validation_does_not_echo_rejected_input(address):
    with pytest.raises(ValueError) as error:
        CameraSource.parse(address)
    assert "example-text" not in str(error.value)


def test_empty_camera_argument_does_not_fall_back_to_sensor_only(tmp_path, monkeypatch):
    create_sensor = Mock()
    monkeypatch.setattr(main, "create_sensor", create_sensor)
    monkeypatch.setattr(sys, "argv", ["enose-client", "--live", "--record-camera", "",
                                     "--record-session", str(tmp_path / "test.npz")])
    with pytest.raises(SystemExit) as error:
        main.main()
    assert error.value.code == 2
    create_sensor.assert_not_called()


def test_rtsp_reader_requests_tcp_and_bounded_open_and_read(monkeypatch):
    key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
    monkeypatch.setenv(key, "original;value")
    source = CameraSource.parse("rtsp://127.0.0.1:8554/video1")

    def open_decoder(address, backend, params):
        assert address == source.address and backend == cv2.CAP_FFMPEG
        assert os.environ[key] == "rtsp_transport;tcp"
        assert dict(zip(params[::2], params[1::2])) == {
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC: 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC: 1500,
        }
        return object()

    monkeypatch.setattr(cv2.videoio_registry, "hasBackend", lambda backend: backend == cv2.CAP_FFMPEG)
    monkeypatch.setattr(cv2, "VideoCapture", open_decoder)
    source.open(cv2)
    assert os.environ[key] == "original;value"


@pytest.mark.parametrize("failure", [None, "camera", "disk", "no_matches"])
def test_local_rgb_client_keeps_output_consistent_and_reports_failures(tmp_path, monkeypatch, failure):
    data = tmp_path / "test.npz"
    read_count = 0
    sensor = SimpleNamespace(backend="pcb", heater=Mock(), connect=Mock(return_value=True),
                             disconnect=Mock())

    def read_sensor():
        nonlocal read_count
        read_count += 1
        if failure != "camera" and read_count == 5:
            _thread.interrupt_main()
        return {f"R{i}": float(i + 100) for i in range(1, 18)}

    def read_frame():
        time.sleep(0.01)
        if failure == "camera" and read_count >= 5:
            return False, None
        return True, np.full((32, 48, 3), (20, 40, 100), dtype=np.uint8)

    sensor.read_single_measurement = read_sensor
    sensor.get_acquisition_metadata = lambda: {
        "backend": "pcb", "sample_age_seconds": 100 if failure == "no_matches" else 0.004}
    camera = SimpleNamespace(isOpened=lambda: True, set=Mock(), read=read_frame, release=Mock())
    original_save = SessionRecorder.save

    def save_after_disconnect(recorder, *args, **kwargs):
        sensor.disconnect.assert_called_once()
        if failure == "disk":
            raise OSError("mock disk write failed")
        return original_save(recorder, *args, **kwargs)

    monkeypatch.setattr(SessionRecorder, "save", save_after_disconnect)
    stop = LivePublisher.stop

    def try_delayed_callback(publisher):
        stop(publisher)
        # Simulate one late callback after a bounded publisher shutdown.
        publisher.on_sample({"sample": {"R1": -777.0}, "t": time.time(),
                             "acquired_monotonic": time.monotonic()})

    monkeypatch.setattr(LivePublisher, "stop", try_delayed_callback)
    monkeypatch.setattr(cv2, "VideoCapture", Mock(return_value=camera))
    monkeypatch.setattr(main, "create_sensor", Mock(return_value=sensor))
    monkeypatch.setattr(main.ServerAPI, "test_connection", Mock(side_effect=AssertionError("must not contact server")))
    device_check = Path.is_char_device
    monkeypatch.setattr(Path, "is_char_device", lambda path: str(path) == "/dev/test-rgb" or device_check(path))
    monkeypatch.setattr(sys, "argv", ["enose-client", "--port_enose", "/dev/test-pcb", "--live",
                                     "--record-camera", "/dev/test-rgb", "--record-session", str(data),
                                     "--camera-max-skew-ms", "250", "--live-rate", "20"])

    failed = failure in ("camera", "disk")
    if failed:
        with pytest.raises(SystemExit, match="RGB recording failed"):
            main.main()
    else:
        main.main()

    sensor.disconnect.assert_called_once()
    sensor.heater.start.assert_not_called()
    cv2.VideoCapture.assert_called_once_with("/dev/test-rgb", cv2.CAP_V4L2)
    camera.release.assert_called_once()
    root = tmp_path / "test-rgb"
    manifest = json.loads((root / "manifest.json").read_text())
    assert manifest["camera_transport"] == "v4l2" and manifest["camera_device"] == "/dev/test-rgb"
    assert manifest["status"] == ("incomplete" if failed else "complete")
    if failure == "disk":
        assert not data.exists()
        assert manifest["sensor_npz_saved"] is False
        assert "mock disk write failed" in manifest["error"]
        return
    if failure == "no_matches":
        assert manifest["matched"] == 0
        assert manifest["pairing_coverage"] == {"status": "none", "fraction": 0}
    else:
        assert manifest["matched"] > 0
    with np.load(data, allow_pickle=False) as npz, (root / "pairs.csv").open() as handle:
        pairs = list(csv.DictReader(handle))
        assert len(npz["samples"]) == len(pairs) == manifest["sensor_rows"]
        assert (npz["samples"][:, 0] == 101.0).all()
        assert npz["session_id"].item() == manifest["session_id"]
        assert not any(npz["predictions"].tolist())
        for x in pairs:
            if x["status"] == "matched":
                assert abs(float(x["delta_ms"])) <= manifest["max_skew_ms"]
                assert (root / x["frame_path"]).is_file()

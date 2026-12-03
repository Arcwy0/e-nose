import errno
import json
import os

import numpy as np
import pytest

from enose.client.recording_journal import SensorJournal, reserve_recording_output
from enose.client.recover_recording import recover
from enose.client.session import SessionRecorder


def test_recover_complete_prefix_with_prediction_and_torn_tail(tmp_path):
    source = tmp_path / "run.npz.jsonl"
    journal = SensorJournal(source, "session", "ethanol")
    for i in range(3):
        journal.submit({"session_id": "session", "t": 100.0 + i, "sample": {"R1": 10.0 + i},
                        "acquisition": {"frame_index": i}})
    journal.complete({"session_id": "session", "t": 101.0, "predicted": "air", "confidence": .8})
    journal.close()
    with source.open("ab") as handle:
        handle.write(b'{"row":3')
    original = source.read_bytes()
    dest = tmp_path / "recovered"
    report = recover(source, dest)
    assert report["discarded_unterminated_journal_record"] and report["sensor_rows"] == 3
    with np.load(dest / "sensors.npz", allow_pickle=False) as data:
        assert data["samples"].shape == (3, 22)
        assert data["samples"][:, 0].tolist() == [10, 11, 12]
        assert data["predictions"].tolist() == ["", "air", ""]
        assert [json.loads(v)["frame_index"] for v in data["acquisition_json"]] == [0, 1, 2]
    with pytest.raises(FileExistsError):
        recover(source, dest)
    assert original == source.read_bytes()
    with source.open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError):
        recover(source, tmp_path / "bad")


def test_failed_export_never_exposes_unfinished_archive(tmp_path, monkeypatch):
    path = tmp_path / "new.npz"
    recorder = SessionRecorder(str(path))
    recorder.submit({"sample": {"R1": 7}})

    def failed_save(handle, **arrays):
        handle.write(b"partial zip")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", failed_save)
    with pytest.raises(OSError, match="disk full"):
        recorder.save()
    assert not path.exists()


@pytest.mark.parametrize("unsupported_links", [False, True])
def test_export_preserves_npz_created_during_serialization(tmp_path, monkeypatch, unsupported_links):
    path = tmp_path / "race.npz"
    recorder = SessionRecorder(str(path.with_suffix("")))
    recorder.submit({"sample": {"R1": 7}})
    save = np.savez

    def competing_save(handle, **arrays):
        path.write_bytes(b"first writer")
        save(handle, **arrays)

    if unsupported_links:
        def link_unsupported(*args):
            raise OSError(errno.ENOTSUP, "hard links unsupported")
        monkeypatch.setattr(os, "link", link_unsupported)
    monkeypatch.setattr(np, "savez", competing_save)
    with pytest.raises(FileExistsError):
        recorder.save(exclusive=False)
    assert path.read_bytes() == b"first writer"


def test_live_and_rgb_share_run_name_through_startup_and_interruption(tmp_path):
    path = tmp_path / "same.npz"
    with reserve_recording_output(path):
        with pytest.raises(FileExistsError):
            with reserve_recording_output(path):
                pytest.fail("second writer started")
        (tmp_path / "same-rgb").mkdir()
    with pytest.raises(FileExistsError):
        with reserve_recording_output(path):
            pytest.fail("started over incomplete RGB run")

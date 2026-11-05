"""Protect operator confirmation, raw CSV payloads and every-row diagnostics."""

import copy
import csv
from types import SimpleNamespace

import pytest

from enose.client.api import ServerAPI
from enose.client.controls import ClientControls
from enose.config import RESISTANCE_SENSORS


class FakeAPI:
    def __init__(self):
        self.preview = None
        self.trained = None
        self.deployed = None
        self.predictions = []

    def preview_csv(self, payload):
        self.preview = copy.deepcopy(payload)
        return {"training_ready": True, "selected_rows": 8, "class_counts": {"air": 4, "acetone": 4}}, None

    def train_csv_payload(self, payload):
        self.trained = copy.deepcopy(payload)
        return {"staged": True}, None

    def promote_candidate(self, *args, **kwargs):
        self.deployed = (args, kwargs)
        return {}, None

    def test_console_input(self, values, **kwargs):
        self.predictions.append((values, kwargs))
        if float(values.split(",")[0]) == 300:
            return None, "HTTP 409: mismatched units"
        return {"predicted_smell": "air", "confidence": .9}, None


def _answers(monkeypatch, values):
    answers = iter(values)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))


@pytest.mark.parametrize("confirm", ["yes", "no"])
def test_csv_preview_and_confirmed_training_use_identical_request(tmp_path, monkeypatch, confirm):
    path = tmp_path / "supplier.csv"
    path.write_text("rs_ch0_ohm,timestamp_iso\n100,12:00:00\n")
    # Raw avoids extraction prompts; annotations permit a supplier file without labels.
    _answers(monkeypatch, [str(path), "", "raw", "", "none", "n", "n", "", "", "", "",
                           "2026-11-05", "session-1", "recording-1", "0,1,air", "", confirm])
    api = FakeAPI()
    assert ClientControls(api).csv_training() == (confirm == "yes")
    assert api.preview["csv_data"] == path.read_text()
    assert api.preview["merge_history"] is True
    assert api.preview["stage_candidate"] is True
    assert api.preview["annotations"] == [{"start_row": 0, "end_row": 1, "label": "air"}]
    assert api.trained == (api.preview if confirm == "yes" else None)


def test_declining_promotion_never_mutates_model(monkeypatch):
    _answers(monkeypatch, ["3", "a" * 32, "", "", "no"])
    api = FakeAPI()
    assert ClientControls(api).model_management() is False
    assert api.deployed is None


def test_offline_predictions_preserve_every_row_and_errors(tmp_path):
    path = tmp_path / "input.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*RESISTANCE_SENSORS, "smell_label", "resistance_unit"])
        writer.writeheader()
        for value, label in ((100, "air"), (-1, "acetone"), (300, "ethanol"), (400, "acetone")):
            writer.writerow({**dict.fromkeys(RESISTANCE_SENSORS, value), "smell_label": label, "resistance_unit": "ohm"})
    output = tmp_path / "predictions.csv"
    api = FakeAPI()
    assert ClientControls(api).predict_csv(path, output, resistance_unit="ohm")
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["source_row"] for row in rows] == ["0", "1", "2", "3"]
    assert [row["truth"] for row in rows] == ["air", "acetone", "ethanol", "acetone"]
    assert rows[0]["correct"] == "True"
    assert rows[1]["error"] and rows[2]["error"]
    assert rows[3]["correct"] == "False"
    assert all(kwargs["baseline_reference"] == "training" for _, kwargs in api.predictions)
    snapshot = output.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        ClientControls(api).predict_csv(path, output, resistance_unit="ohm")
    assert output.read_bytes() == snapshot


def test_supplier_fault_is_preserved_as_output_error(tmp_path):
    path = tmp_path / "supplier.csv"
    columns = ["timestamp_iso", *[f"rs_ch{i}_ohm" for i in range(17)], "heater1_fault", "smell_label"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index, fault in enumerate((0, 1, 0)):
            writer.writerow({"timestamp_iso": f"12:00:0{index}", "heater1_fault": fault,
                             "smell_label": "air", **{f"rs_ch{i}_ohm": 100 for i in range(17)}})
    output = tmp_path / "results.csv"
    assert ClientControls(FakeAPI()).predict_csv(path, output, resistance_unit="ohm")
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 3 and rows[1]["error"] and not rows[0]["error"] and not rows[2]["error"]


@pytest.mark.parametrize("supplier", [False, True])
def test_blank_records_cannot_shift_measurements_to_different_truth(tmp_path, supplier):
    path = tmp_path / "blanks.csv"
    resistance_columns = [f"rs_ch{i}_ohm" for i in range(17)] if supplier else RESISTANCE_SENSORS
    columns = [*resistance_columns, "smell_label", "resistance_unit"]
    if supplier:
        columns += ["timestamp_iso", "heater1_fault"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for index, (value, label) in enumerate(((100, "air"), (200, "acetone"), (400, "ethanol"))):
            writer.writerow({**dict.fromkeys(resistance_columns, value), "smell_label": label,
                             "resistance_unit": "ohm",
                             **({"timestamp_iso": f"12:00:0{index}", "heater1_fault": int(index == 1)} if supplier else {})})
            if index == 0:
                stream.write("   \n\n")
    output = tmp_path / "results.csv"
    api = FakeAPI()
    assert ClientControls(api).predict_csv(path, output, resistance_unit="ohm")
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [row["source_row"] for row in rows] == ["0", "1", "2", "3", "4"]
    assert [row["truth"] for row in rows] == ["air", "", "", "acetone", "ethanol"]
    assert rows[1]["error"] and rows[2]["error"]
    assert bool(rows[3]["error"]) is supplier
    assert not rows[4]["error"]
    expected = [100, 400] if supplier else [100, 200, 400]
    assert [float(values.split(",")[0]) for values, _ in api.predictions] == expected


def test_api_preserves_supplier_text_and_window_session_deadline(tmp_path, monkeypatch):
    requests = []

    def post(url, **kwargs):
        requests.append((url, kwargs))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"ok": True})

    monkeypatch.setattr("enose.client.api.requests.post", post)
    path = tmp_path / "supplier.csv"
    source = "timestamp_iso,rs_ch0_ohm\r\n12:00:00,100\r\n"
    path.write_bytes(source.encode())
    api = ServerAPI("http://synthetic")
    result, error = api.learn_from_csv(str(path), annotations=[{"start_row": 0, "end_row": 1, "label": "air"}])
    assert error is None
    assert requests[-1][1]["json"]["csv_data"] == source
    api.classify_fast_window(12, session_id="publisher-1", timeout=.5, bin_seconds=2)
    assert requests[-1][1]["timeout"] == .5
    assert requests[-1][1]["params"] == {"window": 12, "session_id": "publisher-1", "bin_seconds": 2}

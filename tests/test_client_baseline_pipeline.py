"""Critical full-cycle baseline ordering, identity and failure-path contracts."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from enose.client import pipeline as client_pipeline
from enose.config import ENV_DEFAULTS


class Clock:
    def __init__(self):
        self.now = 0.0
        self.interrupt_at = None

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds
        if self.interrupt_at is not None and self.now >= self.interrupt_at:
            raise KeyboardInterrupt


class Sensor:
    backend = "pcb"
    offline_mode = False

    def __init__(self, clock, events, problem=None):
        self.clock, self.events, self.problem = clock, events, problem
        self.reads = 0
        self.metadata = {"backend": "pcb", "resistance_unit": "ohm", "valid": True,
                         "device_id": "synthetic-board", "segment_id": 1,
                         "sample_age_seconds": 0.0, "stale_after_seconds": 1.0,
                         "config": {"temp_setpoint_c": 300}}

    def get_acquisition_metadata(self):
        return deepcopy(self.metadata)

    def prepare_recording(self):
        return True

    def _read_fresh_baseline_measurement(self):
        return self.read_single_measurement()

    def _discard_legacy_pending_input(self):
        pass

    def read_single_measurement(self):
        self.reads += 1
        if self.problem == "empty" or (self.problem == "short_span" and self.clock.now < 45):
            return None
        if self.problem == "dropout" and self.clock.now > 35:
            return None
        if self.problem == "gap" and 20 < self.clock.now < 27:
            return None
        if self.problem == "invalid":
            self.metadata["valid"] = False
        if self.problem == "stale":
            self.metadata["sample_age_seconds"] = 2.0
        if self.problem == "device_change" and self.reads == 20:
            self.metadata["device_id"] = "other-board"
        if self.problem == "reset" and self.reads == 20:
            self.metadata["segment_id"] += 1
        if self.problem == "session_change" and self.reads == 20:
            self.client_session_id = "changed-session"
        factor = 1 + .003 * self.clock.now if self.problem == "drifting" else 1
        if self.problem == "noisy":
            factor = .85 if self.reads % 2 else 1.15
        sample = {**{f"R{i}": (100000.0 + i * 100) * factor for i in range(1, 18)}, **ENV_DEFAULTS}
        if self.problem == "nan":
            sample["R1"] = float("nan")
        return sample

    def start_recording_after_confirmation(self, seconds, samples):
        self.events.append("analyte_recording")
        return True

    def stop_recording(self):
        if self.problem == "analyte_change":
            self.metadata["config"]["temp_setpoint_c"] = 310
        return [{**{f"R{i}": 50000.0 + i * 100 for i in range(1, 18)}, **ENV_DEFAULTS}] * 100

    def get_average_reading(self, samples):
        return samples[0]


class API:
    def __init__(self, events, mode="logratio"):
        self.events = events
        self.info = {"is_fitted": True, "resistance_unit": "ohm", "drift": {"baseline_mode": mode}}
        self.baselines, self.updates = [], []
        self.baseline_response = ({"applied": True}, None)

    def get_model_info(self):
        return self.info, None

    def detect_object(self, path, name):
        self.events.append("vision")
        return {}, None

    def set_baseline(self, samples, **kwargs):
        self.events.append("baseline")
        self.baselines.append((samples, kwargs))
        return self.baseline_response

    def online_learning(self, samples, name, **kwargs):
        self.events.append("learning")
        self.updates.append((samples, name, kwargs))
        return {"success": True, "classes": ["air", "acetone"]}, None


def fixture_cycle(monkeypatch, tmp_path, mode="logratio", problem=None, answers=None):
    monkeypatch.chdir(tmp_path)
    clock, events = Clock(), []
    monkeypatch.setattr(client_pipeline, "time", clock)
    sensor, api = Sensor(clock, events, problem), API(events, mode)
    webcam = SimpleNamespace(
        capture_image=lambda: (events.append("camera") or True, "synthetic.png"),
        display_detection_result=lambda *_: None,
    )
    pipeline = client_pipeline.TrainingPipeline(api, webcam, sensor, recording_time=1)
    saved = []
    monkeypatch.setattr(pipeline, "save_local_data", lambda samples, label: saved.append(label))
    replies = iter(answers if answers is not None else ["acetone", "yes", "yes", "yes"])
    monkeypatch.setattr("builtins.input", lambda _: next(replies))
    return pipeline, sensor, api, clock, events, saved


def test_relative_cycle_registers_clean_air_before_analyte_with_matching_context(monkeypatch, tmp_path):
    cycle, sensor, api, _, events, saved = fixture_cycle(monkeypatch, tmp_path)
    assert cycle.run_training_cycle()
    assert events == ["camera", "vision", "baseline", "analyte_recording", "learning"]
    air, baseline_context = api.baselines[0]
    _, label, learning_context = api.updates[0]
    assert len(air) >= 10 and label == "acetone"
    assert baseline_context["ema"] is False
    assert baseline_context["acquisition"] == learning_context["acquisition"]
    assert baseline_context["session_id"] == learning_context["session_id"] == sensor.client_session_id
    assert sensor.client_session_id
    assert saved == ["air", "acetone"]


def test_absolute_cycle_skips_baseline_and_additional_clean_air_prompt(monkeypatch, tmp_path):
    cycle, sensor, api, _, events, saved = fixture_cycle(
        monkeypatch, tmp_path, mode="none", answers=["acetone", "yes", "yes"],
    )
    assert cycle.run_training_cycle()
    assert sensor.reads == 0 and not api.baselines
    assert events == ["camera", "vision", "analyte_recording", "learning"]
    assert saved == ["acetone"]


@pytest.mark.parametrize("problem", ["empty", "short_span", "invalid", "stale", "nan",
                                    "device_change", "reset", "session_change", "drifting", "noisy",
                                    "dropout", "gap"])
def test_bad_clean_air_never_registers_baseline_or_starts_analyte(monkeypatch, tmp_path, problem):
    cycle, _, api, _, events, saved = fixture_cycle(monkeypatch, tmp_path, problem=problem)
    assert not cycle.run_training_cycle()
    assert not api.baselines and not api.updates and not saved
    assert "analyte_recording" not in events


@pytest.mark.parametrize("response", [({"applied": False}, None), (None, "HTTP 409: rejected"), ([], None)])
def test_unconfirmed_server_baseline_blocks_analyte_capture(monkeypatch, tmp_path, response):
    cycle, _, api, _, events, saved = fixture_cycle(monkeypatch, tmp_path)
    api.baseline_response = response
    assert not cycle.run_training_cycle()
    assert len(api.baselines) == 1 and not api.updates and not saved
    assert "analyte_recording" not in events


def test_clean_air_cancellation_never_registers_or_learns(monkeypatch, tmp_path):
    cycle, sensor, api, _, events, _ = fixture_cycle(monkeypatch, tmp_path, answers=["acetone", "no"])
    assert not cycle.run_training_cycle()
    assert sensor.reads == 0 and not api.baselines and not api.updates
    assert "analyte_recording" not in events


def test_changed_analyte_context_keeps_data_local_but_never_learns(monkeypatch, tmp_path):
    cycle, _, api, _, events, saved = fixture_cycle(monkeypatch, tmp_path, problem="analyte_change")
    assert not cycle.run_training_cycle()
    assert "analyte_recording" in events and not api.updates
    assert saved == ["air", "acetone"]


def test_no_model_or_unknown_units_stops_before_photo(monkeypatch, tmp_path):
    cycle, _, api, _, events, _ = fixture_cycle(monkeypatch, tmp_path)
    api.info["is_fitted"] = False
    assert not cycle.run_training_cycle() and not events
    api.info["is_fitted"] = True
    api.info["resistance_unit"] = None
    assert not cycle.run_training_cycle() and not events


def test_legacy_baseline_keeps_legacy_units_and_uses_no_binary_commands(monkeypatch, tmp_path):
    cycle, sensor, api, _, _, _ = fixture_cycle(monkeypatch, tmp_path)
    sensor.backend = "legacy"
    sensor.metadata.update(backend="legacy", resistance_unit="legacy/RLOW")
    api.info["resistance_unit"] = None
    assert cycle.run_training_cycle()
    assert api.baselines[0][1]["acquisition"]["resistance_unit"] == "legacy/RLOW"


def test_baseline_ctrl_c_propagates_to_existing_client_lifecycle(monkeypatch, tmp_path):
    cycle, _, api, clock, events, _ = fixture_cycle(monkeypatch, tmp_path)
    clock.interrupt_at = 2
    with pytest.raises(KeyboardInterrupt):
        cycle.run_training_cycle()
    assert not api.baselines and not api.updates and "analyte_recording" not in events


def _bind_baseline(cycle, sensor, api):
    sensor.client_session_id = "same-session"
    fingerprint, segment, session = cycle._acquisition_context()
    api.info["drift"]["baseline_captured"] = True
    api.info["baseline_context"] = {"fingerprint": fingerprint, "segment_id": segment,
                                    "session_id": session}


def test_existing_baseline_is_reused_only_in_matching_acquisition_context(monkeypatch, tmp_path):
    cycle, sensor, api, _, _, _ = fixture_cycle(monkeypatch, tmp_path, answers=[])
    _bind_baseline(cycle, sensor, api)
    assert cycle.baseline.ensure(policy="require-existing")
    assert not api.baselines and sensor.reads == 0
    sensor.metadata["config"]["temp_setpoint_c"] = 310
    assert not cycle.baseline.ensure(policy="require-existing")
    assert not api.baselines and sensor.reads == 0


@pytest.mark.parametrize("change", ["session", "segment", "server_restart"])
def test_stale_baseline_never_satisfies_require_existing(monkeypatch, tmp_path, change):
    cycle, sensor, api, _, _, _ = fixture_cycle(monkeypatch, tmp_path, answers=[])
    _bind_baseline(cycle, sensor, api)
    if change == "session":
        sensor.client_session_id = "new-session"
    elif change == "segment":
        sensor.metadata["segment_id"] += 1
    else:
        api.info["drift"]["baseline_captured"] = False
    assert not cycle.baseline.ensure(policy="require-existing")
    assert not api.baselines


def test_none_mode_needs_no_capture_even_with_require_existing(monkeypatch, tmp_path):
    cycle, sensor, api, _, _, _ = fixture_cycle(monkeypatch, tmp_path, mode="none", answers=[])
    assert cycle.baseline.ensure(policy="require-existing")
    assert sensor.client_session_id and sensor.reads == 0 and not api.baselines


def test_full_cycle_can_use_operator_selected_existing_baseline(monkeypatch, tmp_path):
    cycle, sensor, api, _, _, saved = fixture_cycle(
        monkeypatch, tmp_path, answers=["acetone", "yes", "yes"],
    )
    _bind_baseline(cycle, sensor, api)
    cycle.baseline_policy = "require-existing"
    assert cycle.run_training_cycle()
    assert not api.baselines and saved == ["acetone"]


@pytest.mark.parametrize("seconds", [0, 9.9, 301, float("nan"), float("inf")])
def test_baseline_duration_rejects_unsafe_or_unbounded_capture(seconds):
    from enose.client.baseline import BaselineManager

    with pytest.raises(ValueError):
        BaselineManager(None, None, seconds=seconds)


def test_row_identification_requires_matching_baseline_and_passes_live_context(monkeypatch, tmp_path):
    cycle, sensor, api, _, _, _ = fixture_cycle(monkeypatch, tmp_path, answers=[])
    cycle.baseline_policy = "require-existing"
    predictions = []
    api.classify_smell = lambda sample, **context: (
        predictions.append((sample, context)) or {"predicted_smell": "air", "confidence": .9}, None,
    )
    assert not cycle.identify_current_smell()
    assert sensor.reads == 0 and not predictions
    _bind_baseline(cycle, sensor, api)
    assert cycle.identify_current_smell()
    assert predictions[0][1]["session_id"] == sensor.client_session_id
    assert predictions[0][1]["acquisition"] == sensor.get_acquisition_metadata()


@pytest.mark.parametrize("reference", ["training", "live"])
def test_manual_reference_is_explicit_and_never_borrows_live_context_for_training(monkeypatch, tmp_path, reference):
    values = ",".join(["100000"] * 17)
    cycle, sensor, api, _, _, _ = fixture_cycle(
        monkeypatch, tmp_path, answers=[reference, values, "back"],
    )
    _bind_baseline(cycle, sensor, api)
    requests = []
    api.test_console_input = lambda text, **context: (
        requests.append((text, context)) or {"predicted_smell": "air", "confidence": .9}, None,
    )
    cycle.test_manual_22_feature_input()
    assert requests[0][0] == values
    context = requests[0][1]
    assert context["baseline_reference"] == reference
    assert context["session_id"] == (sensor.client_session_id if reference == "live" else None)
    assert context["acquisition"] == (sensor.get_acquisition_metadata() if reference == "live" else None)


def test_manual_live_none_mode_primes_bootstrap_metadata_but_classifies_entered_values(monkeypatch, tmp_path):
    values = ",".join(["123456"] * 17)
    cycle, sensor, api, _, _, _ = fixture_cycle(
        monkeypatch, tmp_path, mode="none", answers=["live", values, "back"],
    )
    original_metadata = sensor.get_acquisition_metadata
    sensor.get_acquisition_metadata = lambda: original_metadata() if sensor.reads else {
        "backend": "pcb", "resistance_unit": "ohm", "valid": False,
    }
    requests = []
    api.test_console_input = lambda text, **context: (
        requests.append((text, context)) or {"predicted_smell": "air", "confidence": .9}, None,
    )
    cycle.test_manual_22_feature_input()
    assert sensor.reads >= 2
    assert requests[0][0] == values
    assert requests[0][1]["acquisition"]["device_id"] == "synthetic-board"
    assert requests[0][1]["acquisition"]["valid"] is True


def test_manual_live_rechecks_changed_configuration_after_operator_entry(monkeypatch, tmp_path):
    values = ",".join(["123456"] * 17)
    cycle, sensor, api, _, _, _ = fixture_cycle(monkeypatch, tmp_path, answers=[])
    _bind_baseline(cycle, sensor, api)
    cycle.baseline_policy = "require-existing"
    replies = iter(["live", values])

    def operator_entry(_prompt):
        response = next(replies)
        if response == values:
            sensor.metadata["config"]["temp_setpoint_c"] = 310
        return response

    monkeypatch.setattr("builtins.input", operator_entry)
    api.test_console_input = lambda *_args, **_kwargs: pytest.fail("Stale acquisition must not classify")
    cycle.test_manual_22_feature_input()
    assert sensor.reads >= 2 and not api.baselines


def test_window_stops_publisher_and_rejects_changed_context_before_prediction(monkeypatch, tmp_path):
    from enose.client import live

    cycle, sensor, api, _, events, _ = fixture_cycle(monkeypatch, tmp_path, answers=[])
    _bind_baseline(cycle, sensor, api)
    api.base_url = "http://synthetic.invalid"

    class Publisher:
        n_pushed = 20
        last_error = None

        def __init__(self, used_sensor, url, **options):
            assert used_sensor is sensor and options["session_id"] == sensor.client_session_id
            assert options["classify"] is False

        def start(self):
            events.append("publisher_start")
            sensor.metadata["segment_id"] += 1

        def stop(self):
            events.append("publisher_stop")

    monkeypatch.setattr(live, "LivePublisher", Publisher)
    endpoint = lambda **_: pytest.fail("Changed acquisition must not reach the prediction endpoint")
    result, error = cycle._collect_live_window(15, endpoint)
    assert result is None and "Acquisition changed" in error
    assert events[0] == "publisher_start" and events[-1] == "publisher_stop"
    assert events.count("publisher_stop") == 1


def test_window_keeps_publishing_during_request_and_rejects_context_changed_in_flight(monkeypatch, tmp_path):
    from enose.client import live

    cycle, sensor, api, _, events, _ = fixture_cycle(monkeypatch, tmp_path, answers=[])
    _bind_baseline(cycle, sensor, api)
    api.base_url = "http://synthetic.invalid"

    class Publisher:
        n_pushed = 20
        last_error = None

        def __init__(self, *_args, **_options):
            pass

        def start(self):
            events.append("publisher_start")

        def stop(self):
            events.append("publisher_stop")

    def endpoint(**_options):
        assert events == ["publisher_start"]
        events.append("prediction")
        sensor.metadata["segment_id"] += 1
        return {"predicted_smell": "acetone"}, None

    monkeypatch.setattr(live, "LivePublisher", Publisher)
    result, error = cycle._collect_live_window(15, endpoint)
    assert result is None and "Acquisition changed during prediction" in error
    assert events == ["publisher_start", "prediction", "publisher_stop"]


def test_first_pcb_window_primes_frame_before_binding_acquisition_context(monkeypatch, tmp_path):
    from enose.client import live

    cycle, sensor, api, clock, _, _ = fixture_cycle(monkeypatch, tmp_path, mode="none", answers=[])
    api.base_url = "http://synthetic.invalid"
    original_metadata = sensor.get_acquisition_metadata
    original_read = sensor.read_single_measurement
    sensor.get_acquisition_metadata = lambda: original_metadata() if sensor.reads >= 2 else {
        "backend": "pcb", "resistance_unit": "ohm", "valid": False,
    }

    def delayed_first_read():
        if sensor.reads == 0:
            sensor.reads += 1
            return None
        return original_read()

    sensor.read_single_measurement = delayed_first_read
    assert cycle.baseline.ensure()

    class Publisher:
        n_pushed = 20
        last_error = None

        def __init__(self, *_args, **_options):
            assert sensor.get_acquisition_metadata()["device_id"] == "synthetic-board"

        def start(self):
            pass

        def stop(self):
            pass

    monkeypatch.setattr(live, "LivePublisher", Publisher)
    result, error = cycle._collect_live_window(15, lambda **_: ({"predicted_smell": "air"}, None))
    assert error is None and result["predicted_smell"] == "air"
    assert clock.now >= 15.05


def test_row_retries_first_frame_but_never_predicts_on_a_missing_stream(monkeypatch, tmp_path):
    cycle, sensor, api, clock, _, _ = fixture_cycle(monkeypatch, tmp_path, mode="none", answers=[])
    api.classify_smell = lambda *_args, **_options: pytest.fail("No frame must never reach classification")
    sensor.read_single_measurement = lambda: None
    assert not cycle.identify_current_smell()
    assert 3 <= clock.now < 3.1


def test_legacy_fresh_baseline_read_discards_backlogs_and_partial_numeric_fields():
    from enose.client.sensors import ENoseSensor

    class BufferedSerial:
        is_open = True

        def __init__(self, old_line, fresh_lines):
            self.lines, self.fresh_lines = [old_line], fresh_lines
            self.flushed = 0

        @property
        def in_waiting(self):
            return sum(map(len, self.lines))

        def reset_input_buffer(self):
            self.flushed += 1
            # The flush cuts through the first ADC/environment field. Its
            # numeric suffix could parse successfully without a boundary gate.
            self.lines = list(self.fresh_lines)

        def readline(self):
            return self.lines.pop(0) if self.lines else b""

    sensor = ENoseSensor(port=("fake-enose", "fake-uart"), rlow=1.0)
    adc_line = b" ".join([b"1000"] * 17) + b"\n"
    sensor.serial_conn_enose = BufferedSerial(b" ".join([b"100"] * 17), [adc_line[1:], adc_line])
    sensor.serial_conn_UART = BufferedSerial(b"30\t50\t600\t0\t6", [b"1\t49\t400\t0\t5\n", b"21\t49\t400\t0\t5\n"])
    sample = sensor._read_fresh_baseline_measurement()
    expected = sensor._parse_and_transform_line(" ".join(["1000"] * 17), "21\t49\t400\t0\t5")
    assert sample == expected
    assert sensor.serial_conn_enose.flushed == sensor.serial_conn_UART.flushed == 1

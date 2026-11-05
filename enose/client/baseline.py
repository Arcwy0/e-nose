"""Shared clean-air acquisition and live-session baseline validation."""

from __future__ import annotations

import copy
import math
import time
import uuid

import pandas as pd

from enose.config import RESISTANCE_SENSORS
from enose.utils.acquisition import (
    acquisition_fingerprint, normalize_resistance_unit, resistance_sample_error,
)
from enose.utils.plateau import relative_slope_score
from enose.utils.quality import summarize_online_capture


class BaselineManager:
    """Reuse a baseline only for its exact acquisition, segment and client session."""

    def __init__(self, api, sensor, on_capture=None, seconds=60.0, clock=None):
        self.api, self.sensor, self.on_capture = api, sensor, on_capture
        self.seconds = float(seconds)
        if not math.isfinite(self.seconds) or not 10 <= self.seconds <= 300:
            raise ValueError("Baseline duration must be finite and between 10 and 300 seconds")
        self.clock = clock if clock is not None else time

    def check_model(self):
        """Inspect the active model, not a staged candidate, and verify declared units."""
        info, error = self.api.get_model_info()
        if error or not isinstance(info, dict):
            print(f"Cannot check the active model: {error or 'invalid server response'}")
            return None
        if not info.get("is_fitted"):
            print("No active trained model. Use menu 5 with at least two verified classes first.")
            print("For immediate activation, answer n to candidate staging; back up before replacement.")
            return None
        metadata = self.sensor.get_acquisition_metadata()
        incoming = normalize_resistance_unit(metadata.get("resistance_unit"))
        expected = normalize_resistance_unit(info.get("resistance_unit"))
        if incoming != expected and (incoming or expected):
            print(f"Resistance units are incompatible: sensor={incoming or 'unverified'}, "
                  f"active model={expected or 'unverified'}.")
            print("Verify units and use menu 5 with a correctly annotated CSV. "
                  "Back up before replacing incompatible history; do not relabel unknown values.")
            return None
        mode = self.mode(info)
        if mode not in {"none", "delta", "ratio", "logratio"}:
            print(f"Unsupported active-model baseline mode: {mode}")
            return None
        return info

    @staticmethod
    def mode(info):
        return str((info.get("drift") or {}).get("baseline_mode", "none") or "none").lower()

    def context(self, metadata=None):
        metadata = self.sensor.get_acquisition_metadata() if metadata is None else metadata
        return (acquisition_fingerprint(metadata), metadata.get("segment_id"),
                getattr(self.sensor, "client_session_id", None))

    def ensure(self, force=False, policy="auto"):
        if policy not in {"auto", "require-existing"}:
            raise ValueError("Baseline policy must be auto or require-existing; relative models cannot skip it")
        info = self.check_model()
        if info is None:
            return False
        if not getattr(self.sensor, "client_session_id", None):
            self.sensor.client_session_id = uuid.uuid4().hex[:12]
        if self.mode(info) == "none":
            print("Baseline capture not required (active model baseline_mode=none).")
            return True
        binding = info.get("baseline_context") or {}
        current = self.context()
        matches = bool((info.get("drift") or {}).get("baseline_captured")) and (
            binding.get("fingerprint"), binding.get("segment_id"), binding.get("session_id")
        ) == current
        if matches and not force:
            print(f"Reusing clean-air baseline for session={current[2]}.")
            return True
        if policy == "require-existing":
            print("No matching clean-air baseline for this session. Use Capture clean-air baseline "
                  "or --baseline-policy auto; do not disable correction for a relative model.")
            return False
        try:
            return self.capture() is not None
        except (EOFError, ValueError, OSError) as error:
            print(f"Clean-air capture failed: {error}. Use an interactive terminal to confirm clean air, "
                  "or --baseline-policy require-existing with a matching captured baseline.")
            return False

    def capture(self):
        """Collect timed clean air without changing heating or opening another port."""
        print(f"Capture {self.seconds:g}s of clean-air baseline")
        print("Move the sensor away from the analyte into verified clean air.")
        print("Allow full recovery and stable operating temperature before confirming.")
        print("Keep the board, heater setpoint and other acquisition settings unchanged.")
        if input("Confirm clean air and start baseline recording? (yes/no): ").strip().lower() not in {"yes", "y"}:
            print("Cancelled; no analyte recording or learning performed.")
            return None
        if not getattr(self.sensor, "client_session_id", None):
            self.sensor.client_session_id = uuid.uuid4().hex[:12]
        if self.sensor.offline_mode:
            self.sensor.set_simulation_smell("air")
        if not self.sensor.prepare_recording():
            print("Cannot prepare clean-air recording.")
            return None
        samples, timestamps = [], []
        context, metadata = None, None
        started = self.clock.monotonic()
        print(f"Recording clean air for {self.seconds:g}s; Ctrl+C cancels the operation.")
        while self.clock.monotonic() - started < self.seconds:
            sample = self.sensor._read_fresh_baseline_measurement()
            received = self.clock.monotonic()
            if timestamps and received - timestamps[-1] > 5.0:
                raise ValueError("Clean-air measurements stopped for more than 5s; check acquisition and retry")
            if sample is not None:
                current_metadata = copy.deepcopy(self.sensor.get_acquisition_metadata())
                if current_metadata.get("valid") is False:
                    raise ValueError("Clean-air acquisition is invalid; reconnect/inspect the sensor before retrying")
                error = resistance_sample_error(sample, current_metadata)
                if error:
                    raise ValueError(error)
                if any(not math.isfinite(float(sample.get(name, float("nan"))))
                       or float(sample[name]) < 0 for name in RESISTANCE_SENSORS):
                    raise ValueError("Clean-air resistance readings must be finite and nonnegative")
                age = current_metadata.get("sample_age_seconds")
                if age is not None:
                    limit = float(current_metadata.get("stale_after_seconds", 1.0))
                    if (not math.isfinite(limit) or limit <= 0 or not math.isfinite(float(age))
                            or float(age) < 0 or float(age) > limit):
                        raise ValueError("Clean-air acquisition is stale; resume fresh measurements before retrying")
                current_context = self.context(current_metadata)
                if context is not None and current_context != context:
                    raise ValueError("Acquisition identity/configuration/session changed during clean-air capture; restart")
                context, metadata = current_context, current_metadata
                samples.append(dict(sample))
                timestamps.append(received)
            self.clock.sleep(0.2)
        if len(samples) < 10 or timestamps[-1] - timestamps[0] < self.seconds * 0.5:
            raise ValueError(f"Clean-air capture needs at least 10 fresh readings spanning half of "
                             f"the {self.seconds:g}s capture; retry acquisition")
        if self.clock.monotonic() - timestamps[-1] > 5.0:
            raise ValueError("Clean-air acquisition stopped before capture ended; retry acquisition")
        frame = pd.DataFrame(samples)
        frame["_timestamp"] = pd.to_datetime([value - timestamps[0] for value in timestamps], unit="s")
        summarize_online_capture(frame, max_windows=1)
        slope = relative_slope_score(frame)
        if not math.isfinite(slope) or slope > 0.002:
            raise ValueError("Clean-air response is still changing; allow recovery/stabilization and restart")
        if self.context() != context:
            raise ValueError("Acquisition changed before baseline registration; restart")
        result, error = self.api.set_baseline(samples, ema=False, acquisition=metadata, session_id=context[2])
        if error or not isinstance(result, dict) or result.get("applied") is not True:
            message = result.get("message", "baseline not applied") if isinstance(result, dict) else "invalid server response"
            print(f"Clean-air baseline was not applied: {error or message}")
            print("No analyte recording or learning performed. Check the active model and retry.")
            return None
        if self.on_capture is not None:
            self.on_capture(samples, "air")
        print(f"Clean-air baseline applied: {len(samples)} readings; session={context[2]}.")
        return context

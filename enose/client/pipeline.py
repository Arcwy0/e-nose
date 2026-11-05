"""Interactive training pipeline: capture → detect → record 22-feature sample → learn."""

from __future__ import annotations

import datetime
import json
import math
import os
import time
from typing import Dict, List

import pandas as pd

from enose.config import (
    DEFAULT_RECORDING_TIME,
    DEFAULT_TARGET_SAMPLES,
    ENVIRONMENTAL_SENSORS,
    N_FEATURES,
    RESISTANCE_SENSORS,
    TEMP_IMAGE_PATH,
)

from .api import ServerAPI
from .sensors import ENoseSensor
from .webcam import WebcamHandler
from .baseline import BaselineManager
from enose.utils.acquisition import resistance_sample_error


class TrainingPipeline:
    """Orchestrates webcam + server + e-nose for training / inference / analysis flows."""

    def __init__(
        self,
        server_api: ServerAPI,
        webcam_handler: WebcamHandler,
        enose_sensor: ENoseSensor,
        recording_time: int = DEFAULT_RECORDING_TIME,
        target_samples: int = DEFAULT_TARGET_SAMPLES,
        local_log_path: str = "training_data_22features_log.csv",
        *,
        baseline_seconds: float = 60.0,
        baseline_policy: str = "auto",
    ) -> None:
        self.server_api = server_api
        self.webcam_handler = webcam_handler
        self.enose_sensor = enose_sensor
        self.recording_time = recording_time
        self.target_samples = target_samples
        self.local_data_path = local_log_path
        if baseline_policy not in {"auto", "require-existing"}:
            raise ValueError("Baseline policy must be auto or require-existing")
        self.baseline_policy = baseline_policy
        self.baseline = BaselineManager(server_api, enose_sensor,
                                       on_capture=lambda samples, label: self.save_local_data(samples, label),
                                       seconds=baseline_seconds, clock=time)

    # ── Local data logging ────────────────────────────────────────────────
    def save_local_data(self, sensor_data: List[Dict[str, float]], object_name: str) -> None:
        if not sensor_data:
            return
        try:
            metadata = self.enose_sensor.get_acquisition_metadata()
            log_path = self.local_data_path
            if metadata.get("backend") in ("pcb", "replay"):
                # Do not append newly-default ohms to a historical RLOW-scale
                # CSV. A sidecar alone would be ignored by CSV training.
                from pathlib import Path
                path = Path(log_path)
                unit = metadata["resistance_unit"]
                log_path = str(path.with_name(f"{path.stem}.{metadata['backend']}-{unit}{path.suffix}"))
            df = pd.DataFrame(sensor_data)
            df["smell_label"] = object_name
            df["timestamp"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if metadata.get("backend") in ("pcb", "replay"):
                df["resistance_unit"] = metadata["resistance_unit"]
            header = not os.path.isfile(log_path)
            if not header and list(pd.read_csv(log_path, nrows=0).columns) != list(df.columns):
                raise ValueError("Local log schema changed; use a new recording filename")
            df.to_csv(log_path, mode="a", header=header, index=False)
            with open(log_path + ".acquisition.jsonl", "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"saved_at": datetime.datetime.now().isoformat(),
                                         "n_samples": len(sensor_data), "label": object_name,
                                         "acquisition": metadata}, allow_nan=False) + "\n")
            mode = "simulated" if self.enose_sensor.offline_mode else "hardware"
            print(f"Logged {len(sensor_data)} {mode} samples → {log_path}")
        except Exception as e:
            print(f"Local save error: {e}")

    def display_22_feature_sample(self, sample: Dict[str, float]) -> None:
        print("22-Feature Sensor Reading:")
        print("  Resistance (R1–R17):")
        active = {k: v for k, v in sample.items() if k in RESISTANCE_SENSORS and v > 0.01}
        if active:
            items = list(active.items())
            for i in range(0, len(items), 5):
                row = ", ".join(f"{k}={v:.3f}" for k, v in items[i:i + 5])
                print(f"    {row}")
        else:
            print("    (no significant activity)")

        print("  Environmental:")
        env = {k: sample.get(k, 0) for k in ENVIRONMENTAL_SENSORS}
        print("    " + ", ".join(f"{k}={v:.1f}" for k, v in env.items()))

    def display_learning_feedback(self, result) -> None:
        if not result:
            return
        print("\nLearning complete.")
        print(f"  update_type      : {result.get('update_type', '?')}")
        print(f"  samples          : {result.get('samples_processed', '?')}")
        acc = result.get("current_accuracy")
        if isinstance(acc, (int, float)):
            print(f"  accuracy         : {acc:.4f}")

        fb = result.get("feature_breakdown", {})
        if fb:
            print(f"  features         : {fb.get('resistance_sensors', 0)} R + "
                  f"{fb.get('environmental_sensors', 0)} env = {fb.get('total_features', 0)}")

        if result.get("update_type") == "retrain_for_consistency":
            print("  note             : model inconsistency was resolved")
        elif result.get("new_classes_detected"):
            print("  note             : new classes added")
        if result.get("model_reloaded"):
            print("  model reloaded   : yes")

        classes = result.get("classes", [])
        print(f"  classes ({len(classes)})    : {', '.join(classes)}")
        if result.get("visualizations"):
            print(f"  visualizations   : {len(result['visualizations'])} generated")

    # ── Main flows ────────────────────────────────────────────────────────
    def _training_baseline_mode(self):
        info = self.baseline.check_model()
        return None if info is None else self.baseline.mode(info)

    def _acquisition_context(self, metadata=None):
        return self.baseline.context(metadata)

    def _capture_clean_air_baseline(self):
        return self.baseline.capture()

    def capture_baseline(self) -> bool:
        """Explicitly capture fresh air for the active relative model."""
        try:
            return self.baseline.ensure(force=True, policy="auto")
        except Exception as error:
            print(f"Baseline capture failed: {error}")
            return False

    def run_training_cycle(self) -> bool:
        """Inspect model → vision → required clean air → analyte capture → confirmed learning."""
        mode = "SIMULATED" if self.enose_sensor.offline_mode else "HARDWARE"
        print("\n" + "=" * 70)
        print(f"TRAINING CYCLE ({mode})")
        print("=" * 70)

        try:
            baseline_mode = self._training_baseline_mode()
            if baseline_mode is None:
                return False
            print("Step 1: capture image")
            _, image_path = self.webcam_handler.capture_image()
            if not image_path:
                print("Image capture failed")
                return False

            object_name = input("Enter object name: ").strip()
            if not object_name:
                print("No object name")
                return False

            print(f"Step 2: detecting '{object_name}'")
            detection, err = self.server_api.detect_object(image_path, object_name)
            if err:
                print(f"Detection failed: {err}")
                return False
            self.webcam_handler.display_detection_result(image_path, detection)

            baseline_context = None
            if baseline_mode != "none":
                if self.baseline_policy == "require-existing":
                    if not self.baseline.ensure(policy="require-existing"):
                        return False
                    baseline_context = self._acquisition_context()
                else:
                    baseline_context = self._capture_clean_air_baseline()
                if baseline_context is None:
                    return False
            else:
                print("Step 3: baseline capture not required (active model baseline_mode=none)")
            if self.enose_sensor.offline_mode:
                self.enose_sensor.set_simulation_smell(object_name)

            print(f"Step 4: record {self.target_samples} samples in {self.recording_time}s")
            if not self.enose_sensor.offline_mode:
                print(f"  Position sensors near '{object_name}' and let them settle (~2 min)")
                print("  Do NOT move the sensors during recording")

            if not self.enose_sensor.prepare_recording():
                return False

            while True:
                ans = input(f"Start recording for '{object_name}'? (yes/no): ").lower().strip()
                if ans in ("yes", "y"):
                    if baseline_context is not None and self._acquisition_context() != baseline_context:
                        print("Acquisition changed after baseline capture; restart the cycle in clean air.")
                        return False
                    if baseline_context is not None:
                        self.enose_sensor._discard_legacy_pending_input()
                    if not self.enose_sensor.start_recording_after_confirmation(
                        self.recording_time, self.target_samples
                    ):
                        return False
                    break
                if ans in ("no", "n"):
                    print("Cancelled")
                    return False

            print("Recording in progress…")
            time.sleep(self.recording_time + 2)
            sensor_data = self.enose_sensor.stop_recording()
            if not sensor_data:
                print("No data recorded")
                return False

            avg = self.enose_sensor.get_average_reading(sensor_data)
            if avg:
                self.display_22_feature_sample(avg)

            print("Step 5: online learning (stable median windows)")
            if input(f"Confirm '{object_name}' is the verified sample identity, not just a visual guess (yes/no): ").strip().lower() not in {"yes", "y"}:
                print("Learning cancelled; visual localization does not establish chemical identity")
                return False
            self.save_local_data(sensor_data, object_name)
            if baseline_context is not None and self._acquisition_context() != baseline_context:
                print("Acquisition changed since clean-air capture; data saved locally but learning cancelled. Restart the cycle.")
                return False
            result, err = self.server_api.online_learning(
                sensor_data, object_name,
                acquisition=self.enose_sensor.get_acquisition_metadata(),
                session_id=getattr(self.enose_sensor, "client_session_id", None),
            )
            if err:
                print(f"Online learning failed: {err}")
                return False
            self.display_learning_feedback(result)
            return True

        except Exception as e:
            print(f"Training cycle error: {e}")
            return False
        finally:
            _remove_if_exists(TEMP_IMAGE_PATH)

    def run_vision_only(self) -> bool:
        print("\n" + "=" * 50)
        print("VISION-ONLY DETECTION")
        print("=" * 50)
        try:
            _, image_path = self.webcam_handler.capture_image()
            if not image_path:
                return False
            object_name = input("Enter object to detect: ").strip()
            if not object_name:
                return False
            detection, err = self.server_api.detect_object(image_path, object_name)
            if err:
                print(f"Detection failed: {err}")
                return False
            self.webcam_handler.display_detection_result(image_path, detection)
            return True
        except Exception as e:
            print(f"Vision cycle error: {e}")
            return False
        finally:
            _remove_if_exists(TEMP_IMAGE_PATH)

    def identify_current_smell(self, mode="row", window=None, baseline_policy=None) -> bool:
        """Classify one row or a session-bound fast/stable sensor window."""
        acquisition_mode = "SIMULATED" if self.enose_sensor.offline_mode else "HARDWARE"
        print("\n" + "=" * 60)
        print(f"SMELL IDENTIFICATION ({acquisition_mode}; {mode})")
        print("=" * 60)
        try:
            if mode not in {"row", "fast-window", "stable-window"}:
                raise ValueError("Prediction mode must be row, fast-window or stable-window")
            if not self.baseline.ensure(policy=baseline_policy or self.baseline_policy):
                return False
            if self.enose_sensor.offline_mode:
                smell_name = input("Simulation smell (default 'air'): ").strip() or "air"
                self.enose_sensor.set_simulation_smell(smell_name)

            if mode != "row":
                duration = window if window is not None else (15.0 if mode == "fast-window" else 60.0)
                if mode == "fast-window" and not 3 < float(duration) <= 120:
                    raise ValueError("Fast prediction window must be greater than 3 and at most 120 seconds")
                if mode == "stable-window" and not 5 < float(duration) <= 300:
                    raise ValueError("Stable prediction window must be greater than 5 and at most 300 seconds")
                endpoint = (self.server_api.classify_fast_window if mode == "fast-window"
                            else self.server_api.classify_stable_window)
                result, err = self._collect_live_window(duration, endpoint)
                if err:
                    print(f"Classification failed: {err}")
                    return False
                self._display_prediction(result)
                return True

            self.enose_sensor._discard_legacy_pending_input()
            reading = self._read_current_measurement()
            if len(reading) != N_FEATURES:
                print(f"Warning: expected {N_FEATURES} features, got {len(reading)}")

            self.display_22_feature_sample(reading)
            result, err = self.server_api.classify_smell(
                reading, acquisition=self.enose_sensor.get_acquisition_metadata(),
                session_id=getattr(self.enose_sensor, "client_session_id", None),
            )
            if err:
                print(f"Classification failed: {err}")
                return False

            self._display_prediction(result)
            return True
        except Exception as e:
            print(f"Identification error: {e}")
            return False

    @staticmethod
    def _display_prediction(result):
        print(f"\nPredicted: {result.get('predicted_smell', '?')}")
        print(f"Confidence: {result.get('confidence', 0):.3f}")
        for key in ("provisional", "stable", "accepted", "n_samples", "measurement_latency_seconds",
                    "inference_compute_ms", "requested_window_seconds"):
            if key in result:
                print(f"{key}: {result[key]}")
        probabilities = result.get("probabilities", result.get("all_probabilities", {}))
        for smell, prob in sorted(probabilities.items(), key=lambda item: item[1], reverse=True):
            print(f"  {smell:<15} {prob:.3f} {'█' * int(prob * 20)}")

    def _read_current_measurement(self, timeout=3.0):
        """Wait briefly for a delivered frame before trusting its acquisition identity."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            sample = self.enose_sensor.read_single_measurement()
            if sample is not None:
                metadata = self.enose_sensor.get_acquisition_metadata()
                if metadata.get("valid") is False:
                    raise ValueError("Acquisition is invalid; inspect the sensor before predicting")
                error = resistance_sample_error(sample, metadata)
                if error:
                    raise ValueError(error)
                if any(not math.isfinite(float(sample.get(name, float("nan"))))
                       or float(sample[name]) < 0 for name in RESISTANCE_SENSORS):
                    raise ValueError("Resistance readings must be finite and nonnegative")
                age = metadata.get("sample_age_seconds")
                if age is not None:
                    limit = float(metadata.get("stale_after_seconds", 1.0))
                    if (not math.isfinite(limit) or limit <= 0 or not math.isfinite(float(age))
                            or float(age) < 0 or float(age) > limit):
                        raise ValueError("Acquisition is stale; wait for fresh measurements")
                return sample
            time.sleep(0.05)
        raise ValueError("No fresh sensor measurement arrived within 3 seconds; check the stream")

    def _collect_live_window(self, window, endpoint):
        from .live import LivePublisher

        window = float(window)
        if not math.isfinite(window) or not 2 <= window <= 300:
            raise ValueError("Prediction/recovery window must be between 2 and 300 seconds")
        self.enose_sensor._discard_legacy_pending_input()
        # PCB metadata is intentionally incomplete until its first frame is
        # delivered. Prime that frame before snapshotting the identity, rather
        # than confusing initial delivery with a later board/configuration change.
        self._read_current_measurement()
        context = self._acquisition_context()
        publisher = LivePublisher(self.enose_sensor, self.server_api.base_url,
                                  rate_hz=5, classify=False, session_id=context[2])
        try:
            print(f"Collecting {window:g}s of fresh live measurements; keep acquisition settings unchanged.")
            publisher.start()
            time.sleep(window)
            if self._acquisition_context() != context:
                return None, "Acquisition changed during the window; capture a new baseline and retry"
            if publisher.n_pushed < 2:
                return None, publisher.last_error or "Too few measurements reached the server"
            # Keep publishing while HTTP runs so teardown/network join latency
            # cannot age an otherwise fresh window before the server reads it.
            result, error = endpoint(window=window, session_id=context[2])
            if self._acquisition_context() != context:
                return None, "Acquisition changed during prediction; capture a new baseline and retry"
            return result, error
        finally:
            publisher.stop()

    def check_recovery(self, window=15.0) -> bool:
        """Compare a fresh session window with its verified clean-air reference."""
        try:
            if not 3 < float(window) <= 120:
                raise ValueError("Recovery window must be greater than 3 and at most 120 seconds")
            info = self.baseline.check_model()
            if info is None:
                return False
            if self.baseline.mode(info) == "none":
                print("Recovery checking needs a clean-air reference; the active none-mode model "
                      "does not maintain one. Classification does not require recovery capture.")
                return False
            if not self.baseline.ensure(policy="require-existing"):
                return False
            result, error = self._collect_live_window(window, self.server_api.recovery_status)
            if error:
                print(f"Recovery check failed: {error}")
                return False
            print(json.dumps(result, indent=2))
            return True
        except Exception as error:
            print(f"Recovery check failed: {error}")
            return False

    def test_manual_22_feature_input(self) -> None:
        """Manual comma-separated entry → classify. 'generate' makes a sample."""
        print("\n" + "=" * 60)
        print("MANUAL SENSOR INPUT")
        print("=" * 60)
        print("Format: R1,...,R17 (17 values) OR R1,...,R17,T,H,CO2,H2S,CH2O (22 values)")
        print("Commands: 'generate' (synth sample), 'back' (exit)")
        print("-" * 60)

        reference = input("Reference (training/live/back, default training): ").strip().lower() or "training"
        if reference == "back":
            return
        if reference not in {"training", "live"}:
            print("Reference must be training or live.")
            return
        if reference == "training":
            print("OFFLINE DIAGNOSTIC: using the saved training reference, not today's clean air. "
                  "This does not validate the hardware session.")
        else:
            try:
                self.enose_sensor._discard_legacy_pending_input()
                self._read_current_measurement()
                if not self.baseline.ensure(policy=self.baseline_policy):
                    return
            except Exception as error:
                print(f"Baseline check failed: {error}")
                return

        while True:
            try:
                user_input = input("\nValues (or 'generate'): ").strip()
                if user_input.lower() == "back":
                    return
                if user_input.lower() == "generate":
                    smell_name = input("Smell name (default 'coffee'): ").strip() or "coffee"
                    sample = self.enose_sensor.generate_realistic_sensor_data(smell_name)
                    values = [sample[f"R{i}"] for i in range(1, 18)] + \
                             [sample[s] for s in ENVIRONMENTAL_SENSORS]
                    user_input = ",".join(f"{v:.3f}" for v in values)
                    print(f"Generated for '{smell_name}': {user_input}")
                if not user_input:
                    continue

                if reference == "live":
                    # Operator entry can take arbitrarily long. Deliver a new
                    # frame to refresh identity/configuration before the guard;
                    # classify the entered values, never substitute that frame.
                    self.enose_sensor._discard_legacy_pending_input()
                    self._read_current_measurement()
                    if not self.baseline.ensure(policy=self.baseline_policy):
                        return
                result, err = self.server_api.test_console_input(
                    user_input, resistance_unit=getattr(self.enose_sensor, "resistance_unit", None),
                    baseline_reference=reference,
                    acquisition=self.enose_sensor.get_acquisition_metadata() if reference == "live" else None,
                    session_id=getattr(self.enose_sensor, "client_session_id", None) if reference == "live" else None,
                )
                if err:
                    print(f"Failed: {err}")
                    continue

                print(f"\nPredicted: {result.get('predicted_smell', '?')}")
                print(f"Confidence: {result.get('confidence', 0):.3f}")
                for smell, prob in result.get("sorted_probabilities", []):
                    bar = "█" * int(prob * 20)
                    print(f"  {smell:<15} {prob:.3f} {bar}")
            except KeyboardInterrupt:
                return
            except Exception as e:
                print(f"Error: {e}")

    def learn_from_csv_file(self) -> bool:
        from .controls import ClientControls

        return ClientControls(self.server_api, self.enose_sensor).csv_training()

    def view_model_info(self) -> None:
        print("\n" + "=" * 60)
        print("MODEL INFO")
        print("=" * 60)
        result, err = self.server_api.get_model_info()
        if err:
            print(f"Failed: {err}")
            return
        if not isinstance(result, dict):
            print(f"Unexpected response: {result}")
            return

        print(f"  loaded     : {result.get('model_loaded', False)}")
        print(f"  type       : {result.get('model_type', '?')}")
        print(f"  fitted     : {result.get('is_fitted', False)}")
        print(f"  online     : {result.get('supports_online_learning', False)}")
        drift = result.get("drift") or {}
        print(f"  units      : {result.get('resistance_unit') or 'unverified'}")
        print(f"  baseline   : {drift.get('baseline_mode', 'none')}")
        print(f"  captured   : {drift.get('baseline_captured', False)}")
        print(f"  air context: {result.get('baseline_context') or '(none)'}")

        fc = result.get("feature_configuration")
        if fc:
            print(f"  features   : {fc.get('total_features', 0)}")
            print(f"  resistance : {len(fc.get('resistance_sensors', []))}")
            print(f"  env        : {len(fc.get('environmental_sensors', []))}")

        if result.get("is_fitted"):
            classes = result.get("classes", [])
            print(f"  n_classes  : {result.get('n_classes', 0)}")
            print(f"  classes    : {', '.join(classes) if classes else '(none)'}")
            acc = result.get("current_accuracy")
            if isinstance(acc, (int, float)):
                print(f"  accuracy   : {acc:.4f}")
            if "training_samples" in result:
                print(f"  samples    : {result['training_samples']}")
        else:
            print("  (model not trained yet)")

    def visualize_and_analyze(self) -> bool:
        print("\n" + "=" * 60)
        print("DATA VISUALIZATION + ANALYSIS")
        print("=" * 60)
        try:
            print("Generating visualizations…")
            viz, err = self.server_api.visualize_data()
            if err:
                print(f"Visualization failed: {err}")
            else:
                plots = (viz or {}).get("plots", [])
                print(f"  plots: {plots}")

            print("Analyzing data quality…")
            _, err = self.server_api.analyze_data_quality()
            if err:
                print(f"Analysis failed: {err}")
            else:
                print("  ok")

            print("Environmental sensor analysis…")
            env, err = self.server_api.environmental_analysis()
            if err:
                print(f"Env analysis failed: {err}")
            else:
                sensors = (env or {}).get("environmental_sensors", [])
                print(f"  analyzed {len(sensors)} sensors: {', '.join(sensors)}")
            return True
        except Exception as e:
            print(f"Visualization/analysis error: {e}")
            return False


def _remove_if_exists(path: str) -> None:
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass

"""Interactive training pipeline: capture → detect → record 22-feature sample → learn."""

from __future__ import annotations

import copy
import datetime
import json
import math
import os
import time
import uuid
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
from enose.utils.acquisition import (
    acquisition_fingerprint, normalize_resistance_unit, resistance_sample_error,
)
from enose.utils.plateau import relative_slope_score
from enose.utils.quality import summarize_online_capture


_BASELINE_SECONDS = 60.0
_BASELINE_MIN_SAMPLES = 10
_BASELINE_MAX_RELATIVE_SLOPE = 0.002
_BASELINE_MAX_GAP_SECONDS = 5.0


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
    ) -> None:
        self.server_api = server_api
        self.webcam_handler = webcam_handler
        self.enose_sensor = enose_sensor
        self.recording_time = recording_time
        self.target_samples = target_samples
        self.local_data_path = local_log_path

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
        """Inspect the active model before camera/recording work, not a staged candidate."""
        info, error = self.server_api.get_model_info()
        if error or not isinstance(info, dict):
            print(f"Cannot check the active model: {error or 'invalid server response'}")
            return None
        if not info.get("is_fitted"):
            print("No active trained model. Use menu 5 with at least two verified classes first.")
            print("For immediate activation, answer n to candidate staging; back up before replacement.")
            return None
        metadata = self.enose_sensor.get_acquisition_metadata()
        incoming = normalize_resistance_unit(metadata.get("resistance_unit"))
        expected = normalize_resistance_unit(info.get("resistance_unit"))
        if incoming != expected and (incoming or expected):
            print(f"Resistance units are incompatible: sensor={incoming or 'unverified'}, "
                  f"active model={expected or 'unverified'}.")
            print("Verify units and use menu 5 with a correctly annotated CSV. "
                  "Back up before replacing incompatible history; do not relabel unknown values.")
            return None
        mode = str((info.get("drift") or {}).get("baseline_mode", "none") or "none").lower()
        if mode not in {"none", "delta", "ratio", "logratio"}:
            print(f"Unsupported active-model baseline mode: {mode}")
            return None
        return mode

    def _acquisition_context(self, metadata=None):
        metadata = self.enose_sensor.get_acquisition_metadata() if metadata is None else metadata
        return (acquisition_fingerprint(metadata), metadata.get("segment_id"),
                getattr(self.enose_sensor, "client_session_id", None))

    def _capture_clean_air_baseline(self):
        """Collect timed clean air locally; never enable/change heating or open another port."""
        print(f"Step 3: capture {_BASELINE_SECONDS:g}s of clean-air baseline")
        print("Move the sensor away from the analyte into verified clean air.")
        print("Allow full recovery and stable operating temperature before confirming.")
        print("Keep the board, heater setpoint and other acquisition settings unchanged.")
        if input("Confirm clean air and start baseline recording? (yes/no): ").strip().lower() not in {"yes", "y"}:
            print("Cancelled; no analyte recording or learning performed.")
            return None
        if not getattr(self.enose_sensor, "client_session_id", None):
            self.enose_sensor.client_session_id = uuid.uuid4().hex[:12]
        if self.enose_sensor.offline_mode:
            self.enose_sensor.set_simulation_smell("air")
        if not self.enose_sensor.prepare_recording():
            print("Cannot prepare clean-air recording.")
            return None

        samples, timestamps = [], []
        context = None
        metadata = None
        started = time.monotonic()
        print(f"Recording clean air for {_BASELINE_SECONDS:g}s; Ctrl+C cancels the cycle.")
        while time.monotonic() - started < _BASELINE_SECONDS:
            sample = self.enose_sensor._read_fresh_baseline_measurement()
            received = time.monotonic()
            if timestamps and received - timestamps[-1] > _BASELINE_MAX_GAP_SECONDS:
                raise ValueError("Clean-air measurements stopped for more than 5s; check acquisition and retry")
            if sample is not None:
                current_metadata = copy.deepcopy(self.enose_sensor.get_acquisition_metadata())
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
                    if (not math.isfinite(limit) or limit <= 0
                            or not math.isfinite(float(age)) or float(age) < 0 or float(age) > limit):
                        raise ValueError("Clean-air acquisition is stale; resume fresh measurements before retrying")
                current_context = self._acquisition_context(current_metadata)
                if context is not None and current_context != context:
                    raise ValueError("Acquisition identity/configuration/session changed during clean-air capture; restart the cycle")
                context = current_context
                metadata = current_metadata
                samples.append(dict(sample))
                timestamps.append(received)
            time.sleep(0.2)

        if len(samples) < _BASELINE_MIN_SAMPLES or timestamps[-1] - timestamps[0] < _BASELINE_SECONDS * 0.5:
            raise ValueError("Clean-air capture needs at least 10 fresh readings spanning half of the 60s capture; retry acquisition")
        if time.monotonic() - timestamps[-1] > _BASELINE_MAX_GAP_SECONDS:
            raise ValueError("Clean-air acquisition stopped before capture ended; retry acquisition")
        frame = pd.DataFrame(samples)
        # A monotonic acquisition clock measures slope; batch CSV save-time is not used.
        frame["_timestamp"] = pd.to_datetime([value - timestamps[0] for value in timestamps], unit="s")
        summarize_online_capture(frame, max_windows=1)
        slope = relative_slope_score(frame)
        if not math.isfinite(slope) or slope > _BASELINE_MAX_RELATIVE_SLOPE:
            raise ValueError("Clean-air response is still changing; allow recovery/stabilization and restart the cycle")
        if self._acquisition_context() != context:
            raise ValueError("Acquisition changed before baseline registration; restart the cycle")
        result, error = self.server_api.set_baseline(
            samples, ema=False, acquisition=metadata, session_id=context[2],
        )
        if error or not isinstance(result, dict) or result.get("applied") is not True:
            message = result.get("message", "baseline not applied") if isinstance(result, dict) else "invalid server response"
            print(f"Clean-air baseline was not applied: {error or message}")
            print("No analyte recording or learning performed. Check the active model and retry the cycle.")
            return None
        self.save_local_data(samples, "air")
        print(f"Clean-air baseline applied: {len(samples)} readings; session={context[2]}.")
        return context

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

    def identify_current_smell(self) -> bool:
        """Single sensor read → classify."""
        mode = "SIMULATED" if self.enose_sensor.offline_mode else "HARDWARE"
        print("\n" + "=" * 60)
        print(f"SMELL IDENTIFICATION ({mode})")
        print("=" * 60)
        try:
            if self.enose_sensor.offline_mode:
                smell_name = input("Simulation smell (default 'air'): ").strip() or "air"
                self.enose_sensor.set_simulation_smell(smell_name)

            reading = self.enose_sensor.read_single_measurement()
            if not reading:
                print("Failed to read sensor data")
                return False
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

            print(f"\nPredicted: {result.get('predicted_smell', '?')}")
            print(f"Confidence: {result.get('confidence', 0):.3f}")
            probs = result.get("probabilities", {})
            if probs:
                print("\nProbabilities:")
                for smell, prob in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
                    bar = "█" * int(prob * 20)
                    print(f"  {smell:<15} {prob:.3f} {bar}")
            return True
        except Exception as e:
            print(f"Identification error: {e}")
            return False

    def test_manual_22_feature_input(self) -> None:
        """Manual comma-separated entry → classify. 'generate' makes a sample."""
        print("\n" + "=" * 60)
        print("MANUAL SENSOR INPUT")
        print("=" * 60)
        print("Format: R1,...,R17 (17 values) OR R1,...,R17,T,H,CO2,H2S,CH2O (22 values)")
        print("Commands: 'generate' (synth sample), 'back' (exit)")
        print("-" * 60)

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

                result, err = self.server_api.test_console_input(
                    user_input, resistance_unit=getattr(self.enose_sensor, "resistance_unit", None))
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
        print("\n" + "=" * 60)
        print("CSV LEARNING")
        print("=" * 60)
        try:
            csv_path = input("CSV file path: ").strip()
            if not csv_path or not os.path.exists(csv_path):
                print(f"File not found: {csv_path}")
                return False

            target = input("Target column (default 'Gas name'): ").strip() or "Gas name"
            plateau = input(
                "Extract stable plateaus from timestamped recording? (y/n, default y): "
            ).lower().strip() != "n"
            training_profile = "plateau" if plateau else "raw"
            backend_default = "balanced_rf"
            classifier_backend = input(
                f"Classifier (two_stage/balanced_rf/xgboost, default {backend_default}): "
            ).strip().lower() or backend_default
            baseline_mode = "logratio" if classifier_backend == "two_stage" else (
                input("Baseline mode (none/delta/ratio/logratio, default logratio): ").strip().lower()
                or "logratio"
            )
            snv = False
            if classifier_backend != "two_stage":
                snv = input("Apply SNV normalization? (y/n, default n): ").lower().strip() == "y"
            use_aug = input("Use augmentation? (y/n, default n): ").lower().strip() == "y"
            if classifier_backend == "two_stage":
                use_aug = False
            n_aug = 5 if use_aug else 0
            if use_aug:
                try:
                    n_aug_in = input("Augmentations (default 5): ").strip()
                    if n_aug_in:
                        n_aug = int(n_aug_in)
                except ValueError:
                    n_aug = 5
            lowercase = input("Lowercase labels? (y/n, default y): ").lower().strip() != "n"
            merge_history = input(
                "Merge with historical data? (y/n, default y; n replaces model): "
            ).lower().strip() != "n"
            stage_candidate = input(
                "Train a candidate without replacing active model/history? (y/n, default y): "
            ).lower().strip() != "n"

            result, err = self.server_api.learn_from_csv(
                csv_path,
                target,
                use_aug,
                n_aug,
                lowercase,
                merge_history,
                training_profile,
                classifier_backend,
                baseline_mode,
                snv,
                resistance_unit=getattr(self.enose_sensor, "resistance_unit", "ohm"),
                stage_candidate=stage_candidate,
            )
            if err:
                print(f"CSV learning failed: {err}")
                return False
            self.display_learning_feedback(result)
            return True
        except Exception as e:
            print(f"CSV learning error: {e}")
            return False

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

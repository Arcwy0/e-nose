"""Operator-selected training, deployment and offline diagnostic controls.

These controls never open sensor ports or change heaters. Offline diagnostics
call the server with its saved training reference, not a live air baseline.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from io import StringIO
from pathlib import Path

from enose.config import ENVIRONMENTAL_SENSORS, RESISTANCE_SENSORS
from enose.utils.acquisition import normalize_resistance_unit
from enose.utils.csv_io import parse_uploaded_enose_csv


def _confirm(prompt: str, default: bool = False) -> bool:
    answer = input(prompt).strip().lower()
    if not answer:
        return default
    if answer not in {"y", "yes", "n", "no"}:
        raise ValueError("Answer yes or no")
    return answer in {"y", "yes"}


def _choice(prompt: str, choices, default: str) -> str:
    value = input(prompt).strip().lower() or default
    if value not in choices:
        raise ValueError(f"Expected one of {', '.join(choices)}")
    return value


def _number(prompt: str, default, *, minimum=0, maximum=None, integer=False):
    text = input(prompt).strip()
    value = int(text) if integer and text else float(text) if text else default
    if not math.isfinite(value) or value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"Value outside allowed range: {value}")
    return value


def _show(result, error) -> bool:
    if error:
        print(f"Failed: {error}")
        return False
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return True


def _read_csv_text(path) -> str:
    # Preserve field spelling and line endings, including quoted multiline data.
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return handle.read()


class ClientControls:
    def __init__(self, api, sensor=None):
        self.api = api
        self.sensor = sensor

    def csv_training(self) -> bool:
        """Preview one immutable request, then explicitly authorize its fit."""
        print("\nCSV TRAINING — preview does not modify the model or history")
        try:
            path = Path(input("CSV file path: ").strip())
            content = _read_csv_text(path)
            target = input("Verified label column (default smell_label): ").strip() or "smell_label"
            profile = _choice("Training profile (plateau/raw, default plateau): ",
                              ("plateau", "raw"), "plateau")
            backend = _choice("Classifier (balanced_rf/two_stage/xgboost, default balanced_rf): ",
                              ("balanced_rf", "two_stage", "xgboost"), "balanced_rf")
            mode = "logratio" if backend == "two_stage" else _choice(
                "Baseline mode (none/delta/ratio/logratio, default logratio): ",
                ("none", "delta", "ratio", "logratio"), "logratio")
            snv = backend != "two_stage" and _confirm("Apply SNV? (y/n, default n): ")
            augmentation = backend != "two_stage" and _confirm("Use augmentation? (y/n, default n): ")
            count = _number("Augmentations (default 5): ", 5, integer=True, maximum=100) if augmentation else 0
            lowercase = _confirm("Lowercase labels? (y/n, default y): ", True)
            merge = _confirm("Merge historical data? (y/n, default y): ", True)
            stage = _confirm("Stage candidate, preserving active model/history? (y/n, default y): ", True)
            unit = _choice("Supplier CSV output unit (ohm/kohm/mohm, default ohm): ",
                           ("ohm", "kohm", "mohm"), "ohm")
            print("Canonical R columns must already contain resistance_unit; this option does not rescale them.")
            payload = {
                "csv_data": content, "target_column": target, "training_profile": profile,
                "classifier_backend": backend, "baseline_mode": mode, "snv": snv,
                "use_augmentation": augmentation, "n_augmentations": count, "noise_std": 0.0015,
                "lowercase_labels": lowercase, "merge_history": merge,
                "stage_candidate": stage, "resistance_unit": unit,
                "recording_date": input("Recording date YYYY-MM-DD (blank = unknown): ").strip() or None,
                "session_id": input("Session ID override (blank = source/default): ").strip() or None,
                "recording_id": input("Recording ID override (blank = source/default): ").strip() or None,
                "annotations": [],
            }
            print("Optional verified labels: start_row,end_row,label; zero-based, end exclusive. Blank finishes.")
            while True:
                annotation = input("Annotation: ").strip()
                if not annotation:
                    break
                fields = next(csv.reader([annotation]))
                if len(fields) != 3:
                    raise ValueError("Annotation requires start_row,end_row,label")
                start, end, label = int(fields[0]), int(fields[1]), fields[2].strip()
                if start < 0 or end <= start or not label:
                    raise ValueError("Invalid annotation range or empty label")
                payload["annotations"].append({"start_row": start, "end_row": end, "label": label})
            if profile == "plateau":
                payload["plateau_options"] = {
                    "window_seconds": _number("Window seconds (default 60): ", 60, minimum=1, maximum=86400),
                    "stride_seconds": _number("Stride seconds (default 60): ", 60, minimum=1, maximum=86400),
                    "baseline_tail_seconds": _number("Air tail seconds (default 600): ", 600, minimum=1, maximum=86400),
                    "plateau_fraction": _number("Analyte tail fraction (default .25): ", .25, minimum=1e-9, maximum=1),
                    "tail_margin_seconds": _number("Tail margin seconds (default 30): ", 30, maximum=86400),
                    "max_relative_slope": _number("Maximum relative slope per second (default .002): ", .002, maximum=1),
                }
            preview, error = self.api.preview_csv(payload)
            if error:
                print(f"Preview failed: {error}")
                return False
            if isinstance(preview, dict):
                # Traces are useful in the browser, but thousands of plot points
                # obscure the extraction counts and warnings in a terminal.
                summary = {key: value for key, value in preview.items() if key != "plot"}
                _show(summary, None)
            if not isinstance(preview, dict) or not preview.get("training_ready"):
                print("Preview is not training-ready; no fit requested.")
                return False
            action = "stage a candidate" if stage else "REPLACE ACTIVE MODEL AND HISTORY"
            if not _confirm(f"Fit this exact preview and {action}? (yes/no, default no): "):
                print("Cancelled; model and history unchanged.")
                return False
            return _show(*self.api.train_csv_payload(payload))
        except (OSError, ValueError, EOFError) as error:
            print(f"CSV training cancelled: {error}")
            return False

    def diagnostics(self):
        """Read-only server, model, buffer and drift reports."""
        session = getattr(self.sensor, "client_session_id", None)
        for name, request in (("Connection", self.api.test_connection), ("Health", self.api.get_health),
                              ("Model", self.api.get_model_info),
                              ("Live buffer", lambda: self.api.live_stats(session_id=session)),
                              ("Drift", self.api.get_drift)):
            print(f"\n{name}")
            _show(*request())

    def model_management(self):
        """Deployment changes require explicit confirmation; overrides default off."""
        print("\nMODEL MANAGEMENT: 1 list; 2 evaluate independent CSV; 3 promote; 4 rollback; Enter return")
        try:
            action = input("Choice: ").strip()
            if action == "1":
                return _show(*self.api.list_candidates())
            if action not in {"2", "3", "4"}:
                return False
            identifier = input("Candidate ID: " if action != "4" else "Rollback snapshot ID: ").strip()
            if len(identifier) != 32 or any(c not in "0123456789abcdef" for c in identifier):
                raise ValueError("Expected a 32-character lowercase hexadecimal ID")
            if action == "2":
                path = Path(input("Independent evaluation CSV path: ").strip())
                text = _read_csv_text(path)
                target = input("Label column (default smell_label): ").strip() or "smell_label"
                unit = _choice("Unit (ohm/kohm/mohm, default ohm): ", ("ohm", "kohm", "mohm"), "ohm")
                if not _confirm("Verified these exposures/sessions are absent from BOTH training histories? (yes/no): "):
                    return False
                return _show(*self.api.evaluate_candidate(identifier, text, target, unit, independent_confirmed=True))
            if action == "3":
                unevaluated = _confirm("Override missing independent evaluation? (y/n, default n): ")
                regression = _confirm("Override independently measured regression? (y/n, default n): ")
                if not _confirm("Replace active model AND history? New air baseline will be required. (yes/no): "):
                    return False
                return _show(*self.api.promote_candidate(identifier, allow_unevaluated=unevaluated,
                                                        allow_regression=regression))
            if not _confirm("Restore BOTH model and history? New air baseline will be required. (yes/no): "):
                return False
            return _show(*self.api.rollback_model(identifier))
        except (OSError, ValueError, EOFError) as error:
            print(f"Model management cancelled: {error}")
            return False

    def offline_csv_predictions(self) -> bool:
        """Predict every source row without training or silently dropping errors."""
        print("\nOFFLINE CSV DIAGNOSTICS — saved training reference, not live classification")
        try:
            path = Path(input("CSV file path: ").strip())
            target = input("Optional truth column (default smell_label): ").strip() or "smell_label"
            unit = _choice("Explicit unit for unannotated rows / supplier output (ohm/kohm/mohm): ",
                           ("ohm", "kohm", "mohm"), "")
            date = input("Recording date YYYY-MM-DD for supplier time-only CSV (optional): ").strip() or None
            output = Path(input("NEW prediction CSV path (must not exist): ").strip())
            return self.predict_csv(path, output, target_column=target, resistance_unit=unit, recording_date=date)
        except (OSError, ValueError, EOFError) as error:
            print(f"Offline predictions cancelled: {error}")
            return False

    def predict_csv(self, path, output_path, *, target_column="smell_label",
                    resistance_unit, recording_date=None) -> bool:
        """Explicit units and exclusive output creation protect recorded data."""
        output = Path(output_path)
        if output.exists():
            raise ValueError("Output exists; refusing to overwrite it")
        if normalize_resistance_unit(resistance_unit) is None:
            raise ValueError("Provide verified resistance_unit=ohm, kohm, or mohm")
        text = _read_csv_text(path)
        reader = csv.reader(StringIO(text))
        header = next(reader, None)
        if header is None:
            raise ValueError("CSV is empty")
        records = list(reader)
        source = [dict(zip(header, record)) for record in records]
        # pandas skips whitespace-only lines, while DictReader retains them.
        # Normalize once and keep an explicit original-record map so dropped
        # blanks and supplier faults cannot shift measurements onto other labels.
        parsed_positions = []
        variable_width = header[:18] == ["Timestamp", *RESISTANCE_SENSORS] and any(
            not name.strip() for name in header)
        normalized = StringIO()
        normalized_writer = csv.writer(normalized)
        normalized_writer.writerow(header)
        for index, record in enumerate(records):
            if not any(field.strip() for field in record):
                continue
            if not variable_width and len(record) != len(header):
                continue
            parsed_positions.append(index)
            normalized_writer.writerow(record)
        parse_error = None
        try:
            frame, report = parse_uploaded_enose_csv(normalized.getvalue(), label_column=target_column,
                                                   pcb_resistance_unit=resistance_unit,
                                                   recording_date=recording_date)
        except (ValueError, TypeError) as error:
            # A fully invalid supplier export still has one explicit error per
            # source row; no measurements are guessed or sent to the server.
            frame = None
            parse_error = str(error)
            report = {"parser": "failed", "dropped_rows": len(source)}
        # Recovery parser positions refer to the normalized input, not the
        # original file; compose both mappings rather than using ordinal joins.
        mapped = {} if frame is None else {
            parsed_positions[int(row.get("_source_row", index)) if report.get("parser") != "standard" else index]: row
            for index, (_, row) in enumerate(frame.iterrows())
        }
        fields = ["source_row", "truth", "predicted_smell", "confidence", "correct", "error", "all_probabilities"]
        counts = Counter()
        confusion = Counter()
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for index, original in enumerate(source):
                truth = original.get(target_column, "")
                record = {"source_row": index, "truth": truth}
                try:
                    row = mapped.get(index)
                    if row is None:
                        raise ValueError(parse_error or "Source row rejected by parser (invalid resistance/heater fault); not predicted")
                    declared = row.get("resistance_unit", resistance_unit)
                    declared = normalize_resistance_unit(declared)
                    if declared is None:
                        raise ValueError("Unverified resistance unit")
                    values = [float(row[name]) for name in RESISTANCE_SENSORS]
                    if not all(math.isfinite(value) and value > 0 for value in values):
                        raise ValueError("R1-R17 must be finite positive resistance values")
                    present = [name in row for name in ENVIRONMENTAL_SENSORS]
                    if any(present) and not all(present):
                        raise ValueError("Partial environmental columns; provide all five or none")
                    if all(present):
                        values.extend(float(row[name]) for name in ENVIRONMENTAL_SENSORS)
                        if not all(math.isfinite(value) for value in values):
                            raise ValueError("Non-finite environmental value")
                    result, error = self.api.test_console_input(
                        ",".join(map(str, values)), resistance_unit=declared, baseline_reference="training")
                    if error:
                        raise ValueError(error)
                    if not isinstance(result, dict) or not result.get("predicted_smell"):
                        raise ValueError("Malformed prediction response")
                    prediction = str(result["predicted_smell"])
                    record.update(predicted_smell=prediction, confidence=result.get("confidence", ""),
                                  all_probabilities=json.dumps(result.get("all_probabilities", {})))
                    counts["predicted"] += 1
                    if truth and str(truth).strip():
                        actual = str(truth).strip().lower()
                        correct = actual == prediction.strip().lower()
                        record["correct"] = correct
                        counts["right" if correct else "wrong"] += 1
                        confusion[(actual, prediction)] += 1
                except (ValueError, TypeError, KeyError) as error:
                    record["error"] = str(error)
                    counts["errors"] += 1
                writer.writerow(record)
                handle.flush()
        print(f"Saved {len(source)} source rows to {output}; {dict(counts)}")
        print(f"Parser: {report.get('parser')}; rejected source rows retained as explicit output errors: {len(source) - len(mapped)}")
        total = counts["right"] + counts["wrong"]
        if total:
            print(f"Accuracy on {total} labelled successful predictions: {counts['right'] / total:.1%}; errors excluded, reported separately.")
            for (truth, prediction), count in sorted(confusion.items()):
                print(f"  {truth} -> {prediction}: {count}")
            print("Training-data accuracy is not independent validation.")
        return True

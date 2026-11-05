"""Human-readable predictions and exclusive-create CSV export; no inference."""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path


class PredictionOutput:
    fields = ("timestamp", "session_id", "frame_index", "mode", "predicted", "candidate_smell",
              "confidence", "stable", "provisional", "decision_confirmed", "error",
              "measurement_latency_seconds", "network_latency_ms", "network_samples_skipped", "probabilities")

    def __init__(self, path=None):
        self.handle = self.writer = None
        if path:
            output = Path(path)
            output.parent.mkdir(parents=True, exist_ok=True)
            self.handle = output.open("x", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.handle, fieldnames=self.fields)
            self.writer.writeheader()

    def complete(self, entry):
        if not entry.get("predicted") and not entry.get("prediction_error"):
            return
        timestamp = datetime.datetime.fromtimestamp(entry["t"]).isoformat(timespec="milliseconds")
        status = "error" if entry.get("prediction_error") else (
            "provisional" if entry.get("provisional") else "prediction")
        confidence = entry.get("confidence")
        print(f"[{timestamp}] {entry.get('prediction_mode', 'row')} {status}: "
              f"{entry.get('prediction_error') or entry.get('predicted')}"
              + (f" confidence={confidence:.3f}" if confidence is not None else "")
              + f" stable={entry.get('stable', 'n/a')} provisional={entry.get('provisional', 'n/a')}"
              + f" confirmed={entry.get('decision_confirmed', 'n/a')}"
              + f" network_ms={entry.get('network_latency_ms', 0):.1f}"
              + f" skipped={entry.get('network_samples_skipped', 0)}"
              + f" probabilities={json.dumps(entry.get('probabilities', {}), sort_keys=True)}", flush=True)
        if self.writer:
            row = {field: entry.get(field, "") for field in self.fields}
            row.update(timestamp=timestamp, frame_index=(entry.get("acquisition") or {}).get("frame_index", ""),
                       mode=entry.get("prediction_mode", "row"), error=entry.get("prediction_error", ""),
                       probabilities=json.dumps(entry.get("probabilities", {}), allow_nan=False))
            self.writer.writerow(row)
            self.handle.flush()

    def close(self):
        if self.handle:
            self.handle.close()

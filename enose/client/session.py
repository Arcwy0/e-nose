"""Session recorder — saves a live sensor run to an .npz file for replay.

Design goals:
    * Zero coupling with the server. The recorder is an ``on_sample`` callback
      for :class:`LivePublisher`; any other callback chain can tee into the
      same data the server / plot sees.
    * Live acquisition persists rows to a separate journal. This class assembles
      the compatible NPZ at export time, including completed predictions.
    * One npz per session with stable keys so ``scripts/replay.py`` can load
      sessions from any future client build without a schema migration:

        timestamps   (N,)   float64 — host acquisition seconds since epoch
        client_t     (N,)   float64 — client-clock seconds (may be NaN)
        samples      (N, 22) float32 — canonical values, not raw ADC; units in metadata
        sensor_names object       — the column ordering as a 1-D array of strings
        predictions  (N,)   str   — predicted label (empty when classify=False)
        confidences  (N,)   float — max probability (NaN when unknown)
        labels       (N,)   str   — ground-truth label passed by the user
        session_id   scalar str
        session_label scalar str
        created_at   scalar str — ISO-8601
        acquisition_json (N,) str — optional device diagnostics, JSON (no pickle)

Loader is in ``scripts/replay.py``.
"""

from __future__ import annotations

import datetime
import copy
import errno
import json
import math
import os
import shutil
import tempfile
import threading
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from enose.config import ALL_SENSORS


def npz_output_path(path) -> Path:
    """Match NumPy's automatic suffix for callers that supply a run name."""
    name = os.fspath(path)
    return Path(name if name.endswith('.npz') else name + '.npz')


class SessionRecorder:
    """Append-only in-memory recorder.

    Plug submit into ``on_sample`` and complete into ``on_complete``. Local
    recording never waits for HTTP; completed predictions enrich matching rows.
    """

    def __init__(
        self,
        path: str,
        session_id: Optional[str] = None,
        session_label: Optional[str] = None,
    ) -> None:
        self.path = path
        self.session_id = session_id or ""
        self.session_label = session_label or ""
        self._rows: List[Dict] = []
        self._lock = threading.Lock()
        self._created_at = datetime.datetime.now().isoformat(timespec="seconds")

    # ── writer ────────────────────────────────────────────────────────────
    def submit(self, entry: Dict) -> None:
        """Callback plugged into the publisher — stashes one frame."""
        with self._lock:
            self._rows.append(copy.deepcopy(entry))

    def complete(self, entry: Dict) -> None:
        """Enrich an existing locally recorded frame; never drop unsent frames."""
        with self._lock:
            for row in reversed(self._rows):
                if row.get("t") == entry.get("t") and row.get("session_id") == entry.get("session_id"):
                    row.update(copy.deepcopy(entry))
                    break

    def __len__(self) -> int:
        with self._lock:
            return len(self._rows)

    def pairing_times(self) -> list[tuple[int, int, float | None]]:
        """NPZ row order: wall/read time and optional estimated PCB receipt age."""
        with self._lock:
            result = []
            for row in self._rows:
                acquisition = row.get("acquisition") or {}
                age = acquisition.get("sample_age_seconds") if acquisition.get("backend") == "pcb" else None
                if not isinstance(age, (int, float)) or not math.isfinite(age) or age < 0:
                    age = None
                result.append((round(row["t"] * 1e9), round(row["acquired_monotonic"] * 1e9), age))
            return result

    # ── flush ─────────────────────────────────────────────────────────────
    def save(self, path: Optional[str] = None, *, exclusive: bool = True) -> str:
        """Serialize to .npz. Returns the resolved path.

        Intentionally tolerant of missing fields — an ``entry`` with no
        ``predicted`` (because the run wasn't classifying) lands as an
        empty-string row; downstream ``replay.py`` treats that as "not
        classified yet, please classify now".
        """
        # The legacy keyword remains accepted; all exports now refuse overwrites.
        out = str(npz_output_path(path or self.path))
        out_dir = os.path.dirname(out)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        with self._lock:
            rows = list(self._rows)
        n = len(rows)
        if n == 0:
            print(f"[session] nothing to save — empty recorder for {out}")
            return out

        timestamps = np.array([float(r.get("t", np.nan)) for r in rows], dtype=np.float64)
        client_t = np.array(
            [float(r.get("client_t", r.get("t", np.nan))) for r in rows],
            dtype=np.float64,
        )
        samples = np.zeros((n, len(ALL_SENSORS)), dtype=np.float32)
        for i, r in enumerate(rows):
            s = r.get("sample", {}) or {}
            for j, name in enumerate(ALL_SENSORS):
                v = s.get(name)
                samples[i, j] = float(v) if v is not None else np.nan
        predictions = np.array([str(r.get("predicted") or "") for r in rows])
        confidences = np.array(
            [float(r["confidence"]) if r.get("confidence") is not None else np.nan for r in rows],
            dtype=np.float32,
        )
        labels = np.array([str(r.get("label") or "") for r in rows])
        # Unicode JSON keeps device diagnostics out of the feature matrix and
        # remains readable with allow_pickle=False (including older loaders).
        acquisition_json = np.array([
            json.dumps(r.get("acquisition") or {}, allow_nan=False, sort_keys=True)
            for r in rows
        ], dtype=str)

        arrays = dict(
            timestamps=timestamps,
            client_t=client_t,
            samples=samples,
            sensor_names=np.array(list(ALL_SENSORS)),
            predictions=predictions,
            confidences=confidences,
            labels=labels,
            acquisition_json=acquisition_json,
            network_latency_ms=np.array([r.get("network_latency_ms", np.nan) for r in rows], dtype=np.float64),
            candidate_predictions=np.array([str(r.get("candidate_smell") or "") for r in rows]),
            decision_confirmed=np.array([bool(r.get("decision_confirmed", False)) for r in rows]),
            prediction_mode=np.array([str(r.get("prediction_mode") or "") for r in rows]),
            prediction_errors=np.array([str(r.get("prediction_error") or "") for r in rows]),
            provisional=np.array([bool(r.get("provisional", False)) for r in rows]),
            measurement_latency_seconds=np.array([r.get("measurement_latency_seconds", np.nan) for r in rows], dtype=np.float64),
            session_id=np.array(self.session_id),
            session_label=np.array(self.session_label),
            created_at=np.array(self._created_at),
        )
        # A failed export must never replace a previous run. Publish a
        # complete archive in one operation wherever the filesystem supports it.
        with tempfile.TemporaryDirectory(prefix=".enose-export-", dir=out_dir or ".") as staging:
            pending = Path(staging) / "session.npz"
            with pending.open("xb") as destination:
                np.savez(destination, **arrays)
                destination.flush()
                os.fsync(destination.fileno())
            if os.name == "nt":
                os.rename(pending, out)  # On Windows rename rejects an existing destination.
            else:
                try:
                    os.link(pending, out)
                except OSError as exc:
                    if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.ENOSYS):
                        raise
                    # FAT and some network shares cannot link. An interrupted
                    # copy may leave a partial new NPZ; the journal is retained.
                    with pending.open("rb") as source, open(out, "xb") as destination:
                        shutil.copyfileobj(source, destination)
                        destination.flush()
                        os.fsync(destination.fileno())
        print(
            f"[session] wrote {n} samples → {out} "
            f"(session_id={self.session_id or '?'}, label={self.session_label or '?'})"
        )
        return out


def tee_callbacks(*callbacks):
    """Combine several `on_sample` callbacks into one.

    Used when the live dashboard needs to feed both the plot and the session
    recorder from a single :class:`LivePublisher`.
    """
    cbs = [cb for cb in callbacks if cb is not None]

    def _tee(entry):
        for cb in cbs:
            try:
                cb(entry)
            except Exception as e:  # pragma: no cover — defensive
                print(f"[session.tee] callback failed: {e}")

    return _tee

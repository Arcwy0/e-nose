"""Append-only sensor journal. A newline commits one UTF-8 JSON record."""

from __future__ import annotations

import datetime
from contextlib import contextmanager
import json
import os
from pathlib import Path
import threading

from .session import SessionRecorder


_FORMAT = 'enose-sensor-journal-v1'
_PREDICTION_FIELDS = (
    'predicted', 'confidence', 'network_latency_ms', 'candidate_smell', 'decision_confirmed',
    'prediction_mode', 'prediction_error', 'provisional', 'measurement_latency_seconds',
)


def check_recording_output(npz: Path, *, prediction_output=None, include_reservation=True):
    """Reject names held by another recorder or an interrupted run."""
    paths = [npz, npz.with_suffix('.npz.jsonl'), npz.with_name(f'{npz.stem}-rgb')]
    if include_reservation:
        paths.append(npz.with_suffix('.npz.reserve'))
    prediction = Path(prediction_output).resolve() if prediction_output else None
    for path in paths:
        if prediction is not None and (path.resolve() == prediction or path.resolve() in prediction.parents):
            raise ValueError(f'Prediction CSV must have a separate path from the recording: {path}')
        if os.path.lexists(path):
            raise FileExistsError(f'Recording output already exists; choose a new run name: {path}')


@contextmanager
def reserve_recording_output(npz: Path):
    """Serialize startup until the run directory or durable sidecar takes ownership."""
    npz.parent.mkdir(parents=True, exist_ok=True)
    check_recording_output(npz)
    lock = npz.with_suffix('.npz.reserve')
    lock.touch(exist_ok=False)
    try:
        # Another recorder could have completed startup between the two checks.
        check_recording_output(npz, include_reservation=False)
        yield
    finally:
        lock.unlink()


class SensorJournal:
    """Keep the acquisition prefix on disk independently of HTTP and NPZ export."""

    def __init__(self, path: Path, session_id: str, session_label: str | None):
        self.path = path
        self.count = 0
        self.error: Exception | None = None
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open('xb')
        try:
            self._write({'format': _FORMAT, 'session_id': session_id, 'session_label': session_label,
                         'created_at': datetime.datetime.now().isoformat(timespec='seconds')})
        except BaseException:
            self._stream.close()
            raise

    def _write(self, record):
        if self.error is not None:
            raise OSError('Sensor journal failed') from self.error
        try:
            data = json.dumps(record, separators=(',', ':'), allow_nan=False).encode('utf-8') + b'\n'
            self._stream.write(data)
            self._stream.flush()
            os.fsync(self._stream.fileno())
        except (OSError, ValueError, TypeError) as exc:
            self.error = exc
            raise

    def submit(self, entry):
        with self._lock:
            self._write({'row': self.count, 'sample': entry})
            self.count += 1

    def complete(self, entry):
        update = {k: entry[k] for k in _PREDICTION_FIELDS if k in entry}
        if update:
            update.update(t=entry['t'], session_id=entry['session_id'])
            with self._lock:
                self._write({'update': update})

    def close(self):
        with self._lock:
            self._stream.close()


def load_journal(path: Path, npz: Path) -> tuple[SessionRecorder, bool]:
    """Read the committed prefix. A torn final record alone can be discarded."""
    with path.open('rb') as handle:
        line = handle.readline()
        if not line.endswith(b'\n'):
            raise ValueError(f'Incomplete sensor journal header in {path}')
        header = json.loads(line)
        if header.get('format') != _FORMAT:
            raise ValueError(f'Unknown sensor journal format in {path}')
        recorder = SessionRecorder(str(npz), header['session_id'], header['session_label'])
        recorder._created_at = header['created_at']
        for number, line in enumerate(handle, start=2):
            if not line.endswith(b'\n'):
                return recorder, True
            record = json.loads(line)
            if 'sample' in record and record.get('row') == len(recorder):
                recorder.submit(record['sample'])
            elif 'update' in record:
                recorder.complete(record['update'])
            else:
                raise ValueError(f'Invalid sensor journal record on line {number} in {path}')
    return recorder, False

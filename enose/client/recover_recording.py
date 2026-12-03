"""Recover an interrupted RGB run or sensor-only journal without opening devices."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from .camera_recording import FrameTime, pairing_coverage, write_pairs
from .recording_journal import load_journal


def _indexed_frames(root: Path, destination: Path) -> list[FrameTime]:
    """Use complete index lines pointing to saved JPEGs. Orphans have no clock."""
    frames = []
    index = root / 'frames.csv'
    if index.exists():
        with index.open('rb') as handle:
            lines = (line.decode('utf-8') for line in handle if line.endswith(b'\n'))
            for row in csv.DictReader(lines):
                frame_id = int(row['frame_id'])
                path = root / 'frames' / f'{frame_id:09d}.jpg'
                if row['frame_path'] != path.relative_to(root).as_posix():
                    raise ValueError(f'Unexpected path in frame index for frame {frame_id}')
                if path.is_file() and path.stat().st_size:
                    stamp = int(row['host_monotonic_ns'])
                    if frames and (stamp < frames[-1].monotonic_ns or frame_id <= frames[-1].index):
                        raise ValueError('Frame index is out of order')
                    frames.append(FrameTime(frame_id, Path(os.path.relpath(path, destination)).as_posix(), stamp))
    return frames


def recover(source: Path, destination: Path) -> dict:
    """Rebuild into a fresh directory, preserving the original interrupted run."""
    camera_run = source.is_dir()
    journal = source / 'sensors.jsonl' if camera_run else source
    recorder, torn_tail = load_journal(journal, destination / 'sensors.npz')
    if not len(recorder):
        raise ValueError('The journal contains no complete sensor rows')
    if camera_run:
        original = json.loads((source / 'manifest.json').read_text(encoding='utf-8'))
        if original['session_id'] != recorder.session_id:
            raise ValueError('Manifest and sensor journal have different session IDs')
        frames = _indexed_frames(source, destination)
    destination.mkdir(parents=True, exist_ok=False)
    recorder.save()
    report = {'schema_version': 2, 'status': 'recovered', 'session_id': recorder.session_id,
              'sensor_rows': len(recorder), 'sensor_npz': 'sensors.npz', 'sensor_npz_saved': True,
              'discarded_unterminated_journal_record': torn_tail}
    if camera_run:
        summary = write_pairs(destination / 'pairs.csv', recorder.pairing_times(), frames,
                              round(original['max_skew_ms'] * 1e6))
        report.update(summary, pairing_coverage=pairing_coverage(summary['matched'], len(recorder)),
                      source_status=original['status'], camera_frames=len(frames), pairs_csv='pairs.csv',
                      pairing_clock=original['pairing_clock'], max_skew_ms=original['max_skew_ms'],
                      camera_timestamp_source=original['camera_timestamp_source'],
                      camera_transport=original['camera_transport'])
    with (destination / 'manifest.json').open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write('\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Run RGB directory or sensor-only .jsonl journal')
    parser.add_argument('--output-dir', required=True, type=Path, help='New directory for recovered files')
    args = parser.parse_args()
    try:
        report = recover(args.source, args.output_dir)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f'Recovery failed: {exc}\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

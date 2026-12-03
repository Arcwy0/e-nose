"""V4L2 or RTSP RGB + e-nose recording, paired in the host monotonic clock domain."""

from __future__ import annotations

from bisect import bisect_left
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading
import time
from urllib.parse import urlsplit


@dataclass(frozen=True)
class CameraSource:
    transport: str
    address: str

    @classmethod
    def parse(cls, value: str) -> CameraSource:
        if "://" in value or value.lower().startswith("rtsp:"):
            try:
                # urlsplit otherwise strips certain controls before parsing.
                if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in value) or "\\" in value:
                    raise ValueError
                url = urlsplit(value)
                port = url.port
                if url.scheme != "rtsp" or not url.hostname or port == 0:
                    raise ValueError
            except ValueError:
                raise ValueError("Camera URL must be a valid rtsp://HOST[:PORT]/PATH address") from None
            # Keep credentials/tokens out of decoder diagnostics and dataset metadata.
            if url.username is not None or url.password is not None or "?" in value or "#" in value:
                raise ValueError("RTSP camera URL must not contain credentials, query parameters, or fragments")
            return cls("rtsp", url.geturl())
        if not Path(value).is_char_device():
            raise ValueError("Camera source must be a V4L2 device (e.g. /dev/video2) or an rtsp:// URL")
        return cls("v4l2", value)

    def open(self, cv2):
        if self.transport == "v4l2":
            return cv2.VideoCapture(self.address, cv2.CAP_V4L2)
        if not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG):
            raise OSError("OpenCV FFmpeg backend is unavailable; use the headless client Docker image")

        # Only the RTSP worker opens a camera in this recording-only process.
        # TCP keeps RTP and RTSP control on one outbound connection in Docker.
        key = "OPENCV_FFMPEG_CAPTURE_OPTIONS"
        previous = os.environ.get(key)
        os.environ[key] = "rtsp_transport;tcp"
        try:
            return cv2.VideoCapture(self.address, cv2.CAP_FFMPEG,
                                    [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
                                     cv2.CAP_PROP_READ_TIMEOUT_MSEC, 1500])
        finally:
            if previous is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = previous


@dataclass(frozen=True)
class FrameTime:
    index: int
    path: str
    monotonic_ns: int


def recording_paths(path: str) -> tuple[Path, Path]:
    from .recording_journal import check_recording_output

    npz = Path(path)
    if npz.suffix != ".npz":
        raise ValueError("Camera recording requires --record-session with a .npz filename")
    rgb = npz.with_name(f"{npz.stem}-rgb")
    try:
        check_recording_output(npz)
    except FileExistsError as exc:
        raise ValueError(str(exc)) from exc
    return npz, rgb


def write_pairs(path: Path, sensor_times, frames: list[FrameTime], max_skew_ns: int) -> dict:
    """Keep one row per NPZ row. Deterministically break nearest-frame ties earlier."""
    frame_times = [frame.monotonic_ns for frame in frames]
    matched = 0
    max_abs_delta = 0
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sensor_row", "sensor_read_wall_ns", "sensor_read_monotonic_ns",
                         "sensor_match_monotonic_ns", "sensor_timestamp_source", "frame_id",
                         "frame_path", "frame_monotonic_ns", "delta_ms", "status"])
        for row, (wall, poll, age) in enumerate(sensor_times):
            clock = poll - round(age * 1e9) if age is not None else poll
            source = "host_pcb_receipt_estimate" if age is not None else "host_sensor_read_return"
            pos = bisect_left(frame_times, clock)
            candidates = [index for index in (pos - 1, pos) if 0 <= index < len(frames)]
            best = min(candidates, key=lambda i: (abs(frame_times[i] - clock), i), default=None)
            if best is not None and abs(delta := frame_times[best] - clock) <= max_skew_ns:
                frame = frames[best]
                writer.writerow([row, wall, poll, clock, source, frame.index, frame.path,
                                 frame.monotonic_ns, delta / 1e6, "matched"])
                matched += 1
                max_abs_delta = max(max_abs_delta, abs(delta))
            else:
                writer.writerow([row, wall, poll, clock, source, "", "", "", "", "unmatched"])
    return {"matched": matched, "unmatched": len(sensor_times) - matched,
            "max_abs_matched_delta_ms": max_abs_delta / 1e6 if matched else None}


def pairing_coverage(matched: int | None, sensor_rows: int) -> dict:
    if matched is None or sensor_rows == 0:
        return {"status": "unavailable", "fraction": None}
    status = "full" if matched == sensor_rows else "partial" if matched else "none"
    return {"status": status, "fraction": matched / sensor_rows}


class RGBWriter:
    """Camera I/O and JPEG writes run off the sensor thread; no image queue grows in RAM."""

    def __init__(self, root: Path, source: CameraSource):
        self.root = root
        self.source = source
        self.frames: list[FrameTime] = []
        self.error: str | None = None
        self.stop_requested = threading.Event()
        self.first_frame = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._capture, daemon=True, name="enose-rgb")

    def _capture(self) -> None:
        cap = None
        try:
            import cv2

            cap = self.source.open(cv2)
            if not cap.isOpened():
                if self.source.transport == "rtsp":
                    raise OSError("Cannot open RTSP video; check the camera URL and TCP connectivity from the client")
                raise OSError(f"Cannot open {self.source.address} as a V4L2 image device")
            if self.source.transport == "v4l2":
                # Best effort: discard camera backlog where the driver permits.
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            with (self.root / "frames.csv").open("x", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["frame_id", "frame_path", "host_wall_ns", "host_monotonic_ns",
                                 "width_px", "height_px"])
                handle.flush()
                while not self.stop_requested.is_set():
                    ok, image = cap.read()
                    monotonic_ns, wall_ns = time.monotonic_ns(), time.time_ns()
                    if self.stop_requested.is_set():
                        break
                    if not ok or image is None or image.ndim != 3 or image.shape[2] != 3:
                        raise OSError(f"{self.source.transport.upper()} camera stopped or returned no decoded color frame")
                    encoded, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    if not encoded:
                        raise OSError("Could not encode a camera frame as JPEG")
                    if self.stop_requested.is_set():
                        break
                    index = len(self.frames)
                    relative = f"frames/{index:09d}.jpg"
                    with (self.root / relative).open("xb") as output:
                        output.write(jpeg.tobytes())
                    writer.writerow([index, relative, wall_ns, monotonic_ns, image.shape[1], image.shape[0]])
                    handle.flush()
                    self.frames.append(FrameTime(index, relative, monotonic_ns))
                    self.first_frame.set()
        except Exception as error:
            self.error = str(error)
        finally:
            try:
                if cap is not None:
                    cap.release()
            except Exception as error:
                self.error = self.error or f"Camera release failed: {error}"
            finally:
                self.done.set()


def prepare_rgb_recording(sensor, *, rate_hz: float, record_path: str, source: CameraSource,
                          max_skew_ms: float, session_label: str | None):
    """Reserve outputs and return capture/finalize callbacks; no hardware I/O here."""
    from .live import LivePublisher
    from .recording_journal import SensorJournal, load_journal, reserve_recording_output

    npz, root = recording_paths(record_path)
    with reserve_recording_output(npz):
        root.mkdir()
    (root / "frames").mkdir()
    camera = RGBWriter(root, source)
    last_sensor_at = 0
    inputs_stopped = threading.Event()

    def record_sensor(entry):
        nonlocal last_sensor_at
        if not inputs_stopped.is_set():
            journal.submit(entry)
            last_sensor_at = time.monotonic_ns()

    publisher = LivePublisher(sensor, rate_hz=rate_hz, on_sample=record_sensor,
                              session_label=session_label)
    journal = SensorJournal(root / "sensors.jsonl", publisher.session_id, session_label)
    manifest = {
        "schema_version": 2, "sensor_journal": journal.path.name, "session_id": publisher.session_id, "status": "recording",
        "camera_transport": source.transport, "camera_timestamp_source": "host_video_read_return",
        "pairing_clock": "host_monotonic", "max_skew_ms": max_skew_ms,
        "sensor_npz": f"../{npz.name}", "frames_csv": "frames.csv",
    }
    if source.transport == "rtsp":
        manifest.update({"camera_rtsp_url": source.address, "rtsp_lower_transport": "tcp"})
    else:
        manifest["camera_device"] = source.address
    target = root / "manifest.json"
    try:
        with target.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
    except BaseException:
        journal.close()
        raise
    error = "Capture did not start; check the preceding client diagnostics"

    def capture():
        nonlocal error, last_sensor_at
        error = None
        try:
            camera.thread.start()
            deadline = time.monotonic() + 8.0
            while not camera.first_frame.wait(0.05):
                if camera.done.is_set() or time.monotonic() >= deadline:
                    raise OSError(camera.error or "No RGB frame within the camera startup deadline")
            if camera.error:
                raise OSError(camera.error)
            last_sensor_at = time.monotonic_ns()
            publisher.start()
            print(f"[rgb] Recording sensors + RGB locally → {npz} and {root}. Ctrl+C stops.")
            while publisher.running:
                if camera.done.wait(0.1):
                    raise OSError(camera.error or "Camera capture stopped unexpectedly")
                if journal.error is not None:
                    raise OSError(f"Sensor journal write failed: {journal.error}")
                now = time.monotonic_ns()
                if now - camera.frames[-1].monotonic_ns > 8_000_000_000:
                    raise OSError("No RGB frames saved for 8 seconds; check the camera and output disk")
                if now - last_sensor_at > 8_000_000_000:
                    raise OSError("No e-nose readings saved for 8 seconds; check the board and serial port")
            raise OSError("Sensor recording worker stopped unexpectedly")
        except Exception as exc:
            error = str(exc)
            raise
        finally:
            camera.stop_requested.set()
            inputs_stopped.set()
            publisher.request_stop()

    def finalize():
        # The caller executes this only after sensor_lifecycle has attempted
        # heater shutdown/disconnect. Slow storage must not preempt that path.
        nonlocal error
        capture_already_failed = error is not None
        publisher.stop()
        if camera.thread.ident is not None:
            camera.thread.join(timeout=2.0)
        if camera.thread.is_alive():
            error = error or "Camera did not stop within the cleanup deadline"
        error = error or camera.error
        sensor_rows = journal.count
        try:
            journal.close()
            if journal.error is not None:
                error = error or f"Sensor journal write failed: {journal.error}"
            sensor_log, torn_tail = load_journal(journal.path, npz)
            sensor_rows = len(sensor_log)
            if torn_tail:
                error = error or "Incomplete final sensor journal record"
            if sensor_rows:
                sensor_log.save(exclusive=True)
                manifest["sensor_npz_saved"] = True
                if not camera.thread.is_alive():
                    times = sensor_log.pairing_times()
                    manifest.update(write_pairs(root / "pairs.csv", times, camera.frames,
                                                round(max_skew_ms * 1e6)))
                    manifest["pairs_csv"] = "pairs.csv"
        except (OSError, ValueError) as exc:
            error = error or str(exc)
        manifest.setdefault("sensor_npz_saved", False)
        if not sensor_rows or not camera.frames:
            error = error or "One or both recording streams are empty"
        coverage = pairing_coverage(manifest.get("matched"), sensor_rows)
        manifest.update({"status": "incomplete" if error else "complete", "error": error,
                         "sensor_rows": sensor_rows, "camera_frames": len(camera.frames),
                         "pairing_coverage": coverage})
        pending = root / "manifest.final.json"
        with pending.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)
            handle.write("\n")
        pending.replace(target)
        print(f"[rgb] {manifest['status']}: pairing {coverage['status']}, "
              f"{manifest.get('matched', 'unknown')}/{sensor_rows} sensor rows matched; {target}")
        if error:
            print(f"[rgb] {error}")
            if not capture_already_failed:
                raise OSError(error)

    return capture, finalize

"""Live sensor streaming — matplotlib window + server publisher.

Two cooperating components that share the ENoseSensor:

    LivePublisher   — background thread that reads from the sensor at a
                      fixed rate, pushes each sample to the server's live
                      buffer (POST /sensor/live/push) and optionally asks
                      the server to classify it. Also writes to an
                      in-process callback queue so LiveSensorPlot can draw.

    LiveSensorPlot  — interactive matplotlib window (plt.ion) that shows
                      R1–R17 on one axis and T/H/CO2/H2S/CH2O on another.
                      Optional baseline subtraction, rolling window, and a
                      confidence time-series underneath when the publisher
                      is classifying.

Design choices worth knowing:
    * Threaded publisher + main-thread plot. Matplotlib TkAgg/Qt backends
      are not thread-safe, so the plot stays on the main thread and pulls
      samples through a queue. This is also why the publisher uses a
      callback pattern rather than letting the plot call into sensor.read().
    * A single ``stop_event`` drives teardown so Ctrl-C is clean.
    * If the server is unreachable the publisher keeps plotting locally —
      every HTTP error is caught and counted but never raised. Useful in
      the field when wifi drops.
    * Session id is a UUID stamped at publisher start so ``/sensor/live/stats``
      can attribute a block of samples to one recording.
"""

from __future__ import annotations

import queue
import copy
import json
import math
import threading
import time
import uuid
from collections import deque
from typing import Callable, Deque, Dict, List, Optional

import requests

from enose.config import (
    ALL_SENSORS,
    ENVIRONMENTAL_SENSORS,
    RESISTANCE_SENSORS,
)


# ── Publisher ────────────────────────────────────────────────────────────────


class LivePublisher:
    """Background thread that streams sensor samples to the server + a local queue.

    Usage:
        pub = LivePublisher(sensor, server_url, rate_hz=5, classify=True)
        pub.start()
        ...                  # samples flow; pub.q.get() yields (t, sample, pred)
        pub.stop()

    The ``on_sample`` callback is invoked synchronously from the publisher
    thread — keep it cheap (e.g. `queue.put_nowait`). The plot class uses
    that to decouple the network loop from the rendering loop.
    ``on_complete`` receives a separate snapshot after optional HTTP prediction;
    recorders should use it when they need the completed classification.
    """

    def __init__(
        self,
        sensor,
        server_url: str = "",
        rate_hz: float = 5.0,
        classify: bool = False,
        session_label: Optional[str] = None,
        on_sample: Optional[Callable[[Dict], None]] = None,
        http_timeout: float = 2.0,
        pose_lookup: Optional[Callable[[], Optional[Dict[str, float]]]] = None,
        on_complete: Optional[Callable[[Dict], None]] = None,
        prediction_confirmations: int = 1,
        prediction_mode: str = "row",
        prediction_window: Optional[float] = None,
        prediction_interval: Optional[float] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.sensor = sensor
        self.server_url = server_url.rstrip("/") if server_url else ""
        self.rate_hz = max(0.5, float(rate_hz))
        self.classify = bool(classify)
        self.session_id = session_id or uuid.uuid4().hex[:12]
        self.sensor.client_session_id = self.session_id
        self.session_label = session_label
        self.on_sample = on_sample
        self.on_complete = on_complete
        self._timeout = http_timeout
        if not math.isfinite(http_timeout) or http_timeout <= 0 or prediction_confirmations < 1:
            raise ValueError("HTTP timeout must be finite and positive; prediction confirmations must be >= 1")
        self.prediction_confirmations = int(prediction_confirmations)
        if prediction_mode not in {"row", "fast-window", "stable-window"}:
            raise ValueError("Unknown prediction mode")
        self.prediction_mode = prediction_mode
        self.prediction_window = prediction_window if prediction_window is not None else (60.0 if prediction_mode == "stable-window" else 15.0)
        self.prediction_interval = prediction_interval if prediction_interval is not None else (0.0 if prediction_mode == "row" else 1.0)
        if (not math.isfinite(self.prediction_window) or self.prediction_window <= 0
                or not math.isfinite(self.prediction_interval) or self.prediction_interval < 0):
            raise ValueError("Prediction window/interval must be finite and valid")
        if prediction_mode == "fast-window" and not 3 < self.prediction_window <= 120:
            raise ValueError("Fast window must be >3 and <=120 seconds")
        if prediction_mode == "stable-window" and not 5 < self.prediction_window <= 300:
            raise ValueError("Stable window must be >5 and <=300 seconds")
        if prediction_mode != "row" and self.prediction_interval == 0:
            raise ValueError("Window prediction interval must be positive")
        self._last_prediction_at = float("-inf")
        self._candidate = None
        self._candidate_count = 0
        self._network_queue = queue.Queue(maxsize=1)
        self._network_stop = threading.Event()
        self._network_thread = None
        self._callback_lock = threading.RLock()
        self._callbacks_enabled = True
        self._inflight = None
        # When set, called once per tick to get the robot's current pose;
        # the returned dict (or None) is attached to the live-buffer push so
        # every sample is spatially anchored. Required for Idea 2 / nice for
        # Idea 1 audit. The callback runs on the publisher thread, must be
        # cheap and must not raise (we still defend against it below).
        self.pose_lookup = pose_lookup

        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

        # Diagnostics — exposed so the plot's status bar can report health.
        self.n_pushed: int = 0
        self.n_push_failed: int = 0
        self.n_read_failed: int = 0
        self.n_waiting: int = 0
        self.n_network_dropped: int = 0
        self.last_error: Optional[str] = None

    # ── lifecycle ─────────────────────────────────────────────────────────
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._network_stop.clear()
        self._callbacks_enabled = True
        if self.server_url:
            self._network_thread = threading.Thread(target=self._network_loop, daemon=True)
            self._network_thread.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def request_stop(self) -> None:
        """Stop acquisition and new HTTP work without waiting for storage or callbacks."""
        self._stop.set()
        self._network_stop.set()

    def stop(self, join_timeout: float = 3.0) -> None:
        self.request_stop()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)
        # Cancel queued work explicitly. Draining a backlog after stopping the
        # sensor would both add latency and publish obsolete measurements.
        while True:
            try:
                cancelled = self._network_queue.get_nowait()
            except queue.Empty:
                break
            self._cancel_queued(cancelled)
        if self._network_thread and self._network_thread.is_alive():
            self._network_thread.join(timeout=max(join_timeout, 2 * self._timeout + 1))
        with self._callback_lock:
            if self._callbacks_enabled and self._network_thread and self._network_thread.is_alive():
                if self._inflight is not None and self.classify:
                    cancelled = dict(self._inflight)
                    cancelled.pop("predicted", None)
                    cancelled["prediction_mode"] = self.prediction_mode
                    cancelled["prediction_error"] = "Prediction cancelled: network shutdown deadline exceeded"
                    self._complete(cancelled)
                print("[live] Network request detached at shutdown; late callbacks disabled.")
            # A requests timeout is not an absolute wall-clock deadline. A
            # delayed request may still finish, but cannot write closed files
            # or mutate a recording after finalization.
            self._callbacks_enabled = False

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # ── worker loop ───────────────────────────────────────────────────────
    def _loop(self) -> None:
        period = 1.0 / self.rate_hz
        next_tick = time.monotonic()
        while not self._stop.is_set():
            now = time.monotonic()
            if now < next_tick:
                # Fine-grained wait so Ctrl-C isn't blocked for a whole period.
                self._stop.wait(min(period, next_tick - now))
                continue
            next_tick = now + period

            sample = self._read_one()
            if self._stop.is_set():
                break
            if sample is None:
                continue
            # Timestamp completion, not the start of a blocking sensor read.
            sample_t = time.time()

            entry = {
                "t": sample_t,
                "sample": sample,
                "session_id": self.session_id,
                "label": self.session_label,
                "acquired_monotonic": time.monotonic(),
            }
            metadata = getattr(self.sensor, "get_acquisition_metadata", None)
            if callable(metadata):
                try:
                    acquisition = json.loads(json.dumps(metadata(), allow_nan=False))
                    if not isinstance(acquisition, dict) or not acquisition:
                        raise ValueError("Acquisition metadata must be a non-empty object")
                    entry["acquisition"] = acquisition
                except (TypeError, ValueError, OSError):
                    # Never downgrade a failed PCB provenance read to a
                    # metadata-free legacy sample and bypass unit checks.
                    self.n_read_failed += 1
                    self.last_error = "acquisition metadata unavailable; sample skipped"
                    continue
            pose = self._lookup_pose()
            if pose is not None:
                entry["pose"] = pose
            # Plot/robot consumers receive the reading immediately. HTTP may
            # enrich only our private entry, never the already-submitted copy.
            if self.on_sample is not None:
                try:
                    self.on_sample(copy.deepcopy(entry))
                except Exception:  # pragma: no cover — defensive
                    pass
            if self.server_url:
                if self._stop.is_set():
                    self._cancel_queued(entry)
                    break
                try:
                    self._network_queue.put_nowait(entry)
                except queue.Full:
                    try:
                        self._network_queue.get_nowait()
                        self.n_network_dropped += 1
                    except queue.Empty:
                        pass
                    self._network_queue.put_nowait(entry)
            else:
                self._complete(entry)

    def _complete(self, entry):
        with self._callback_lock:
            if self._callbacks_enabled and self.on_complete is not None:
                try:
                    self.on_complete(copy.deepcopy(entry))
                except Exception:  # pragma: no cover — defensive
                    pass

    def _cancel_queued(self, entry):
        self.n_network_dropped += 1
        if self.classify:
            entry["prediction_mode"] = self.prediction_mode
            entry["prediction_error"] = "Prediction cancelled during shutdown (queued measurement)"
            self._complete(entry)

    def _network_loop(self):
        while not self._network_stop.is_set() or not self._network_queue.empty():
            try:
                entry = self._network_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if self._stop.is_set():
                self._cancel_queued(entry)
                continue
            started = time.monotonic()
            with self._callback_lock:
                self._inflight = entry
            try:
                self._push(entry["t"], entry["sample"], entry, pose=entry.get("pose"))
            except Exception as exc:
                entry["prediction_error"] = f"Inference request failed: {exc}"
                self.last_error = entry["prediction_error"]
            entry["network_latency_ms"] = 1000 * (time.monotonic() - started)
            entry["network_samples_skipped"] = self.n_network_dropped
            prediction = entry.get("predicted")
            if prediction and prediction != "unknown":
                self._candidate_count = self._candidate_count + 1 if prediction == self._candidate else 1
                self._candidate = prediction
                entry["candidate_smell"] = prediction
                entry["decision_confirmed"] = self._candidate_count >= self.prediction_confirmations
                if not entry["decision_confirmed"]:
                    entry["predicted"] = "unknown"
            elif entry.get("prediction_error") or prediction == "unknown":
                self._candidate, self._candidate_count = None, 0
                entry["decision_confirmed"] = False
            self._complete(entry)
            with self._callback_lock:
                self._inflight = None

    def _lookup_pose(self) -> Optional[Dict[str, float]]:
        if self.pose_lookup is None:
            return None
        try:
            pose = self.pose_lookup()
        except Exception as e:  # pragma: no cover — defensive
            self.last_error = f"pose: {e}"
            return None
        if not pose:
            return None
        # Be lenient: require at least x, y, theta. frame_id defaults server-side.
        if not all(k in pose for k in ("x", "y", "theta")):
            return None
        return pose

    def _read_one(self) -> Optional[Dict[str, float]]:
        try:
            s = self.sensor.read_single_measurement()
        except Exception as e:  # pragma: no cover — sensor driver edge cases
            self.last_error = f"read: {e}"
            self.n_read_failed += 1
            return None
        if s is None or len(s) == 0:
            self.n_waiting += 1
            return None
        return s

    def _push(
        self,
        t: float,
        sample: Dict[str, float],
        entry: Dict,
        pose: Optional[Dict[str, float]] = None,
    ) -> None:
        now = time.monotonic()
        predict_now = self.classify and now - self._last_prediction_at >= self.prediction_interval
        if predict_now:
            self._last_prediction_at = now
        entry["prediction_mode"] = self.prediction_mode
        payload = {
            "sample": sample,
            "client_t": t,
            "classify": predict_now and self.prediction_mode == "row",
            "session_id": self.session_id,
        }
        if self.session_label:
            payload["label"] = self.session_label
        if pose is not None:
            payload["pose"] = pose
        if entry.get("acquisition"):
            acquisition = copy.deepcopy(entry["acquisition"])
            queued_age = (time.monotonic() - entry["acquired_monotonic"]
                          if "acquired_monotonic" in entry else time.time() - t)
            acquisition["sample_age_seconds"] = float(acquisition.get("sample_age_seconds", 0)) + max(0, queued_age)
            if acquisition["sample_age_seconds"] > float(acquisition.get("stale_after_seconds", float("inf"))):
                entry["prediction_error"] = "Sample became stale before publication; not sent for inference"
                self.n_network_dropped += 1
                return
            payload["acquisition"] = acquisition
        prediction_received = False
        pushed = False
        try:
            r = requests.post(
                f"{self.server_url}/sensor/live/push",
                json=payload,
                timeout=self._timeout,
            )
            r.raise_for_status()
            # Echo the server's classification back into the local entry so
            # the plot can draw the confidence line without a second request.
            try:
                body = r.json()
            except ValueError:
                body = {}
            if payload["classify"] and isinstance(body, dict):
                if body.get("prediction_error"):
                    entry["prediction_error"] = str(body["prediction_error"])
                    prediction_received = True
                    self.last_error = entry["prediction_error"]
                elif body.get("predicted") is not None:
                    entry.update({k: body[k] for k in ("predicted", "confidence", "top3", "probabilities") if k in body})
                    prediction_received = True
            self.n_pushed += 1
            pushed = True
        except requests.RequestException as e:
            self.n_push_failed += 1
            self.last_error = f"push: {e}"

        if predict_now and self.prediction_mode != "row":
            if not pushed:
                entry["prediction_error"] = "Publication failed; window inference skipped to avoid using an older window"
                return
            from .api import ServerAPI
            api = ServerAPI(self.server_url)
            method = api.classify_fast_window if self.prediction_mode == "fast-window" else api.classify_stable_window
            result, error = method(self.prediction_window, session_id=self.session_id, timeout=self._timeout)
            if error:
                entry["prediction_error"] = error
                self.last_error = error
            elif isinstance(result, dict) and result.get("predicted_smell"):
                entry.update({key: result[key] for key in (
                    "candidate_smell", "stable", "provisional", "accepted", "abstained", "stability_score",
                    "measurement_latency_seconds", "inference_compute_ms", "bins_used", "n_samples",
                ) if key in result})
                entry["predicted"] = result.get("predicted_smell")
                entry["confidence"] = result.get("confidence")
                entry["probabilities"] = result.get("all_probabilities", {})
                entry["top3"] = sorted(entry["probabilities"].items(), key=lambda pair: pair[1], reverse=True)[:3]
            else:
                entry["prediction_error"] = "Malformed window prediction response"
            return

        # Compatibility fallback for older servers without prediction echoes,
        # or a failed push. New servers avoid this duplicate inference.
        if predict_now and not prediction_received:
            try:
                r = requests.post(
                    f"{self.server_url}/smell/classify",
                    json={**sample, "session_id": self.session_id,
                          **({"acquisition": payload["acquisition"]} if payload.get("acquisition") else {})},
                    timeout=self._timeout,
                )
                if r.ok:
                    body = r.json()
                    entry["predicted"] = body.get("predicted_smell")
                    entry["confidence"] = body.get("confidence")
                    entry["probabilities"] = body.get("probabilities", {})
                else:
                    entry["prediction_error"] = f"Row inference rejected: HTTP {r.status_code} {r.text}"
            except (requests.RequestException, ValueError) as exc:
                entry["prediction_error"] = f"Row inference failed: {exc}"


# ── Plot ─────────────────────────────────────────────────────────────────────


class LiveSensorPlot:
    """Rolling line plot of the 22-feature stream with optional confidence trace.

    The plot owns a deque of the last ``window_seconds`` of samples and
    redraws on a timer. Baseline subtraction is optional — on the first
    ``baseline_seconds`` of samples we snapshot per-sensor means, then
    every subsequent point is plotted as ``value - baseline[sensor]``.
    That makes the "step" when you bring a vial close easy to see.
    """

    def __init__(
        self,
        window_seconds: float = 60.0,
        baseline_seconds: float = 5.0,
        subtract_baseline: bool = False,
        show_confidence: bool = False,
        title_prefix: str = "E-Nose Live",
    ) -> None:
        self.window_seconds = float(window_seconds)
        self.baseline_seconds = float(baseline_seconds)
        self.subtract_baseline = bool(subtract_baseline)
        self.show_confidence = bool(show_confidence)
        self.title_prefix = title_prefix

        self._entries: Deque[Dict] = deque(maxlen=int(60 * window_seconds))  # cap at ~60Hz*window
        self._lock = threading.Lock()
        self._baseline: Dict[str, float] = {}
        self._baseline_ready: bool = False
        self._t0: Optional[float] = None

        self._fig = None
        self._axes: List = []
        self._closed = threading.Event()

    # ── feed from publisher ───────────────────────────────────────────────
    def submit(self, entry: Dict) -> None:
        """Publisher callback — just stashes the entry. Rendering happens in run()."""
        with self._lock:
            if self._entries and self._acquisition_identity(entry) != self._acquisition_identity(self._entries[-1]):
                # A baseline is only meaningful for one board/configuration/unit.
                self._baseline = {}
                self._baseline_ready = False
                self._entries.clear()
                self._t0 = None
            if self._t0 is None:
                self._t0 = entry.get("t", time.time())
            self._entries.append(entry)
            self._update_baseline_locked()

    @staticmethod
    def _acquisition_identity(entry: Dict) -> str:
        metadata = entry.get("acquisition") or {}
        return json.dumps({k: metadata.get(k) for k in
                           ("backend", "device_id", "resistance_unit", "segment_id", "config")}, sort_keys=True)

    def complete(self, entry: Dict) -> None:
        """Enrich an already-plotted frame without appending it a second time."""
        with self._lock:
            for existing in reversed(self._entries):
                if existing.get("t") == entry.get("t") and existing.get("session_id") == entry.get("session_id"):
                    existing.update(entry)
                    break

    def _update_baseline_locked(self) -> None:
        """Compute baseline once enough samples have accumulated.

        Called under ``self._lock`` from submit(); keeps the baseline a
        cheap rolling mean until ``baseline_seconds`` have elapsed, then
        freezes it so subtraction stays stable for the rest of the session.
        """
        if self._baseline_ready or not self._entries or self._t0 is None:
            return
        elapsed = self._entries[-1].get("t", time.time()) - self._t0
        if elapsed < self.baseline_seconds:
            # Update rolling mean on the fly so early frames also have a
            # reasonable baseline even before we "lock in".
            sums: Dict[str, float] = {}
            counts: Dict[str, int] = {}
            for e in self._entries:
                for k, v in e.get("sample", {}).items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                    counts[k] = counts.get(k, 0) + 1
            self._baseline = {k: sums[k] / counts[k] for k in sums}
            return
        self._baseline_ready = True
        print(
            f"[live-plot] baseline locked after {elapsed:.1f}s — "
            f"subtraction {'ON' if self.subtract_baseline else 'OFF'}"
        )

    # ── main-thread rendering loop ────────────────────────────────────────
    def run(self, refresh_hz: float = 5.0) -> None:
        """Block the caller in a matplotlib render loop until the window closes.

        Matplotlib is notoriously tetchy about threading — keep run() on the
        main thread, run LivePublisher in a background thread that feeds
        submit(). Close the plot window or press Ctrl-C to stop.
        """
        import matplotlib

        # Use an interactive backend if available. On headless Linux (Docker)
        # the default Agg backend can't open a window, so we fall back to
        # "Agg mode" — just print a message and exit politely. The browser
        # UI's Live tab is the headless-friendly alternative.
        if matplotlib.get_backend().lower() in ("agg", "module://matplotlib_inline.backend_inline"):
            print(
                "[live-plot] no interactive matplotlib backend available; "
                "use the browser UI Live tab instead."
            )
            return

        import matplotlib.pyplot as plt

        plt.ion()
        n_panels = 3 if self.show_confidence else 2
        heights = [3, 2, 1] if self.show_confidence else [3, 2]
        self._fig, axes = plt.subplots(
            n_panels, 1,
            figsize=(11, 6 if not self.show_confidence else 7),
            gridspec_kw={"height_ratios": heights},
            sharex=True,
        )
        self._axes = list(axes) if hasattr(axes, "__iter__") else [axes]
        heater = getattr(self, "heater", None)
        if heater is not None:
            from matplotlib.widgets import Button
            self._heater_buttons = [Button(self._fig.add_axes([0.12, 0.01, 0.24, 0.04]), "Enable PI heater"),
                                    Button(self._fig.add_axes([0.40, 0.01, 0.24, 0.04]), "Disable / verify zero")]
            def enable(_event):
                try:
                    heater.start()
                except Exception as exc:
                    print(f"[heater] Enable refused: {exc}")
            self._heater_buttons[0].on_clicked(enable)
            self._heater_buttons[1].on_clicked(lambda _event: heater.stop())
        self._fig.canvas.mpl_connect("close_event", lambda _evt: self._closed.set())

        period = 1.0 / max(1.0, refresh_hz)
        try:
            while not self._closed.is_set():
                self._redraw()
                plt.pause(period)
        finally:
            plt.ioff()
            try:
                plt.close(self._fig)
            except Exception:
                pass

    def close(self) -> None:
        self._closed.set()

    # ── drawing ───────────────────────────────────────────────────────────
    def _redraw(self) -> None:
        with self._lock:
            entries = list(self._entries)
            baseline = dict(self._baseline)

        if not entries:
            return

        t_now = entries[-1].get("t", time.time())
        t_min = t_now - self.window_seconds
        entries = [e for e in entries if e.get("t", 0) >= t_min]
        if not entries:
            return

        metadata = entries[-1].get("acquisition") or {}
        age = max(0.0, time.time() - entries[-1]["t"]) + float(metadata.get("sample_age_seconds") or 0.0)
        stale_after = float(metadata.get("stale_after_seconds") or 3.0)
        # Insert missing points rather than drawing straight across lost frames,
        # disconnected periods, or a board counter reset. Frame skips alone are
        # normal when the publisher runs slower than the board stream.
        intervals = sorted(b["t"] - a["t"] for a, b in zip(entries, entries[1:]) if b["t"] > a["t"])
        gap_limit = max(3.0, 3.0 * intervals[len(intervals) // 2]) if intervals else 3.0
        spaced = []
        for entry in entries:
            if spaced:
                previous = spaced[-1]
                before = previous.get("acquisition") or {}
                after = entry.get("acquisition") or {}
                counter_reset = (before.get("frame_index") is not None and after.get("frame_index") is not None
                                 and after["frame_index"] <= before["frame_index"])
                dropped = after.get("dropped_frames", 0) > before.get("dropped_frames", 0)
                if entry["t"] - previous["t"] > gap_limit or counter_reset or dropped:
                    spaced.append({"t": entry["t"], "sample": {}})
            spaced.append(entry)
        entries = spaced
        ts = [e["t"] - t_now for e in entries]  # seconds-from-now, negative

        ax_r, ax_e = self._axes[0], self._axes[1]
        ax_r.clear()
        ax_e.clear()

        sub = self.subtract_baseline and baseline

        # Resistance panel (R1-R17) — blue palette so it reads as one group.
        for i, name in enumerate(RESISTANCE_SENSORS):
            vals = [e.get("sample", {}).get(name) for e in entries]
            vals = [float(v) - baseline.get(name, 0.0) if sub and v is not None
                    else (float(v) if v is not None else float("nan"))
                    for v in vals]
            ax_r.plot(ts, vals, lw=0.9, alpha=0.75, label=name)

        unit = {"ohm": "Ω", "kohm": "kΩ", "mohm": "MΩ"}.get(metadata.get("resistance_unit"), metadata.get("resistance_unit", "legacy / unspecified"))
        ax_r.set_ylabel(("ΔR" if sub else "R") + f" ({unit})")
        ax_r.set_title(
            f"{self.title_prefix} — {len(entries)} samples, window={self.window_seconds:.0f}s"
            + (" [baseline-subtracted]" if sub else "")
            + f" — sample age {age:.1f}s" + (" [STALE]" if age > stale_after else "")
        )
        ax_r.grid(True, alpha=0.3)
        ax_r.legend(loc="upper left", ncol=6, fontsize=6, framealpha=0.7)

        # Environmental panel — different axis scales, so draw each on its
        # own twin-axis would be nice, but 5 twins get unreadable. Just
        # normalize-per-sensor to a 0-1 band and label with units in legend.
        env_labels: List[str] = []
        for name in ENVIRONMENTAL_SENSORS:
            vals_raw = [e.get("sample", {}).get(name) for e in entries
                        if (e.get("acquisition") or {}).get("environment_source") != "defaults"]
            vals_raw = [v for v in vals_raw if v is not None]
            if not vals_raw:
                continue
            vmin = min(vals_raw)
            vmax = max(vals_raw)
            rng = (vmax - vmin) or 1.0
            ys = [(float(v) - vmin) / rng if v is not None else float("nan")
                  for v in [e.get("sample", {}).get(name)
                            if (e.get("acquisition") or {}).get("environment_source") != "defaults" else None
                            for e in entries]]
            ax_e.plot(ts, ys, lw=1.1, label=f"{name} [{vmin:.1f}–{vmax:.1f}]")
            env_labels.append(name)

        ax_e.set_ylabel("env (normalized)")
        if metadata.get("environment_source") == "defaults":
            ax_e.set_title("Environmental values unmeasured (compatibility defaults are not plotted)", fontsize=9)
        ax_e.set_xlabel("time before now (s)")
        ax_e.set_ylim(-0.05, 1.05)
        ax_e.grid(True, alpha=0.3)
        if env_labels:
            ax_e.legend(loc="upper left", ncol=5, fontsize=7, framealpha=0.7)

        if self.show_confidence and len(self._axes) >= 3:
            ax_c = self._axes[2]
            ax_c.clear()
            confs = [e.get("confidence") for e in entries]
            # Colour-code by predicted class so you can see the label
            # switching during a session. One line per class that appears.
            classes_seen: Dict[str, List] = {}
            for tt, e in zip(ts, entries):
                pred = e.get("predicted")
                conf = e.get("confidence")
                if pred is None or conf is None:
                    continue
                classes_seen.setdefault(pred, [[], []])
                classes_seen[pred][0].append(tt)
                classes_seen[pred][1].append(float(conf))
            for name, (xx, yy) in classes_seen.items():
                ax_c.plot(xx, yy, marker=".", ls="-", lw=1.0, alpha=0.8, label=name)
            ax_c.set_ylim(0, 1)
            ax_c.set_ylabel("confidence")
            ax_c.set_xlabel("time before now (s)")
            ax_c.grid(True, alpha=0.3)
            if classes_seen:
                ax_c.legend(loc="upper left", ncol=4, fontsize=7, framealpha=0.7)

        try:
            self._fig.tight_layout()
        except Exception:
            pass


# ── Convenience runner ───────────────────────────────────────────────────────


def run_live_dashboard(
    sensor,
    server_url: str = "",
    rate_hz: float = 5.0,
    window_seconds: float = 60.0,
    subtract_baseline: bool = False,
    classify: bool = False,
    session_label: Optional[str] = None,
    record_path: Optional[str] = None,
    http_timeout: float = 2.0,
    prediction_confirmations: int = 1,
    headless: bool = False,
    prediction_mode: str = "row",
    prediction_window: Optional[float] = None,
    prediction_interval: Optional[float] = None,
    baseline_policy: str = "auto",
    baseline_seconds: float = 60.0,
    prediction_output: Optional[str] = None,
    defer_export=None,
) -> None:
    """Kick off publisher + plot (+ recorder) together. Blocks until the window closes.

    This is what the CLI ``--live`` flag / menu item calls. Callers that want
    finer control (e.g. running the publisher without a window, headless) can
    instantiate ``LivePublisher`` directly with their own ``on_sample`` callback.

    ``record_path`` activates a :class:`SessionRecorder`; the recorder tees off
    the same stream so it captures every sample the plot saw, including any
    server-returned prediction / confidence.
    """
    # Local import to avoid dragging numpy into every client import.
    from .session import npz_output_path, tee_callbacks
    from .recording_journal import SensorJournal, check_recording_output, load_journal, reserve_recording_output
    from .baseline import BaselineManager
    from .api import ServerAPI
    from .predictions import PredictionOutput

    # One physical client session survives menu actions. Never invent air from
    # the first samples or start a second reader alongside the publisher.
    if not getattr(sensor, "client_session_id", None):
        sensor.client_session_id = uuid.uuid4().hex[:12]
    if record_path:
        npz = npz_output_path(record_path)
        journal_path = npz.with_suffix('.npz.jsonl')
        check_recording_output(npz, prediction_output=prediction_output)
    if classify and not BaselineManager(ServerAPI(server_url), sensor, seconds=baseline_seconds).ensure(policy=baseline_policy):
        print("Live inference not started; resolve model/units/baseline first.")
        return

    plot = LiveSensorPlot(
        window_seconds=window_seconds,
        subtract_baseline=subtract_baseline,
        show_confidence=classify,
    )
    plot.heater = sensor.heater if getattr(sensor, "backend", None) == "pcb" else None

    journal = None
    if record_path:
        with reserve_recording_output(npz):
            journal = SensorJournal(journal_path, sensor.client_session_id, session_label)
    try:
        output = PredictionOutput(prediction_output)
    except BaseException:
        if journal is not None:
            journal.close()
        raise

    def record(entry):
        if journal is not None:
            try:
                journal.submit(entry)
            except (OSError, ValueError, TypeError):
                plot.close()
                raise
        plot.submit(entry)

    def completed(entry):
        if journal is not None:
            try:
                journal.complete(entry)
            except (OSError, ValueError, TypeError):
                plot.close()
                raise
        display_result(entry)

    display_result = tee_callbacks(plot.complete, output.complete)

    pub = LivePublisher(
        sensor=sensor,
        server_url=server_url,
        rate_hz=rate_hz,
        classify=classify,
        session_label=session_label,
        on_sample=record,
        on_complete=completed,
        http_timeout=http_timeout,
        prediction_confirmations=prediction_confirmations,
        prediction_mode=prediction_mode,
        prediction_window=prediction_window,
        prediction_interval=prediction_interval,
        session_id=sensor.client_session_id,
    )

    print(
        f"[live] publishing to {server_url or '(local only)'} at "
        f"{rate_hz:.1f} Hz — session={pub.session_id}"
        + (f" label={session_label}" if session_label else "")
        + (f" → recording to {record_path}" if record_path else "")
    )
    def finish():
        try:
            pub.stop()
        finally:
            try:
                output.close()
            finally:
                if journal is not None:
                    journal.close()
        print(
            f"[live] stopped — pushed={pub.n_pushed} push_failed={pub.n_push_failed} "
            f"read_failed={pub.n_read_failed} waiting={pub.n_waiting} "
            f"network_samples_skipped={pub.n_network_dropped} last_error={pub.last_error}"
        )
        if journal is not None:
            if journal.error is not None:
                raise OSError(f"Sensor journal write failed; recover {journal.path}: {journal.error}")
            if journal.count:
                recorder, torn_tail = load_journal(journal.path, npz)
                if torn_tail:
                    raise ValueError(f"Incomplete sensor journal; recover {journal.path}")
                recorder.save()

    try:
        pub.start()
        import matplotlib
        if headless or matplotlib.get_backend().lower() in ("agg", "module://matplotlib_inline.backend_inline"):
            print("[live] Headless acquisition active; predictions/errors print here. Ctrl+C stops acquisition.")
            while pub.running:
                if journal is not None and journal.error is not None:
                    break
                if getattr(sensor, "backend", None) == "replay" and sensor._rows is not None and sensor._row_index >= len(sensor._rows):
                    print("[live] Replay reached the end of the recording")
                    break
                time.sleep(0.1)
        else:
            plot.run()
        if journal is not None and journal.error is not None:
            raise OSError(f"Sensor journal write failed: {journal.error}")
    finally:
        if defer_export is None:
            finish()
        else:
            pub.request_stop()
            defer_export(finish)

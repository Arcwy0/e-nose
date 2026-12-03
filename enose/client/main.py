"""Interactive CLI entry point. Wires ServerAPI + WebcamHandler + ENoseSensor + TrainingPipeline."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
import sys
import time
from pathlib import Path

from enose.config import (
    DEFAULT_BAUD_RATE,
    DEFAULT_RECORDING_TIME,
    DEFAULT_SERVER_URL,
    DEFAULT_TARGET_SAMPLES,
    N_FEATURES,
    RLOW,
)

from .api import ServerAPI
from .pipeline import TrainingPipeline
from .sensors import ENoseSensor
from .pcb_replay import create_sensor
from .webcam import WebcamHandler


MENU = """
================================================================================
MAIN MENU
================================================================================
1. Full training cycle (vision + smell)
2. Vision only (object detection)
3. Smell identification
4. Model info
5. Learn from CSV
6. Manual 17/22-value prediction (training diagnostic or live reference)
7. Generate visualizations + analysis
8. Live sensor stream (plot + push to server)
9. Replay a recorded session
10. Set RLOW calibration (legacy only)
11. Start monitored heater (PCB only; explicit confirmation)
12. Stop heater and verify zero duty (PCB only)
13. Acquisition preflight / diagnostic report
14. Capture clean-air baseline / check baseline status
15. Check recovery to clean air
16. Select prediction mode and window
17. Model candidates: list / evaluate / promote / rollback
18. Predict every CSV row (offline diagnostics)
19. Server / model / acquisition diagnostics
0. Exit
================================================================================
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="E-Nose vision-smell training client")
    p.add_argument("--server", default=DEFAULT_SERVER_URL, help="Server URL")
    p.add_argument("--port_enose", help="E-nose serial port")
    p.add_argument("--sensor-backend", choices=["pcb", "legacy", "replay"], default="pcb",
                   help="Acquisition backend (default: new USB CDC PCB)")
    p.add_argument("--resistance-unit", choices=["ohm", "kohm", "mohm"], default="ohm",
                   help="PCB/replay output units; legacy RLOW scaling is unchanged")
    p.add_argument("--sensor-csv", help="Resistance-mode desktop CSV for replay; never infers smell labels")
    p.add_argument("--replay-speed", type=float, default=1.0,
                   help="CSV time multiplier (0 = one row per read without timing)")
    p.add_argument(
        "--port_UART",
        help="Optional environmental UART; omit to use T/H/CO2/H2S/CH2O defaults",
    )
    p.add_argument("--camera", type=int, default=0, help="Camera index")
    p.add_argument("--time", type=int, default=DEFAULT_RECORDING_TIME, help="Recording seconds")
    p.add_argument("--samples", type=int, default=DEFAULT_TARGET_SAMPLES, help="Target samples")
    p.add_argument("--baud_enose", type=int, default=None,
                   help="Override backend baud (PCB 250000, legacy 9600)")
    p.add_argument("--baud_UART", type=int, default=DEFAULT_BAUD_RATE)
    p.add_argument("--rlow", type=float, default=RLOW,
                   help="Load resistance for ADC conversion (default: ENOSE_RLOW or 1.0)")
    p.add_argument("--offline", action="store_true", help="Simulate sensors")
    p.add_argument("--vision-timeout", type=float, default=float(os.environ.get("ENOSE_VISION_TIMEOUT", "30")),
                   help="Object detection request deadline in seconds (CPU may need longer)")
    p.add_argument("--scene-timeout", type=float, default=float(os.environ.get("ENOSE_SCENE_TIMEOUT", "60")))
    p.add_argument("--preflight", action="store_true", help="Inspect connected acquisition without camera/VLM, then exit")
    p.add_argument("--diagnostic-report", metavar="PATH", help="Save preflight JSON report locally")
    p.add_argument("--preflight-seconds", type=float, default=3.0)
    p.add_argument("--heater-control", choices=["external", "client"], default="external",
                   help="PCB: supplier-configured PI (default), or explicitly enable using client limits; off requested on exit")
    p.add_argument("--heater-target-c", type=float, default=300.0, help="PI setpoint in deg C; only written in client mode")
    p.add_argument("--heater-max-c", type=float, default=350.0, help="Conservative host trip temperature, not a certified hardware limit")
    p.add_argument("--heater-max-seconds", type=float, default=1800.0)
    p.add_argument("--heater-shutdown-timeout", type=float, default=240.0, help="Maximum seconds to verify controlled cooldown to zero duty")
    p.add_argument(
        "--live",
        action="store_true",
        help=(
            "Skip the interactive menu and jump straight into the live "
            "sensor-stream dashboard (publishes samples to --server and "
            "draws a matplotlib window)."
        ),
    )
    p.add_argument("--live-rate", type=float, default=5.0,
                   help="Live stream rate in Hz (default 5)")
    p.add_argument("--live-window", type=float, default=60.0,
                   help="Live plot rolling window in seconds (default 60)")
    p.add_argument("--live-baseline", action="store_true",
                   help="Subtract the first few seconds as an air baseline")
    p.add_argument("--live-classify", action="store_true",
                   help="Also call /smell/classify per sample so the plot shows confidence")
    p.add_argument("--live-label",
                   help="Tag every live sample with this label (useful when recording a known odour)")
    p.add_argument("--live-http-timeout", type=float, default=2.0)
    p.add_argument("--headless", action="store_true", help="Publish live data without opening a local plot")
    p.add_argument("--prediction-confirmations", type=int, default=2,
                   help="Consecutive matching network predictions before a local confirmed label")
    p.add_argument("--record-session", metavar="PATH",
                   help=(
                       "Also save a session recording to this .npz file "
                       "(works with --live or menu option 8)"
                   ))
    p.add_argument("--record-camera", metavar="SOURCE",
                   help="Save RGB + olfaction locally from a V4L2 device or RTSP URL; requires --live and --record-session")
    p.add_argument("--camera-max-skew-ms", type=float, metavar="MS",
                   help="Maximum absolute host time difference for an RGB/sensor pair (default 50 ms)")
    p.add_argument("--prediction-mode", choices=["row", "fast-window", "stable-window"],
                   help="Enable live predictions with this mode; --live-classify alone remains row mode")
    p.add_argument("--prediction-window", type=float,
                   help="Prediction window seconds: default 15 fast / 60 stable; unrelated to plot window")
    p.add_argument("--prediction-interval", type=float,
                   help="Seconds between inference requests; default every published row / 1s for windows")
    p.add_argument("--baseline-policy", choices=["auto", "require-existing"], default="auto",
                   help="Relative models: confirm/capture air when needed, or require an existing matching baseline; none skips")
    p.add_argument("--baseline-seconds", type=float, default=60.0,
                   help="Confirmed clean-air capture seconds (10..300; default 60)")
    p.add_argument("--prediction-output", metavar="PATH", help="New CSV file for prediction results; never overwrites")
    p.add_argument("--predict-csv", metavar="PATH", help="Predict every CSV row using saved training reference; no sensor/camera/heater")
    p.add_argument("--csv-target-column", default="smell_label", help="Optional truth-label column for offline CSV diagnostics")
    p.add_argument("--recording-date", help="Explicit YYYY-MM-DD for supplier CSV with time-only timestamps")
    return p


def _prediction_settings(args):
    mode = args.prediction_mode or "row"
    window = args.prediction_window if args.prediction_window is not None else (60.0 if mode == "stable-window" else 15.0)
    interval = args.prediction_interval if args.prediction_interval is not None else (0.0 if mode == "row" else 1.0)
    if not math.isfinite(window) or window <= 0 or not math.isfinite(interval) or interval < 0:
        raise ValueError("Prediction window must be positive; interval finite and nonnegative")
    if mode == "fast-window" and not 3 < window <= 120:
        raise ValueError("Fast prediction window must be >3 and <=120 seconds")
    if mode == "stable-window" and not 5 < window <= 300:
        raise ValueError("Stable prediction window must be >5 and <=300 seconds")
    if mode != "row" and interval == 0:
        raise ValueError("Window prediction interval must be positive")
    if not math.isfinite(args.baseline_seconds) or not 10 <= args.baseline_seconds <= 300:
        raise ValueError("Clean-air baseline duration must be 10..300 seconds")
    return mode, window, interval


def _select_prediction_settings(args):
    original = args.prediction_mode, args.prediction_window, args.prediction_interval
    try:
        args.prediction_mode = input("Prediction mode (row/fast-window/stable-window, default row): ").strip() or "row"
        if args.prediction_mode not in {"row", "fast-window", "stable-window"}:
            raise ValueError("Unknown prediction mode")
        text = input("Prediction window seconds (blank = mode default): ").strip()
        args.prediction_window = float(text) if text else None
        text = input("Prediction interval seconds (blank = mode default): ").strip()
        args.prediction_interval = float(text) if text else None
        print("Prediction settings:", _prediction_settings(args))
    except ValueError as exc:
        args.prediction_mode, args.prediction_window, args.prediction_interval = original
        print(f"Settings unchanged: {exc}")


def _launch_live(args, sensor, defer_export=None) -> None:
    """Shared entry for both ``--live`` (non-interactive) and menu option 8."""
    from .live import run_live_dashboard

    mode, window, interval = _prediction_settings(args)
    run_live_dashboard(
        sensor=sensor,
        server_url=args.server,
        rate_hz=args.live_rate,
        window_seconds=args.live_window,
        subtract_baseline=args.live_baseline,
        classify=args.live_classify or args.prediction_mode is not None,
        session_label=args.live_label,
        record_path=args.record_session,
        http_timeout=args.live_http_timeout,
        prediction_confirmations=args.prediction_confirmations,
        headless=args.headless,
        prediction_mode=mode,
        prediction_window=window,
        prediction_interval=interval,
        baseline_policy=args.baseline_policy,
        baseline_seconds=args.baseline_seconds,
        prediction_output=args.prediction_output,
        defer_export=defer_export,
    )


def _launch_replay(args) -> None:
    """Menu 9 — uses packaged replay so it works from an installed wheel.

    We prompt for the session path here rather than forcing it through CLI
    args so the interactive menu is self-contained.
    """
    path = input("Session .npz path: ").strip().strip('"').strip("'")
    if not path:
        print("Aborted.")
        return
    from .replay import replay_session
    try:
        replay_session(path, server_url=args.server)
    except Exception as e:
        print(f"Replay failed: {e}")


def _change_rlow(sensor: ENoseSensor) -> None:
    """Menu 10 — change calibration without restarting the client."""
    if getattr(sensor, "backend", "legacy") != "legacy":
        print("RLOW is legacy-only. PCB resistance is converted and calibrated in firmware.")
        return
    raw = input(f"New RLOW (current {sensor.rlow:g}, > 0; blank to cancel): ").strip()
    if not raw:
        print("Unchanged.")
        return
    try:
        sensor.set_rlow(float(raw))
    except (TypeError, ValueError) as exc:
        print(f"Invalid RLOW: {exc}")
        return
    print(f"RLOW set to {sensor.rlow:g}. It applies to subsequent hardware readings.")


def _validate_camera_args(parser, args):
    if args.record_camera is None:
        if args.camera_max_skew_ms is not None:
            parser.error("--camera-max-skew-ms requires --record-camera")
        return
    if not args.live or not args.record_session:
        parser.error("--record-camera requires --live and --record-session PATH.npz")
    if (args.offline or args.sensor_backend == "replay" or args.preflight or args.predict_csv
            or args.live_classify or args.prediction_mode or args.prediction_output or args.live_baseline):
        parser.error("--record-camera is for local hardware recording, not replay, diagnostics or inference")
    if args.camera_max_skew_ms is None:
        args.camera_max_skew_ms = 50.0
    if not math.isfinite(args.camera_max_skew_ms) or not 0 < args.camera_max_skew_ms <= 1000:
        parser.error("--camera-max-skew-ms must be finite, > 0 and <= 1000")
    if not math.isfinite(args.live_rate) or args.live_rate < 0.5:
        parser.error("RGB recording requires a finite --live-rate of at least 0.5 Hz")
    from .camera_recording import CameraSource, recording_paths

    try:
        source = CameraSource.parse(args.record_camera)
        recording_paths(args.record_session)
        return source
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    camera_source = _validate_camera_args(parser, args)
    if args.record_session and not camera_source and not args.predict_csv:
        from .recording_journal import check_recording_output
        from .session import npz_output_path
        try:
            check_recording_output(npz_output_path(args.record_session), prediction_output=args.prediction_output)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    mode = "CSV DIAGNOSTIC" if args.predict_csv else "OFFLINE" if args.offline else args.sensor_backend.upper()

    print("=" * 80)
    print(f"E-NOSE VISION-SMELL CLIENT — 22 FEATURES ({mode})")
    print("=" * 80)

    try:
        server_api = ServerAPI(args.server, vision_timeout=args.vision_timeout, scene_timeout=args.scene_timeout)
        _prediction_settings(args)
        if args.prediction_output and Path(args.prediction_output).exists():
            raise ValueError("Prediction output already exists; choose a new filename")
        if args.predict_csv:
            if not args.prediction_output:
                raise ValueError("--predict-csv requires --prediction-output")
            from .controls import ClientControls
            ClientControls(server_api).predict_csv(
                args.predict_csv, args.prediction_output, target_column=args.csv_target_column,
                resistance_unit=args.resistance_unit, recording_date=args.recording_date,
            )
            return
        from .heater import HeaterPolicy
        heater_policy = HeaterPolicy(args.heater_target_c, args.heater_max_c,
                                     args.heater_max_seconds, args.heater_shutdown_timeout)
        if args.heater_control == "client" and (args.sensor_backend != "pcb" or args.offline or args.preflight):
            raise ValueError("Client heater enable is PCB-only and is never allowed in offline/replay/preflight mode")
    except (ValueError, OSError) as exc:
        print(f"Invalid configuration: {exc}")
        return
    webcam = WebcamHandler(args.camera)
    port_tuple = (args.port_enose, args.port_UART) if (args.port_enose or args.port_UART) else None
    try:
        sensor = create_sensor(
            args.sensor_backend, port_tuple, args.baud_enose, args.baud_UART,
            offline=args.offline, rlow=args.rlow, resistance_unit=args.resistance_unit,
            csv_path=args.sensor_csv, replay_speed=args.replay_speed,
        )
    except ValueError as exc:
        print(f"Invalid sensor configuration: {exc}")
        return

    if getattr(sensor, "backend", None) == "pcb":
        sensor.heater.configure(heater_policy)
    from .lifecycle import sensor_lifecycle
    if args.record_camera:
        from .camera_recording import prepare_rgb_recording

        try:
            capture, finalize = prepare_rgb_recording(
                sensor, rate_hz=args.live_rate, record_path=args.record_session,
                source=camera_source, max_skew_ms=args.camera_max_skew_ms,
                session_label=args.live_label)
            with sensor_lifecycle(sensor, after_disconnect=finalize):
                _run_client(args, sensor, server_api, webcam, rgb_capture=capture)
        except (OSError, ValueError) as exc:
            raise SystemExit(f"RGB recording failed: {exc}") from exc
    else:
        # A standalone Live run exits the client. Export the already durable
        # sensor journal after disconnect/cooldown, including on SIGTERM.
        with ExitStack() as exports, sensor_lifecycle(sensor):
            _run_client(args, sensor, server_api, webcam, defer_export=exports.callback)


def _preflight(args, sensor, server_api):
    from .preflight import collect_preflight
    report = collect_preflight(sensor, server_api, args.preflight_seconds)
    encoded = json.dumps(report, indent=2, allow_nan=False)
    print(encoded)
    if args.diagnostic_report:
        path = Path(args.diagnostic_report)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise ValueError("Diagnostic output already exists; choose a new filename")
        path.write_text(encoded + "\n", encoding="utf-8")
        print(f"Diagnostic report: {path}")


def _check_server(args, server_api):
    print("Testing server connection…")
    info, err = server_api.test_connection()
    if err:
        print(f"Server connection failed: {err}")
        print(f"Is the server running at {args.server}?")
        # --live against a dead server is still useful (local plot only), so
        # we don't return here when --live is set.
        if not args.live and not args.preflight:
            return False
    info = info if isinstance(info, dict) else {}
    print(f"Server: {info.get('message', 'OK')} v{info.get('version', '?')}")
    cfg = info.get("sensor_configuration", {})
    total = cfg.get("total_features", 0)
    print(f"  feature support : {total} ({'OK' if total == N_FEATURES else 'MISMATCH'})")
    models = info.get("models", {})
    print(f"  vlm             : {models.get('vlm_loaded', False)}")
    print(f"  smell clf       : {models.get('smell_classifier_loaded', False)}")
    backend = models.get("smell_classifier_backend")
    if backend:
        print(f"  backend         : {backend}")
    return True


def _run_client(args, sensor, server_api, webcam, *, rgb_capture=None, defer_export=None):
    mode = "OFFLINE" if args.offline else args.sensor_backend.upper()
    if args.record_camera:
        print("RGB recording saves locally; no e-nose server connection or inference.")
    elif not _check_server(args, server_api):
        return

    print(f"\nConnecting sensors ({mode.lower()})…")
    if not sensor.connect():
        if args.record_camera:
            raise SystemExit("Sensor connection failed; RGB recording did not start")
        print("Sensor connection failed" + (" — try --offline" if not args.offline else ""))
        return

    if args.preflight:
        _preflight(args, sensor, server_api)
        return
    if getattr(sensor, "backend", None) == "pcb":
        if args.heater_control == "client":
            sensor.heater.start()
        else:
            sensor.heater.observe_external()

    # Fast path: --live skips the menu entirely.
    if args.live:
        if rgb_capture is not None:
            rgb_capture()
        else:
            _launch_live(args, sensor, defer_export=defer_export)
        return

    # Camera is opened lazily when menu option 1 or 2 is selected.
    # No open_camera() call here so the client works headless / without hardware.

    pipeline = TrainingPipeline(server_api, webcam, sensor, args.time, args.samples,
                                baseline_seconds=args.baseline_seconds, baseline_policy=args.baseline_policy)
    from .controls import ClientControls
    controls = ClientControls(server_api, sensor)
    try:
        while True:
            print(MENU)
            calibration = (f"RLOW={sensor.rlow:g}" if sensor.backend == "legacy"
                           else f"resistance unit={sensor.resistance_unit}; firmware conversion")
            print(f"Recording: {args.samples} samples in {args.time}s ({mode}); {calibration}")
            choice = input("Select (0-19): ").strip()
            if choice == "1":
                pipeline.run_training_cycle()
            elif choice == "2":
                pipeline.run_vision_only()
            elif choice == "3":
                mode, window, _ = _prediction_settings(args)
                pipeline.identify_current_smell(mode=mode, window=window)
            elif choice == "4":
                pipeline.view_model_info()
            elif choice == "5":
                pipeline.learn_from_csv_file()
            elif choice == "6":
                pipeline.test_manual_22_feature_input()
            elif choice == "7":
                pipeline.visualize_and_analyze()
            elif choice == "8":
                # Window close returns to the menu. A signal or error exits
                # through sensor_lifecycle before waiting for recorder I/O.
                def finish_menu_recording(callback):
                    if defer_export is not None and sys.exc_info()[0] is not None:
                        defer_export(callback)
                    else:
                        callback()

                _launch_live(args, sensor, defer_export=finish_menu_recording)
            elif choice == "9":
                _launch_replay(args)
            elif choice == "10":
                _change_rlow(sensor)
            elif choice in {"11", "12"}:
                if getattr(sensor, "backend", None) != "pcb":
                    print("Heater commands are unavailable for legacy, replay and simulation")
                elif choice == "12":
                    sensor.heater.stop()
                elif input(f"Enable PI heating to {args.heater_target_c:g} C, trip at {args.heater_max_c:g} C? (yes/no): ").strip().lower() == "yes":
                    sensor.heater.start()
            elif choice == "13":
                _preflight(args, sensor, server_api)
            elif choice == "14":
                pipeline.capture_baseline()
            elif choice == "15":
                pipeline.check_recovery()
            elif choice == "16":
                _select_prediction_settings(args)
            elif choice == "17":
                controls.model_management()
            elif choice == "18":
                controls.offline_csv_predictions()
            elif choice == "19":
                controls.diagnostics()
            elif choice == "0":
                break
            else:
                print("Invalid — select 0-19")
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        print("Cleaning up…")
        if webcam.cap is not None:
            webcam.close_camera()
        print("Done.")


if __name__ == "__main__":
    main()

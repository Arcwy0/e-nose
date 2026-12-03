# Record robot camera RGB and e-nose data

Run the recorder on the **Linux computer that has the e-nose PCB attached**, e.g. a Jetson Orin. No e-nose server, model, inference, training, or robot motion commands are involved. Sensor-only Live recordings also keep a recovery journal.

The primary platform is the [AgiBot D1 Max](#agibot-d1-max-primary-workflow). The [DEEP Robotics Lynx](#lynx-front-camera-rtsp) and [Unitree Go-1 with USB RealSense](#usb-realsense-v4l2) are optional. Choose one camera per run. All produce the [same dataset layout and timestamp pairs](#check-and-archive-the-dataset). These workflows do not capture depth, infrared, IMU, camera hardware timestamps, or robot pose. The client image is CPU-only; CUDA and robot vendor SDKs are not required.

## AgiBot D1 Max: primary workflow

### 1. Check the recorder host and front camera

Use the **Orin NX compute board**, if the lab has approved Docker and device access on it, or a separate Linux recorder connected to the private robot network. Do not deploy the recorder on the RK3588 motion controller. AgiBot identifies the two boards in the [D1 Max SDK guide, §1.6](https://cms-tos.agibot.com/legacy/agibot-en/en/file/ueditor/php/upload/file/20260825/1787638086429168.pdf#page=26).

The [same guide, §4.1](https://cms-tos.agibot.com/legacy/agibot-en/en/file/ueditor/php/upload/file/20260825/1787638086429168.pdf#page=61) lists `rtsp://192.168.234.1:8554/front` for the front RGB camera on the factory robot Wi-Fi network. Confirm the reachable endpoint from the **recorder host**, especially if using the onboard NX or wired network. Set `ENOSE_D1_RTSP_URL` if the lab uses another address. Do not change network settings or switch robot control modes to match an example. Start with the robot stationary and verify the front view with an existing video player, if available; close that preview before recording.

Use the lab-approved e-nose power and mounting arrangement. Connect the PCB to the **recorder host's USB port**. Do not connect its USB serial interface to the robot's RS-232/RS-485 expansion port. Keep the inlet fixed relative to the camera and document its offset and orientation.

### 2. Build the client, then check the PCB before warm-up

From the repository root on the recorder host (release `v3.4.0` or newer).
Use a checkout for Docker Compose; the wheel contains the client, not the Compose files.

```bash
uname -m                                  # aarch64 on the Orin NX
ip route get 192.168.234.1                # Check the confirmed camera IP instead if different.
ls -l /dev/serial/by-id/ /dev/ttyACM* 2>/dev/null
export ENOSE_D1_SERIAL=/dev/ttyACM0        # Replace with the verified PCB device.
export ENOSE_D1_RTSP_URL='rtsp://192.168.234.1:8554/front'  # Confirm or replace.
export ENOSE_D1_OUTPUTS=/workspace/outputs/enose-d1-max
export ENOSE_D1_RUN="d1-max-front-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$ENOSE_D1_OUTPUTS"
test -c "$ENOSE_D1_SERIAL"
df -h "$ENOSE_D1_OUTPUTS"

docker compose -f docker/compose.d1-max.yaml config --quiet
docker compose -f docker/compose.d1-max.yaml build recorder
docker image inspect enose-client:d1-max --format '{{.Os}}/{{.Architecture}}'
```

This builds the existing lightweight client natively (`linux/arm64` on Orin NX or `linux/amd64` on x86-64). The container uses outbound RTSP over TCP, publishes no ports, and maps only the e-nose serial device. The URL must not contain credentials or tokens. The selected endpoint is recorded in dataset metadata.

Close other clients holding the PCB port. Run this **before** lab-approved heater preparation: preflight does not enable heating and requests disable on exit. Check for nonzero valid samples, `ohm` units and no persistent acquisition faults. A failed e-nose server probe is expected with this preflight command.

```bash
docker compose -f docker/compose.d1-max.yaml run --rm recorder \
  python -u -m enose.client.main --server '' --sensor-backend pcb \
  --port_enose /dev/enose --resistance-unit ohm --preflight --preflight-seconds 5 \
  --diagnostic-report "/workspace/outputs/${ENOSE_D1_RUN}-preflight.json"
```

### 3. Record a stationary trial

The `external` heater setting never enables heat or writes a setpoint. If the experiment requires heating, prepare it using the approved procedure and release the serial port before starting. Start only after verifying the intended operating state.

```bash
docker compose -f docker/compose.d1-max.yaml run --rm --name "$ENOSE_D1_RUN" recorder
```

Wait for `[rgb] Recording sensors + RGB locally`. [Stop safely](#stop-safely) and [check the dataset](#check-and-archive-the-dataset). In particular, inspect the saved front view and check that most e-nose rows have matches. Test exposure-to-recorder delay and jitter before motion trials. Use a new run ID for each experiment and log air, sample exposure and recovery on the recorder's clock. The recorder neither runs the e-nose classifier nor controls the D1 Max.

If the front stream opens elsewhere but not in Docker, check the host's route and the lab's Docker/firewall policy; do not make the container privileged or expose the camera publicly. RTSP uses OpenCV's [FFmpeg backend with open/read deadlines](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html). Stream loss marks the run incomplete instead of silently resuming in the same session.

## Lynx front camera (RTSP)

Optional DEEP Robotics workflow; use the Lynx URL only on a confirmed Lynx unit.

1. Keep the Lynx stationary. Verify the unit's exact model and firmware and confirm its video endpoint with the lab owner. The [Lynx M20-series software manual, Appendix 2](https://www.deeprobotics.us/wp-content/uploads/2025/08/Lynx-M20-Series-Software-Development-Manual-V0.0.4-0.pdf#page=35) gives `rtsp://10.21.31.103:8554/video1` for the front view. Treat that IP as a reference, not a discovery result. Use the front view only for the first dataset. Mount the e-nose with respect to the selected view and document its offset and orientation.
2. Connect the recorder host to the private robot LAN and attach the PCB to that host's USB port. From the recorder host, check the route to the confirmed camera IP (e.g. `ip route get 10.21.31.103`). Do not change the robot's network settings to match the example. If the lab already has a video player, view the known URL to confirm it shows the front camera; close the player before the short check. Never expose the robot's video endpoint publicly.
3. Use the updated checkout from its root. The Lynx Compose recipe builds the existing lightweight client image for **the host's native architecture**: `linux/arm64` on Orin, or `linux/amd64` on an x86-64 PC. It uses Docker's bridge for outbound RTSP over TCP, publishes no ports, and maps the serial device only. Use a plain `rtsp://` URL without credentials or query tokens. The endpoint is saved in dataset metadata.

```bash
ls -l /dev/serial/by-id/ /dev/ttyACM* 2>/dev/null
export ENOSE_ORIN_SERIAL=/dev/ttyACM0  # Replace with the verified PCB port.
export ENOSE_LYNX_RTSP_URL='rtsp://10.21.31.103:8554/video1'  # Confirm or replace.
export ENOSE_ORIN_OUTPUTS=/workspace/outputs/enose-lynx
export ENOSE_ORIN_RUN="lynx-front-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$ENOSE_ORIN_OUTPUTS"
test -c "$ENOSE_ORIN_SERIAL"
df -h "$ENOSE_ORIN_OUTPUTS"

docker compose -f docker/compose.lynx.yaml config --quiet
docker compose -f docker/compose.lynx.yaml build recorder
docker image inspect enose-client:lynx --format '{{.Os}}/{{.Architecture}}'
```

4. Run PCB preflight **before heating**. Confirm nonzero valid samples, expected units, and no persistent faults. It does not enable heating and requests disable on disconnect. The expected server warning is unrelated to the camera. If heating is required, use lab-approved preparation and release the serial port before recording. `external` does not enable heat or change the setpoint.

```bash
docker compose -f docker/compose.lynx.yaml run --rm recorder \
  python -u -m enose.client.main --server '' --sensor-backend pcb \
  --port_enose /dev/enose --resistance-unit ohm --preflight --preflight-seconds 5 \
  --diagnostic-report "/workspace/outputs/${ENOSE_ORIN_RUN}-preflight.json"
```

5. Record a short stationary session. Wait for `[rgb] Recording sensors + RGB locally`. Stop with **Ctrl+C** and [check the saved files](#check-and-archive-the-dataset), including a JPEG that shows the correct front view. Use a fresh run ID for the experiment.

```bash
docker compose -f docker/compose.lynx.yaml run --rm --name "$ENOSE_ORIN_RUN" recorder
```

The RTSP reader uses OpenCV's [FFmpeg backend with open/read deadlines](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html). It stops on stream loss and marks the run incomplete; it does not reconnect silently into the same session. If the URL works on the host but not in Docker, check the container's route and the lab firewall/Docker policy. No runtime video server is started by this container. Do not use `--privileged` or publish ports as a connectivity workaround.

## USB RealSense (V4L2)

Optional Unitree Go-1 workflow, also usable on the D1 Max with an external RealSense. Use the RealSense color node on the Linux recorder host. The Orin-specific recipe builds `linux/arm64` from the same Dockerfile and starts with networking disabled. Both USB devices connect to the Orin in this layout.

### 1. Identify the two devices

Use an updated source checkout, Docker Compose v2 or later, a writable SSD/output directory, and lab-approved access to the selected serial and video devices. Connect the camera to the Orin using the tested lab USB path. Keep the robot stationary for this check.

```bash
uname -m                            # Expect aarch64 on the Orin.
head -n 1 /etc/nv_tegra_release
ls -l /dev/serial/by-id/ /dev/v4l/by-id/ /dev/video* 2>/dev/null
command -v v4l2-ctl >/dev/null && v4l2-ctl --list-devices
```

RealSense can expose several `/dev/video*` nodes. Do not guess the index or use the first node automatically. Choose the actual **RGB** capture interface, not a depth, infrared, or metadata node. If available, `v4l2-ctl -d /dev/videoN --list-formats-ext` shows the node's formats. A successful frame read alone does not prove it is RGB: look at a saved JPEG from the first short run. Use the lab's approved wiring, strain relief and power arrangement. Fix the camera relative to the e-nose inlet and note the camera model, selected host node, and mounting position and orientation.

### 2. Build the ARM64 client image on the Orin

Run from the `e-nose` repository root. Replace both paths below with the discovered devices. Resolve stable `by-id` aliases with `readlink -f` if using them; Docker binds the chosen devices when the container starts. The values shown are examples, not fixed assignments.

```bash
export ENOSE_ORIN_SERIAL=/dev/ttyACM0       # Actual e-nose PCB node.
export ENOSE_ORIN_RGB=/dev/video2          # Actual RealSense RGB node.
export ENOSE_ORIN_OUTPUTS=/workspace/outputs/enose-orin
export ENOSE_ORIN_RUN="go1-rgb-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$ENOSE_ORIN_OUTPUTS"
test -c "$ENOSE_ORIN_SERIAL" && test -c "$ENOSE_ORIN_RGB"
df -h "$ENOSE_ORIN_OUTPUTS"

docker compose -f docker/compose.orin.yaml config --quiet
docker compose -f docker/compose.orin.yaml build recorder
docker image inspect enose-client:orin-arm64 --format '{{.Os}}/{{.Architecture}}'
```

Expect `linux/arm64`. Resolve missing devices, directory permissions, or Docker access before continuing. The build may need internet to fetch the Python base image and wheels. The running recorder has networking disabled and sees only the selected serial device (`/dev/enose`) and video node (`/dev/video0`). It does not need `--privileged`. A host without an ARM64 runner or emulator cannot execute the ARM64 build steps; build natively on the Orin in that case.

### 3. Preflight, then record a short stationary run

Close the RealSense viewer and any programs holding the camera/serial port. Run e-nose preflight **before heater warm-up**. It does not turn heat on, and the PCB disconnect path requests controlled heater disable. The report must show nonzero valid samples, the right device, and no persistent acquisition errors. The server probe warning in this preflight is expected.

```bash
docker compose -f docker/compose.orin.yaml run --rm recorder \
  python -u -m enose.client.main --server '' --sensor-backend pcb \
  --port_enose /dev/enose --resistance-unit ohm --preflight --preflight-seconds 5 \
  --diagnostic-report "/workspace/outputs/${ENOSE_ORIN_RUN}-preflight.json"
```

If heating is required, use the lab's approved preparation and verify the operating state. The Compose recorder uses `external`, which monitors existing heating without enabling it or writing a setpoint. Release the serial connection from the supplier tool before starting. Do not bypass heater or PCB checks.

```bash
docker compose -f docker/compose.orin.yaml run --rm --name "$ENOSE_ORIN_RUN" recorder
```

Wait for `[rgb] Recording sensors + RGB locally`. Record a short smoke run before collecting the experiment. Use the same Orin clock for any separately logged air/exposure/recovery events (e.g. `date -u +%Y-%m-%dT%H:%M:%S.%NZ`). Do not assign the whole run one smell when it includes transitions. The recorder does not use vision to label smells. Use a new `ENOSE_ORIN_RUN` for every run; existing output is refused.

## Stop safely

Stop with **Ctrl+C once**. The PCB shutdown attempt runs before the NPZ and pairing files are finalized. Wait for `Power-off verified (disabled, duty=0)` and `[rgb] complete`. If the terminal interrupt is not delivered, run `docker stop --timeout 300 ACTUAL_RUN_ID` from a second terminal, with the exact container name from the launch command. The code handles SIGINT and SIGTERM; do not force-kill it. If heater-off is not verified, follow the lab's approved power-isolation procedure. Zero duty does not mean cool. Stop the recorder before disconnecting hardware.

Each sensor reading is appended, flushed and synced to `<run>-rgb/sensors.jsonl` during capture. JPEGs and their host timestamps are written during the run. Clean shutdown exports the NPZ and pairs after the PCB shutdown attempt. A process kill can leave the manifest at `recording`. Heater state requires a separate physical check. Storage/controller behavior during power loss has not been validated.

### Recover an interrupted recording

After the recorder has stopped, run this from the updated checkout with the same client image. This invocation opens no devices. Supply a **new** recovery directory on every attempt.

```bash
docker run --rm --network none \
  -e PYTHONPATH=/workspace/repo -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/workspace/repo:ro" \
  -v "$ENOSE_D1_OUTPUTS:/workspace/outputs" enose-client:d1-max \
  python -m enose.client.recover_recording "/workspace/outputs/${ENOSE_D1_RUN}-rgb" \
  --output-dir "/workspace/outputs/${ENOSE_D1_RUN}-recovered"
```

Recovery reads the original files and writes `sensors.npz`, `pairs.csv` and a `manifest.json` with `status=recovered`. Recovered pair paths are relative to the **recovery directory** and refer to JPEGs in the original run. Keep both directories together. Recovery accepts a complete journal prefix and reports an unterminated final record. It rejects corrupt complete records. Only complete frame-index lines referring to existing, nonempty JPEGs are eligible for pairing. If the camera manifest or frame index is damaged, pass the path to `sensors.jsonl` to recover the sensor NPZ alone.

## Check and archive the dataset

The commands use the D1 Max output variables. For Lynx or USB, set `RUN` and `OUT` to your `ENOSE_ORIN_RUN` and `ENOSE_ORIN_OUTPUTS` instead.

```bash
RUN="$ENOSE_D1_RUN"
OUT="$ENOSE_D1_OUTPUTS"
RGB_DIR="$OUT/$RUN-rgb"
ls -lh "$OUT/$RUN.npz"
sed -n '1,80p' "$RGB_DIR/manifest.json"
head -n 5 "$RGB_DIR/frames.csv" "$RGB_DIR/pairs.csv"
du -sh "$RGB_DIR"
```

Inspect a JPEG in `frames/`; verify it shows the expected **color** view. Check `status` for finalization and inspect `pairing_coverage` separately. A `complete` capture can have zero matches. `fraction` is matched sensor rows divided by exported sensor rows. Coverage is `full`, `partial`, `none`, or `unavailable` (fraction `null` when the denominator or pairing result is missing). Inspect counts and the sign and spread of `delta_ms`. Inspect long gaps before using the run. If either stream stalls for 8 seconds or the RGB device fails, the recorder stops, preserves what it can and marks the manifest `incomplete`. A `recording` status left behind means finalization did not complete. Keep the NPZ and its sibling RGB directory together, plus your exposure event log and preflight report. Do not put captures in Git.

| Output | Meaning |
|---|---|
| `<run>.npz` | Standard e-nose arrays, timestamps, channel names and acquisition metadata. Existing NPZ replay tools still read it. PCB R1–R17 are calibrated ohms, not raw ADC. Without an environmental UART, ambient columns are compatibility defaults, not measurements. |
| `<run>-rgb/frames/` | JPEGs saved from the selected camera; the camera worker writes them independently of the e-nose thread. |
| `sensors.jsonl` | Session header followed by one synced JSON record per sensor reading in acquisition order. |
| `frames.csv` | JPEG index and relative path, host Unix/monotonic timestamps in ns, and decoded pixel dimensions. |
| `pairs.csv` | One row per zero-based `sensor_row` in the NPZ, preserving row order. Includes host sensor clocks, matched JPEG and signed `delta_ms = camera time − e-nose matching time`. Unmatched rows have no frame ID or delta. |
| `manifest.json` | Shared session ID, camera transport/source, clock interpretation, tolerance, counts and completion status. |

The matcher uses nearest **host monotonic** time (default tolerance **50 ms**, configurable via `ENOSE_D1_MAX_SKEW_MS`, `ENOSE_ORIN_MAX_SKEW_MS` for the optional Compose setups, or `--camera-max-skew-ms`, valid `0 < ms ≤ 1000`). A frame can be reused by multiple readings; both original streams remain intact. PCB matching time estimates host serial receipt by subtracting the last measured sample age; legacy uses the host read-return time. The camera clock is stamped after OpenCV returns a decoded frame, so exposure time, USB/driver/decoder buffering, gas transport time and sensor response dynamics are **not** measured by this skew. This is software alignment on one host, not an external-trigger precision claim. Do not widen the tolerance to hide systematic lag. Compare observed skew, expected frame rate, and image contents on the actual rig before recording experimental data.

RTSP adds camera-side encoding, network and decoder delay. **A 50 ms match does not mean the underlying exposure is within 50 ms of the e-nose measurement.** Before walking trials, use a visible timing reference with an independently logged time on the recorder host to measure video latency and jitter under the intended network conditions. Keep that qualification separate from the odor response timing. During recording, log actual air/exposure/recovery events on the recorder host clock and do not infer chemical identity from video or give a mixed run one class label.

## Direct client invocation

If the lightweight client environment is already installed, use the host device paths directly instead of Compose. The example uses D1 Max variables; substitute the serial, output, run and camera source values for Lynx or USB RealSense. The camera flags are for `--live` hardware collection only; there is no camera preview, prediction, or CSV fit in this mode.

```bash
CAMERA_SOURCE="${ENOSE_D1_RTSP_URL:-rtsp://192.168.234.1:8554/front}"
python -m enose.client.main --sensor-backend pcb --port_enose "$ENOSE_D1_SERIAL" \
  --heater-control external --resistance-unit ohm --live --live-rate 5 \
  --record-camera "$CAMERA_SOURCE" --camera-max-skew-ms 50 \
  --record-session "$ENOSE_D1_OUTPUTS/$ENOSE_D1_RUN.npz"
```

5 Hz is the requested sensor polling rate, not a guarantee of every PCB frame. Camera frame cadence depends on actual V4L2 negotiation, USB, decoding and filesystem throughput; the camera has no unbounded write queue. Monitor disk and actual counts. For legacy hardware choose `--sensor-backend legacy` and the verified `--rlow`; the supplied Compose service specifically targets the new PCB.

References: [RealSense D400 product-family data sheet](https://www.realsenseai.com/wp-content/uploads/2022/11/Intel-RealSense-D400-Series-Datasheet-November-2022.pdf), [NVIDIA Jetson Linux camera interfaces](https://docs.nvidia.com/jetson/archives/r35.7.0/DeveloperGuide/SD/CameraDevelopment/CameraSoftwareDevelopmentSolution.html), [official Python image architectures](https://github.com/docker-library/official-images/blob/master/library/python).

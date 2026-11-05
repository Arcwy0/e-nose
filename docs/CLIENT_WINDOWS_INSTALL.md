# Installing the E-Nose client on Windows

This guide covers the **3.3.0 wheel**, PowerShell, and uv. The client acquires
sensors/camera data and talks to a remote server; it does not need Torch, the
VLM, or classifier libraries.

For a server on this PC, follow [SETUP.md](SETUP.md#2-server-environment-the-same-runtime-lock-as-docker).
Keep client and server environments separate because their OpenCV distributions
differ. Upgrade both packages for matching acquisition/UI behaviour.
For the latest source-only controls, update the server and client checkouts
together; reinstalling the same published 3.3.0 wheel does not add those controls.
From the updated repository root, use
`uv run --active --no-project python -m enose.client.main` so the checkout takes
precedence over an older wheel.

## 1. Download and verify

Install uv and use 64-bit Python 3.11 for this client setup. Download these two
assets from [release v3.3.0](https://github.com/Arcwy0/e-nose/releases/tag/v3.3.0):

- `enose-3.3.0-py3-none-any.whl`
- `SHA256SUMS`

In their download directory:

```powershell
$wheelName = "enose-3.3.0-py3-none-any.whl"
$checksumLine = Get-Content .\SHA256SUMS | Where-Object { $_ -match ([regex]::Escape($wheelName) + "$") }
if (@($checksumLine).Count -ne 1) { throw "Missing or ambiguous wheel checksum" }
$expectedHash = ($checksumLine -split "\s+")[0].ToLowerInvariant()
$actualHash = (Get-FileHash -Algorithm SHA256 ".\$wheelName").Hash.ToLowerInvariant()
if ($actualHash -ne $expectedHash) { throw "Wheel checksum mismatch" }
```

The package wheel is pure Python. Dependencies such as NumPy and OpenCV still
need platform-specific native wheels and Windows runtime DLLs. This does not
guarantee installation on every Windows/Python combination; native Windows
hardware/GUI operation remains to be validated on the colleague's machine.

## 2. Create a client-only environment

```powershell
uv venv --python 3.11 .venv-client
.\.venv-client\Scripts\Activate.ps1
uv pip install ".\enose-3.3.0-py3-none-any.whl[client]"
uv pip check
uv run --active --no-project python -c "import enose.client.api, enose.client.live; print('e-nose client OK')"
uv run --active --no-project enose-client --help
```

Use `uv run --active --no-project` so a nearby project file cannot silently
select a different environment. No Git checkout is needed for `enose-client`
or packaged NPZ replay. Repository scripts require a checkout.

The lightweight client dependencies are NumPy, pandas, Pillow, requests,
pyserial, Matplotlib, and desktop OpenCV. FastAPI, Torch, scikit-learn and
Transformers are intentionally absent.

If using a trusted offline/mirror installation, obtain all native dependency
wheels for the target Windows/Python architecture first. With a matching
`requirements-client.txt` and configured local index:

```powershell
uv pip install -r requirements-client.txt
uv pip install --no-deps ".\enose-3.3.0-py3-none-any.whl"
uv pip check
```

The requirements file alone is not an air-gapped wheelhouse.

## 3. Test without hardware

```powershell
uv run --active --no-project enose-client --offline --server http://LAB_SERVER:8016 --preflight
uv run --active --no-project enose-client --offline --server http://LAB_SERVER:8016
```

Replace `LAB_SERVER` with the actual server address. The browser UI is
`http://LAB_SERVER:8016/ui`; test connectivity at `/health`.
No client installation is needed for browser-only classify/train/model-info.
Live sensor data still needs an acquisition client.

Replay a supplier resistance-mode CSV without USB hardware:

```powershell
uv run --active --no-project enose-client --sensor-backend replay --sensor-csv ".\E-NOSE-recording.csv" --server http://LAB_SERVER:8016 --live --headless
```

Replay an existing recorded NPZ session:

```powershell
uv run --active --no-project python -m enose.client.replay ".\session.npz" --server http://LAB_SERVER:8016 --limit 50
```

Replay is read-only acquisition: it sends no heater commands and infers no
chemical labels from filenames.

## 4. Hardware setup and options

Before the first photo/recording cycle, follow
[Client-only training and CSV format](CLIENT_TRAINING.md). It gives complete
CSV headers and exact menu-5 responses for initial fitting or unverified-unit
recovery, then returns to menu 1 without browser interaction or a model path.
Selecting `--resistance-unit ohm` does not add unit metadata to canonical CSVs.

The published 3.3.0 wheel lacks the newer shared baseline/prediction/deployment
controls. Use an updated editable checkout for these features, following
[the checkout installation](CLIENT_QUICKSTART.md#windows-powershell). With the
updated source client, menu 1 checks the active fitted model and unit compatibility
before the photo, then relative models with default `auto` capture verified clean air (default 60 seconds)
after detection and before recording the analyte. No browser or second PowerShell
terminal is needed. Wait for full recovery and stable operating temperature;
only a baseline accepted by the server allows learning to continue. See the
[full procedure](CLIENT_TRAINING.md#6-full-training-cycle-capture-clean-air-in-the-client).

For source-client row predictions with the PCB, without simulation:

```powershell
uv run --active --no-project python -m enose.client.main --port_enose COM3 --server http://LAB_SERVER:8016 --heater-control external --live --headless --prediction-mode row --baseline-policy auto --prediction-confirmations 1 --prediction-output ".\predictions-new.csv"
```

Relative models prompt for verified air only when a new matching baseline is
needed. Models trained with baseline `none` skip capture; no startup flag safely
disables correction on an already relative-trained model. `--baseline-policy
require-existing` never prompts and does not bypass missing calibration. It is
not a no-baseline switch. `--baseline-seconds 60` sets capture duration (10–300).
Menu 1 normally forces a fresh capture; `require-existing` instead reuses a
matching one without prompting and stops if none exists. Menu 14 can capture first.

For fast windows choose `--prediction-mode fast-window --prediction-window 15`;
stable windows use `--prediction-mode stable-window --prediction-window 60`.
The plot's `--live-window` is independent. Menu 14 captures clean air, menu 15
checks recovery and menu 16 changes prediction settings. After a midstream
baseline/context error, stop Live, use menu 14, then restart within the same process.

Every-row CSV diagnostics, with no sensor/camera/heater access:

```powershell
uv run --active --no-project python -m enose.client.main --server http://LAB_SERVER:8016 --predict-csv ".\pcb-labelled.csv" --resistance-unit ohm --csv-target-column smell_label --prediction-output ".\csv-predictions-new.csv"
```

This uses only the saved training reference, not the active live baseline. Each
source row produces a prediction or explicit error; output files cannot already
exist. Live row predictions can be skipped under network load; this offline
workflow instead accounts for every CSV row. It reports labelled right/wrong and
confusion counts, not independent accuracy unless the data is truly independent.
Menu 18 provides the interactive equivalent. UI Classify and menu 6 explicitly
choose diagnostic training or guarded live reference. Menu 5 previews extraction,
supports verified annotations and stages candidates by default; menu 17 evaluates,
promotes or rolls back with explicit confirmation. Menu 19 displays diagnostics.

Review [PCB_ACQUISITION.md](PCB_ACQUISITION.md) before connecting the board.
The default backend is the new binary USB CDC PCB, not the legacy board.
Preflight observes acquisition/status without enabling heating:

```powershell
uv run --active --no-project enose-client --sensor-backend pcb --port_enose COM3 --server http://LAB_SERVER:8016 --preflight --diagnostic-report ".\pcb-preflight.json"
```

Use a new report filename; diagnostic output refuses to overwrite a file.
For the old board select `--sensor-backend legacy`; INFO/STATUS are unavailable
by design. RLOW calibration applies to that legacy conversion, not PCB ohms.
Environmental UART is optional: omit `--port_UART` for R1–R17-only operation.

The default heater mode `external` preserves the supplier-set PI target and
monitors heating. Close the supplier GUI before our client opens the same COM
port. Explicit client heating requires `--heater-control client`; its defaults
are a 300°C target, 350°C host trip guard, and 1800-second limit. These are not
certified board safety ratings.

On graceful exit, the client requests heater disable and verifies fresh zero
duty; firmware cooldown is not an immediate cut-off. USB loss, process kill,
host crash and power failure cannot guarantee shutdown without a firmware
watchdog/interlock. `OFF UNVERIFIED` is not a safe-off confirmation.

For **all options and menu controls**, use the
[client README](../enose/client/README.md). Important groups include:

| Group | Flags |
|---|---|
| Acquisition | `--sensor-backend`, `--port_enose`, `--baud_enose`, `--resistance-unit`, `--rlow`, optional `--port_UART` |
| Replay / simulation | `--sensor-csv`, `--replay-speed`, `--offline` |
| Diagnostics | `--preflight`, `--preflight-seconds`, `--diagnostic-report` |
| Heating | `--heater-control`, `--heater-target-c`, `--heater-max-c`, `--heater-max-seconds`, `--heater-shutdown-timeout` |
| Vision deadlines | `--vision-timeout`, `--scene-timeout` |
| Live recording | `--live`, `--headless`, `--live-rate`, `--live-classify`, `--live-http-timeout`, `--prediction-confirmations`, `--record-session` |
| Prediction/baseline | `--prediction-mode`, `--prediction-window`, `--prediction-interval`, `--baseline-policy`, `--baseline-seconds`, `--prediction-output` |
| Every-row CSV diagnostic | `--predict-csv`, `--csv-target-column`, `--recording-date`, `--prediction-output` |

Example offline CPU-server timing test:

```powershell
uv run --active --no-project enose-client --offline --server http://LAB_SERVER:8016 --vision-timeout 180 --scene-timeout 240
```

Those are request deadlines, not a guaranteed inference time. Before standalone live
baseline-dependent predictions, capture current clean air after a new
board/session or server restart. PCB ohms and legacy scaling must not be mixed
without verified conversion and compatible training provenance.

## Troubleshooting

| Symptom | Check |
|---|---|
| Classifier/Torch dependencies install on the client | Use the current wheel's `[client]` extra in a clean client-only environment. |
| No native dependency wheel / compiler requested | Confirm 64-bit Python 3.11 and the target platform; the universal package wheel does not make its dependencies universal. |
| DLL load failed on Torch/OpenCV | Install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe); do not mix headless and desktop OpenCV. |
| `No module named enose` | Activate `.venv-client` and use `uv run --active --no-project`. |
| COM port unavailable | Check Device Manager; close the supplier GUI or another process owning the port. |
| Detection timeout | Increase client deadlines and distinguish timeout from an empty detection response; CPU can be slow. |
| Baseline/unit mismatch | Declare actual units and reacquire clean air for the current session. |
| No predictions after training | Browser training stages a candidate by default; explicitly promote it after evaluation. |

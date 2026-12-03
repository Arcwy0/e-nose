# enose/client — Client commands and options

Reference for **3.4.0**. The hardware/API client runs separately from the
server; it needs neither Torch, Florence weights nor a GPU. Install it using
[Client quickstart](../../docs/CLIENT_QUICKSTART.md) or the
[Windows wheel guide](../../docs/CLIENT_WINDOWS_INSTALL.md).

`enose-client`, `python -m enose.client.main`, and, from an installed checkout,
`python scripts/run_client.py` use the same parser. Wheel-only installations
have no repository `scripts/` directory. Run `enose-client --help` to check
which options your installed version supports.

Use the matching server version: older servers may ignore `baseline_reference`
or omit `baseline_context`.

## Choose an acquisition source

The default is the **new PCB**, not the original ASCII/ADC board.

```bash
# New PCB: firmware-calibrated resistance, default ohms, 250000 baud
enose-client --port_enose /dev/ttyACM0 --server http://SERVER:8016

# Legacy: host ADC conversion, 9600 baud; use the experiment's RLOW
enose-client --sensor-backend legacy --port_enose /dev/ttyUSB0 --rlow 0.1 --server http://SERVER:8016

# Simulation: no serial ports or heater commands
enose-client --offline --server http://SERVER:8016

# Supplier Rs CSV: recorded readings, no USB or heating
enose-client --sensor-backend replay --sensor-csv /path/to/recording.csv --live --headless --server http://SERVER:8016
```

On Windows use COM ports and the active uv environment, for example:

```powershell
uv run --active --no-project enose-client --port_enose COM3 --server http://SERVER:8016
```

Environmental UART is optional for both physical boards. Without it the
22-key transport uses `T=21`, `H=49`, `CO2=400`, `H2S=0`, `CH2O=5`: these are
**unmeasured defaults**. A 17-feature model ignores them. PCB heater temperature
is separate metadata, never ambient `T`.

## Complete CLI reference

Defaults below come from `main.build_parser()` and `enose/config.py`.
Paths are relative to the client process's working directory.

### Connection and acquisition

| Option | Default | Meaning |
|---|---|---|
| `-h`, `--help` | — | Print help and exit without connecting |
| `--server URL` | `http://localhost:8080` | Server base URL, without `/ui` |
| `--sensor-backend {pcb,legacy,replay}` | `pcb` | New binary USB CDC, original ASCII/ADC, or supplier CSV playback |
| `--port_enose PORT` | interactive selection | Physical serial port; replay must not use serial ports |
| `--port_UART PORT` | omitted | Optional separate environmental UART |
| `--baud_enose N` | PCB `250000`; legacy `9600` | Hardware serial baud, not sampling rate |
| `--baud_UART N` | `9600` | Environmental UART baud |
| `--resistance-unit {ohm,kohm,mohm}` | `ohm` | PCB/replay output units; `mohm` means megaohms here; does not rescale legacy conversion |
| `--rlow VALUE` | `ENOSE_RLOW`, otherwise `1.0` | Positive finite load resistance for **legacy only**, in the experiment's units |
| `--offline` | off | Synthetic sensors; incompatible with `--sensor-csv` |
| `--sensor-csv PATH` | omitted | Supplier Rs-mode CSV, required with replay; no labels inferred |
| `--replay-speed N` | `1.0` | CSV time multiplier; `0` removes time gating, while polling still limits reads |

`--resistance-unit` converts supplier `rs_ch*_ohm` values once. It never
establishes the units of an old model or arbitrary canonical `R1`–`R17` CSV.
Verified model/input units must match; unverified legacy units block PCB
prediction/history merging. Do not change units merely to bypass that check.
For canonical CSV training, supply a `resistance_unit` column on every row;
`--resistance-unit ohm` does not annotate the uploaded file.

**First model / unit-error recovery without the browser:** use
[Client-only training and CSV format](../../docs/CLIENT_TRAINING.md).
It lists every required field and the exact menu-5 responses, including why
backed-up replacement needs merge `n` and immediate activation needs candidate
`n`. A fresh single-smell menu-1 capture cannot initialize the classifier.

### Capture and vision deadlines

| Option | Default | Meaning |
|---|---|---|
| `--camera N` | `0` | Camera index; opened only for vision workflows |
| `--time N` | `60` | Recording duration, seconds |
| `--samples N` | `100` | Target unique readings per recording, not a guarantee |
| `--vision-timeout SECONDS` | `ENOSE_VISION_TIMEOUT`, otherwise `30` | Object-detection HTTP deadline |
| `--scene-timeout SECONDS` | `ENOSE_SCENE_TIMEOUT`, otherwise `60` | Scene-description HTTP deadline |

For a slow CPU VLM, try `--vision-timeout 180 --scene-timeout 300` initially.
These are request budgets, not measured latency guarantees; increasing them
does not speed up inference. Florence must be loaded on the server. A bottle's
appearance cannot establish whether its contents are acetone.

### Preflight and diagnostics

| Option | Default | Meaning |
|---|---|---|
| `--preflight` | off | Connect, inspect acquisition/server compatibility, print diagnostics, then exit; no camera/VLM inference |
| `--preflight-seconds SECONDS` | `3.0` | Observation period; serial/HTTP waits can extend total runtime |
| `--diagnostic-report PATH` | omitted | Save JSON with preflight or menu 13; refuses to overwrite an existing file |

Preflight reports units, identity, freshness, read/fault counters, sample rate
and model compatibility. Only the new PCB receives INFO/STATUS requests;
legacy has neither. Preflight never enables heating, but PCB disconnect still
requests heater-off. It is not a passive observer of an externally heated board.

```bash
enose-client --port_enose /dev/ttyACM0 --preflight --diagnostic-report outputs/preflight-01.json --server http://SERVER:8016
```

### PCB heater policy

| Option | Default | Meaning |
|---|---|---|
| `--heater-control {external,client}` | `external` | Preserve supplier-prepared PI settings, or explicitly enable heating here |
| `--heater-target-c CELSIUS` | `300` | Integer PI setpoint, written only when enabling through this client |
| `--heater-max-c CELSIUS` | `350` | Host trip temperature, **not a certified hardware limit** |
| `--heater-max-seconds SECONDS` | `1800` | Maximum host-monitored heating session |
| `--heater-shutdown-timeout SECONDS` | `240` | Controlled cooldown deadline including lock waiting; in-flight serial I/O may finish later |

Limits must be finite, with `0 < target < maximum <= 32767` and positive
deadlines. Software acceptance does not establish thermal safety. Client
heating requires calibrated, fault-free feedback and normal PI mode; fixed-duty
operation is unsupported. No flash settings, calibration or gains are written.

`external` never enables heating or changes the setpoint. Close the supplier's
tool before opening the same port here. Our client monitors existing heating
and requests shutdown on exit in **both** modes. `client` starts PI heating
after connection; it is refused in offline/replay/preflight modes. Menu 11
asks for `yes`. The local plot's **Enable PI heater** button enables directly
with the configured policy; there is no additional confirmation dialog.

On normal exit, exceptions, Ctrl+C/SIGINT, SIGTERM and supported SIGBREAK,
cleanup requests disable and waits for fresh confirmation of disabled state
**and zero duty**. Disable ramps down; it is not an emergency cut-off.
`OFF UNVERIFIED` means off was not confirmed. Zero duty does not mean cool.
USB loss, forced kill, host/power failure cannot guarantee off: the supplied
firmware documents no host-loss watchdog. See
[PCB safety limits](../../docs/PCB_ACQUISITION.md#conversion-and-configuration).

### Live display, publication and recording

| Option | Default | Meaning |
|---|---|---|
| `--live` | off | Skip menu and start live acquisition/publication |
| `--live-rate HZ` | `5.0` | Requested client polling/publication cadence, not MCU stream/export rate |
| `--live-window SECONDS` | `60.0` | Local plot rolling window |
| `--live-baseline` | off | Subtract initial baseline **on local plot only**; does not set server clean-air baseline |
| `--live-classify` | off | Request predictions for published samples |
| `--prediction-mode {row,fast-window,stable-window}` | omitted | Explicit selection enables prediction; legacy `--live-classify` selects row mode |
| `--prediction-window SECONDS` | fast `15`; stable `60` | Aggregation window: fast >3 and <=120 s; stable >5 and <=300 s; unrelated to plot `--live-window` |
| `--prediction-interval SECONDS` | row: each published sample; windows: `1` | Finite request interval; row permits `0`, windows require >0; not the acquisition or MCU rate |
| `--baseline-policy {auto,require-existing}` | `auto` | For relative models, prompt for verified air when needed, or require an already matching capture without prompting |
| `--baseline-seconds SECONDS` | `60` | Clean-air capture duration, range `10`–`300`; does not change analyte `--time` |
| `--prediction-output PATH` | omitted | New CSV for prediction results; refuses to overwrite an existing file |
| `--live-label LABEL` | omitted | Operator session tag; does not automatically train the model |
| `--live-http-timeout SECONDS` | `2.0` | Live request deadline, separate from vision deadlines |
| `--headless` | off | No local plot; print predictions/errors and publish to server. Agg also selects headless behavior |
| `--prediction-confirmations N` | `2` | Consecutive matching network predictions before local confirmation; adds delay |
| `--record-session PATH` | omitted | Journal each reading and export to a new NPZ with live mode or menu 8 |
| `--record-camera SOURCE` | omitted | With `--live --record-session`, record RGB and e-nose pairs from a V4L2 device or an `rtsp://` URL. Saved locally; no e-nose server or inference |
| `--camera-max-skew-ms MS` | `50` in RGB mode | Maximum absolute software timestamp difference for a pair; `0 < MS ≤ 1000` |

Start with the [AgiBot D1 Max dataset workflow](../../docs/ORIN_RGB_RECORDING.md#agibot-d1-max-primary-workflow)
for the built-in front camera over RTSP. The guide also covers the optional
DEEP Robotics Lynx RTSP and offline Unitree/USB RealSense setups.

Local acquisition/recording runs before HTTP. A bounded latest-sample queue
prevents slow HTTP from blocking it; skipped network frames remain locally
without predictions. This does not guarantee recording every MCU frame.
NPZ includes units/acquisition metadata, network latency, candidate predictions
and confirmation flags. New optional arrays include `prediction_mode`,
`prediction_errors`, `provisional` and `measurement_latency_seconds`.
Graceful shutdown cancels queued predictions; an in-flight HTTP request may
outlive its bounded join. Its callbacks are detached before CSV closure and
session finalization; this does not kill a server-side request. The recorder syncs every sensor reading to `<run>.npz.jsonl` and writes the NPZ
on graceful exit. Live and RGB recording share the run name and reject an
existing NPZ, journal or RGB directory. After an interrupted Live run, recover
the recorded prefix locally into a new directory with
`python -m enose.client.recover_recording <run>.npz.jsonl --output-dir <new-directory>`.
The journal survives export. On filesystems with hard links (and on Windows),
the completed NPZ appears atomically. On other filesystems a forced stop
during the final exclusive copy can leave a partial NPZ. Recovery always
writes a new file. See the [RGB recovery procedure](../../docs/ORIN_RGB_RECORDING.md#recover-an-interrupted-recording)
for camera recordings.

```bash
enose-client --port_enose /dev/ttyACM0 --live --headless --live-classify --record-session outputs/session-01.npz --server http://SERVER:8016
```

Baseline capture and prediction windows are independent. `row` classifies one
reading; `fast-window` aggregates short bins and can report provisional results;
`stable-window` rejects transitioning data and classifies a stable median. All
three use the active model's saved baseline representation. A model trained with
`none` skips clean-air capture; there is no inference-only no-baseline switch.
`two_stage` requires `logratio`.

For relative models, menu 3 and Live reuse only a matching current baseline;
otherwise default policy `auto` asks for verified clean air before capture.
`require-existing` never prompts and does not bypass missing-baseline errors.
It applies to the current running client's session; restarting the client
creates a new session, so a capture from another process cannot satisfy it.
Menu 1 with default `auto` deliberately requests fresh air for each relative-model
cycle; `require-existing` instead validates/reuses a matching capture without
prompting and stops if none exists. Menu 14
captures air explicitly; menu 15 checks recovery. The binding includes board,
critical configuration, connection segment and client session. If it changes
during Live, stop streaming, use menu 14, then restart Live in the same process.
The client never guesses that early measurements are air. Local
`--live-baseline` remains unrelated plot subtraction.

Windows PowerShell, updated checkout with its client environment activated:

```powershell
# Individual readings; none models skip air, relative models prompt when needed
uv run --active --no-project python -m enose.client.main --port_enose COM3 --server http://SERVER:8016 --heater-control external --live --headless --prediction-mode row --prediction-confirmations 1 --prediction-output ".\predictions-row.csv"

# Short aggregation; provisional output is not a stable-response guarantee
uv run --active --no-project python -m enose.client.main --port_enose COM3 --server http://SERVER:8016 --heater-control external --live --headless --prediction-mode fast-window --prediction-window 15 --prediction-interval 1
```

Headless mode prints prediction/status updates. Local acquisition precedes HTTP;
row mode does not promise a prediction for every MCU frame. For a saved CSV,
use the every-row diagnostic workflow below rather than timed sensor replay.

## Menu and browser equivalents

Interactive workflows connect the selected sensor first; use `--offline`
for remote CSV/manual/model functions when no hardware is connected.

| Menu | Action | Browser equivalent / requirement |
|---|---|---|
| 1 | Full vision + smell training cycle; integrated clean-air capture for relative models | Fitted active model, compatible units, camera + sensor or simulation; Florence required; not browser CSV training |
| 2 | Vision only | Camera; Florence required |
| 3 | Current smell | Selected row/fast/stable mode with shared baseline handling |
| 4 | Model information | Model Info |
| 5 | CSV preview and learning | Train; extraction settings, annotations, staging and historical merge |
| 6 | Manual 17/22-value input | Explicit saved-training diagnostic or guarded live reference, like Classify |
| 7 | Visualizations and analysis | Metrics/drift in UI; full plot generation via API |
| 8 | Live stream | Live displays it; browser cannot open client USB ports |
| 9 | Reclassify recorded NPZ | Packaged replay; no browser NPZ upload |
| 10 | Change legacy RLOW | No browser calibration control; refused for PCB/replay |
| 11 | Start monitored PCB PI heating | Explicit local confirmation; no HTTP/browser enable control |
| 12 | Stop heater and verify zero duty | Local CLI/plot only; browser heater diagnostics are read-only |
| 13 | Preflight / optional JSON report | Browser downloads server/live diagnostics, not local serial preflight |
| 14 | Capture clean-air baseline | Live → Set clean-air baseline; local capture needs no browser |
| 15 | Check recovery | Live recovery check using current binding |
| 16 | Prediction mode and options | Select row/fast/stable, aggregation duration and request interval |
| 17 | Model management | List/evaluate candidates, explicitly promote or restore a rollback snapshot |
| 18 | Every-row offline CSV predictions | Saved-training diagnostic; writes each source row or its error |
| 19 | Server diagnostics | Read-only health/model/live-buffer/drift reports |
| 0 | Exit with cleanup | Closing browser does not stop client/heater |

Menu 5 defaults to `smell_label`. It previews the exact upload/extraction
settings before asking permission to fit. Historical merging and candidate
staging default on; promotion is a separate menu-17 action. For a client-only
initial pipeline test, the documented baseline-`none` recipe remains available.

In the updated source client, menu 1 checks the active fitted model and unit
compatibility before taking a photo. Relative modes (`delta`, `ratio`,
`logratio`) with default `auto` require verified-clean-air confirmation and a separate
stable capture (`--baseline-seconds`, default 60) before analyte recording. The client applies it to the
server with the same acquisition/session identity and proceeds only when
`applied: true`. Failed capture or observed identity changes stop learning.
Mode `none` explicitly skips this step. Heater controls are unchanged.
See [the complete baseline procedure](../../docs/CLIENT_TRAINING.md#6-full-training-cycle-capture-clean-air-in-the-client).
Local `--live-baseline` never substitutes for a server baseline.

Menu 5 and browser Train support extraction preview, row annotations, recording
date/identity and plateau parameters. Menu 17 and Model Info support paired
independent comparison, promotion and rollback. Direct API
training defaults to immediate update for compatibility; staging is separate
from history merging. See the
[training workflow](../../docs/PCB_ACQUISITION.md#preview-annotation-evaluation-and-deployment).

## Offline every-row CSV diagnostics

These commands open no sensor, camera or heater. They still need the server's
active fitted model. They classify each source row against its **saved training
reference**, not any active live baseline, and never train or promote a model.

| Option | Default | Meaning |
|---|---|---|
| `--predict-csv PATH` | omitted | Predict every source CSV row, then exit |
| `--csv-target-column NAME` | `smell_label` | Optional ground-truth column for right/wrong and confusion counts |
| `--recording-date YYYY-MM-DD` | omitted | Acquisition date for supplier time-only CSVs |

```powershell
uv run --active --no-project python -m enose.client.main --server http://SERVER:8016 --predict-csv ".\pcb-labelled.csv" --resistance-unit ohm --csv-target-column smell_label --prediction-output ".\pcb-predictions.csv"
```

Use a new output filename. Canonical annotated rows retain their declared units;
the unit option supplies verified units for otherwise unannotated rows and
selects supplier-output conversion. It does not repair incorrect annotations.
Rejected/faulted source rows remain explicit errors in the output, not dropped
successful predictions. The terminal reports successful right/wrong counts and
truth-to-prediction mistakes when labels exist; errors are reported separately.
Results on training data are diagnostics, not independent validation.

Manual UI Classify and client menu 6 default to this same offline diagnostic
reference. Their live-reference selection requires the current acquisition and
session binding for a relative model; it never silently borrows another board's
air reference. Baseline mode `none` needs no air reference in either mode.

## Two kinds of replay

`--sensor-backend replay --sensor-csv PATH` streams supplier Rs CSV as a sensor.
NPZ replay reclassifies canonical stored values without unit conversion,
forwarding their saved units to `/smell/test_console` with explicit
`baseline_reference=training`:

```bash
python -m enose.client.replay outputs/session-01.npz --server http://SERVER:8016 --rate 10 --limit 500
```

NPZ options: positional `path`, `--server`, `--rate` (10 Hz; 0 = no throttling),
`--limit` (0 = all), `--timeout` (5 s), `--quiet`. Menu 9 and checkout wrapper
`scripts/replay.py` use this packaged implementation.
This is an offline diagnostic against the current model's saved training
reference. Replay neither reuses a recorded clean-air baseline nor borrows,
invalidates or modifies the active live baseline. Results may differ from the
original recorded live predictions, which used their session's reference and
possibly a different model or prediction mode. Comparing them is not an
independent accuracy estimate.

## Modules

`pcb.py` / `pcb_protocol.py` handle USB CDC; `pcb_replay.py` supplies the factory
and CSV replay. `sensors.py` retains legacy/synthetic acquisition. `heater.py`
/ `lifecycle.py` implement monitored PI and cleanup; `preflight.py` reports
diagnostics. `api.py`, `pipeline.py`, `webcam.py`, `live.py`, `session.py`,
`replay.py`, `main.py` handle HTTP, workflows, camera, streaming and entry points.

For serial permissions and headless Docker mapping see
[Client quickstart](../../docs/CLIENT_QUICKSTART.md). Physical USB timing,
thermal behavior and native Windows execution still need field validation.

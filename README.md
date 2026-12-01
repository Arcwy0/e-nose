# E-Nose — Vision + Smell Multimodal Classification

A robotic olfaction system combining **Florence-2** vision with a **17-channel electronic nose** and five optional environmental channels. Smell models can use R1–R17 only. The **AgiBot D1 Max** is the primary target for paired RGB and e-nose dataset collection; Unitree Go-1 and DEEP Robotics Lynx remain optional platforms.

## Architecture

```
┌─────────────────────────────────────────────────────┐
│  FastAPI Server  (GPU machine / Docker)             │
│  ├── Florence-2 VLM   (object detection)            │
│  └── BalancedRF classifier  (smell classification)  │
└──────────────────┬──────────────────────────────────┘
                   │ REST / JSON
┌──────────────────▼──────────────────────────────────┐
│  Client  (laptop / robot)                           │
│  ├── PCB USB CDC / legacy UART (env optional)     │
│  ├── WebcamHandler (OpenCV capture)                 │
│  └── TrainingPipeline (interactive CLI)             │
└─────────────────────────────────────────────────────┘
```

## Quick start

**Collect a dataset:** Start with the [AgiBot D1 Max front-camera workflow](docs/ORIN_RGB_RECORDING.md#agibot-d1-max-primary-workflow). It pairs the built-in RTSP camera with the USB e-nose using the [D1 Max Docker preset](docker/compose.d1-max.yaml). No model server or robot motion commands are required. The same guide covers the optional Lynx and USB RealSense setups.

> **First time on this machine?** Read [`docs/SETUP.md`](docs/SETUP.md) —
> it walks through isolated environments, locked installation, Florence-2 download, and
> `.env` setup. The steps below assume that's done.

### Install the server — one lock for Docker, pip, and uv

Use **64-bit Python 3.10–3.12** on Windows/Linux; Python 3.10 matches Docker.
`requirements-server.txt` locks the complete runtime, including Torch
**2.4.1+cu124**, torchvision **0.19.1+cu124**, Transformers **4.44.2**, and
tokenizers **0.19.1**. Keep the server and hardware client in separate environments.

**Windows PowerShell, fresh server environment:**

```powershell
uv venv --python 3.10 .venv-server
.\.venv-server\Scripts\Activate.ps1
uv pip sync --python .venv-server requirements-server.txt
uv pip install --python .venv-server --no-deps -e .
uv pip check --python .venv-server
```

**Linux, fresh server environment:**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade "pip==24.3.1"
python -m pip install -r requirements-server.txt
python -m pip install --no-deps -e .
python -m pip check
```

**uv alternative, same runtime versions:**

```bash
uv venv --python 3.10 .venv
uv pip sync --python .venv requirements-server.txt
uv pip install --python .venv --no-deps -e .
uv pip check --python .venv
```

Use `uv pip sync` with this lock; `uv sync` is not the documented installation
path. Activate the environment before the commands below. Docker installs
this same lock and retains **FlashAttention 2.7.3**. Native Windows, or Linux
without a CUDA compiler, uses the tested eager-attention fallback. Native Linux
CUDA extension installation is described in [`docs/SETUP.md`](docs/SETUP.md#flashattention-and-platform-differences).

For an existing installation, create a fresh environment from the lock rather
than upgrading individual ML libraries.
Use [release v3.3.0](https://github.com/Arcwy0/e-nose/releases/tag/v3.3.0) for
PCB acquisition, configurable monitored heating, backend-aware preflight,
CSV previews, and staged model deployment. It retains the v3.2.2 Florence fixes.
Update both server and client; the dependency lock is unchanged. Older wheels
do not contain the new PCB workflow.

Florence weights, trained smell models, and experimental datasets are separate
from the wheel and source checkout. Follow the [download instructions](docs/SETUP.md#3-florence-2-large-model-files)
and [migration guide](docs/MIGRATION.md) when moving PCs.

### 1 — Server (classifier only, no GPU / VLM required)

```bash
# Start without Florence-2 — all smell endpoints work normally
ENOSE_NO_VLM=1 python scripts/run_server.py
# Or with auto-reload for development:
ENOSE_NO_VLM=1 python scripts/run_server.py --reload
```

Windows PowerShell:

```powershell
$env:ENOSE_NO_VLM = "1"
uv run --active --no-project enose-server --host 0.0.0.0 --port 8016
```

Open **http://localhost:8080/ui** for the default port, or
**http://localhost:8016/ui** for the PowerShell example.

### 2 — Server (full, with VLM)

```bash
unset ENOSE_NO_VLM
python scripts/verify_server_environment.py --vlm
python scripts/run_server.py
```

Windows PowerShell:

```powershell
$env:ENOSE_NO_VLM = "0"
uv run --active --no-project python scripts/verify_server_environment.py --vlm
uv run --active --no-project enose-server --host 0.0.0.0 --port 8016
```

Requires Florence-2 weights at `model/Florence-2-Large/`. The verification command
checks library versions, runs real server startup, and generates a caption.
Some official downloads omit `merges.txt`; the loader reconstructs missing
slow-tokenizer files from that snapshot's own `tokenizer.json`. The model folder
must be writable for this one-time recovery. Separate `added_tokens.json` and
`special_tokens_map.json` files are not required for the official snapshot.
See [Florence model files](docs/FLORENCE_MODEL_FILES.md) for why folders differ,
the pinned download command, and repair/export instructions for existing installs.
Use `--device cpu` or `--device cuda` to select the verification device explicitly.
CPU inference is supported; a CUDA GPU improves latency. Set `--host 127.0.0.1`
for access only from this PC, or `0.0.0.0` for LAN access. If a port is busy,
choose another with `--port`; remote clients connect to the PC's IP, not `0.0.0.0`.

Docker uses the same runtime lock:

```bash
docker build -t enose-server -f docker/Dockerfile-cu124 .
docker run --rm --gpus all -p 8016:8080 -v "$PWD":/app -w /app \
  -e PYTHONPATH=/app -e ENOSE_NO_VLM=0 enose-server python scripts/run_server.py
```

For Docker smell-only mode, omit `--gpus all` and set `ENOSE_NO_VLM=1`.
For an explicitly CPU-isolated run, also use `--runtime runc`,
`-e NVIDIA_VISIBLE_DEVICES=void`, and `-e CUDA_VISIBLE_DEVICES=`; the default
NVIDIA runtime may expose GPUs even without `--gpus`. Use one server worker.
The API has no built-in authentication; keep it behind a trusted network/proxy.

### 3 — Client (offline / simulated sensors)

Install the lightweight client in a **separate environment** first:
[client quickstart](docs/CLIENT_QUICKSTART.md) or
[Windows wheel setup](docs/CLIENT_WINDOWS_INSTALL.md). All options, defaults,
menu items and browser equivalents are in the
[complete client reference](enose/client/README.md#complete-cli-reference).
The installed `enose-client` command works without a checkout; `scripts/`
commands below require one. The wheel also installs `enose-server`.

Before the first hardware training cycle, initialize a compatible model through
**client menu 5**. Follow [client-only first training and CSV format](docs/CLIENT_TRAINING.md)
for the exact prompt answers, full R1–R17 examples, required unit/label metadata,
and recovery from unverified historical units. No UI or client model path is
required. A single-smell menu-1 capture cannot initialize a fresh classifier.

```bash
python scripts/run_client.py --offline --server http://localhost:8080
```

### 4 — Client (hardware)

```bash
# New PCB (default backend): USB CDC, 250000 baud, calibrated ohms
python scripts/run_client.py --port_enose /dev/ttyACM0 --server http://localhost:8080

# Old board: retain ADC conversion, RLOW, and optional environmental UART
python scripts/run_client.py --sensor-backend legacy --port_enose /dev/ttyUSB0 --port_UART /dev/ttyUSB1 --server http://localhost:8080

# Real measurements from a desktop CSV, no physical sensor required
python scripts/run_client.py --sensor-backend replay --sensor-csv /path/to/recording.csv --live --headless --server http://localhost:8080

# Diagnostic only: legacy backend never receives binary INFO/STATUS commands
python scripts/run_client.py --sensor-backend pcb --port_enose /dev/ttyACM0 --preflight --diagnostic-report outputs/preflight.json

# Explicit opt-in PI heating (target/max are deg C, no flash writes)
python scripts/run_client.py --port_enose /dev/ttyACM0 --heater-control client --heater-target-c 300 --heater-max-c 350
```

The PCB/replay default unit is **ohm**. `--resistance-unit kohm` or `mohm`
requests an explicit conversion; legacy `--rlow` scaling is unchanged. Do not
guess the historical model's units. Verified units are persisted with new
models; incompatible or unverified PCB/model units block prediction and
historical merging instead of silently rescaling. Back up models/history before
choosing replacement training. Unlabelled CSVs can be replayed but cannot train.

See [PCB acquisition and replay](docs/PCB_ACQUISITION.md) for setup, metadata,
UI diagnostics, limitations, and software-only validation. PCB heating defaults
to `--heater-control external`: use settings prepared in the supplier's tool,
close that tool, then connect here. This mode does not enable heating or write
a setpoint. Both PCB modes request controlled heater shutdown on client exit.
Zero duty is reported only after fresh firmware confirmation. Host crashes,
USB loss, power loss, and forced kills cannot guarantee off with this firmware.

The Train tab previews labels and retained/rejected windows before fitting.
Candidate staging keeps the active model/history unchanged until explicit
promotion; rollback snapshots preserve the previous pair. Historical merging
remains the default data policy. Independent validation may be unavailable for
single-exposure data; the UI reports this instead of row-split accuracy.

### 5 — Remote clients (colleagues on the LAN or a private tunnel)

Point `--server` at whatever base URL the server is reachable at (LAN
IP, VPN, private TCP tunnel — see [`docs/SERVER_CLIENT_GUIDE.md`](docs/SERVER_CLIENT_GUIDE.md)
for Docker pass-through and other deployment notes). The client-side
command is identical to the local case above, just with a different
`--server` value.

## Testing without any hardware

| What you want | How |
|---|---|
| Classify a single sample | Browser UI → **Classify** tab, paste 17 resistance values or all 22 values |
| Classify via API | `POST /smell/test_console` with `values` (17 or 22 numbers) and actual `resistance_unit` for verified-unit models |
| Train on CSV data | Browser UI → **Train** tab, upload/paste CSV |
| Train via API | `POST /smell/learn_from_csv` |
| Simulate full pipeline | `python scripts/run_client.py --offline` |
| Live stream to UI | Client: `--live` · UI: **Live** tab |
| Replay a recorded session | `python scripts/replay.py session.npz --server http://…` |

For continuous labelled recordings, use the UI's **Stable plateaus** profile
with **Balanced RF + baseline** and **Log ratio to clean air**. It removes
transition/recovery leakage and supports R1–R17-only datasets. See
[`docs/MODEL_IMPROVEMENTS.md`](docs/MODEL_IMPROVEMENTS.md) for the live-baseline
workflow and independent-session benchmark.

**Full-cycle clean air (updated source client):** menu 1 checks active-model
readiness and units before taking a photo. After detection, relative models
(`delta`, `ratio`, `logratio`) with default `auto` ask for verified, recovered clean air at stable
operating temperature and collect a separate 60-second baseline before the
analyte. Learning proceeds only after the server accepts it; mode `none` skips
this step. No browser or manual HTTP request is needed. See
[the client-only procedure](docs/CLIENT_TRAINING.md#6-full-training-cycle-capture-clean-air-in-the-client).
The current source also shares baseline handling across menu 3 and Live, adds
menu 14 for capture and menu 15 for recovery, and skips capture for `none` models.
`--baseline-policy auto` prompts for verified air when needed; `require-existing`
never prompts and does not bypass calibration. These improvements are not in the
published **3.3.0 wheel**. `--live-baseline` remains plot-only.
For menu 1, `require-existing` reuses a matching current-session baseline instead
of requesting the default fresh capture; capture first with menu 14 if needed.

**Prediction modes (updated source):** `--prediction-mode row`, `fast-window`
or `stable-window` selects individual readings, short provisional aggregation,
or stability-gated medians. `--prediction-window` is independent of the plot's
`--live-window`. Menu 16 changes these controls; menu 17 handles candidate
evaluation/promotion/rollback, menu 18 predicts every CSV row, and menu 19 shows
diagnostics. Menu 5 previews extraction/annotations before fitting and retains
historical merging by default.

Windows PowerShell, updated checkout with its client environment activated:

```powershell
uv run --active --no-project python -m enose.client.main --port_enose COM3 --server http://SERVER:8016 --heater-control external --live --headless --prediction-mode row --baseline-policy auto --prediction-confirmations 1

uv run --active --no-project python -m enose.client.main --server http://SERVER:8016 --predict-csv ".\pcb-labelled.csv" --resistance-unit ohm --prediction-output ".\predictions-new.csv"
```

CSV diagnostics open no sensor/camera/heater and use the saved training reference,
not a current live baseline. Every source row produces a result or explicit error;
existing output files are never overwritten. Manual UI Classify and client menu 6
offer that same labelled diagnostic reference or explicitly guarded live reference.
See [all flags and menu controls](enose/client/README.md#complete-cli-reference).

## Live streaming, drift, and replay

* **Client — live dashboard:** run the client with `--live` (or pick menu
  option 8) to open a matplotlib window and publish latest samples to the UI.
  Add `--headless` for terminal predictions/server publication without a local plot. Local recording precedes HTTP;
  slow network inference may skip published frames without blocking capture.
  ```bash
  python scripts/run_client.py --offline --live --live-classify \
      --live-label coffee --record-session runs/coffee_2026-04-23.npz
  ```
* **UI — Live tab:** polls `/sensor/live/recent` once per second and draws
  R-sensor / env / confidence charts plus a drift panel comparing the live
  buffer against the training distribution.
* **`python -m enose.client.replay`** (or checkout `scripts/replay.py`) reads a `.npz` recorded by `--record-session`
  and re-runs it through `/smell/classify` so you can verify that a saved
  session still predicts the expected label after a retrain.
* **Out-of-distribution indicator:** every `/smell/classify` response now
  includes an `ood` block (score, nearest centroid, status). The UI
  renders it as a green / yellow / red badge above the result.
* **Per-class metrics:** `/smell/model_info` returns metrics from an independent
  group holdout when possible. Otherwise accuracy is null and the UI explains
  why generalization is not estimable; a row split is not substituted.
* **New plots** from `/smell/visualize_data`: per-class feature importance
  (one-vs-rest F-ratio heatmap) and calibration / reliability diagram with
  Expected Calibration Error (ECE).

## Package layout

```
enose/
├── config.py              — all constants and paths
├── classifier/            — BalancedRFClassifier, XGBOdorClassifier
├── server/                — FastAPI app, routes, state
├── client/                — sensors, webcam, API client, pipeline, CLI
├── visualization/         — matplotlib plot functions
├── vision/                — Florence-2 loader + GPU helper
└── utils/                 — CSV I/O helpers

scripts/
├── run_server.py          — uvicorn launcher
├── run_client.py          — client entry point
├── verify_server_environment.py — locked versions + real VLM startup/inference
└── smoke_test.py          — AST + export validation

docs/
├── CHEMIST_GUIDE.md       — step-by-step for non-Python users
└── SERVER_CLIENT_GUIDE.md — developer integration reference
```

## Sensor features (22 total)

| Group | Sensors | Preprocessing |
|---|---|---|
| Resistance (R1–R17) | 17 resistance channels | PCB: firmware-calibrated ohms; legacy: client ADC/RLOW conversion in experiment units; optional baseline representation and scaling on server |
| Environmental | T, H, CO2, H2S, CH2O | Optional measured engineering values; absent channels use unmeasured defaults and are excluded from R-only models |

The PCB's heater temperature, faults and duty are diagnostics, not ambient
temperature or smell-model features. Physical channel equivalence between
boards has not been verified. Never merge new ohm data into unverified legacy
units or treat an unlabelled recording as chemical ground truth.

## API overview

| Endpoint | Method | Purpose |
|---|---|---|
| `/ui` | GET | Browser web interface |
| `/` | GET | Server status JSON |
| `/health` | GET | Liveness check |
| `/smell/classify` | POST | Classify named-sensor dict (+ OOD block) |
| `/smell/baseline/live` | POST | Capture a stable clean-air baseline from the live buffer |
| `/smell/classify_window` | POST | Fast aggregated 5–120 s prediction with confidence abstention |
| `/smell/classify_stable` | POST | Classify the median of a stable live window |
| `/smell/recovery` | GET | Check return to the captured clean-air baseline |
| `/smell/test_console` | POST | Classify 17 or 22 comma-separated values |
| `/smell/debug_input` | POST | Diagnostics (z-scores, OOD, centroids) |
| `/smell/online_learning` | POST | Incremental training |
| `/smell/learn_from_csv` | POST | Batch CSV training |
| `/smell/preview_csv` | POST | Preview labels, extraction and retained/rejected source windows without fitting |
| `/smell/models/candidates` | GET | List staged candidates |
| `/smell/models/evaluate` | POST | Compare active/candidate on the same independent labelled CSV |
| `/smell/models/promote` | POST | Explicit deployment with comparison/override checks and rollback snapshot |
| `/smell/models/rollback` | POST | Restore a model/history snapshot |
| `/smell/model_info` | GET | Classes, accuracy, per-class P/R/F1, confusion matrix |
| `/smell/visualize_data` | GET | Generate plots (incl. per-class importance, calibration) |
| `/smell/drift` | GET | Live-vs-training per-sensor drift report |
| `/sensor/live/push` | POST | Client → server: one live sample |
| `/sensor/live/recent` | GET | Incremental live-buffer poll (`?since=<id>`) |
| `/sensor/live/stats` | GET | Aggregate stats over the live buffer |
| `/sensor/live/clear` | DELETE | Reset the live ring buffer |
| `/docs` | GET | Interactive Swagger UI |

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `ENOSE_NO_VLM` | `0` | Set to `1` to skip Florence-2 (smell-only mode) |
| `ENOSE_CLASSIFIER` | `balanced_rf` | Classifier backend: `balanced_rf` or `xgb` |
| `ENOSE_BASELINE_MODE` | `none` | New classifier config: `none`, `delta`, `ratio`, `logratio`; saved model/explicit CSV settings take precedence |
| `ENOSE_SNV` | off | New classifier config SNV normalization; not a conversion of an existing saved model |
| `SERVER_HOST` | `0.0.0.0` | Bind address |
| `SERVER_PORT` | `8080` | Listen port |
| `ENOSE_RLOW` | `1.0` | Client-side load resistance for ADC conversion; `--rlow` overrides it |
| `ENOSE_VISION_TIMEOUT` | `30` | Client object-detection HTTP deadline, seconds |
| `ENOSE_SCENE_TIMEOUT` | `60` | Client scene-description HTTP deadline, seconds |

`.env` is not auto-loaded. Set/export variables in the relevant process or pass
Docker `--env-file`. RLOW affects **legacy client** conversion only. Heater
settings, backend selection and live controls are client CLI options, not
server environment variables.

For CSV training the browser/menu defaults are plateau extraction, log-ratio
baseline, augmentation off and candidate staging on. Direct API defaults remain
raw/no-baseline, augmentation on and immediate update for compatibility.
Historical merging defaults to on in both; see
[training and deployment](docs/SERVER_CLIENT_GUIDE.md#training-and-candidate-deployment).

## License

This project is released under the [MIT License](LICENSE) — use, modify,
distribute, and sublicense freely. Attribution (the copyright notice in
[`LICENSE`](LICENSE)) is the only requirement.

Third-party components keep their own licenses:

- **Florence-2-Large** weights (downloaded separately, see
  [`docs/SETUP.md`](docs/SETUP.md#3-florence-2-large-model-files)) — MIT,
  © Microsoft.
- All Python dependencies listed in `pyproject.toml` are permissively
  licensed (MIT / BSD / Apache 2.0) and compatible with MIT
  redistribution.

## Further reading

- [**Setup guide**](docs/SETUP.md) — clone → venv → download Florence-2 → first classification
- [**Client quickstart**](docs/CLIENT_QUICKSTART.md) — PCB, legacy, replay, preflight and live examples
- [**Client options**](enose/client/README.md#complete-cli-reference) — every flag/default and menu/UI equivalents
- [**Client-only training and CSV format**](docs/CLIENT_TRAINING.md) — first model, exact menu-5 answers and unit-conflict recovery
- [**PC migration guide**](docs/MIGRATION.md) — move code, weights, trained models, data, and configuration safely
- [**Stable/drift-robust training**](docs/MODEL_IMPROVEMENTS.md) — plateau extraction, recommended settings, live workflow, and benchmark
- [Chemist guide](docs/CHEMIST_GUIDE.md) — no Python needed
- [Server + Client integration guide](docs/SERVER_CLIENT_GUIDE.md) — developer reference
- [Classifier internals](enose/classifier/README.md)
- [Server routes](enose/server/README.md)
- [Client modules](enose/client/README.md)

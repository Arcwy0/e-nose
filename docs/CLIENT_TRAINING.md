# Train the first PCB model through the client — CSV format and recovery

This guide describes the client script without using the browser UI.
The shared baseline, prediction and deployment controls below require the
**updated source client**; the published **3.3.0 wheel does not include them**. Use this guide before menu 1
on a fresh server, or after an error about
unverified historical resistance units. Installation is in
[CLIENT_QUICKSTART.md](CLIENT_QUICKSTART.md); all flags are in the
[client reference](../enose/client/README.md).

## 1. What runs where

The client reads a CSV from the **client PC** and uploads its contents.
The **server** trains, saves and activates the smell model. There is no
client model-path argument and no model selection step inside menu 1.

| Client menu | Purpose |
|---|---|
| 5 — Learn from CSV | Initialize or retrain a model from labelled data |
| 4 — Model info | Check which classes are active on this server |
| 1 — Full training cycle | Check model/units, take photo, localize object, capture clean-air baseline when required, record analyte, confirm identity, update the existing model |
| 14 / 15 | Capture current-session clean air / check recovery |
| 16 | Select individual readings, fast windows or stable windows |
| 17 | List/evaluate candidates, promote explicitly, or roll back |
| 18 | Predict every saved CSV row without acquisition or learning |

Menu 1 cannot currently bootstrap a fresh server from a single smell. Its
100 recorded frames become at most five stable median windows, still belonging
to **one class**. Initial fitting requires at least two distinct usable labels.
Failed first batches are **not accumulated as pending server training data**.
Running one failed air cycle and then one failed acetone cycle does not solve
this. Prepare a combined labelled dataset first.

## 2. Canonical R1–R17 CSV: required data structure

Use ordinary comma-separated UTF-8 CSV with one header and one measurement per
row. Use decimal points, not decimal commas. Column names are case-sensitive;
CSV column order does not matter because upload uses names. Do not paste
`...` as a column/value: every resistance channel must be present.

### Required for a new-PCB model

| Columns | Meaning and allowed values |
|---|---|
| `R1` through `R17` | All 17 resistance channels. Supply finite positive resistance values, not raw ADC codes or heater readings |
| `smell_label` | Verified identity for that row, e.g. `air`, `acetone`, `ethanol`. Select this exact column in menu 5 |
| `resistance_unit` | One verified unit on **every row**: `ohm`, `kohm`, or `mohm`. Use a single unit throughout a file |

For the first model, include at least two classes in the same upload, normally
clean air plus the target analyte. Class count is a fitting requirement, not a
sufficient dataset-size or quality criterion. Collect repeated independent
exposures for useful evaluation. Empty/unknown labels do not supply a class.

This is a **synthetic two-row format example**, not a training dataset or an
accuracy test. Replace values with verified measurements; do not use these
numbers to initialize a real sensor model.

```csv
R1,R2,R3,R4,R5,R6,R7,R8,R9,R10,R11,R12,R13,R14,R15,R16,R17,smell_label,resistance_unit
100000,120000,140000,160000,180000,200000,220000,240000,260000,280000,300000,320000,340000,360000,380000,400000,420000,air,ohm
45000,66000,84000,104000,126000,144000,165000,187000,208000,229000,249000,269000,289000,309000,329000,349000,369000,acetone,ohm
```

### Optional metadata and environmental columns

| Columns | Required when / interpretation |
|---|---|
| `Timestamp` or `timestamp` | Actual acquisition time for continuous-recording plateau extraction; prefer full date/time such as `2026-11-02T10:00:00.000` |
| `session_id` | Distinct acquisition session/day identifier; strongly recommended |
| `exposure_id` | One complete air/analyte exposure pair; strongly recommended for grouped validation |
| `recording_id` | Recording identity; retained as grouping/provenance, not a sensor feature |
| `T`, `H`, `CO2`, `H2S`, `CH2O` | Optional measured ambient °C, relative humidity %, and gas concentrations in ppm |

For example, add the metadata columns to **every** measurement as follows.
These numbers are also synthetic and only illustrate the structure:

```csv
Timestamp,R1,R2,R3,R4,R5,R6,R7,R8,R9,R10,R11,R12,R13,R14,R15,R16,R17,smell_label,resistance_unit,session_id,exposure_id,recording_id
2026-11-02T10:00:00.000,100000,120000,140000,160000,180000,200000,220000,240000,260000,280000,300000,320000,340000,360000,380000,400000,420000,air,ohm,pcb8-day1,pcb8-day1-e1,pcb8-run1
2026-11-02T10:10:00.000,45000,66000,84000,104000,126000,144000,165000,187000,208000,229000,249000,269000,289000,309000,329000,349000,369000,acetone,ohm,pcb8-day1,pcb8-day1-e1,pcb8-run1
```

The two rows do not form valid plateau windows. A continuous recording needs
many actual timed readings throughout air, onset, stable response and recovery.
Keep one pair under the same exposure ID; assign the next repetition a new ID.
More rows or invented per-row IDs do not create independent exposures.

Environmental columns are **not required** for R-only training. Omit them
when unmeasured rather than inventing room conditions. The 22-key live transport
fills compatibility defaults (`21,49,400,0,5`), but those are not measurements
and a 17-feature model ignores them. Sensor heater temperature, around 300°C,
must never be placed in ambient `T`.
The client's “22-feature” heading describes the transport/sample layout, not
a requirement for 22 measured inputs or proof that all 22 are model features.

## 3. Units: annotation is not conversion

The new PCB supplies calibrated ohms by default. Legacy RLOW conversion keeps
the units of the original experiment. Confirm those units before using old
data; signal magnitude alone is not evidence of units or board equivalence.

| Data / setting | What happens |
|---|---|
| Canonical `R1`–`R17` CSV | Values are **not rescaled** on upload; `resistance_unit` declares their existing units |
| Client `--resistance-unit ohm` | Selects PCB/replay output; does **not** insert a missing unit column into a canonical CSV |
| Supplier `rs_ch*_ohm` CSV | Parser knows input is ohms and converts once to selected PCB/replay output unit |
| Saved model with no verified unit metadata | PCB prediction/online merging is refused even if its numerical values look plausible |

`ohm` means Ω; `kohm` means kΩ; **`mohm` means MΩ (megaohms)** in this project,
not milliohms. For a verified conversion, 1 MΩ = 1,000 kΩ = 1,000,000 Ω.
Adding `resistance_unit=ohm` to existing MΩ numbers does not convert them.
Never change metadata merely to silence the guard.

Canonical CSV training persists the unit column into the new model/history.
A separate JSON sidecar does not substitute for that column on CSV upload.

## 4. Supplier CSV versus client log versus session recording

| File | Contents | How to use it |
|---|---|---|
| Supplier Rs export | `timestamp_iso`, `rs_ch0_ohm` through `rs_ch16_ohm`; optional heater diagnostics | Add verified label column for menu 5, or replay without labels |
| Client `training_data_22features_log.pcb-ohm.csv` | Canonical R/env columns, `smell_label`, `timestamp`, `resistance_unit=ohm` | Curate verified stable portions for menu 5; a file containing only acetone is insufficient for the first fit |
| Matching `.csv.acquisition.jsonl` | Batch metadata/provenance | Retain privately; it is not a second training dataset or automatic unit repair |
| `--record-session PATH.npz` | Per-reading timing, canonical samples and acquisition metadata | Menu 9 / packaged replay; menu 5 accepts CSV, not NPZ |

For supplier CSVs, retain all 17 channel headers, map CH0→R1 through CH16→R17
by index, and add a verified `smell_label` to each training row. Do not include
both header families in one file. `raw_ch*`/RAW_LPF contains ADC codes and is
not accepted as resistance input. `temp_actual_c` and `duty_permille` remain
heater diagnostics, not classifier features. Faulted rows are excluded by the
supplier parser. Physical channel equivalence to the old board is unverified.

Synthetic supplier-format example with labels added (not sufficient for
plateau extraction or a useful physical model):

```csv
timestamp_iso,rs_ch0_ohm,rs_ch1_ohm,rs_ch2_ohm,rs_ch3_ohm,rs_ch4_ohm,rs_ch5_ohm,rs_ch6_ohm,rs_ch7_ohm,rs_ch8_ohm,rs_ch9_ohm,rs_ch10_ohm,rs_ch11_ohm,rs_ch12_ohm,rs_ch13_ohm,rs_ch14_ohm,rs_ch15_ohm,rs_ch16_ohm,temp_actual_c,duty_permille,heater1_fault,heater2_fault,smell_label
2026-11-02T10:00:00.000,100000,120000,140000,160000,180000,200000,220000,240000,260000,280000,300000,320000,340000,360000,380000,400000,420000,300,250,0,0,air
2026-11-02T10:10:00.000,45000,66000,84000,104000,126000,144000,165000,187000,208000,229000,249000,269000,289000,309000,329000,349000,369000,301,250,0,0,acetone
```

Here `temp_actual_c=300` is heater feedback. The normalized frame contains it
as `pcb_temp_actual_c`, not `T`. Input resistance units are fixed by the
`_ohm` headers; no legacy RLOW transform is applied.

Use the new PCB's default `--resistance-unit ohm` for the examples here.
Menu 5 accepts a recording date, session/recording identity and verified source-row
annotations (`start_row,end_row,label`, zero-based, end exclusive). Full source
timestamps are still preferred. An unlabelled supplier CSV supports preview;
training requires a label column or verified annotations. Keep the original unchanged.

**Important timestamp limitation:** the client training log assigns the same
save-time `timestamp` to a captured batch. It is not a per-frame acquisition
timeline. Do not feed that log to plateau extraction as though it contained
accurate sample timing. Use verified stable rows with raw-row profile, or a
properly timestamped continuous source for plateau extraction.

## 5. Client-only first model / unverified-unit recovery

This procedure uses an **absolute-resistance baseline mode (`none`) for the
initial end-to-end test**. It avoids a separate live-baseline requirement; it
is not the recommended final drift-robust configuration. It still requires
correct units and verified, stable training data.

Before replacement, back up the server's active pair:
`trained_models/smell_classifier_sgd_latest.joblib` and root
`database_robodog.csv`. Also preserve `trained_models/candidates/` when present.
Menu-5 immediate replacement does not create a registry rollback snapshot.
The server operator must make the backup; these files need not exist on the
client PC. See [migration](MIGRATION.md).

If the hardware client is already running, select menu 5 there. No new command
is necessary. For CSV-only preparation without attached hardware, Windows
PowerShell in the installed client environment can use:

```powershell
uv run --active --no-project python -m enose.client.main --offline --server http://LAB_SERVER:8016
```

Replace the URL with the **same server** used for the later hardware cycle.
`--offline` does not alter or synthesize the CSV uploaded through menu 5.
Do not run a simulated menu-1 cycle and interpret it as physical learning.

Prepare a CSV containing real stable air and analyte readings, all 17 R columns
and `resistance_unit=ohm` on every row. Then select **5 — Learn from CSV**:

| Prompt, in order | Answer for this first-test / incompatible-history recovery |
|---|---|
| CSV file path | Full path on the client PC, e.g. `C:\EnoseData\pcb_air_acetone.csv`; enter without surrounding quotes |
| Verified label column (default `smell_label`) | Press Enter for these examples |
| Training profile (`plateau`/`raw`) | `raw` **only for already-curated stable readings**. For a real continuous recording with valid timing, see the plateau note below |
| Classifier | `balanced_rf` |
| Baseline mode | `none` |
| Apply SNV normalization? | `n` |
| Use augmentation? | `n` — there is then no augmentation-count prompt |
| Lowercase labels? | `y` |
| Merge with historical data? | **`n`** — initialize from this correctly annotated dataset, not incompatible history |
| Train a candidate without replacing active model/history? | **`n`** — activate immediately on successful fitting; backup first |
| Supplier CSV output unit | `ohm`; canonical R columns still need their own unit annotation |
| Recording date, session ID, recording ID | Supply known acquisition identity; leave blank only if genuinely unknown or present in source |
| Annotation | Blank when the file already has verified labels; otherwise enter verified ranges, then blank |
| Fit this exact preview? | Inspect label counts, rejected rows/windows and warnings; answer `yes` only when correct |

The two final answers control different things: merge `n` chooses this CSV
only; candidate `n` makes the trained model active instead of staging it.
Neither makes unverified old data safe. For compatible routine learning,
historical merging remains the default; do not replace history before every run.

If using the plateau profile instead, it requires actual acquisition timestamps
and complete air/analyte phases. Defaults retain 60 s windows from the final
25% of an exposure after a 30 s end exclusion; short exposures (roughly under
six minutes) can yield no analyte windows. Do not select raw merely to accept
unfiltered transients. See [MODEL_IMPROVEMENTS.md](MODEL_IMPROVEMENTS.md).

After menu 5 succeeds:

1. Select **menu 4** and confirm the active classes include `air` and `acetone`.
   A staged candidate is not the active model. Use **menu 17** to evaluate and
   explicitly promote it; the first-test recipe above requests immediate activation.
2. If you used `--offline`, exit and restart with the actual PCB, for example:

   ```powershell
   uv run --active --no-project python -m enose.client.main --sensor-backend pcb --port_enose COM3 --resistance-unit ohm --server http://LAB_SERVER:8016
   ```

3. Follow [PCB acquisition/heater safety](PCB_ACQUISITION.md), confirm the
   physical sensor is ready, then choose **menu 1**. The full cycle requires
   a camera and Florence loaded on the server. Verify chemical identity;
   a visible bottle does not prove acetone contents.

The server automatically uses/saves its active classifier. Restart it from the
same working directory/persistent Docker mount to reload the same model/history.
The `none` first-test recipe needs no clean-air baseline. Relative models
(`delta`, `ratio`, `logratio`) use the integrated menu-1 capture described below.
Standalone Live and menu 3 now share baseline handling: default `auto` prompts
for verified clean air only when a relative model lacks a matching capture.
Menu 14 captures explicitly; menu 15 checks recovery.
`--live-baseline` only changes the local plot.

## 6. Full training cycle: capture clean air in the client

**Requires the updated source client; not included in the published 3.3.0 wheel.**
No browser, live-stream session, second terminal or manual HTTP request is needed
for this menu-1 workflow. Start with a fitted active model and verified units
matching the connected sensor. Menu 1 checks those prerequisites before taking
the photo; use menu 5 first if initial training or unit recovery is required.

The steps below assume default policy `auto`.

1. Select **1 — Full training cycle**. Steps 1–2 capture the photo and localize
   the object. Visual detection is not chemical ground truth.
2. For a relative model, **Step 3** asks you to place the sensor in verified
   clean air. Remove the analyte, allow full recovery, and wait for stable
   readings at the intended operating temperature. Confirm only when ready.
   The client does not enable heating or change its setpoint here.
3. The client collects a **clean-air window locally** (default 60 seconds,
   configurable with `--baseline-seconds`, range 10–300) and checks
   resistance validity, freshness, stability and acquisition identity. It sends
   the accepted readings to the server's `/smell/baseline` endpoint with the
   same acquisition metadata and client session used for the later update.
   Continue only after the server confirms `applied: true`. Accepted air readings
   are logged locally; that baseline operation does not itself train an air class.
4. **Step 4** records the analyte. Present the verified sample only when prompted.
5. **Step 5** asks you to confirm actual chemical identity, not just the visual
   object name, then performs online learning. Do not reconnect the board, change its
   critical acquisition settings, switch server/model or restart either process
   between baseline capture and the analyte update.

With default `--baseline-policy auto`, every relative-model full cycle captures
fresh clean air; a previous cycle's baseline does not skip Step 3. Policy
`require-existing` instead validates/reuses the matching current-session baseline
without prompting and stops if it is absent; use menu 14 first in that client
process. Baseline mode `none` explicitly skips this capture
and proceeds with absolute resistance. `--time` and `--samples` configure the
analyte recording, not the separate `--baseline-seconds` window.

For the default 60-second capture, the baseline gate requires at least **10 valid readings**, **30 seconds** of
observed span and **12 resistance channels with positive readings**. The
80th percentile of per-channel relative median absolute deviations must not
exceed **0.05**; the 80th percentile of per-channel absolute relative slopes
must not exceed **0.002 per second**. These are software acceptance gates,
not proof of clean-air composition or a certified operating temperature.
Gaps longer than **5 seconds**, including a stopped stream at the end of capture,
reject the baseline. For legacy hardware, the client discards queued e-nose and
optional environmental UART input before each baseline read and before starting
the analyte recording. Legacy firmware has no acquisition timestamps; host
buffer handling does not certify physical measurement age. No `INFO`/`STATUS`
or heater command is sent to legacy hardware.
Invalid/stale readings, insufficient coverage, instability, changed board/config/
connection segment/session, a rejected server baseline or an interrupted capture
stop the cycle without submitting an analyte update. Recover/recheck clean air
and start menu 1 again; do not loosen gates merely to accept unstable data.

The original 3.3.0 wheel has no integrated capture step. Update the client source
before using this procedure; `--live-baseline` is not a workaround because it
only subtracts an initial value on the local plot.

## 7. Errors and expected results

| Message / symptom | Meaning and action |
|---|---|
| `HTTP 500: Initial training failed` on a fresh one-smell capture | Initial fit cannot use one class. Combine at least two verified classes before fitting through menu 5; failed first batches are not pending history |
| Online-learning or CSV-learning timeout | Current client request budgets are 30 s / 600 s; no training-timeout CLI flag exists. A client timeout does not cancel server fitting. Check server logs, active model and history before retrying, to avoid duplicate updates |
| `HTTP 409: Historical resistance units are unverified` | Active model has no verified units. Back up, then use the correctly annotated replacement procedure above; never relabel unknown units blindly |
| Persistent history unit conflict | Disk history and input units are incompatible/unverified. Replacement must use merge `n`, not file deletion |
| Missing target column | Enter the exact header (default `smell_label`; older files may use `Gas name`) and provide verified labels |
| No valid labelled windows / at least two classes | Labels/extraction leave too few classes. Check stable portions, real timestamps and profile choice |
| Unit conflict after selecting `--resistance-unit ohm` | Check canonical CSV unit column and active-model metadata; the flag does not repair either |
| `Capture a clean-air baseline for this live session` | Use menu 14 in the current client process, or default `auto` before menu 3/Live. During streaming, stop first, recapture, then restart |
| Baseline capture rejected / too few stable readings | Keep the sensor in verified clean air, allow recovery and temperature stabilization, check acquisition freshness, then restart menu 1 |
| Training succeeded but menu 4 shows old classes | Candidate may only be staged, or client targets another server. Verify URL and deployment policy |
| Accuracy absent / generalization not estimable | Model can be fitted without enough independent exposure groups for a valid holdout; no accuracy should be invented |

No format example establishes chemical recognition accuracy. Validate on
separately collected exposures/days before relying on predictions.

## 8. Prediction modes, baseline policy and saved-data checks

Baseline correction and windowing solve different problems. A clean-air reference
corrects resistance features relative to the current session; windows aggregate
measurements to reduce noise and assess stability. All three prediction modes
can use baseline-relative models. Only a model trained with baseline `none`
skips clean-air capture; there is no safe inference-only bypass for a relative model.

Windows PowerShell, updated checkout and active client environment:

```powershell
# Row predictions; prompts for verified air only if the active relative model needs it
uv run --active --no-project python -m enose.client.main --port_enose COM3 --server http://LAB_SERVER:8016 --heater-control external --live --headless --prediction-mode row --baseline-policy auto --baseline-seconds 60 --prediction-confirmations 1

# Stable medians; prediction window is separate from the plot's --live-window
uv run --active --no-project python -m enose.client.main --port_enose COM3 --server http://LAB_SERVER:8016 --heater-control external --live --headless --prediction-mode stable-window --prediction-window 60 --prediction-interval 1

# No sensor/camera/heater; every saved row gets a prediction or explicit error
uv run --active --no-project python -m enose.client.main --server http://LAB_SERVER:8016 --predict-csv ".\pcb-labelled.csv" --resistance-unit ohm --csv-target-column smell_label --prediction-output ".\predictions-new.csv"
```

`--prediction-mode fast-window` defaults to 15 seconds and can return provisional
results. Stable windows default to 60 seconds and reject transitioning data.
`--baseline-policy require-existing` never prompts or captures automatically; it
does not disable correction. If Live reports changed context or lost baseline,
stop it, recapture with menu 14 and restart Live in the same client process.
Heater controls are unchanged by prediction/baseline selection.

Menu 6 and browser Classify explicitly choose **saved-training diagnostic** or
**live reference**. Diagnostic results do not borrow or modify a live baseline.
The live choice requires matching acquisition/session metadata for relative models.
Offline CSV diagnostics use the saved training reference and report right/wrong
counts and mistaken labels where truth exists. Rejected rows remain output errors;
training-row accuracy is not a generalization estimate. Live row mode can skip
network predictions under load; saved-CSV diagnostics process every source row.

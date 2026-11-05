"""Serves the chemist-friendly browser UI at GET /ui."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>E-Nose — Smell Classifier</title>
<style>
:root{--pri:#2563eb;--ok:#16a34a;--err:#dc2626;--bg:#f8fafc;--card:#fff;--bdr:#e2e8f0;--txt:#1e293b;--muted:#64748b}
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:system-ui,sans-serif;background:var(--bg);color:var(--txt)}
.hdr{background:var(--pri);color:#fff;padding:1rem 2rem}
.hdr h1{font-size:1.4rem;font-weight:600}
.hdr p{font-size:.85rem;opacity:.8;margin-top:.25rem}
.wrap{max-width:960px;margin:2rem auto;padding:0 1rem}
.sbar{display:flex;gap:.75rem;margin-bottom:1.5rem;align-items:center;flex-wrap:wrap}
.badge{padding:.25rem .75rem;border-radius:999px;font-size:.75rem;font-weight:600}
.badge.g{background:#dcfce7;color:#15803d}
.badge.r{background:#fee2e2;color:#dc2626}
.badge.y{background:#fef9c3;color:#92400e}
.badge.gr{background:#f1f5f9;color:#64748b}
.tabs{display:flex;gap:.25rem;border-bottom:2px solid var(--bdr);margin-bottom:1.5rem;flex-wrap:wrap}
.tb{padding:.6rem 1.2rem;border:none;background:none;cursor:pointer;font-size:.95rem;color:var(--muted);border-bottom:2px solid transparent;margin-bottom:-2px;transition:all .15s}
.tb.on{color:var(--pri);border-bottom-color:var(--pri);font-weight:600}
.tb:hover:not(.on){color:var(--txt)}
.card{background:var(--card);border:1px solid var(--bdr);border-radius:.75rem;padding:1.5rem;margin-bottom:1.5rem}
.card h2{font-size:1rem;font-weight:600;margin-bottom:.25rem}
.hint{font-size:.8rem;color:var(--muted);margin-bottom:1rem}
label{display:block;font-size:.85rem;font-weight:500;margin-bottom:.35rem}
input,textarea,select{width:100%;padding:.5rem .75rem;border:1px solid var(--bdr);border-radius:.5rem;font-size:.9rem;font-family:inherit}
input:focus,textarea:focus{outline:none;border-color:var(--pri);box-shadow:0 0 0 2px #dbeafe}
textarea{resize:vertical;font-family:monospace;font-size:.85rem}
.sgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(110px,1fr));gap:.45rem;margin-bottom:1rem}
.sf label{font-size:.72rem;margin-bottom:.15rem;color:var(--muted)}
.sf.r label{color:#1d4ed8}.sf.e label{color:#15803d}
.sf input{padding:.3rem .45rem;font-size:.82rem}
.slbl{font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:var(--muted);margin:.75rem 0 .35rem}
.btn{display:inline-block;padding:.55rem 1.25rem;border:none;border-radius:.5rem;font-size:.9rem;font-weight:600;cursor:pointer;transition:opacity .15s}
.btn:hover{opacity:.82}
.bp{background:var(--pri);color:#fff}
.bs{background:#f1f5f9;color:var(--txt)}
.bsuc{background:var(--ok);color:#fff}
.brow{display:flex;gap:.5rem;margin-top:.75rem;flex-wrap:wrap;align-items:center}
.rbox{background:#f0fdf4;border:1px solid #bbf7d0;border-radius:.75rem;padding:1.25rem;margin-top:1rem}
.rbox.err{background:#fef2f2;border-color:#fecaca}
.rlbl{font-size:1.7rem;font-weight:700;color:#15803d;margin-bottom:.4rem}
.rlbl.lo{color:#b45309}
.rconf{font-size:.85rem;color:var(--muted);margin-bottom:1rem}
.plist{display:flex;flex-direction:column;gap:.35rem}
.prow{display:flex;align-items:center;gap:.5rem;font-size:.82rem}
.pname{width:95px;flex-shrink:0;font-weight:500;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.pbg{flex:1;background:#e2e8f0;border-radius:999px;height:10px}
.pbar{height:10px;border-radius:999px;transition:width .3s}
.ppct{width:42px;text-align:right;color:var(--muted);flex-shrink:0}
.htable{width:100%;border-collapse:collapse;font-size:.84rem}
.htable th{text-align:left;padding:.4rem .5rem;background:#f8fafc;border-bottom:1px solid var(--bdr);font-weight:600}
.htable td{padding:.4rem .5rem;border-bottom:1px solid #f1f5f9}
.htable tr:last-child td{border-bottom:none}
.ctags{display:flex;flex-wrap:wrap;gap:.4rem;margin-top:.5rem}
.ctag{background:#eff6ff;color:#1d4ed8;border-radius:999px;padding:.2rem .6rem;font-size:.8rem}
.div{font-size:.78rem;color:var(--muted);margin:.75rem 0;text-align:center;position:relative}
.div::before,.div::after{content:'';position:absolute;top:50%;width:44%;height:1px;background:var(--bdr)}
.div::before{left:0}.div::after{right:0}
.spin{display:inline-block;width:15px;height:15px;border:2px solid #ccc;border-top-color:var(--pri);border-radius:50%;animation:sp .6s linear infinite;vertical-align:middle}
@keyframes sp{to{transform:rotate(360deg)}}
.hidden{display:none!important}
.msg{padding:.7rem 1rem;border-radius:.5rem;font-size:.84rem;margin-top:.75rem;line-height:1.5}
.msg.ok{background:#f0fdf4;color:#166534;border:1px solid #bbf7d0}
.msg.err{background:#fef2f2;color:#991b1b;border:1px solid #fecaca}
.msg.info{background:#eff6ff;color:#1e40af;border:1px solid #bfdbfe}
.tgrid{display:grid;grid-template-columns:1fr 1fr;gap:.75rem;margin-bottom:.75rem}
@media(max-width:500px){.tgrid{grid-template-columns:1fr}}
.lvmeta{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:.5rem;margin:.5rem 0 1rem}
.lvstat{background:#f8fafc;border:1px solid var(--bdr);border-radius:.5rem;padding:.5rem .75rem}
.lvstat .k{font-size:.7rem;color:var(--muted);text-transform:uppercase;letter-spacing:.05em}
.lvstat .v{font-size:1rem;font-weight:600;margin-top:.15rem;font-variant-numeric:tabular-nums}
.lvchart{background:#fff;border:1px solid var(--bdr);border-radius:.5rem;margin-top:.5rem;width:100%;display:block}
.lvdot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:.35rem;vertical-align:middle}
.lvdot.on{background:var(--ok);box-shadow:0 0 0 3px #bbf7d055}
.lvdot.off{background:#94a3b8}
</style>
</head>
<body>

<div class="hdr">
  <h1>&#9879;&#65039; E-Nose &mdash; Smell Classifier</h1>
  <p>Classify odour samples &middot; Train the model &middot; Inspect results</p>
</div>

<div class="wrap">

  <div class="sbar">
    <span style="font-size:.85rem;font-weight:500">Server:</span>
    <span id="srv-b" class="badge gr" title="Server address this page is talking to">&hellip;</span>
    <span id="bk-b" class="badge gr" title="Classifier backend currently loaded on the server">Backend: &hellip;</span>
    <span id="vlm-b" class="badge gr">VLM: &hellip;</span>
    <span id="clf-b" class="badge gr">Classifier: &hellip;</span>
    <span id="cls-b" class="badge gr">Known smells: &mdash;</span>
    <button class="btn bs" style="padding:.25rem .7rem;font-size:.78rem" onclick="refreshStatus()">&#8635; Refresh</button>
  </div>

  <div class="tabs">
    <button class="tb on" onclick="showTab('classify')">&#128269; Classify</button>
    <button class="tb" onclick="showTab('train')">&#128640; Train</button>
    <button class="tb" onclick="showTab('live')">&#128200; Live</button>
    <button class="tb" onclick="showTab('status')">&#128202; Model Info</button>
  </div>

  <!-- CLASSIFY -->
  <div id="tab-classify">
    <div class="card">
      <h2>Enter one sensor reading</h2>
      <p class="hint">Fill in individual fields or paste either 17 resistance values, or all 22 values. Environmental values are optional for a 17-feature model.</p>

      <div class="slbl">&#128309; Resistance sensors R1 &ndash; R17</div>
      <div class="sgrid" id="rgrid"></div>

      <div class="slbl">&#128994; Environmental sensors</div>
      <div class="sgrid" id="egrid"></div>

      <div class="div">or paste 17 resistance values (or all 22 values)</div>

      <label for="classify-unit">Resistance units of the entered values</label>
      <select id="classify-unit" style="width:auto">
        <option value="">Not declared (unverified legacy models only)</option>
        <option value="ohm">Ω (ohm)</option><option value="kohm">kΩ (kohm)</option><option value="mohm">MΩ (mohm)</option>
      </select>
      <p id="classify-unit-hint" class="hint">Declare the units; numbers are not silently rescaled. They must match the trained model.</p>

      <label for="classify-reference">Baseline reference</label>
      <select id="classify-reference" onchange="updateManualReferenceHint()">
        <option value="training">Offline diagnostic — saved training reference</option>
        <option value="live">Current live sensor session reference</option>
      </select>
      <p id="classify-reference-hint" class="msg info">Offline diagnostic: uses the saved training reference, never another board's live baseline. This does not validate current sensor calibration.</p>

      <div style="margin-bottom:.75rem">
        <label for="qp">17 or 22 comma-separated values &mdash; R1, &hellip;, R17 [, T, H, CO2, H2S, CH2O]</label>
        <textarea id="qp" rows="2" placeholder="e.g. 15.2, 8.3, 12.1, 3.4, 18.9, 11.2, 9.8, 6.7, 14.3, 10.5, 13.2, 7.8, 5.6, 12.4, 8.9, 6.3, 11.7, 21.0, 49.0, 400, 0.0, 5.0"></textarea>
      </div>

      <div class="brow">
        <button class="btn bp" onclick="classify()">&#128269; Classify smell</button>
        <button class="btn bs" onclick="clearAll()">Clear</button>
        <!-- One "Try: <class>" button per smell the model actually knows,
             filled from /smell/class_examples. Falls back to the two built-in
             examples when the model is unfitted. -->
        <span id="try-btns" style="display:contents"></span>
      </div>
      <div id="cr"></div>
    </div>

    <div class="card">
      <h2>Session history</h2>
      <p class="hint">All classifications made during this browser session.</p>
      <table class="htable">
        <thead><tr><th>#</th><th>Prediction</th><th>Confidence</th><th>Time</th></tr></thead>
        <tbody id="hbody"><tr><td colspan="4" style="color:var(--muted);padding:.5rem">No classifications yet.</td></tr></tbody>
      </table>
    </div>
  </div>

  <!-- TRAIN -->
  <div id="tab-train" class="hidden">
    <div class="card">
      <h2>Train from CSV data</h2>
      <p class="hint">Each row must include <strong>R1&ndash;R17</strong> and a label column (default <em>Gas name</em>). T, H, CO2, H2S, and CH2O are optional and receive defaults when absent.</p>

      <div style="margin-bottom:.75rem">
        <label>Upload CSV file <span style="font-weight:400;color:var(--muted)">(or paste text below)</span></label>
        <input type="file" id="csvf" accept=".csv,.txt" onchange="loadFile(this)">
      </div>

      <div style="margin-bottom:.75rem">
        <label for="csvp">Paste CSV text</label>
        <textarea id="csvp" rows="7" placeholder="R1,R2,...,R17,T,H,CO2,H2S,CH2O,Gas name&#10;15.2,8.3,12.1,...,21.0,49.0,400,0,5,coffee&#10;0.1,0.05,...,21.0,49.0,400,0,5,air"></textarea>
      </div>

      <div class="tgrid">
        <div>
          <label for="tcol">Label column name</label>
          <input id="tcol" value="Gas name">
        </div>
        <div>
          <label for="naug">Augmentations (0 = none)</label>
          <input id="naug" type="number" value="0" min="0" max="20">
        </div>
        <div>
          <label for="tprofile">Training data profile</label>
          <select id="tprofile" onchange="syncTrainingOptions()">
            <option value="plateau" selected>Stable plateaus (recommended)</option>
            <option value="raw">Every CSV row (legacy)</option>
          </select>
        </div>
        <div>
          <label for="tbackend">Classifier</label>
          <select id="tbackend" onchange="syncTrainingOptions()">
            <option value="balanced_rf" selected>Balanced RF + baseline (recommended)</option>
            <option value="two_stage">Two-stage response shape (experimental)</option>
            <option value="xgboost">Tabular XGBoost</option>
          </select>
        </div>
        <div>
          <label for="tbmode">Baseline representation</label>
          <select id="tbmode">
            <option value="logratio" selected>Log ratio to clean air</option>
            <option value="ratio">Ratio to clean air</option>
            <option value="delta">Difference from clean air</option>
            <option value="none">Absolute resistance (legacy)</option>
          </select>
        </div>
      </div>

      <p id="train-profile-hint" class="hint">Stable mode uses one-minute medians from late, low-slope analyte plateaus and clean air immediately before each exposure. A Timestamp column is required.</p>
      <details style="margin-bottom:1rem">
        <summary>Extraction settings, recording identity and verified annotations</summary>
        <div class="tgrid" style="margin-top:.75rem">
          <div><label for="pwindow">Window (seconds)</label><input id="pwindow" type="number" value="60" min="1" max="86400"></div>
          <div><label for="pstride">Stride (seconds)</label><input id="pstride" type="number" value="60" min="1" max="86400"></div>
          <div><label for="ptail">Clean-air tail (seconds)</label><input id="ptail" type="number" value="600" min="1" max="86400"></div>
          <div><label for="pfraction">Retained exposure fraction</label><input id="pfraction" type="number" value="0.25" min="0.001" max="1" step="0.05"></div>
          <div><label for="pmargin">Exposure end exclusion (seconds)</label><input id="pmargin" type="number" value="30" min="0" max="86400"></div>
          <div><label for="pslope">Maximum relative slope (1/second)</label><input id="pslope" type="number" value="0.002" min="0" max="1" step="0.0001"></div>
          <div><label for="recording-date">PCB recording date (if missing)</label><input id="recording-date" type="date"></div>
          <div><label for="recording-session">Session ID (independent collection session)</label><input id="recording-session" placeholder="e.g. board8-day1"></div>
          <div><label for="recording-id">Recording ID (optional)</label><input id="recording-id" placeholder="Defaults to CSV content fingerprint"></div>
        </div>
        <label for="csv-annotations">Optional verified annotations: start_row,end_row,label</label>
        <textarea id="csv-annotations" rows="3" placeholder="0,100,air&#10;100,250,acetone"></textarea>
        <p class="hint">Zero-based data rows, end row excluded; header is not counted. Annotations override labels only in their ranges. No labels are inferred. Unlabelled rows are excluded. Use actual experiment records, not guesses from signal shape.</p>
      </details>
      <label for="pcb-csv-unit">PCB CSV output resistance units</label>
      <select id="pcb-csv-unit" style="width:auto">
        <option value="ohm" selected>Ω (ohm)</option>
        <option value="kohm">kΩ (kohm)</option>
        <option value="mohm">MΩ (mohm)</option>
      </select>
      <p class="hint">Applies only to PCB <code>rs_ch0_ohm…rs_ch16_ohm</code> columns; ordinary R1–R17 values are unchanged. Match the acquisition/model units. Raw ADC columns are rejected. A smell-label column is required; unlabeled PCB recordings cannot train a classifier.</p>

      <label style="display:flex;align-items:center;gap:.5rem;font-size:.85rem;cursor:pointer;margin-bottom:.5rem">
        <input type="checkbox" id="uaug" style="width:auto"> Use synthetic data augmentation (experimental)
      </label>
      <label style="display:flex;align-items:center;gap:.5rem;font-size:.85rem;cursor:pointer;margin-bottom:.75rem">
        <input type="checkbox" id="lc" checked style="width:auto"> Convert labels to lowercase automatically
      </label>
      <label style="display:flex;align-items:center;gap:.5rem;font-size:.85rem;cursor:pointer;margin-bottom:.75rem">
        <input type="checkbox" id="tsnv" style="width:auto"> Apply SNV array normalization (experimental)
      </label>
      <label style="display:flex;align-items:flex-start;gap:.5rem;font-size:.85rem;cursor:pointer;margin-bottom:.75rem">
        <input type="checkbox" id="mh" checked style="width:auto;margin-top:.15rem">
        <span><strong>Merge with historical training data</strong> (Idea 1 default). Uncheck to replace the model and canonical history with only this CSV.</span>
      </label>

      <label style="display:flex;align-items:flex-start;gap:.5rem;font-size:.85rem;cursor:pointer;margin-bottom:.75rem">
        <input type="checkbox" id="stage-candidate" checked style="width:auto;margin-top:.15rem">
        <span><strong>Train candidate first</strong> (recommended). Keep the active model and canonical history unchanged until explicit promotion.</span>
      </label>

      <div class="brow">
        <button class="btn bs" onclick="previewCsv()">Preview CSV / retained windows</button>
        <button class="btn bsuc" onclick="trainCsv()">&#128640; Train model</button>
        <button class="btn bs" onclick="document.getElementById('csvp').value='';document.getElementById('csvf').value=''">Clear</button>
      </div>
      <div id="tr"></div>
      <div id="csv-preview"></div>
    </div>
    <div class="card">
      <h2>Model candidates and rollback</h2>
      <p class="hint">Candidate holdout scores do not establish improvement over the active model. Promotion requires an independent paired comparison or your explicit override. After promotion or rollback, capture a new clean-air baseline.</p>
      <button class="btn bs" onclick="loadCandidates()">Refresh candidates</button>
      <label style="display:flex;gap:.5rem;margin-top:.75rem"><input type="checkbox" id="allow-unevaluated" style="width:auto"> Explicitly permit promotion without independent paired evaluation</label>
      <label style="display:flex;gap:.5rem;margin-top:.5rem"><input type="checkbox" id="allow-regression" style="width:auto"> Explicitly permit a measured regression</label>
      <div id="candidate-list"></div>
      <div class="tgrid" style="margin-top:1rem"><div><label for="rollback-id">Rollback snapshot ID (returned by promotion)</label><input id="rollback-id" placeholder="32-character snapshot ID"></div></div>
      <button class="btn bs" onclick="rollbackModel()">Restore rollback snapshot</button>
      <div id="candidate-result"></div>
    </div>
  </div>

  <!-- LIVE -->
  <div id="tab-live" class="hidden">
    <div class="card">
      <h2>Live sensor stream</h2>
      <p class="hint">Shows samples the client is pushing to <code>/sensor/live/push</code>. Start a client with <code>--live</code> or menu option 8 to begin streaming. Polls the server every second &mdash; works through the tuna.am tunnel.</p>

      <div class="brow" style="margin-bottom:.25rem">
        <button id="lv-tgl" class="btn bp" onclick="lvToggle()">&#9654; Start polling</button>
        <button class="btn bs" onclick="lvClear()" title="Empty the server-side ring buffer">&#128465;&#65039; Clear buffer</button>
        <button class="btn bs" onclick="lvBaseline()" title="Use the last stable minute of clean air">Set clean-air baseline</button>
        <button class="btn bp" onclick="lvClassifyFast()" title="Average a short live window; may return a provisional or unknown result">Fast prediction</button>
        <label style="display:flex;align-items:center;gap:.35rem;font-size:.82rem;margin-bottom:0">
          Fast window:
          <select id="lv-fast-win" style="width:auto;padding:.2rem .4rem;font-size:.8rem">
            <option value="5">5&thinsp;s</option>
            <option value="10">10&thinsp;s</option>
            <option value="15" selected>15&thinsp;s</option>
            <option value="30">30&thinsp;s</option>
          </select>
        </label>
        <button class="btn bsuc" onclick="lvClassifyStable()" title="Classify the median of the last stable minute">Classify stable window</button>
        <button class="btn bs" onclick="lvRecovery()" title="Verify return to the captured clean-air baseline">Check recovery</button>
        <label style="display:flex;align-items:center;gap:.35rem;font-size:.82rem;margin-left:auto;margin-bottom:0;cursor:pointer">
          <input type="checkbox" id="lv-norm" checked style="width:auto"> Normalize R sensors (per-trace)
        </label>
        <label style="display:flex;align-items:center;gap:.35rem;font-size:.82rem;margin-bottom:0">
          Window:
          <select id="lv-win" style="width:auto;padding:.2rem .4rem;font-size:.8rem" onchange="lvRedraw()">
            <option value="60">60&thinsp;s</option>
            <option value="120" selected>2&thinsp;min</option>
            <option value="300">5&thinsp;min</option>
            <option value="0">all</option>
          </select>
        </label>
      </div>
      <div id="lv-action"></div>
      <button class="btn bs" onclick="downloadLiveDiagnostics()">Download read-only diagnostics</button>

      <div class="lvmeta">
        <div class="lvstat"><div class="k">Browser polling</div><div class="v"><span id="lv-dot" class="lvdot off"></span><span id="lv-state">idle</span></div></div>
        <div class="lvstat"><div class="k">Acquisition / sample age</div><div class="v" id="lv-fresh">no samples</div></div>
        <div class="lvstat"><div class="k">Samples (buffer)</div><div class="v" id="lv-n">&mdash;</div></div>
        <div class="lvstat"><div class="k">Shown</div><div class="v" id="lv-shown">0</div></div>
        <div class="lvstat"><div class="k">Last label</div><div class="v" id="lv-last">&mdash;</div></div>
        <div class="lvstat"><div class="k">Last conf.</div><div class="v" id="lv-conf">&mdash;</div></div>
      </div>
      <p id="lv-device" class="hint">Acquisition metadata not available.</p>
      <p id="lv-heater" class="hint">Heater status unavailable. Missing telemetry does not establish that heating is off.</p>
      <p id="lv-env-source" class="hint"></p>
      <p id="lv-prediction-error" class="hint" style="color:var(--err)"></p>

      <div class="slbl">&#128309; Resistance sensors (R1&ndash;R17) <span id="lv-unit"></span></div>
      <svg id="lv-svgR" class="lvchart" viewBox="0 0 800 220" preserveAspectRatio="none"></svg>

      <div class="slbl">&#128994; Environmental sensors (T / H / CO2 / H2S / CH2O)</div>
      <svg id="lv-svgE" class="lvchart" viewBox="0 0 800 180" preserveAspectRatio="none"></svg>

      <div class="slbl">&#127919; Prediction confidence</div>
      <svg id="lv-svgC" class="lvchart" viewBox="0 0 800 120" preserveAspectRatio="none"></svg>

      <div id="lv-msg"></div>
    </div>

    <div class="card">
      <h2>Sensor drift vs. training data</h2>
      <p class="hint">Compares the live buffer's per-sensor statistics against the mean/std of the <em>training</em> set. Large |z-shift| or a std-ratio far from 1 means the sensor is seeing a distribution the model hasn't been trained on &mdash; so its predictions shouldn't be trusted until the model is retrained on the new regime.</p>
      <div class="brow" style="margin-bottom:.5rem">
        <button class="btn bs" onclick="drRefresh()">&#8635; Refresh drift report</button>
        <span id="dr-sum" style="font-size:.85rem;color:var(--muted);align-self:center"></span>
      </div>
      <div id="dr-body"><em style="color:var(--muted)">Click Refresh to compute drift.</em></div>
    </div>
  </div>

  <!-- STATUS -->
  <div id="tab-status" class="hidden">
    <div class="card">
      <h2>Model information</h2>
      <button class="btn bs" style="font-size:.8rem;padding:.3rem .7rem;margin-bottom:1rem" onclick="loadInfo()">&#8635; Refresh</button>
      <div id="sdet"><span style="color:var(--muted)">Click Refresh to load.</span></div>
    </div>
    <div class="card">
      <h2>Compare active model and candidate on the same independent CSV</h2>
      <p class="hint">Upload verified labelled observations/windows from exposures absent from BOTH training histories. Rows are evaluated as supplied, without plateau extraction or retraining. Use stable observations if that is the intended test. Exact-row overlap checks cannot establish independence of neighbouring measurements.</p>
      <div class="tgrid">
        <div><label for="eval-candidate">Candidate ID</label><input id="eval-candidate" placeholder="32-character candidate ID"></div>
        <div><label for="eval-target">Verified label column</label><input id="eval-target" value="smell_label"></div>
        <div><label for="eval-unit">Resistance units</label><select id="eval-unit"><option value="ohm">Ω (ohm)</option><option value="kohm">kΩ (kohm)</option><option value="mohm">MΩ (mohm)</option></select></div>
      </div>
      <label for="eval-file">Independent labelled CSV file</label>
      <input id="eval-file" type="file" accept=".csv,.txt" onchange="loadEvaluationFile(this)">
      <label for="eval-csv">Or paste independent CSV</label><textarea id="eval-csv" rows="4"></textarea>
      <p class="hint">Units must match both models. For PCB rs_ch*_ohm exports, the selected unit specifies output conversion; canonical R1–R17 columns are not silently rescaled.</p>
      <label style="display:flex;align-items:flex-start;gap:.5rem;margin:.75rem 0"><input id="eval-independent" type="checkbox" style="width:auto;margin-top:.15rem"><span>I verified that these exposures/sessions are absent from BOTH the active model's and candidate's training histories. This is not training data or neighbouring samples from the same exposures.</span></label>
      <button class="btn bs" onclick="evaluateCandidate()">Evaluate both on the same set</button>
      <div id="eval-result"></div>
    </div>
  </div>

</div><!-- /wrap -->

<script>
const RES=['R1','R2','R3','R4','R5','R6','R7','R8','R9','R10','R11','R12','R13','R14','R15','R16','R17'];
const ENV=['T','H','CO2','H2S','CH2O'];
const ALL=[...RES,...ENV];
const UNITS={T:'°C',H:'%',CO2:'ppm',H2S:'ppm',CH2O:'ppm'};
// Built-in fallback examples — only used before the model is trained.
const EX={
  coffee:[15.2,8.3,12.1,3.4,18.9,11.2,9.8,6.7,14.3,10.5,13.2,7.8,5.6,12.4,8.9,6.3,11.7,21.0,49.0,400,0.0,5.0],
  air:[0.1,0.05,0.08,0.02,0.12,0.09,0.06,0.04,0.11,0.07,0.08,0.05,0.03,0.09,0.06,0.04,0.08,21.0,49.0,400,0.0,5.0],
};
// Per-class example vectors fetched from /smell/class_examples (the mean of the
// model's training data). Repopulated on load and after every retrain so the
// "Try" buttons always match the classifier's current known smells.
let EX_DYN={};

function mkGrid(){
  const rg=document.getElementById('rgrid');
  RES.forEach(n=>{
    const d=document.createElement('div');d.className='sf r';
    d.innerHTML=`<label>${n}</label><input id="s_${n}" type="number" step="any" placeholder="0" oninput="g2p()">`;
    rg.appendChild(d);
  });
  const eg=document.getElementById('egrid');
  ENV.forEach(n=>{
    const d=document.createElement('div');d.className='sf e';
    d.innerHTML=`<label>${n}<span style="font-weight:400;opacity:.7"> ${UNITS[n]||''}</span></label><input id="s_${n}" type="number" step="any" placeholder="0" oninput="g2p()">`;
    eg.appendChild(d);
  });
}
function g2p(){
  document.getElementById('qp').value=ALL.map(n=>{const e=document.getElementById('s_'+n);return e&&e.value!==''?e.value:'0';}).join(', ');
}
function p2g(){
  const parts=document.getElementById('qp').value.split(',').map(x=>x.trim());
  if(parts.length!==17&&parts.length!==22)return;
  const full=parts.length===17?parts.concat(['21','49','400','0','5']):parts;
  ALL.forEach((n,i)=>{const e=document.getElementById('s_'+n);if(e)e.value=full[i]||'';});
}
document.addEventListener('DOMContentLoaded',()=>{mkGrid();document.getElementById('qp').addEventListener('input',p2g);renderTryButtons();syncTrainingOptions();refreshStatus();loadClassExamples();});

function showTab(t){
  ['classify','train','live','status'].forEach((x,i)=>{
    document.getElementById('tab-'+x).classList.toggle('hidden',x!==t);
    document.querySelectorAll('.tb')[i].classList.toggle('on',x===t);
  });
  if(t==='status')loadInfo();
  if(t==='train')loadCandidates();
  if(t==='live')lvOnShow();
}

function vals(){
  const p=document.getElementById('qp').value.trim();
  if(p){const a=p.split(',').map(x=>parseFloat(x.trim()));if((a.length===17||a.length===22)&&a.every(x=>!isNaN(x)))return a;}
  return ALL.map(n=>{const e=document.getElementById('s_'+n);return e?(parseFloat(e.value)||0):0;});
}
function fillEx(k){const v=EX_DYN[k]||EX[k];if(!v)return;document.getElementById('qp').value=v.join(', ');p2g();}

function renderTryButtons(){
  const box=document.getElementById('try-btns');
  if(!box)return;
  const src=Object.keys(EX_DYN).length?EX_DYN:EX;
  box.innerHTML=Object.keys(src).map(k=>{
    const safe=k.replace(/'/g,"\\'");
    return `<button class="btn bs" style="font-size:.8rem;padding:.3rem .7rem" onclick="fillEx('${safe}')">Try: ${k}</button>`;
  }).join('');
}
async function loadClassExamples(){
  try{
    const r=await fetch('/smell/class_examples',{cache:'no-store'});
    const d=await r.json();
    EX_DYN=d.examples||{};
  }catch(e){EX_DYN={};}
  renderTryButtons();
}
function clearAll(){ALL.forEach(n=>{const e=document.getElementById('s_'+n);if(e)e.value='';});document.getElementById('qp').value='';document.getElementById('cr').innerHTML='';}
function msg(id,cls,html){document.getElementById(id).innerHTML=`<div class="msg ${cls}">${html}</div>`;}

let hc=0;
function updateManualReferenceHint(){
  document.getElementById('classify-reference-hint').textContent=document.getElementById('classify-reference').value==='training'
    ?'Offline diagnostic: uses the saved training reference, never another board\'s live baseline. This does not validate current sensor calibration.'
    :'Live reference: enter values from the currently streaming board and session. Relative models require its captured clean-air baseline.';
}
async function classify(){
  const v=vals();
  if(v.length!==17&&v.length!==22){msg('cr','err','Need exactly 17 or 22 values.');return;}
  document.getElementById('cr').innerHTML='<div class="msg info"><span class="spin"></span> Classifying&hellip;</div>';
  try{
    const unit=document.getElementById('classify-unit').value||null;
    const infoResponse=await fetch('/smell/model_info',{cache:'no-store'});
    if(!infoResponse.ok)throw new Error('Cannot verify model units; refresh Model Info and retry.');
    const info=await infoResponse.json();
    const modelUnit=['ohm','kohm','mohm'].includes(info.resistance_unit)?info.resistance_unit:null;
    if(modelUnit&&unit!==modelUnit){msg('cr','err','Declare the entered resistance units. This model requires '+modelUnit+'; convert your values if necessary.');return;}
    const reference=document.getElementById('classify-reference').value;
    const payload={values:v.join(','),resistance_unit:unit,baseline_reference:reference};
    if(reference==='live'&&((info.drift||{}).baseline_mode||'none')!=='none'){
      const liveResponse=await fetch('/sensor/live/recent?limit=1',{cache:'no-store'});
      if(!liveResponse.ok)throw new Error('Cannot read the current live session. Start client Live publishing first.');
      const live=await liveResponse.json();const entry=(live.items||[]).slice(-1)[0];
      if(!entry||!entry.acquisition||!entry.session_id||live.server_time-entry.t>5)throw new Error('No fresh live acquisition/session metadata. Start client Live publishing and capture its clean-air baseline.');
      payload.acquisition=entry.acquisition;payload.session_id=entry.session_id;
    }
    const r=await fetch('/smell/test_console',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const d=await r.json();
    if(!r.ok){msg('cr','err',d.detail||JSON.stringify(d));return;}
    renderResult(d);addHist(d.predicted_smell,d.confidence);
  }catch(e){msg('cr','err','Request failed: '+e.message);}
}

function renderResult(d){
  const conf=d.confidence||0;const hi=conf>=0.6;
  const probs=d.all_probabilities||{};
  const sorted=Object.entries(probs).sort((a,b)=>b[1]-a[1]);
  const bars=sorted.map(([n,p])=>`<div class="prow">
    <div class="pname" title="${n}">${n}</div>
    <div class="pbg"><div class="pbar" style="width:${(p*100).toFixed(1)}%;background:${p===conf?'#2563eb':'#94a3b8'}"></div></div>
    <div class="ppct">${(p*100).toFixed(1)}%</div></div>`).join('');

  // OOD traffic light — green/yellow/red badge derived from the server's
  // ood.status field. When `available=false` (legacy classifier without
  // centroid stats) we quietly skip the indicator rather than flashing a
  // red "unknown".
  let oodHtml='';
  const ood=d.ood||{};
  if(ood.available){
    const COL={ok:['#16a34a','In-distribution','#dcfce7','#15803d'],
               warn:['#ca8a04','Unusual reading','#fef9c3','#92400e'],
               out:['#dc2626','Out-of-distribution','#fee2e2','#991b1b']};
    const c=COL[ood.status]||COL.warn;
    const help=ood.status==='out'
      ? 'This sample does not resemble any known class &mdash; treat the prediction with caution.'
      : (ood.status==='warn'
          ? 'Partial overlap with training data. Re-measure if you expect a clean reading.'
          : 'Sample falls within the training distribution.');
    oodHtml=`<div style="margin-top:.6rem;padding:.5rem .75rem;background:${c[2]};color:${c[3]};
      border-radius:.4rem;font-size:.82rem">
      <strong style="font-size:.9rem">&#9679; ${c[1]}</strong>
      &nbsp;<span style="opacity:.8">OOD score: ${ood.score}</span>
      ${ood.min_centroid_L2!=null?` &middot; nearest centroid L2: ${ood.min_centroid_L2}`:''}
      <div style="margin-top:.2rem;font-size:.78rem;opacity:.85">${help}</div>
    </div>`;
  }

  document.getElementById('cr').innerHTML=`<div class="rbox">
    ${d.diagnostic_warning?'<div class="msg info">Offline diagnostic — saved training reference; not current-session calibration.</div>':''}
    <div class="rlbl ${hi?'':'lo'}">${d.predicted_smell}</div>
    <div class="rconf">Confidence: <strong>${(conf*100).toFixed(1)}%</strong>${!hi?' &mdash; low confidence, consider re-testing':''}</div>
    ${oodHtml}
    <div class="plist" style="margin-top:.6rem">${bars}</div></div>`;
}

function addHist(smell,conf){
  hc++;const tb=document.getElementById('hbody');
  if(hc===1)tb.innerHTML='';
  const t=new Date().toLocaleTimeString();
  tb.insertAdjacentHTML('afterbegin',`<tr><td>${hc}</td><td><strong>${smell}</strong></td><td>${(conf*100).toFixed(1)}%</td><td>${t}</td></tr>`);
}

function loadFile(inp){
  const f=inp.files[0];if(!f)return;
  const rd=new FileReader();rd.onload=e=>{document.getElementById('csvp').value=e.target.result;};rd.readAsText(f);
}

function syncTrainingOptions(){
  const plateau=document.getElementById('tprofile').value==='plateau';
  const two=document.getElementById('tbackend').value==='two_stage';
  document.getElementById('train-profile-hint').textContent=plateau
    ?'Stable mode uses one-minute medians from late, low-slope analyte plateaus and clean air immediately before each exposure. A Timestamp column is required.'
    :'Legacy mode trains on every row, including exposure and recovery transients.';
  if(two){
    document.getElementById('tbmode').value='logratio';
    document.getElementById('tbmode').disabled=true;
    document.getElementById('tsnv').checked=false;
    document.getElementById('tsnv').disabled=true;
    document.getElementById('uaug').checked=false;
    document.getElementById('naug').value='0';
  }else{
    document.getElementById('tbmode').disabled=false;
    document.getElementById('tsnv').disabled=false;
  }
}

function esc(value){return String(value??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}

function csvTrainingPayload(){
  const csv=document.getElementById('csvp').value.trim();
  if(!csv)throw new Error('No CSV data provided.');
  const tc=document.getElementById('tcol').value.trim()||'Gas name';
  const ua=document.getElementById('uaug').checked;
  const parsedAug=parseInt(document.getElementById('naug').value);
  const na=Number.isFinite(parsedAug)?parsedAug:5;
  const lc=document.getElementById('lc').checked;
  const mh=document.getElementById('mh').checked;
  const profile=document.getElementById('tprofile').value;
  const backend=document.getElementById('tbackend').value;
  const baselineMode=document.getElementById('tbmode').value;
  const snv=document.getElementById('tsnv').checked;
  const resistanceUnit=document.getElementById('pcb-csv-unit').value;
  const annotations=document.getElementById('csv-annotations').value.split(/\r?\n/).filter(line=>line.trim()).map((line,i)=>{
    const parts=line.split(',');
    if(parts.length!==3)throw new Error('Annotation line '+(i+1)+': expected start_row,end_row,label.');
    const start=Number(parts[0]),end=Number(parts[1]),label=parts[2].trim();
    if(!parts[0].trim()||!parts[1].trim()||!Number.isInteger(start)||!Number.isInteger(end)||start<0||end<=start||!label)throw new Error('Invalid annotation line '+(i+1));
    return {start_row:start,end_row:end,label:label};
  });
  const number=id=>{const value=Number(document.getElementById(id).value);if(!Number.isFinite(value))throw new Error('Invalid '+id);return value;};
  return {csv_data:csv,target_column:tc,use_augmentation:ua,n_augmentations:na,lowercase_labels:lc,noise_std:0.0015,merge_history:mh,training_profile:profile,classifier_backend:backend,baseline_mode:baselineMode,snv:snv,resistance_unit:resistanceUnit,
    stage_candidate:document.getElementById('stage-candidate').checked,
    plateau_options:{window_seconds:number('pwindow'),stride_seconds:number('pstride'),baseline_tail_seconds:number('ptail'),plateau_fraction:number('pfraction'),tail_margin_seconds:number('pmargin'),max_relative_slope:number('pslope')},
    recording_date:document.getElementById('recording-date').value||null,session_id:document.getElementById('recording-session').value.trim()||null,recording_id:document.getElementById('recording-id').value.trim()||null,annotations:annotations};
}

async function previewCsv(){
  let payload;
  try{payload=csvTrainingPayload();}catch(e){msg('tr','err',esc(e.message));return;}
  msg('tr','info','<span class="spin"></span> Preparing read-only preview; no model or history will change.');
  try{
    const response=await fetch('/smell/preview_csv',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const data=await response.json();
    if(!response.ok){msg('tr','err',esc(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail)));return;}
    const report=data.profile_report||{},warnings=(report.input_quality||{}).warnings||[];
    msg('tr',data.training_ready?'ok':'err',esc(data.message)+'<br>Selected: '+data.selected_rows+'; classes: '+esc(JSON.stringify(data.class_counts))+(warnings.length?'<br>'+warnings.map(esc).join('<br>'):''));
    const exposures=report.exposure_details||[];
    const rows=exposures.map(exposure=>{
      const windows=exposure.windows||[];
      const rejected=windows.filter(window=>!window.kept);
      const reasons=[...(exposure.rejection_reasons||[]),...new Set(rejected.map(window=>window.reason))];
      return '<tr><td>'+esc(exposure.label)+'</td><td>'+esc(exposure.start)+'<br>'+esc(exposure.end)+'</td><td>'+Number(exposure.baseline_kept||0)+' / '+Number(exposure.plateau_kept||0)+'</td><td>'+esc(reasons.join('; ')||'none')+'</td></tr>';
    }).join('');
    const legend=report.profile==='raw'?'Raw-row mode keeps every verified labelled row; no plateau windows are extracted.':'Green shading: retained windows; red shading: rejected windows. Unshaded regions are outside the selected extraction phases.';
    document.getElementById('csv-preview').innerHTML='<p class="hint">Original resistance traces (each normalized for display only). '+legend+' Plot is bounded to 1,200 source points and 2,000 window overlays.</p><svg id="csv-preview-svg" viewBox="0 0 900 240" style="width:100%;background:#f8fafc"></svg><table class="htable"><thead><tr><th>Exposure</th><th>Time interval</th><th>Kept air / analyte</th><th>Rejection reasons</th></tr></thead><tbody>'+rows+'</tbody></table>';
    drawCsvPreview(data.plot||{},exposures);
  }catch(e){msg('tr','err','Preview failed: '+esc(e.message));}
}

function drawCsvPreview(plot,exposures){
  const svg=document.getElementById('csv-preview-svg'),points=plot.points||[];
  if(!svg||!points.length)return;
  const dates=points.map(point=>Date.parse(point.timestamp));
  const dated=dates.every(Number.isFinite),coordinates=dated?dates:points.map(point=>point.row);
  const low=Math.min(...coordinates),range=Math.max(1,Math.max(...coordinates)-low);
  const x=value=>35+830*(value-low)/range;
  let output='';
  if(dated)for(const exposure of exposures)for(const window of exposure.windows||[]){
    const start=Date.parse(window.start),end=Date.parse(window.end);
    if(Number.isFinite(start)&&Number.isFinite(end))output+='<rect x="'+x(start)+'" y="15" width="'+Math.max(1,x(end)-x(start))+'" height="195" fill="'+(window.kept?'#22c55e':'#ef4444')+'" opacity="0.12"/>';
  }
  (plot.sensors||RES).forEach((sensor,index)=>{
    const values=points.map(point=>point[sensor]).filter(Number.isFinite);
    if(!values.length)return;
    const minimum=Math.min(...values),span=Math.max(1e-12,Math.max(...values)-minimum);
    let path='',previousValid=false;
    points.forEach((point,i)=>{const value=point[sensor];if(!Number.isFinite(value)){previousValid=false;return;}path+=(previousValid?'L':'M')+x(coordinates[i]).toFixed(2)+','+(210-180*(value-minimum)/span).toFixed(2);previousValid=true;});
    output+='<path d="'+path+'" fill="none" stroke="'+R_PALETTE[index%R_PALETTE.length]+'" stroke-width="1" opacity="0.7"/>';
  });
  output+='<text x="35" y="233" font-size="11">'+esc(dated?points[0].timestamp:'Source row '+points[0].row)+'</text><text x="865" y="233" text-anchor="end" font-size="11">'+esc(dated?points[points.length-1].timestamp:'Source row '+points[points.length-1].row)+'</text>';
  svg.innerHTML=output;
}

async function trainCsv(){
  let payload;
  try{payload=csvTrainingPayload();}catch(e){msg('tr','err',esc(e.message));return;}
  if(!payload.stage_candidate&&!payload.merge_history&&!confirm('Replace the current model and training history with ONLY this CSV?'))return;
  if(!payload.stage_candidate&&payload.merge_history&&!confirm('Retrain and immediately replace the active model using merged history? Candidate staging is disabled.'))return;
  msg('tr','info','<span class="spin"></span> Training&hellip; this may take a minute.');
  try{
    const r=await fetch('/smell/learn_from_csv',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(payload)});
    const d=await r.json();
    if(!r.ok){msg('tr','err',esc(typeof d.detail==='string'?d.detail:JSON.stringify(d.detail||d)));return;}
    if(d.staged){
      const metric=d.current_accuracy==null?'Generalization not estimable':(d.current_accuracy*100).toFixed(2)+'% holdout balanced accuracy';
      msg('tr','ok','Candidate '+esc(d.candidate_id)+' saved separately.<br>'+esc(d.message)+'<br>'+esc(metric)+'<br>'+esc((d.validation||{}).warning||'Independent paired comparison is still required before claiming improvement.'));
      loadCandidates();return;
    }
    const cls=(d.classes||[]).join(', ')||'(none)';
    const acc=d.current_accuracy!=null?(d.current_accuracy*100).toFixed(2)+'%':'Generalization not estimable';
    const warnings=((d.profile_report||{}).input_quality||{}).warnings||[];
    const quality=warnings.length?`<br><strong>Data warnings:</strong> ${warnings.join('; ')}`:'';
    const received=d.samples_received||d.samples_processed;
    msg('tr','ok',`&#10003; Training complete!<br>Input rows: ${received} &nbsp;|&nbsp; Training windows used: ${d.samples_processed} &nbsp;|&nbsp; Accuracy: ${acc}<br>Profile: ${d.training_profile} &nbsp;|&nbsp; Classifier: ${d.classifier_backend} &nbsp;|&nbsp; Baseline: ${d.baseline_mode}<br>Update: ${d.update_type}<br>Known smells: <strong>${cls}</strong>${quality}`);
    // Refresh everything that depends on the model so the UI never shows a
    // stale view after a retrain: top badges, Model Info tab, and the dynamic
    // "Try" buttons (which mirror the current known classes).
    refreshStatus();loadInfo();loadClassExamples();
  }catch(e){msg('tr','err','Request failed: '+e.message);}
}

async function loadCandidates(){
  const element=document.getElementById('candidate-list');
  element.textContent='Loading candidates…';
  try{
    const response=await fetch('/smell/models/candidates',{cache:'no-store'}),data=await response.json();
    if(!response.ok)throw new Error(typeof data.detail==='string'?data.detail:JSON.stringify(data));
    const candidates=data.candidates||[];
    element.innerHTML=candidates.length?'<table class="htable"><thead><tr><th>ID / classes</th><th>Validation</th><th>Action</th></tr></thead><tbody>'+candidates.map(candidate=>{
      const validation=candidate.validation||{};
      const id=String(candidate.id||'');
      const button=/^[0-9a-f]{32}$/.test(id)?'<button class="btn bs" onclick="promoteModel(\''+id+'\')">Promote explicitly</button>':'';
      const estimable=validation.estimable===true?'Independent-group generalization estimate available':'Generalization not estimable';
      const calibration=(candidate.calibration||{}).strategy||'legacy_or_unknown';
      return '<tr><td>'+esc(id)+'<br>'+esc((candidate.classes||[]).join(', '))+'</td><td>'+esc(validation.strategy||'unknown')+'<br>'+esc(estimable)+'<br>'+esc(validation.warning||candidate.note||'')+'<br>Calibration strategy: '+esc(calibration)+'</td><td>'+button+'</td></tr>';
    }).join('')+'</tbody></table>':'<p class="hint">No staged candidates.</p>';
    if(!document.getElementById('rollback-id').value){try{document.getElementById('rollback-id').value=localStorage.getItem('enose-rollback:'+window.location.origin)||'';}catch(e){}}
  }catch(e){element.textContent='Could not load candidates: '+e.message;}
}

function loadEvaluationFile(input){
  const file=input.files[0];if(!file)return;
  const reader=new FileReader();reader.onload=event=>{document.getElementById('eval-csv').value=event.target.result;document.getElementById('eval-independent').checked=false;document.getElementById('eval-result').textContent='';};reader.readAsText(file);
}

async function evaluateCandidate(){
  const identifier=document.getElementById('eval-candidate').value.trim(),csv=document.getElementById('eval-csv').value.trim();
  if(!/^[0-9a-f]{32}$/.test(identifier)){msg('eval-result','err','Provide a valid 32-character candidate ID.');return;}
  if(!csv){msg('eval-result','err','Upload or paste the independent labelled CSV.');return;}
  if(!document.getElementById('eval-independent').checked){msg('eval-result','err','Explicitly confirm that these exposures are absent from BOTH training histories.');return;}
  const payload={candidate_id:identifier,csv_data:csv,target_column:document.getElementById('eval-target').value.trim()||'smell_label',resistance_unit:document.getElementById('eval-unit').value,independent_confirmed:true};
  msg('eval-result','info','<span class="spin"></span> Evaluating both models on exactly the same supplied rows. No model is being trained or promoted.');
  try{
    const response=await fetch('/smell/models/evaluate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}),data=await response.json();
    if(!response.ok){msg('eval-result','err',esc(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail||data)));return;}
    const comparison=data.comparison||{},active=comparison.active||{},candidate=comparison.candidate||{};
    const percentage=value=>typeof value==='number'&&Number.isFinite(value)?(100*value).toFixed(2)+'%':'Generalization not estimable';
    const rows=[['Active',active],['Candidate',candidate]].map(([name,metrics])=>'<tr><td>'+name+'</td><td>'+percentage(metrics.accuracy)+'</td><td>'+percentage(metrics.balanced_accuracy)+'</td></tr>').join('');
    document.getElementById('eval-result').innerHTML='<div class="msg info">SAME-set comparison: '+Number(comparison.rows||0)+' supplied rows. This does not establish performance outside this evaluation set.</div><table class="htable"><thead><tr><th>Model</th><th>Accuracy</th><th>Balanced accuracy</th></tr></thead><tbody>'+rows+'</tbody></table><p class="hint">'+esc(comparison.limitation||'Independence is operator-confirmed, not proven by the application.')+'</p>';
    loadCandidates();
  }catch(error){msg('eval-result','err','Evaluation failed: '+esc(error.message));}
}

async function promoteModel(identifier){
  const unevaluated=document.getElementById('allow-unevaluated').checked,regression=document.getElementById('allow-regression').checked;
  let question='Replace the active model and canonical history with candidate '+identifier+'? A rollback snapshot will be created. A new clean-air baseline will be required.';
  if(unevaluated)question+=' You explicitly accept that improvement has NOT been established by an independent paired evaluation.';
  if(regression)question+=' You explicitly permit a measured regression.';
  if(!confirm(question))return;
  try{
    const response=await fetch('/smell/models/promote',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({candidate_id:identifier,allow_unevaluated:unevaluated,allow_regression:regression})}),data=await response.json();
    if(!response.ok){msg('candidate-result','err',esc(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail)));return;}
    document.getElementById('rollback-id').value=data.rollback_id;
    try{localStorage.setItem('enose-rollback:'+window.location.origin,data.rollback_id);}catch(e){}
    msg('candidate-result','ok','Candidate promoted. Capture a new clean-air baseline. Rollback snapshot: '+esc(data.rollback_id));
    document.getElementById('allow-unevaluated').checked=false;document.getElementById('allow-regression').checked=false;
    refreshStatus();loadInfo();loadClassExamples();loadCandidates();
  }catch(e){msg('candidate-result','err','Promotion failed: '+esc(e.message));}
}

async function rollbackModel(){
  const identifier=document.getElementById('rollback-id').value.trim();
  if(!/^[0-9a-f]{32}$/.test(identifier)){msg('candidate-result','err','Provide the 32-character rollback snapshot ID returned by promotion.');return;}
  if(!confirm('Restore the model and training history from snapshot '+identifier+'? Capture a new clean-air baseline afterwards.'))return;
  try{
    const response=await fetch('/smell/models/rollback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({snapshot_id:identifier})}),data=await response.json();
    if(!response.ok){msg('candidate-result','err',esc(typeof data.detail==='string'?data.detail:JSON.stringify(data.detail)));return;}
    msg('candidate-result','ok','Rollback completed. Capture a new clean-air baseline.');
    refreshStatus();loadInfo();loadClassExamples();
  }catch(e){msg('candidate-result','err','Rollback failed: '+esc(e.message));}
}

async function refreshStatus(){
  // Show the server origin the page is talking to — crucial when the same
  // UI can be reached at both http://localhost:8080/ui and via the tuna.am
  // tunnel (http://ru.tuna.am:34200/ui). `window.location.origin` resolves
  // to whichever was actually typed into the browser, so the badge never
  // drifts from reality even behind reverse proxies.
  const sb0=document.getElementById('srv-b');
  sb0.className='badge g';sb0.textContent=window.location.origin;
  try{
    const r=await fetch('/',{cache:'no-store'});const d=await r.json();const m=d.models||{};
    const vb=document.getElementById('vlm-b');
    vb.className='badge '+(m.vlm_loaded?'g':'gr');
    vb.textContent='VLM: '+(m.vlm_loaded?'loaded':'not loaded');
    const cb=document.getElementById('clf-b');
    cb.className='badge '+(m.smell_classifier_fitted?'g':(m.smell_classifier_loaded?'y':'r'));
    cb.textContent='Classifier: '+(m.smell_classifier_fitted?'ready':(m.smell_classifier_loaded?'not trained yet':'not loaded'));
    const bk=document.getElementById('bk-b');
    const bn=m.smell_classifier_backend||'unknown';
    bk.className='badge '+(m.smell_classifier_backend?'g':'gr');
    bk.textContent='Backend: '+bn;
  }catch(e){
    // Tunnel down / server unreachable — flip badges red so researchers see
    // the problem instead of a silent stale page.
    const sb=document.getElementById('srv-b');
    sb.className='badge r';sb.textContent=window.location.origin+' (unreachable)';
  }
  try{
    const r=await fetch('/smell/model_info',{cache:'no-store'});const d=await r.json();
    const cls=d.classes||[];
    document.getElementById('classify-unit-hint').textContent=['ohm','kohm','mohm'].includes(d.resistance_unit)
      ?'Active model requires '+d.resistance_unit+'. Declare the actual units of your entered values; they are not silently rescaled.'
      :'Active model units are unverified. Declare known units and verify acquisition compatibility before trusting predictions.';
    const sb=document.getElementById('cls-b');
    sb.className='badge '+(cls.length?'g':'gr');
    sb.textContent='Known smells: '+(cls.length||'none');
  }catch(e){}
}

async function loadInfo(){
  const el=document.getElementById('sdet');
  el.innerHTML='<span class="spin"></span> Loading&hellip;';
  try{
    const r=await fetch('/smell/model_info',{cache:'no-store'});const d=await r.json();
    if(!d.is_fitted){
      el.innerHTML='<div class="msg info">Model is not trained yet. Go to <strong>Train</strong> to upload a CSV file.</div>';return;
    }
    const cls=d.classes||[];
    const h=d.training_history||{};
    const acc=h.accuracy?.slice(-1)[0];
    const bal=h.balanced_accuracy?.slice(-1)[0];
    const tags=cls.map(c=>`<span class="ctag">${c}</span>`).join('');

    // At-a-glance facts block — surfaces model metadata that used to be buried
    // or not shown at all (feature count, calibration, sample totals).
    const feat=d.features||{};
    const calib=d.calibration||{};
    const drift=d.drift||{};
    const validation=d.validation||{};
    const nFeat=(feat.model_input||feat.all||[]).length;
    const total=d.total_training_samples||0;
    const factsHtml=`<div class="lvmeta" style="margin-top:.75rem">
      <div class="lvstat"><div class="k">Known classes</div><div class="v">${cls.length}</div></div>
      <div class="lvstat"><div class="k">Features</div><div class="v">${nFeat}</div></div>
      <div class="lvstat"><div class="k">Resistance unit</div><div class="v">${['ohm','kohm','mohm'].includes(d.resistance_unit)?d.resistance_unit:'unverified'}</div></div>
      <div class="lvstat"><div class="k">Training samples</div><div class="v">${total}</div></div>
      <div class="lvstat"><div class="k">Training runs</div><div class="v">${h.accuracy?.length||0}</div></div>
      <div class="lvstat"><div class="k">Last accuracy</div><div class="v" style="font-size:.9rem">${acc!=null?(acc*100).toFixed(1)+'%':'Generalization not estimable'}</div></div>
      <div class="lvstat"><div class="k">Balanced acc.</div><div class="v" style="font-size:.9rem">${bal!=null?(bal*100).toFixed(1)+'%':'Generalization not estimable'}</div></div>
      <div class="lvstat"><div class="k">Calibration</div><div class="v" style="font-size:.9rem">${calib.enabled?(calib.method||'on'):'off'}</div></div>
      <div class="lvstat"><div class="k">Calibration strategy</div><div class="v" style="font-size:.8rem">${esc(calib.strategy||'legacy_or_unknown')}</div></div>
      <div class="lvstat"><div class="k">Validation strategy</div><div class="v" style="font-size:.8rem">${esc(validation.strategy||'unknown')}</div></div>
      <div class="lvstat"><div class="k">Generalization estimable</div><div class="v" style="font-size:.9rem">${validation.estimable===true?'yes':'no'}</div></div>
      <div class="lvstat"><div class="k">Backend</div><div class="v" style="font-size:.9rem">${d.classifier_backend||'balanced_rf'}</div></div>
      <div class="lvstat"><div class="k">Baseline mode</div><div class="v" style="font-size:.9rem">${drift.baseline_mode||'none'}</div></div>
      <div class="lvstat"><div class="k">Live baseline</div><div class="v" style="font-size:.9rem">${drift.baseline_captured?'captured':'missing'}</div></div>
    </div>`;
    const validationHtml=validation.warning||validation.estimable!==true
      ?`<div class="msg info"><strong>Validation limitation:</strong> ${esc(validation.warning||'Generalization not estimable from independent groups; collect additional independent exposures.')}</div>`:'';

    // Class distribution — how many training samples back each class. Uneven
    // bars flag under-represented smells that the model will predict weakly.
    const dist=d.class_distribution||{};
    const distKeys=Object.keys(dist);
    let distHtml='';
    if(distKeys.length){
      const mx=Math.max(...distKeys.map(k=>dist[k]),1);
      const denom=total||distKeys.reduce((s,k)=>s+dist[k],0)||1;
      const rows=distKeys.sort((a,b)=>dist[b]-dist[a]).map(k=>{
        const n=dist[k];const pct=(n/denom*100).toFixed(1);
        return `<div class="prow">
          <div class="pname" title="${k}">${k}</div>
          <div class="pbg"><div class="pbar" style="width:${(n/mx*100).toFixed(1)}%;background:#2563eb"></div></div>
          <div class="ppct">${n}</div></div>`;
      }).join('');
      distHtml=`<h3 style="font-size:.95rem;margin-top:1rem;margin-bottom:.5rem">Class distribution
        <span style="font-weight:400;color:var(--muted);font-size:.8rem">(${denom} samples total)</span></h3>
        <div class="plist">${rows}</div>`;
    }

    // Per-class P/R/F1 table — empty dict when the loaded model predates
    // metric persistence; the hint below nudges the user to retrain.
    const pcm=d.per_class_metrics||{};
    const pcmKeys=Object.keys(pcm);
    let pcmHtml='';
    if(pcmKeys.length){
      const rows=pcmKeys.sort().map(k=>{
        const m=pcm[k]||{};
        const p=(m.precision!=null)?(m.precision*100).toFixed(1)+'%':'Generalization not estimable';
        const rc=(m.recall!=null)?(m.recall*100).toFixed(1)+'%':'Generalization not estimable';
        const f=(m.f1!=null)?(m.f1*100).toFixed(1)+'%':'Generalization not estimable';
        const sup=m.support||0;
        // Colour-code F1 so weak classes jump out at a glance.
        const fv=+m.f1||0;
        const col=m.f1==null?'#64748b':fv>=0.85?'#16a34a':(fv>=0.7?'#ca8a04':'#dc2626');
        return `<tr><td><strong>${k}</strong></td><td>${p}</td><td>${rc}</td>
          <td style="color:${col};font-weight:600">${f}</td><td>${sup}</td></tr>`;
      }).join('');
      pcmHtml=`<h3 style="font-size:.95rem;margin-top:1rem;margin-bottom:.5rem">Per-class metrics
        <span style="font-weight:400;color:var(--muted);font-size:.8rem">(last test split: ${d.last_test_size||0} samples)</span></h3>
        <table class="htable">
          <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1</th><th>Support</th></tr></thead>
          <tbody>${rows}</tbody>
        </table>`;
    }else{
      pcmHtml=`<div class="msg info" style="margin-top:1rem">${validation.estimable===true?'Per-class metrics are unavailable in this artifact.':'Generalization not estimable; collect additional independent exposures. Retraining the same correlated rows does not create independent validation.'}</div>`;
    }

    // Confusion matrix — small enough to render as an HTML table.
    let cmHtml='';
    const cm=d.confusion_matrix,cl=d.confusion_labels||[];
    if(cm&&cm.length&&cl.length===cm.length){
      // Find max so we can shade cells by intensity.
      let mx=1;cm.forEach(row=>row.forEach(v=>{if(v>mx)mx=v;}));
      const thead='<tr><th></th>'+cl.map(c=>`<th>${c}</th>`).join('')+'</tr>';
      const body=cm.map((row,i)=>{
        const cells=row.map((v,j)=>{
          const intensity=Math.min(1,v/mx);
          const isDiag=i===j;
          const bg=isDiag?`rgba(22,163,74,${intensity.toFixed(2)})`
                         :(v>0?`rgba(220,38,38,${(intensity*0.75).toFixed(2)})`:'transparent');
          const fg=(intensity>0.5)?'#fff':'var(--txt)';
          return `<td style="text-align:center;background:${bg};color:${fg}">${v||''}</td>`;
        }).join('');
        return `<tr><th style="text-align:right">${cl[i]}</th>${cells}</tr>`;
      }).join('');
      cmHtml=`<h3 style="font-size:.95rem;margin-top:1rem;margin-bottom:.35rem">Confusion matrix
        <span style="font-weight:400;color:var(--muted);font-size:.8rem">rows = true, cols = predicted</span></h3>
        <table class="htable" style="font-variant-numeric:tabular-nums">
          <thead>${thead}</thead><tbody>${body}</tbody></table>`;
    }

    el.innerHTML=`
      <p><strong>Known smells (${cls.length}):</strong></p>
      <div class="ctags">${tags||'<em style="color:var(--muted)">none yet</em>'}</div>
      ${factsHtml}
      ${validationHtml}
      ${distHtml}
      ${pcmHtml}
      ${cmHtml}
      <p style="margin-top:1rem;font-size:.82rem;color:var(--muted)">Full API docs: <a href="/docs" target="_blank">/docs</a></p>`;
  }catch(e){el.innerHTML=`<div class="msg err">Error: ${e.message}</div>`;}
}

// ── LIVE TAB ────────────────────────────────────────────────────────────────
// Polling-based (not WebSocket) because tuna.am is a plain TCP tunnel to
// FastAPI/uvicorn. /sensor/live/recent?since=<id> is incremental so the
// wire cost stays bounded no matter how long the tab is left open.
const LV={on:false,timer:null,lastId:-1,rows:[],err:0,serverOffset:0};
const R_PALETTE=['#1d4ed8','#2563eb','#3b82f6','#60a5fa','#7c3aed','#9333ea','#a855f7','#c084fc',
                 '#0891b2','#06b6d4','#22d3ee','#10b981','#059669','#65a30d','#84cc16','#eab308','#f59e0b'];
const E_PALETTE={T:'#dc2626',H:'#2563eb',CO2:'#16a34a',H2S:'#a855f7',CH2O:'#f59e0b'};

function lvOnShow(){
  // Lazy first poll — surface the current buffer state even without starting
  // the stream. Useful to just *peek* what the client has been sending.
  lvPollOnce();
}
function lvToggle(){
  LV.on=!LV.on;
  const btn=document.getElementById('lv-tgl');
  const dot=document.getElementById('lv-dot');
  const st=document.getElementById('lv-state');
  if(LV.on){
    btn.textContent='\u25A0 Stop polling';btn.classList.remove('bp');btn.classList.add('bs');
    dot.className='lvdot on';st.textContent='polling';
    lvPollOnce();LV.timer=setInterval(lvPollOnce,1000);
  }else{
    btn.textContent='\u25B6 Start polling';btn.classList.remove('bs');btn.classList.add('bp');
    dot.className='lvdot off';st.textContent='idle';
    clearInterval(LV.timer);LV.timer=null;
  }
}
async function lvPollOnce(){
  try{
    const r=await fetch(`/sensor/live/recent?since=${LV.lastId}&limit=500`,{cache:'no-store'});
    if(!r.ok)throw new Error('HTTP '+r.status);
    const d=await r.json();
    if(Number.isFinite(d.server_time))LV.serverOffset=Date.now()/1000-d.server_time;
    const items=d.items||[];
    if(items.length){
      // Rebuild from scratch if the server was cleared (last_id regressed).
      if(d.last_id<LV.lastId)LV.rows=[];
      LV.rows=LV.rows.concat(items);
      // Keep memory bounded even when the tab stays open for hours.
      if(LV.rows.length>2000)LV.rows.splice(0,LV.rows.length-2000);
      LV.lastId=d.last_id??LV.lastId;
    }
    document.getElementById('lv-n').textContent=(d.buffered||0)+' / '+(d.capacity||'?');
    document.getElementById('lv-msg').innerHTML='';
    LV.err=0;
    lvRedraw();
  }catch(e){
    LV.err++;
    if(LV.err>=3)document.getElementById('lv-msg').innerHTML=
      `<div class="msg err">SERVER ERROR: polling failed (${esc(e.message)}). Check the server address, connection and server log. This is not a sensor classification.</div>`;
  }
}
async function lvClear(){
  try{
    const r=await fetch('/sensor/live/clear',{method:'DELETE'});
    if(r.ok){LV.rows=[];LV.lastId=-1;lvRedraw();
      document.getElementById('lv-msg').innerHTML='<div class="msg ok">Buffer cleared.</div>';
      setTimeout(()=>{document.getElementById('lv-msg').innerHTML='';},2000);}
  }catch(e){}
}

async function downloadLiveDiagnostics(){
  msg('lv-action','info','Collecting read-only server, model and acquisition diagnostics. No USB or heater commands will be sent.');
  const endpoints={live:'/sensor/live/stats',health:'/health',server:'/',model:'/smell/model_info'};
  const report={captured_at:new Date().toISOString(),server_origin:window.location.origin,read_only:true};
  await Promise.all(Object.entries(endpoints).map(async([name,path])=>{
    try{const response=await fetch(path,{cache:'no-store'});report[name]={http_status:response.status,data:await response.json()};}
    catch(error){report[name]={error:error.message};}
  }));
  try{
    const blob=new Blob([JSON.stringify(report,null,2)],{type:'application/json'}),url=URL.createObjectURL(blob),anchor=document.createElement('a');
    anchor.href=url;anchor.download='enose-diagnostics-'+report.captured_at.replace(/[:.]/g,'-')+'.json';document.body.appendChild(anchor);anchor.click();anchor.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
    msg('lv-action','ok','Diagnostics downloaded. They contain declared acquisition metadata, not proof of physical calibration or guaranteed heater shutdown.');
  }catch(error){msg('lv-action','err','Could not download diagnostics: '+esc(error.message));}
}

async function lvBaseline(){
  msg('lv-action','info','<span class="spin"></span> Checking stability and capturing clean air&hellip;');
  try{
    const r=await fetch('/smell/baseline/live?window=60&max_relative_slope=0.002&min_samples=10',{method:'POST'});
    const d=await r.json();
    if(!r.ok){msg('lv-action','err',d.detail||JSON.stringify(d));return;}
    msg('lv-action','ok',`Baseline captured from ${d.n_air_samples} stable samples. Stability score: ${Number(d.stability_score).toFixed(6)}.`);
    loadInfo();
  }catch(e){msg('lv-action','err','Request failed: '+e.message);}
}

async function lvClassifyStable(){
  msg('lv-action','info','<span class="spin"></span> Checking and classifying the stable window&hellip;');
  try{
    const r=await fetch('/smell/classify_stable?window=60&max_relative_slope=0.002&min_samples=10',{method:'POST'});
    const d=await r.json();
    if(!r.ok){msg('lv-action','err',d.detail||JSON.stringify(d));return;}
    const pct=(Number(d.confidence||0)*100).toFixed(1);
    msg('lv-action','ok',`Stable-window prediction: <strong>${d.predicted_smell}</strong> (${pct}%), using ${d.n_samples} samples. Stability score: ${Number(d.stability_score).toFixed(6)}.`);
  }catch(e){msg('lv-action','err','Request failed: '+e.message);}
}

async function lvClassifyFast(){
  const windowSeconds=Number(document.getElementById('lv-fast-win').value)||15;
  msg('lv-action','info',`<span class="spin"></span> Aggregating the last ${windowSeconds} seconds&hellip;`);
  try{
    const binSeconds=Math.max(2,Math.min(5,windowSeconds/2));
    const r=await fetch(`/smell/classify_window?window=${windowSeconds}&bin_seconds=${binSeconds}&min_samples=5&min_confidence=0.45&min_margin=0.10`,{method:'POST'});
    const d=await r.json();
    if(!r.ok){msg('lv-action','err',d.detail||JSON.stringify(d));return;}
    const pct=(Number(d.confidence||0)*100).toFixed(1);
    const margin=(Number(d.confidence_margin||0)*100).toFixed(1);
    const state=d.abstained?'Low confidence: abstained':(d.provisional?'Provisional response':'Stable response');
    const cls=d.abstained?`unknown (best candidate: ${d.candidate_smell})`:d.predicted_smell;
    msg('lv-action',d.abstained?'info':'ok',`${state}: <strong>${cls}</strong> (${pct}%, margin ${margin}%), ${Number(d.measurement_latency_seconds).toFixed(1)} s observed across ${d.bins_used} bins; server inference ${Number(d.inference_compute_ms||0).toFixed(1)} ms.`);
  }catch(e){msg('lv-action','err','Request failed: '+e.message);}
}

async function lvRecovery(){
  msg('lv-action','info','<span class="spin"></span> Comparing the last 15 seconds with clean air&hellip;');
  try{
    const r=await fetch('/smell/recovery?window=15&response_threshold=0.12&min_samples=5');
    const d=await r.json();
    if(!r.ok){msg('lv-action','err',d.detail||JSON.stringify(d));return;}
    const text=d.recovered?'Recovered: ready for the next exposure.':'Not recovered: keep purging in clean air.';
    msg('lv-action',d.recovered?'ok':'info',`${text} Response distance: ${Number(d.response_score).toFixed(3)}; stability: ${Number(d.stability_score).toFixed(6)}.`);
  }catch(e){msg('lv-action','err','Request failed: '+e.message);}
}

function lvWindowRows(){
  const w=parseFloat(document.getElementById('lv-win').value)||0;
  if(!LV.rows.length)return [];
  if(w<=0)return LV.rows;
  const tmax=LV.rows[LV.rows.length-1].t;
  return LV.rows.filter(r=>tmax-r.t<=w);
}

function lvRedraw(){
  const rows=lvWindowRows();
  document.getElementById('lv-shown').textContent=rows.length;
  if(rows.length){
    const last=rows[rows.length-1];
    const a=last.acquisition||{};
    const age=Math.max(0,Date.now()/1000-LV.serverOffset-last.t)+Math.max(0,Number(a.sample_age_seconds)||0);
    const staleAfter=Math.max(0.1,Number(a.stale_after_seconds)||3);
    document.getElementById('lv-fresh').textContent=(a.valid===false?'INVALID':age>staleAfter?'STALE':'fresh')+' / '+age.toFixed(1)+' s';
    const value=(v)=>v==null?'unknown':String(v);
    document.getElementById('lv-unit').textContent='['+value(a.resistance_unit||'legacy / unspecified')+']';
    document.getElementById('lv-device').textContent=[
      'Backend: '+value(a.backend), 'Board: '+value(a.device_id), 'Firmware: '+value(a.firmware_version),
      'Frame: '+value(a.frame_index), 'Dropped frames: '+value(a.dropped_frames),
      'Sensor temperatures (not ambient): '+value(a.temp0_c)+' / '+value(a.temp1_c)+' °C; CSV active temperature: '+value(a.temp_actual_c)+' °C',
      'Heater duty: '+value(a.duty_permille)+' ‰', 'Status/fault flags: '+value(a.flags)
    ].join(' | ');
    const heater=a.heater;
    document.getElementById('lv-heater').textContent=heater&&typeof heater==='object'
      ?['Heater (last reported): '+value(heater.state),'Off verified: '+value(heater.off_verified),
        'Reason: '+value(heater.reason),'Target / maximum: '+value(heater.target_c)+' / '+value(heater.maximum_c)+' °C',
        'Host-loss watchdog: '+value(heater.host_loss_watchdog),
        heater.host_loss_watchdog===false?'No firmware host-loss shutdown guarantee. A killed process, USB disconnect or host crash cannot guarantee heater off.':'',
        age>staleAfter?'STALE heater telemetry; do not assume the last state is current.':''].filter(Boolean).join(' | ')
      :'Heater status unavailable (legacy backend or no diagnostics). Missing telemetry does not establish that heating is off.';
    document.getElementById('lv-env-source').textContent=a.environment_source==='defaults'
      ?'Environmental sensors: UNMEASURED. Compatibility defaults are excluded from the chart.'
      :'Environmental source: '+value(a.environment_source);
    document.getElementById('lv-prediction-error').textContent=last.prediction_error||'';
    if(a.valid===false)document.getElementById('lv-prediction-error').textContent='INVALID MEASUREMENT: '+(a.reason||last.prediction_error||'Inspect the acquisition diagnostics and sensor status; prediction is blocked.');
    else if(age>staleAfter)document.getElementById('lv-prediction-error').textContent='STALE STREAM: no fresh reading within '+staleAfter+' seconds. Check the client, USB connection and board stream; do not interpret the last prediction as current.';
    else if(last.predicted==='unknown')document.getElementById('lv-prediction-error').textContent='UNKNOWN: decision thresholds were not met. Check model compatibility and clean-air baseline; collect a stable exposure.';
    else if(!last.predicted&&!last.prediction_error)document.getElementById('lv-prediction-error').textContent='WAITING FOR PREDICTION: readings are arriving. Enable client classification or use Fast / Stable prediction after training a compatible model.';
    document.getElementById('lv-last').textContent=last.predicted||last.label||'\u2014';
    document.getElementById('lv-conf').textContent=
      (last.confidence!=null?(last.confidence*100).toFixed(1)+'%':'\u2014');
  }else{
    document.getElementById('lv-fresh').textContent='WAITING FOR CLIENT';
    document.getElementById('lv-device').textContent='Acquisition metadata not available.';
    document.getElementById('lv-heater').textContent='Heater status unavailable. Missing telemetry does not establish that heating is off.';
    document.getElementById('lv-env-source').textContent='';
    document.getElementById('lv-prediction-error').textContent='No measurements received. Start the acquisition client with --live and the correct --server address. Browser polling alone does not start acquisition.';
    document.getElementById('lv-unit').textContent='';
    document.getElementById('lv-last').textContent='\u2014';
    document.getElementById('lv-conf').textContent='\u2014';
  }
  const norm=document.getElementById('lv-norm').checked;
  lvDrawPanel('lv-svgR',rows,RES,R_PALETTE,{normPerTrace:norm,width:800,height:220});
  lvDrawPanel('lv-svgE',rows,ENV,ENV.map(n=>E_PALETTE[n]),{normPerTrace:true,width:800,height:180});
  lvDrawConf('lv-svgC',rows);
}

function lvBreakBefore(rows,index){
  if(index===0)return true;
  const previous=rows[index-1], current=rows[index];
  const a=previous.acquisition||{}, b=current.acquisition||{};
  const changed=['backend','device_id','resistance_unit','segment_id','config'].some(k=>JSON.stringify(a[k])!==JSON.stringify(b[k]));
  const reset=a.frame_index!=null&&b.frame_index!=null&&b.frame_index<=a.frame_index;
  return changed||reset||Number(b.dropped_frames||0)>Number(a.dropped_frames||0)||current.t-previous.t>3;
}

function lvDrawPanel(id,rows,names,palette,opt){
  const svg=document.getElementById(id);
  const W=opt.width,H=opt.height,PAD_L=28,PAD_R=90,PAD_T=8,PAD_B=20;
  const plotW=W-PAD_L-PAD_R,plotH=H-PAD_T-PAD_B;
  if(!rows.length){
    svg.innerHTML=`<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#94a3b8" font-size="13">
      No live samples yet. Start a client with <tspan font-family="monospace">--live</tspan>.</text>`;
    return;
  }
  const t0=rows[0].t,t1=rows[rows.length-1].t||t0+1,dt=Math.max(t1-t0,1e-6);
  // Pre-extract per-sensor series.
  const series=names.map(n=>rows.map(r=>{
    const a=r.acquisition||{};
    if(a.valid===false||(ENV.includes(n)&&a.environment_source==='defaults'))return null;
    const v=(r.sample||{})[n];return v==null||!Number.isFinite(+v)?null:+v;
  }));
  let parts=[];
  // Axes.
  parts.push(`<rect x="${PAD_L}" y="${PAD_T}" width="${plotW}" height="${plotH}" fill="#fafafa" stroke="#e2e8f0"/>`);
  for(let g=0;g<=4;g++){
    const y=PAD_T+(plotH*g/4);
    parts.push(`<line x1="${PAD_L}" y1="${y}" x2="${PAD_L+plotW}" y2="${y}" stroke="#f1f5f9"/>`);
  }
  parts.push(`<text x="${PAD_L}" y="${H-4}" font-size="10" fill="#64748b">t-${(dt).toFixed(1)}s</text>`);
  parts.push(`<text x="${PAD_L+plotW}" y="${H-4}" font-size="10" fill="#64748b" text-anchor="end">now</text>`);
  // Series.
  names.forEach((n,i)=>{
    const s=series[i];
    const clean=s.filter(v=>v!=null);
    if(!clean.length)return;
    let mn,mx;
    if(opt.normPerTrace){mn=Math.min(...clean);mx=Math.max(...clean);}
    else{const all=series.flat().filter(v=>v!=null);mn=Math.min(...all);mx=Math.max(...all);}
    const rng=mx-mn||1;
    let path='',first=true;
    rows.forEach((r,k)=>{
      if(lvBreakBefore(rows,k))first=true;
      const v=s[k];if(v==null){first=true;return;}
      const x=PAD_L+((r.t-t0)/dt)*plotW;
      const y=PAD_T+plotH-((v-mn)/rng)*plotH;
      path+=(first?'M':'L')+x.toFixed(1)+' '+y.toFixed(1)+' ';
      first=false;
    });
    parts.push(`<path d="${path}" fill="none" stroke="${palette[i%palette.length]}" stroke-width="1.3" stroke-linejoin="round"/>`);
    // Legend.
    const ly=PAD_T+12+i*13;
    if(ly<H-4){
      parts.push(`<rect x="${PAD_L+plotW+8}" y="${ly-8}" width="10" height="3" fill="${palette[i%palette.length]}"/>`);
      const lastVal=clean[clean.length-1];
      parts.push(`<text x="${PAD_L+plotW+22}" y="${ly-4}" font-size="10" fill="#475569" font-family="monospace">${n} ${lastVal.toFixed(2)}</text>`);
    }
  });
  svg.innerHTML=parts.join('');
}

function lvDrawConf(id,rows){
  const svg=document.getElementById(id);
  const W=800,H=120,PAD_L=28,PAD_R=90,PAD_T=8,PAD_B=20;
  const plotW=W-PAD_L-PAD_R,plotH=H-PAD_T-PAD_B;
  const confd=rows.filter(r=>r.confidence!=null);
  if(!confd.length){
    svg.innerHTML=`<text x="${W/2}" y="${H/2}" text-anchor="middle" fill="#94a3b8" font-size="12">
      Run the client with <tspan font-family="monospace">--live-classify</tspan> to see confidence over time.</text>`;
    return;
  }
  const t0=rows[0].t,t1=rows[rows.length-1].t||t0+1,dt=Math.max(t1-t0,1e-6);
  let parts=[];
  parts.push(`<rect x="${PAD_L}" y="${PAD_T}" width="${plotW}" height="${plotH}" fill="#fafafa" stroke="#e2e8f0"/>`);
  // 0.6 threshold line.
  const ythr=PAD_T+plotH*(1-0.6);
  parts.push(`<line x1="${PAD_L}" y1="${ythr}" x2="${PAD_L+plotW}" y2="${ythr}" stroke="#fca5a5" stroke-dasharray="4 3"/>`);
  parts.push(`<text x="${PAD_L+plotW+4}" y="${ythr+3}" font-size="10" fill="#dc2626">0.6</text>`);
  // Colour each segment by its predicted class for a cheap visual grouping.
  const classColor={};let palIdx=0;
  const basePal=['#2563eb','#16a34a','#dc2626','#9333ea','#f59e0b','#0891b2','#db2777','#65a30d'];
  function colorFor(c){if(!c)return '#94a3b8';if(!(c in classColor))classColor[c]=basePal[(palIdx++)%basePal.length];return classColor[c];}
  // Draw as coloured dots + thin connecting line.
  let path='',first=true;
  confd.forEach((r,k)=>{
    if(lvBreakBefore(confd,k)||(r.acquisition||{}).valid===false)first=true;
    const x=PAD_L+((r.t-t0)/dt)*plotW;
    const y=PAD_T+plotH-Math.max(0,Math.min(1,r.confidence))*plotH;
    path+=(first?'M':'L')+x.toFixed(1)+' '+y.toFixed(1)+' ';
    first=false;
    parts.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="2.5" fill="${colorFor(r.predicted)}"/>`);
  });
  parts.push(`<path d="${path}" fill="none" stroke="#cbd5e1" stroke-width="1"/>`);
  // Legend of classes seen.
  let ly=PAD_T+12;
  Object.keys(classColor).forEach(c=>{
    if(ly<H-4){
      parts.push(`<rect x="${PAD_L+plotW+8}" y="${ly-8}" width="10" height="8" fill="${classColor[c]}"/>`);
      parts.push(`<text x="${PAD_L+plotW+22}" y="${ly-1}" font-size="10" fill="#475569">${c}</text>`);
      ly+=13;
    }
  });
  parts.push(`<text x="${PAD_L-4}" y="${PAD_T+6}" font-size="10" fill="#64748b" text-anchor="end">1.0</text>`);
  parts.push(`<text x="${PAD_L-4}" y="${PAD_T+plotH}" font-size="10" fill="#64748b" text-anchor="end">0</text>`);
  svg.innerHTML=parts.join('');
}

// ── DRIFT ───────────────────────────────────────────────────────────────────
async function drRefresh(){
  const body=document.getElementById('dr-body');
  const sum=document.getElementById('dr-sum');
  body.innerHTML='<span class="spin"></span> Computing drift&hellip;';
  sum.textContent='';
  try{
    const r=await fetch('/smell/drift',{cache:'no-store'});
    const d=await r.json();
    if(!r.ok){body.innerHTML=`<div class="msg err">${d.detail||'error'}</div>`;return;}
    const ps=d.per_sensor||{};
    const sensors=Object.keys(ps);
    if(!sensors.length){body.innerHTML='<div class="msg info">No sensors to compare yet.</div>';return;}
    // Overall badge.
    const st=d.overall_status||'ok';
    const label={ok:'In-range',warn:'Shifting',out:'Drifted'}[st]||st;
    const badgeCls={ok:'g',warn:'y',out:'r'}[st]||'gr';
    sum.innerHTML=`<span class="badge ${badgeCls}">${label}</span>
      &nbsp;live=${d.live_buffer_n} / train=${d.train_n}`;
    // Sort: drifted first, then warn, then ok, then na — within a tier by |z|.
    const rank={out:0,warn:1,ok:2,na:3};
    const ordered=sensors.slice().sort((a,b)=>{
      const ra=rank[ps[a].status]||3,rb=rank[ps[b].status]||3;
      if(ra!==rb)return ra-rb;
      return (Math.abs(ps[b].z_shift||0))-(Math.abs(ps[a].z_shift||0));
    });
    const rows=ordered.map(n=>{
      const m=ps[n];
      const col={out:'#dc2626',warn:'#ca8a04',ok:'#16a34a',na:'#94a3b8'}[m.status]||'#64748b';
      const z=(m.z_shift!=null)?m.z_shift.toFixed(2):'&mdash;';
      const sr=(m.std_ratio!=null)?m.std_ratio.toFixed(2):'&mdash;';
      const lm=(m.live_mean!=null)?m.live_mean.toFixed(3):'&mdash;';
      const tm=(m.train_mean!=null)?m.train_mean.toFixed(3):'&mdash;';
      return `<tr>
        <td><strong>${n}</strong></td>
        <td style="color:${col};font-weight:600">${m.status.toUpperCase()}</td>
        <td style="font-variant-numeric:tabular-nums">${tm}</td>
        <td style="font-variant-numeric:tabular-nums">${lm}</td>
        <td style="font-variant-numeric:tabular-nums">${z}</td>
        <td style="font-variant-numeric:tabular-nums">${sr}</td>
        <td>${m.live_n||0}</td>
      </tr>`;
    }).join('');
    body.innerHTML=`<table class="htable">
      <thead><tr><th>Sensor</th><th>Status</th><th>Train mean</th><th>Live mean</th>
        <th>z-shift</th><th>std ratio</th><th>Live n</th></tr></thead>
      <tbody>${rows}</tbody></table>
      <p style="margin-top:.5rem;font-size:.78rem;color:var(--muted)">
        Thresholds &mdash; warn: |z|&gt;${d.thresholds.z_warn}, std-ratio outside [${d.thresholds.std_ratio_warn.join(', ')}];
        out: |z|&gt;${d.thresholds.z_out}, std-ratio outside [${d.thresholds.std_ratio_out.join(', ')}].
      </p>`;
  }catch(e){body.innerHTML=`<div class="msg err">Request failed: ${e.message}</div>`;}
}
</script>
</body>
</html>"""


@router.get("/ui", response_class=HTMLResponse, include_in_schema=False)
async def web_ui() -> HTMLResponse:
    """Browser UI for classifying smells and training the model without any coding."""
    return HTMLResponse(content=_HTML)

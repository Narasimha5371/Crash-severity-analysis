"""Lightweight Web UI for Vehicle Crash Damage Severity Assessment & XAI Report."""

import base64
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from src.inference import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS, format_explanation_report, predict_media

HOST = "127.0.0.1"
PORT = 8000
MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB

MODEL_CHECKPOINTS = {
    "swin": "checkpoints/swin_best.pt",
    "maxvit": "checkpoints/maxvit_best.pt",
    "cnn": "checkpoints/cnn_best.pt",
    "vit": "checkpoints/vit_best.pt",
}

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Crash Severity AI — Vehicle Damage & XAI Report</title>
  <style>
    :root {
      --bg: #0f172a; --card: #1e293b; --border: #334155;
      --text: #f8fafc; --muted: #94a3b8; --accent: #38bdf8;
      --low: #22c55e; --med: #f59e0b; --high: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
    }
    .container { max-width: 1120px; margin: 0 auto; padding: 28px 20px 48px; }
    header { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 24px; }
    h1 { margin: 0; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; }
    .subtitle { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .grid { display: grid; grid-template-columns: 380px 1fr; gap: 20px; align-items: start; }
    @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
    .card {
      background: var(--card); border: 1px solid var(--border);
      border-radius: 14px; padding: 20px; box-shadow: 0 10px 25px rgba(0,0,0,0.25);
    }
    .dropzone {
      border: 2px dashed var(--border); border-radius: 12px; padding: 28px 16px;
      text-align: center; cursor: pointer; transition: border-color .2s, background .2s;
      background: rgba(15, 23, 42, 0.45);
    }
    .dropzone.dragover { border-color: var(--accent); background: rgba(56, 189, 248, 0.08); }
    .dropzone strong { display: block; font-size: 0.98rem; margin-bottom: 4px; }
    .dropzone span { color: var(--muted); font-size: 0.82rem; }
    label { display: block; font-size: 0.85rem; color: var(--muted); margin: 16px 0 6px; font-weight: 600; }
    select, button {
      width: 100%; padding: 10px 12px; border-radius: 10px; font-size: 0.95rem;
      border: 1px solid var(--border); background: #0f172a; color: var(--text);
    }
    button.primary {
      margin-top: 16px; background: var(--accent); color: #0f172a; font-weight: 700;
      border: none; cursor: pointer; transition: opacity .15s;
    }
    button.primary:disabled { opacity: 0.5; cursor: not-allowed; }
    button.secondary {
      margin-top: 12px; background: transparent; color: var(--accent);
      border: 1px solid var(--border); cursor: pointer; width: auto; padding: 8px 14px; font-size: 0.85rem;
    }
    .preview { margin-top: 16px; border-radius: 10px; overflow: hidden; background: #020617; display: none; }
    .preview img, .preview video { width: 100%; max-height: 260px; object-fit: contain; display: block; }
    .file-meta { font-size: 0.82rem; color: var(--muted); margin-top: 8px; word-break: break-all; }
    .empty-state { color: var(--muted); text-align: center; padding: 64px 20px; }
    .badge {
      display: inline-block; padding: 6px 14px; border-radius: 999px; font-weight: 800;
      font-size: 0.88rem; letter-spacing: 0.04em; text-transform: uppercase;
    }
    .badge-low { background: rgba(34,197,94,0.18); color: #4ade80; border: 1px solid rgba(34,197,94,0.4); }
    .badge-medium { background: rgba(245,158,11,0.18); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
    .badge-high { background: rgba(239,68,68,0.18); color: #f87171; border: 1px solid rgba(239,68,68,0.4); }
    .report-top { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid var(--border); padding-bottom: 16px; }
    .conf { font-size: 1.5rem; font-weight: 800; }
    .kv-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; margin-top: 16px; }
    @media (max-width: 600px) { .kv-grid { grid-template-columns: 1fr; } }
    .kv { background: rgba(15, 23, 42, 0.55); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
    .kv .k { font-size: 0.75rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
    .kv .v { font-size: 0.94rem; font-weight: 600; margin-top: 4px; }
    .probs { margin-top: 18px; }
    .prob-row { margin-bottom: 10px; }
    .prob-label { display: flex; justify-content: space-between; font-size: 0.86rem; margin-bottom: 4px; }
    .bar-bg { height: 10px; background: #0f172a; border-radius: 999px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 999px; transition: width .35s ease; }
    .section-title { font-size: 0.92rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--accent); margin: 20px 0 8px; font-weight: 700; }
    ul.drivers { margin: 0; padding-left: 18px; color: #e2e8f0; font-size: 0.92rem; }
    ul.drivers li { margin-bottom: 6px; }
    pre.raw-report {
      background: #020617; border: 1px solid var(--border); border-radius: 10px;
      padding: 14px; font-size: 0.8rem; color: #cbd5e1; overflow-x: auto; white-space: pre-wrap; margin-top: 12px;
    }
    .error-box { background: rgba(239,68,68,0.14); border: 1px solid rgba(239,68,68,0.45); color: #fca5a5; padding: 12px; border-radius: 10px; margin-top: 12px; display: none; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Vehicle Crash Severity &amp; XAI Diagnostic</h1>
        <div class="subtitle">Upload a collision photograph or dashcam video for NHTSA DAMSEV &amp; structural damage analysis</div>
      </div>
    </header>

    <div class="grid">
      <div class="card">
        <div id="dropzone" class="dropzone">
          <strong>Drop crash image or video here</strong>
          <span>or click to browse (.jpg, .png, .webp, .mp4, .avi, .mov)</span>
          <input id="fileInput" type="file" accept="image/*,video/*" hidden />
        </div>

        <div id="previewBox" class="preview"></div>
        <div id="fileMeta" class="file-meta"></div>

        <label for="modelSelect">Vision Model Architecture</label>
        <select id="modelSelect">
          <option value="swin">Swin Transformer (Best — 87.83% Val)</option>
          <option value="maxvit">MaxViT (83.77% Val)</option>
          <option value="cnn">CNN / ResNet-18 (82.03% Val)</option>
          <option value="vit">ViT-Tiny (80.29% Val)</option>
        </select>

        <button id="analyzeBtn" class="primary" disabled>Analyze Damage Severity</button>
        <div id="errorBox" class="error-box"></div>
      </div>

      <div class="card" id="resultCard">
        <div class="empty-state">
          Upload an image or video and click <strong>Analyze Damage Severity</strong> to view the detailed XAI report.
        </div>
      </div>
    </div>
  </div>

  <script>
    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const previewBox = document.getElementById("previewBox");
    const fileMeta = document.getElementById("fileMeta");
    const analyzeBtn = document.getElementById("analyzeBtn");
    const modelSelect = document.getElementById("modelSelect");
    const resultCard = document.getElementById("resultCard");
    const errorBox = document.getElementById("errorBox");

    let selectedFile = null;
    let lastTextReport = "";

    const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

    function handleFile(file) {
      if (!file) return;
      selectedFile = file;
      errorBox.style.display = "none";
      analyzeBtn.disabled = false;
      fileMeta.textContent = `${file.name} (${(file.size / (1024 * 1024)).toFixed(2)} MB)`;
      previewBox.innerHTML = "";
      const url = URL.createObjectURL(file);
      const el = file.type.startsWith("video/") ? document.createElement("video") : document.createElement("img");
      el.src = url;
      if (el.tagName === "VIDEO") el.controls = true;
      previewBox.appendChild(el);
      previewBox.style.display = "block";
    }

    dropzone.addEventListener("click", () => fileInput.click());
    fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault(); dropzone.classList.remove("dragover");
      handleFile(e.dataTransfer.files[0]);
    });

    analyzeBtn.addEventListener("click", async () => {
      if (!selectedFile) return;
      errorBox.style.display = "none";
      analyzeBtn.disabled = true;
      analyzeBtn.textContent = "Analyzing...";
      resultCard.innerHTML = '<div class="empty-state">Running inference &amp; XAI attribution...</div>';

      try {
        const b64 = await new Promise((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(reader.result.split(",")[1]);
          reader.onerror = reject;
          reader.readAsDataURL(selectedFile);
        });

        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ filename: selectedFile.name, model: modelSelect.value, data_b64: b64 })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || "Prediction failed");
        renderReport(data);
      } catch (err) {
        errorBox.textContent = err.message;
        errorBox.style.display = "block";
        resultCard.innerHTML = '<div class="empty-state">Analysis failed. See error message.</div>';
      } finally {
        analyzeBtn.disabled = false;
        analyzeBtn.textContent = "Analyze Damage Severity";
      }
    });

    function renderReport(r) {
      lastTextReport = r.text_report || "";
      const sev = (r.severity || "Low").toLowerCase();
      const pLow = ((r.probabilities?.Low || 0) * 100).toFixed(1);
      const pMed = ((r.probabilities?.Medium || 0) * 100).toFixed(1);
      const pHigh = ((r.probabilities?.High || 0) * 100).toFixed(1);
      const conc = ((r.spatial_concentration || 0) * 100).toFixed(1);

      const peakHtml = r.peak_impact_frame ? `
        <div class="kv">
          <div class="k">Peak Impact Frame</div>
          <div class="v">t = ${r.peak_impact_frame.timestamp_sec.toFixed(2)}s (Frame #${r.peak_impact_frame.frame_index}, ${r.frames_sampled} sampled)</div>
        </div>` : "";

      resultCard.innerHTML = `
        <div class="report-top">
          <div>
            <span class="badge badge-${esc(sev)}">${esc(r.severity)} Damage Severity</span>
            <div style="color: var(--muted); font-size: 0.84rem; margin-top: 6px;">${esc(r.triage_priority)}</div>
          </div>
          <div style="text-align: right;">
            <div class="conf">${((r.confidence || 0) * 100).toFixed(2)}%</div>
            <div style="color: var(--muted); font-size: 0.8rem;">Model Confidence (${esc(r.model_used)})</div>
          </div>
        </div>

        <div class="kv-grid">
          <div class="kv"><div class="k">NHTSA Classification</div><div class="v">${esc(r.damage_scale)}</div></div>
          <div class="kv"><div class="k">Drivability Status</div><div class="v">${esc(r.drivability)}</div></div>
          <div class="kv"><div class="k">Focal Damage Zone (XAI)</div><div class="v">${esc(r.focal_region)} (${conc}% energy)</div></div>
          ${peakHtml}
        </div>

        <div class="probs">
          <div class="section-title">Severity Probability Distribution</div>
          <div class="prob-row">
            <div class="prob-label"><span>Low (Minor / Cosmetic)</span><span>${pLow}%</span></div>
            <div class="bar-bg"><div class="bar-fill" style="width:${pLow}%; background:var(--low);"></div></div>
          </div>
          <div class="prob-row">
            <div class="prob-label"><span>Medium (Moderate / Functional)</span><span>${pMed}%</span></div>
            <div class="bar-bg"><div class="bar-fill" style="width:${pMed}%; background:var(--med);"></div></div>
          </div>
          <div class="prob-row">
            <div class="prob-label"><span>High (Severe / Structural)</span><span>${pHigh}%</span></div>
            <div class="bar-bg"><div class="bar-fill" style="width:${pHigh}%; background:var(--high);"></div></div>
          </div>
        </div>

        <div class="section-title">XAI Decision Drivers (Based On What)</div>
        <ul class="drivers">${(r.decision_drivers || []).map((d) => `<li>${esc(d)}</li>`).join("")}</ul>

        <div class="section-title">Full Diagnostic Report</div>
        <button class="secondary" onclick="downloadReport()">Download Report (.txt)</button>
        <pre class="raw-report">${esc(lastTextReport)}</pre>
      `;
    }

    window.downloadReport = function () {
      const blob = new Blob([lastTextReport], { type: "text/plain;charset=utf-8" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = "crash_severity_report.txt";
      a.click();
    };
  </script>
</body>
</html>
"""


class CrashUIHandler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path not in ("/", "/index.html"):
            self.send_error(404, "Not Found")
            return
        body = HTML_PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/api/predict":
            self.send_error(404, "Not Found")
            return

        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > MAX_UPLOAD_BYTES * 2:
            self._send_json(413, {"error": "Payload missing or exceeds 100 MB limit."})
            return

        tmp_path = None
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            filename = os.path.basename(payload.get("filename", "upload.jpg"))
            ext = os.path.splitext(filename)[1].lower()
            if ext not in IMAGE_EXTENSIONS and ext not in VIDEO_EXTENSIONS:
                self._send_json(400, {"error": f"Unsupported file extension '{ext}'."})
                return

            model_key = payload.get("model", "swin").lower()
            checkpoint = MODEL_CHECKPOINTS.get(model_key)
            if not checkpoint or not os.path.exists(checkpoint):
                self._send_json(400, {"error": f"Checkpoint not found for model '{model_key}'."})
                return

            raw_bytes = base64.b64decode(payload["data_b64"])
            if len(raw_bytes) > MAX_UPLOAD_BYTES:
                self._send_json(413, {"error": "Decoded file exceeds 100 MB limit."})
                return

            with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
                tmp.write(raw_bytes)
                tmp_path = tmp.name

            result = predict_media(tmp_path, checkpoint_path=checkpoint)
            result["source"] = filename
            result["model_used"] = model_key.upper()
            result["text_report"] = format_explanation_report(result)
            self._send_json(200, result)
        except Exception as exc:
            self._send_json(500, {"error": str(exc)})
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)


if __name__ == "__main__":
    print(f"Vehicle Crash Severity UI running at http://{HOST}:{PORT}")
    ThreadingHTTPServer((HOST, PORT), CrashUIHandler).serve_forever()

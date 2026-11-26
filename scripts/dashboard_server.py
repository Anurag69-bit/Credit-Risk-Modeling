"""Lightweight Loan Officer Web Dashboard & REST API (Section 7.1)."""

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_THRESHOLD,
    FIGURES_DIR,
    GRADE_ORDER,
    HOME_OWNERSHIP_CATEGORIES,
    METRICS_DIR,
    MODEL_ARTIFACT_PATH,
    PURPOSE_CATEGORIES,
)
from src.modeling import load_model_bundle
from src.predictor import predict_applicant_risk

_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Credit Risk Modeling — Loan Officer Dashboard</title>
  <style>
    :root { --bg:#0f172a; --card:#1e293b; --muted:#94a3b8; --text:#f8fafc; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --bad:#ef4444; --border:#334155; }
    * { box-sizing: border-box; }
    body { margin:0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; background:var(--bg); color:var(--text); line-height:1.45; }
    header { padding:20px 28px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px; }
    header h1 { margin:0; font-size:1.35rem; }
    header p { margin:2px 0 0; color:var(--muted); font-size:0.9rem; }
    main { max-width:1280px; margin:24px auto; padding:0 20px 40px; display:grid; gap:20px; }
    .grid-2 { display:grid; grid-template-columns: 1.15fr 0.85fr; gap:20px; }
    @media (max-width: 960px) { .grid-2 { grid-template-columns: 1fr; } }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px 20px; }
    .card h2 { margin:0 0 12px; font-size:1.05rem; color:var(--accent); }
    .form-grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap:12px; }
    label { display:flex; flex-direction:column; font-size:0.8rem; color:var(--muted); gap:4px; }
    input, select { padding:8px 10px; border-radius:8px; border:1px solid var(--border); background:#0f172a; color:var(--text); font-size:0.9rem; }
    button { margin-top:14px; padding:10px 18px; border:none; border-radius:8px; background:var(--accent); color:#0f172a; font-weight:700; cursor:pointer; font-size:0.95rem; }
    button:hover { opacity:0.92; }
    .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-weight:700; font-size:0.82rem; }
    .badge-ok { background:rgba(34,197,94,0.18); color:var(--ok); }
    .badge-warn { background:rgba(245,158,11,0.18); color:var(--warn); }
    .badge-bad { background:rgba(239,68,68,0.18); color:var(--bad); }
    .big-prob { font-size:2.3rem; font-weight:800; margin:6px 0; }
    table { width:100%; border-collapse:collapse; font-size:0.86rem; }
    th, td { text-align:left; padding:8px 10px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; }
    .figures-grid { display:grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap:16px; }
    .figures-grid img { width:100%; border-radius:8px; background:#fff; }
    .factor-row { display:flex; justify-content:space-between; padding:6px 0; border-bottom:1px dashed var(--border); font-size:0.88rem; }
    .error { color:var(--bad); font-size:0.9rem; margin-top:8px; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>Credit Risk Modeling Dashboard</h1>
      <p>Loan Default Prediction, Cost-Sensitive Thresholding &amp; Explainability (UC1)</p>
    </div>
    <div id="model-pill" class="badge badge-ok">Loading model...</div>
  </header>
  <main>
    <div class="grid-2">
      <section class="card">
        <h2>Score Loan Applicant (UC1)</h2>
        <form id="predict-form">
          <div class="form-grid">
            <label>Loan Amount ($)<input type="number" name="loan_amnt" value="15000" min="500" step="100" required /></label>
            <label>Term (months)<select name="term"><option value="36" selected>36</option><option value="60">60</option></select></label>
            <label>Interest Rate (%)<input type="number" name="int_rate" value="14.5" min="1" max="50" step="0.1" required /></label>
            <label>Risk Grade<select name="grade">__GRADE_OPTIONS__</select></label>
            <label>Annual Income ($)<input type="number" name="annual_inc" value="52000" min="1000" step="500" required /></label>
            <label>DTI (%)<input type="number" name="dti" value="21.5" min="0" max="100" step="0.1" /></label>
            <label>Revolving Util (%)<input type="number" name="revol_util" value="68.0" min="0" max="200" step="0.1" /></label>
            <label>Employment Years<input type="number" name="emp_length" value="4" min="0" max="50" step="1" /></label>
            <label>Home Ownership<select name="home_ownership">__HOME_OPTIONS__</select></label>
            <label>Loan Purpose<select name="purpose">__PURPOSE_OPTIONS__</select></label>
            <label>Delinq (2 yrs)<input type="number" name="delinq_2yrs" value="0" min="0" step="1" required /></label>
            <label>Inquiries (6 mths)<input type="number" name="inq_last_6mths" value="1" min="0" step="1" required /></label>
            <label>Open Accounts<input type="number" name="open_acc" value="9" min="1" step="1" required /></label>
            <label>Total Accounts<input type="number" name="total_acc" value="18" min="1" step="1" required /></label>
            <label>Decision Threshold<input type="number" name="threshold" value="0.50" min="0.05" max="0.95" step="0.05" required /></label>
          </div>
          <button type="submit">Assess Default Risk</button>
          <div id="form-error" class="error"></div>
        </form>
      </section>

      <section class="card">
        <h2>Risk Assessment Output</h2>
        <div id="result-box">
          <p style="color:var(--muted)">Submit applicant details to compute probability of default, risk tier, and top SHAP drivers.</p>
        </div>
      </section>
    </div>

    <section class="card">
      <h2>Test Set Model Comparison</h2>
      <div style="overflow-x:auto;"><table id="metrics-table"><thead></thead><tbody></tbody></table></div>
    </section>

    <section class="card">
      <h2>Diagnostic &amp; Explainability Charts</h2>
      <div id="figures-grid" class="figures-grid"></div>
    </section>
  </main>

  <script>
    async function loadSummary() {
      const res = await fetch('/api/summary');
      const data = await res.json();
      document.getElementById('model-pill').textContent = 'Active Model: ' + data.best_model_name;

      const thead = document.querySelector('#metrics-table thead');
      const tbody = document.querySelector('#metrics-table tbody');
      if (data.model_comparison.length) {
        const cols = Object.keys(data.model_comparison[0]);
        thead.innerHTML = '<tr>' + cols.map(c => '<th>' + c + '</th>').join('') + '</tr>';
        tbody.innerHTML = data.model_comparison.map(row =>
          '<tr>' + cols.map(c => '<td>' + (typeof row[c] === 'number' ? row[c].toFixed(4) : row[c]) + '</td>').join('') + '</tr>'
        ).join('');
      }

      const figGrid = document.getElementById('figures-grid');
      figGrid.innerHTML = data.figures.map(name =>
        '<div><img src="/figures/' + name + '" alt="' + name + '" /></div>'
      ).join('');
    }

    document.getElementById('predict-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      document.getElementById('form-error').textContent = '';
      const fd = new FormData(e.target);
      const payload = {};
      for (const [k, v] of fd.entries()) {
        if (v === '') continue;
        payload[k] = ['grade', 'home_ownership', 'purpose'].includes(k) ? v : Number(v);
      }
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(payload),
      });
      const out = await res.json();
      if (!res.ok) {
        document.getElementById('form-error').textContent = out.error || 'Prediction failed';
        return;
      }
      const pct = (out.default_probability * 100).toFixed(2) + '%';
      const cls = out.default_probability < 0.30 ? 'badge-ok' : (out.default_probability < 0.50 ? 'badge-warn' : 'badge-bad');
      const factors = out.top_risk_factors.map(f =>
        '<div class="factor-row"><span>' + f.feature + '</span><span>' + (f.contribution >= 0 ? '+' : '') + f.contribution.toFixed(4) + ' (' + f.effect + ')</span></div>'
      ).join('');
      document.getElementById('result-box').innerHTML =
        '<div class="badge ' + cls + '">' + out.risk_category + ' — ' + out.decision + '</div>' +
        '<div class="big-prob">' + pct + '</div>' +
        '<div style="color:var(--muted);font-size:0.85rem;margin-bottom:12px;">Threshold: ' + out.decision_threshold.toFixed(2) + ' | Model: ' + out.model_used + '</div>' +
        '<h3 style="font-size:0.92rem;margin:10px 0 6px;">Top Per-Applicant Risk Drivers (Linear SHAP)</h3>' +
        factors;
    });

    loadSummary();
  </script>
</body>
</html>
"""


def _render_html() -> bytes:
    grade_opts = "".join(
        f'<option value="{g}" {"selected" if g == "C" else ""}>{g}</option>'
        for g in GRADE_ORDER
    )
    home_opts = "".join(
        f'<option value="{h}" {"selected" if h == "RENT" else ""}>{h}</option>'
        for h in HOME_OWNERSHIP_CATEGORIES
    )
    purpose_opts = "".join(
        f'<option value="{p}" {"selected" if p == "debt_consolidation" else ""}>{p}</option>'
        for p in PURPOSE_CATEGORIES
    )
    html = (
        _HTML_PAGE.replace("__GRADE_OPTIONS__", grade_opts)
        .replace("__HOME_OPTIONS__", home_opts)
        .replace("__PURPOSE_OPTIONS__", purpose_opts)
    )
    return html.encode("utf-8")


def _load_summary_payload(bundle: dict) -> dict:
    comp_path = METRICS_DIR / "model_comparison.csv"
    comp_records = (
        pd.read_csv(comp_path).to_dict(orient="records") if comp_path.exists() else []
    )
    figures = (
        sorted(p.name for p in FIGURES_DIR.glob("*.png"))
        if FIGURES_DIR.exists()
        else []
    )
    return {
        "best_model_name": bundle["best_model_name"],
        "model_comparison": comp_records,
        "figures": figures,
    }


def make_handler(bundle: dict):
    class DashboardHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = _render_html()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/summary":
                self._send_json(HTTPStatus.OK, _load_summary_payload(bundle))
                return

            if parsed.path.startswith("/figures/"):
                fname = Path(parsed.path).name
                fpath = (FIGURES_DIR / fname).resolve()
                if fpath.parent != FIGURES_DIR.resolve() or not fpath.exists():
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Figure not found"})
                    return
                data = fpath.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                threshold = float(payload.pop("threshold", DEFAULT_THRESHOLD))
                result = predict_applicant_risk(
                    payload, bundle=bundle, threshold=threshold
                )
                self._send_json(HTTPStatus.OK, result)
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

    return DashboardHandler


def start_server(host: str = "127.0.0.1", port: int = 8501) -> ThreadingHTTPServer:
    bundle = load_model_bundle(MODEL_ARTIFACT_PATH)
    return ThreadingHTTPServer((host, port), make_handler(bundle))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the Credit Risk Loan Officer Web Dashboard."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8501)
    args = parser.parse_args()

    server = start_server(host=args.host, port=args.port)
    print(f"Credit Risk Dashboard running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()


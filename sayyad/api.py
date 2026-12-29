"""HTTP API built on the standard library only (no web framework).

Endpoints:
    GET  /          small HTML form for trying a URL in the browser
    GET  /health    {"status": "ok", "mode": "model" | "rules-only"}
    POST /predict   {"url": "..."} ->
                    {"url", "verdict", "probability", "mode", "reasons", ...}

Run with ``python -m sayyad serve --port 8000``. Add ``--require-model``
to refuse to start when no trained artifact exists instead of serving
the rules-only fallback.
"""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .model import ModelNotTrainedError, load_model, predict

INDEX_HTML = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Sayyad - phishing URL detector</title>
<style>body{font-family:system-ui,sans-serif;max-width:640px;margin:3rem auto;padding:0 1rem}
input{width:100%;padding:.6rem;font-size:1rem}button{padding:.6rem 1.2rem;margin-top:.6rem}
pre{background:#111;color:#eee;padding:1rem;overflow:auto;border-radius:6px}</style></head>
<body><h1>Sayyad</h1><p>Paste a URL to check whether it looks like phishing.</p>
<input id="u" placeholder="https://example.com/login">
<button onclick="check()">Check</button><pre id="out"></pre>
<script>
async function check(){
  const r = await fetch('/predict',{method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({url:document.getElementById('u').value})});
  document.getElementById('out').textContent =
    JSON.stringify(await r.json(), null, 2);
}
</script></body></html>
"""


def make_handler(model, allow_rules_fallback: bool = True):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status, body, content_type="application/json"):
            payload = body if isinstance(body, bytes) else body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path == "/":
                self._send(200, INDEX_HTML, "text/html; charset=utf-8")
            elif self.path == "/health":
                mode = "model" if model is not None else "rules-only"
                self._send(200, json.dumps({"status": "ok", "mode": mode}))
            else:
                self._send(404, json.dumps({"error": "not found"}))

        def do_POST(self):
            if self.path != "/predict":
                self._send(404, json.dumps({"error": "not found"}))
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                data = json.loads(self.rfile.read(length) or b"{}")
            except (ValueError, json.JSONDecodeError):
                self._send(400, json.dumps({"error": "request body must be JSON"}))
                return
            url = str(data.get("url", "")).strip()
            if not url:
                self._send(400, json.dumps({"error": "missing 'url' field"}))
                return
            try:
                result = predict(url, model=model,
                                 allow_rules_fallback=allow_rules_fallback)
            except ModelNotTrainedError as exc:
                self._send(503, json.dumps({"error": str(exc)}))
                return
            self._send(200, json.dumps(result))

        def log_message(self, *args):  # keep test/CLI output clean
            pass

    return Handler


def serve(port: int = 8000, require_model: bool = False) -> None:
    try:
        model = load_model()
        mode = "model"
    except ModelNotTrainedError as exc:
        if require_model:
            raise SystemExit(f"error: {exc}")
        model = None
        mode = "rules-only (train with: python scripts/train.py)"
    server = ThreadingHTTPServer(("127.0.0.1", port),
                                 make_handler(model, allow_rules_fallback=not require_model))
    print(f"Sayyad API on http://127.0.0.1:{port}  mode={mode}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()

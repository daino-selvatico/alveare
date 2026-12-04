"""Finto llama-server per i test dell'operaio: /health e /v1/chat/completions (eco), argomenti ignorati tranne --port."""
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

port = int(sys.argv[sys.argv.index("--port") + 1])


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        last = body["messages"][-1]["content"]
        self._send(200, {"choices": [{"message": {"role": "assistant", "content": "eco:" + last[:20]}, "finish_reason": "stop"}],
                         "timings": {"prompt_n": len(last), "predicted_per_second": 99.0},
                         "_seen": {k: body.get(k) for k in ("model", "cache_prompt", "stream")}})


ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()

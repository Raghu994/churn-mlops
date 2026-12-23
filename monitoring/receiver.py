"""Internal-only Alertmanager receiver and latest batch metrics."""
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        if self.path != "/metrics":
            return self.send_error(404)
        path = Path("/state/latest.json")
        lines = [f"churn_batch_available {int(path.exists())}"]
        if path.exists():
            data = json.loads(path.read_text())
            lines.extend([f"churn_batch_drift {int(data['drift'])}",
                          f"churn_batch_timestamp_seconds {data['timestamp']}"])
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        self.wfile.write(("\n".join(lines) + "\n").encode())

    def do_POST(self):
        if self.path != "/events":
            return self.send_error(404)
        length = int(self.headers.get("Content-Length", "0"))
        if not 0 < length <= 1048576:
            return self.send_error(400)
        for item in json.loads(self.rfile.read(length))["alerts"]:
            print(json.dumps(dict(status=item["status"], name=item["labels"]["alertname"],
                                  summary=item["annotations"].get("summary"))), flush=True)
        self.send_response(200)
        self.end_headers()


ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()

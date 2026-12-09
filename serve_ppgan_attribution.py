"""Serve the PPGAN attribution dashboard on localhost."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re


def replay_percent(log):
    try:
        with log.open("rb") as stream:
            stream.seek(max(0, stream.seek(0, 2) - 4500))
            values = re.findall(rb"(\d+)% progress", stream.read())
            return int(values[-1]) if values else None
    except OSError:
        return None


def serve(run, page, port):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                data = page.read_bytes()
                mime = "text/html; charset=utf-8"
            elif self.path == "/api/run":
                report = {}
                for name in ("status", "sanity", "micro", "replays", "scores", "summary"):
                    try:
                        report[name] = json.loads((run / (name + ".json")).read_bytes())
                    except (OSError, ValueError):
                        report[name] = None
                for key, row in (report["replays"] or {}).items():
                    if row["state"] == "running":
                        row["progress_pct"] = replay_percent(run / "replays" / key / "mqsim.log")
                data = json.dumps(report, ensure_ascii=False).encode()
                mime = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", len(data))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        server.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument("--page", type=Path, default=Path(__file__).with_name("ppgan_attribution.html"))
    args = parser.parse_args()
    serve(args.run, args.page, args.port)

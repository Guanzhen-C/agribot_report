"""Serve a local read-only view of a remote training job's structured log."""

import argparse
from datetime import datetime
import json
import math
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shlex
import subprocess
import threading


def parse_log(text):
    training, validation, ready = {}, {}, {}
    formal = False
    for line in text.splitlines():
        if line.startswith("Starting 40000-step training"):
            formal = True
            continue
        if not formal or not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("ready") is True:
            ready = {key: int(row[key]) for key in ("world", "steps", "batch_per_gpu")}
            ready.update(start_step=int(row.get("start_step", 0)), log_every=int(row.get("log_every", 100)))
        step = row.get("step")
        if not isinstance(step, int) or step < 1:
            continue
        for key, pool in (("train_loss", training), ("four_step_endpoint_mm", validation)):
            value = row.get(key)
            if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0:
                pool[step] = value
    return dict(training=sorted(training.items()), validation=sorted(validation.items()), config=ready)


def poll(args, state):
    path = shlex.quote(args.log)
    remote = f"if kill -0 {args.pid} 2>/dev/null; then printf 'running\\n'; else printf 'stopped\\n'; fi\ncat -- {path}"
    base = ["ssh", "-S", args.socket, "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
            "-o", "ConnectTimeout=5", args.host]
    history = None
    while True:
        try:
            if args.history_log and history is None:
                text = subprocess.run([*base, f"cat -- {shlex.quote(args.history_log)}"], check=True,
                                      capture_output=True, text=True, timeout=12).stdout
                history = parse_log(text)
            data = subprocess.run([*base, remote], check=True, capture_output=True, text=True, timeout=12).stdout
            marker, _, body = data.partition("\n")
            if marker not in ("running", "stopped"):
                raise ValueError("Remote status marker missing")
            current = parse_log(body) | dict(status=marker, updated=datetime.now().astimezone().isoformat(timespec="seconds"))
            if history is not None:
                boundary = current["config"].get("start_step", args.history_through)
                for kind in ("training", "validation"):
                    merged = {k: v for k, v in history[kind] if k <= boundary} | dict(current[kind])
                    current[kind] = sorted(merged.items())
                if not current["config"]:
                    current["config"] = history["config"] | {"start_step": args.history_through, "log_every": 1}
        except (OSError, subprocess.SubprocessError, ValueError):
            current = state[0] | {"status": "unavailable"}
        state[0] = current
        threading.Event().wait(args.interval)


def serve(args):
    state = [dict(status="loading", updated=None, training=[], validation=[], config={})]
    page = Path(__file__).with_name("watch_training.html").read_bytes()

    class Dashboard(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                payload, content = page, "text/html; charset=utf-8"
            elif self.path == "/metrics.json":
                payload = json.dumps(state[0], allow_nan=False).encode()
                content = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Dashboard) as server:
        threading.Thread(target=poll, args=(args, state), daemon=True).start()
        print(f"Local training dashboard: http://127.0.0.1:{args.port}/", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "socket", "log"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--pid", required=True, type=int)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--interval", type=float, default=10.)
    p.add_argument("--history-log")
    p.add_argument("--history-through", type=int, default=0)
    args = p.parse_args()
    if args.pid <= 1 or args.interval < .2 or not 1024 <= args.port <= 65535:
        p.error("Require a private monitor port, a job process and a positive polling interval")
    serve(args)

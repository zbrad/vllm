"""Tests for tuned/record_triton_cache.py served_model: its server runs under tuned_common's MemGuard.

A small HTTP server stands in for vllm serve (no GPU, no model). The floor itself is tested in tuned-common
(tests/test_mem_guard.py, against a fake /proc/meminfo).

Run from the repo root:
    python -m pytest tuned/tests/test_served_model.py
"""

import importlib.util
import os
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("record_triton_cache", REPO_ROOT / "tuned" / "record_triton_cache.py")
record_triton_cache = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(record_triton_cache)
served_model = record_triton_cache.served_model

# Answers /health with 200 and starts a child that would outlive it, as vllm serve's workers can.
HEALTH_SERVER = """
import http.server, subprocess, sys
child = subprocess.Popen(["sleep", "300"])
open(sys.argv[2], "w").write(str(child.pid))
class h(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()
    def log_message(self, *args):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), h).serve_forever()
"""


def _gone(pid: int) -> bool:
    """True once pid is dead or a zombie, waiting up to 5 s."""
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except (FileNotFoundError, ProcessLookupError):
            return True
        if stat.rsplit(")", 1)[1].split()[0] == "Z":
            return True
        time.sleep(0.05)
    return False


def test_served_model_serves_and_stop_ends_the_whole_session(tmp_path: Path) -> None:
    port = served_model.free_port()
    child_pid = tmp_path / "child.pid"
    command = [sys.executable, "-I", "-c", HEALTH_SERVER, str(port), str(child_pid), "--port", str(port)]
    log = tmp_path / "server.log"
    server = served_model(command, {**os.environ, "GPU_TUNED_VARIANT": "gb10"}, log)
    try:
        assert server.wait_ready(30)
        assert server.guard.options.floor_kib == 16 * 1024 * 1024
    finally:
        server.stop()
    assert server.proc.poll() is not None
    assert _gone(int(child_pid.read_text()))
    assert log.exists()


def test_served_model_without_a_variant_refuses_to_start(tmp_path: Path) -> None:
    env = {k: v for k, v in os.environ.items() if k != "GPU_TUNED_VARIANT"}
    with pytest.raises(ValueError, match="GPU_TUNED_VARIANT"):
        served_model(["true", "--port", "1"], env, tmp_path / "server.log")

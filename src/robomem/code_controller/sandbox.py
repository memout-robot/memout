"""Bubblewrap isolation and a deadline-bound numerical RPC supervisor."""

from __future__ import annotations

import json
import importlib.util
import hashlib
import selectors
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .contract import validate_call


class StopExecution(Exception):
    """Host-only stop signal; evaluator outcomes never enter the worker."""


def sandbox_command(inputs: Path, exchange: Path, scratch: Path) -> list[str]:
    if not shutil.which("bwrap"):
        raise RuntimeError("bubblewrap is required; refusing unsandboxed execution")
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv"]
    paths = {Path("/usr"), Path("/lib"), Path("/lib64"), Path(sys.base_prefix)}
    for path in sorted(paths, key=lambda p: len(str(p))):
        if path.exists():
            cmd += ["--ro-bind", str(path), str(path)]
    cmd += ["--dir", "/packages"]
    libraries = {}
    for name in ("numpy", "cv2"):
        source = Path(importlib.util.find_spec(name).origin).parent
        cmd += ["--ro-bind", str(source), f"/packages/{name}"]
        for library_dir in source.parent.glob("*.libs"):
            libraries[library_dir.name] = library_dir
    for name, path in libraries.items():
        cmd += ["--ro-bind", str(path), f"/packages/{name}"]
    cmd += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
            "--ro-bind", str(inputs), "/inputs", "--ro-bind", str(exchange), "/exchange",
            "--bind", str(scratch), "/scratch",
            "--setenv", "OPENBLAS_NUM_THREADS", "1", "--setenv", "OMP_NUM_THREADS", "1",
            "--setenv", "HOME", "/scratch", "--chdir", "/scratch",
            str(Path(sys.executable).resolve()), "-I", "-S", "-u", "/inputs/worker.py",
            json.dumps(["/packages"])]
    return cmd


def run_controller(source: str, memory: dict, dispatch, out: Path,
                   timeout_s: float = 180, max_calls: int = 2000) -> dict:
    out = Path(out).resolve()
    for name in ("inputs", "exchange", "scratch", "observations"):
        (out / name).mkdir(parents=True, exist_ok=True)
    (out / "inputs/controller.py").write_text(source, encoding="utf-8")
    worker_source = Path(__file__).with_name("worker.py").read_text()
    (out / "inputs/worker.py").write_text(worker_source)
    np.savez(out / "inputs/memory.npz", **memory)
    started = time.monotonic()
    calls = 0
    result = {"status": "controller_error"}
    with (out / "stderr.log").open("w") as stderr, (out / "rpc.jsonl").open("w") as trace:
        proc = subprocess.Popen(sandbox_command(out / "inputs", out / "exchange", out / "scratch"),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
                                text=True, env={})
        selector = selectors.DefaultSelector()
        selector.register(proc.stdout, selectors.EVENT_READ)
        try:
            while True:
                remaining = timeout_s - (time.monotonic()-started)
                if remaining <= 0:
                    result = {"status": "timeout"}
                    break
                events = selector.select(min(remaining, 1))
                if not events:
                    if proc.poll() is not None:
                        break
                    continue
                line = proc.stdout.readline()
                if not line:
                    break
                request = {"raw": line[:1000]}
                try:
                    request = json.loads(line)
                    if request.get("finished"):
                        result = {"status": "controller_error" if "error" in request else "returned",
                                  "finished": True}
                        for field in ("result", "error"):
                            if field in request:
                                result[field] = request[field]
                        break
                    operation = request["operation"]
                    arguments = validate_call(operation, request["arguments"])
                    calls += 1
                    if calls > max_calls:
                        raise StopExecution("Numerical RPC budget exhausted")
                    observation = dispatch(operation, arguments)
                    snapshot = Path("observations") / f"{calls:06d}.npz"
                    np.savez_compressed(out / snapshot, **observation)
                    shutil.copyfile(out / snapshot, out / "exchange/current.npz")
                    response = {"snapshot": "/exchange/current.npz"}
                    record = {"call": calls, "operation": operation, "arguments": arguments,
                              "step": int(observation.get("step", 0)),
                              "observation_file": str(snapshot),
                              "eef": np.asarray(observation.get("eef", [])).tolist()}
                except StopExecution as exc:
                    result = {"status": "episode_ended", "stop_reason": str(exc)}
                    break
                except Exception as exc:
                    response = {"error": f"{type(exc).__name__}: {exc}"}
                    record = {"request": request, **response}
                trace.write(json.dumps(record) + "\n")
                trace.flush()
                proc.stdin.write(json.dumps(response) + "\n")
                proc.stdin.flush()
        finally:
            selector.close()
            if result.get("finished") and proc.poll() is None:
                try:
                    proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            proc.stdin.close()
            proc.stdout.close()
    result.update(calls=calls, execution_s=round(time.monotonic()-started, 3),
                  worker_returncode=proc.returncode,
                  worker_sha256=hashlib.sha256(worker_source.encode()).hexdigest())
    if result["status"] == "controller_error" and "error" not in result:
        result["error"] = (out / "stderr.log").read_text()[-6000:]
    return result

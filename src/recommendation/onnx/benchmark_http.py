"""Loopback HTTP benchmark of the unmodified production FastAPI routes, one worker."""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from src.common.config import ROOT, load_config
from src.recommendation.onnx.benchmark import compare_results, stats


def run(folder: Path, output: Path, optimizations: bool = False,
        distilled_dir: Path | None = None, reverse: bool = False) -> dict:
    cfg = load_config("onnx")
    n, warmup = cfg["benchmark"]["requests"], cfg["benchmark"]["warmup"]
    users = pd.read_parquet(folder / "features/users.parquet").user_id.to_numpy()
    chosen = np.random.default_rng(cfg["benchmark"]["seed"]).choice(users, n + warmup, replace=False).tolist()
    chosen[warmup] = "onnx-new-user"
    meta = json.loads((folder / "features/metadata.json").read_text(encoding="utf-8"))
    at = datetime.fromtimestamp(meta["selection_cutoff"] + 86400, timezone.utc).isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"scope": "Real loopback HTTP GET /api/recommend; production src.serving.main app; no session clicks or external preferences",
              "warmup": warmup, "requests": n, "top_n": cfg["benchmark"]["top_n"],
              "threads": cfg["threads"], "concurrency": 1, "at": at, "runs": {}}
    results = {}
    variants = [("torch", "torch", "0"), ("onnx", "onnx", "1")]
    if optimizations:
        variants = [("fp32_base", "onnx", "0"), ("fp32_optimized", "onnx", "1"),
                    ("int8_experimental", "onnx-int8", "1")]
    if distilled_dir is not None:
        variants = [("teacher", "onnx", "1"), ("distilled", "onnx", "1")]
    if reverse:
        variants.reverse()
    report["variants"] = variants
    with tempfile.TemporaryDirectory(prefix="onnx-http-") as tmp:
        for backend, engine, reuse in variants:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            env = os.environ.copy()
            env.pop("REDIS_HOST", None)
            env.pop("REC_DISTILLED_MODEL_DIR", None)
            if backend == "distilled":
                env["REC_DISTILLED_MODEL_DIR"] = str(distilled_dir.resolve())
            env.update(REC_MODEL_DIR=str(folder.resolve()), REC_INFERENCE_BACKEND=engine,
                       REC_REQUEST_REUSE=reuse, REC_CATALOG_REUSE=reuse,
                       PRELOAD_MODELS="0", EVENT_LOG_PATH=str(Path(tmp) / f"{backend}.sqlite3"),
                       OMP_NUM_THREADS=str(cfg["threads"]), MKL_NUM_THREADS=str(cfg["threads"]),
                       OPENBLAS_NUM_THREADS=str(cfg["threads"]))
            logpath = output.parent / f"http_{backend}.log"
            with logpath.open("w", encoding="utf-8") as logfile:
                proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.serving.main:app",
                    "--host", "127.0.0.1", "--port", str(port), "--workers", "1", "--no-access-log"],
                    cwd=ROOT, env=env, stdout=logfile, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                try:
                    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=120, trust_env=False) as client:
                        deadline = time.monotonic() + 90
                        while True:
                            if proc.poll() is not None:
                                raise RuntimeError(f"API startup failed; inspect {logpath}")
                            try:
                                client.get("/health").raise_for_status()
                                break
                            except httpx.TransportError:
                                if time.monotonic() >= deadline:
                                    raise TimeoutError(f"API startup timeout; inspect {logpath}")
                                time.sleep(.1)
                        elapsed, server, records = [], [], []
                        for i, uid in enumerate(chosen):
                            start = time.perf_counter()
                            response = client.get("/api/recommend", params={"user_id": uid,
                                "top_n": report["top_n"], "at": at, "audience": ["all", "men", "women"][i % 3]})
                            response.raise_for_status()
                            data = response.json()
                            if backend == "distilled" and "-kd-" not in data["model_version"]:
                                raise AssertionError("API did not load the distilled model")
                            duration = (time.perf_counter() - start) * 1000
                            if i >= warmup:
                                elapsed.append(duration)
                                server.append(data["pipeline_latency"]["total_ms"])
                                records.append(data["recommendations"])
                        results[backend] = records
                        report["runs"][backend] = {"http": stats(elapsed), "server_pipeline": stats(server)}
                        print(backend, report["runs"][backend], flush=True)
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=10)
    baseline = "teacher" if distilled_dir is not None else variants[0][0]
    report["parity"] = {name: compare_results(results[baseline], results[name])
                        for name, _, _ in variants if name != baseline}
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/onnx/benchmark_http.json"))
    parser.add_argument("--optimizations", action="store_true")
    parser.add_argument("--distilled-dir", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.model_dir, args.output, args.optimizations, args.distilled_dir, args.reverse), indent=2))

"""Paired real-model CPU benchmark, including Stage 3 and the actual API handler."""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from threadpoolctl import threadpool_limits

from src.common.config import load_config
from src.recommendation import pipeline
from src.recommendation.onnx.runtime import get_session
from src.recommendation.reranking.stage2 import get_rerank_service
from src.recommendation.session.encoder import get_session_model, model_path
from src.serving.event_log import get_event_log
from src.serving.feature_store import get_feature_store
from src.serving.model_loader import get_recommendation_models, load_models
from src.serving.routers.recommend import router


def stats(values: list[float]) -> dict:
    return {"mean_ms": float(np.mean(values)), "p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)), "max_ms": float(np.max(values))}


def compare_results(left: list, right: list) -> dict:
    exact, overlap, errors = [], [], []
    for a, b in zip(left, right):
        aid, bid = [x["product_id"] for x in a], [x["product_id"] for x in b]
        exact.append(aid == bid)
        overlap.append(len(set(aid) & set(bid)) / max(len(aid), 1))
        lookup = {x["product_id"]: x["score"] for x in a}
        errors.extend(abs(lookup[x["product_id"]] - x["score"]) for x in b if x["product_id"] in lookup)
    return {"requests": len(exact), "exact_order_fraction": float(np.mean(exact)),
            "mean_set_overlap": float(np.mean(overlap)), "max_shared_score_difference": max(errors, default=0)}


def run(folder: Path, output: Path, count: int | None = None, optimizations: bool = False) -> dict:
    cfg = load_config("onnx")
    n = count or cfg["benchmark"]["requests"]
    faulthandler.dump_traceback_later(max(90, n * .5), repeat=True)
    if n < 2:
        raise ValueError("At least two requests are required for cold-start coverage")
    warmup, top_n = cfg["benchmark"]["warmup"], cfg["benchmark"]["top_n"]
    os.environ["REC_MODEL_DIR"] = str(folder.resolve())
    os.environ.pop("REDIS_HOST", None)
    os.environ["REC_INFERENCE_BACKEND"] = "torch"
    os.environ.pop("REC_DISTILLED_MODEL_DIR", None)
    reference = get_recommendation_models()
    users = reference.store.users.user_id.to_numpy()
    rng = np.random.default_rng(cfg["benchmark"]["seed"])
    chosen = rng.choice(users, n + warmup, replace=False).tolist()
    at = float(reference.store.metadata["selection_cutoff"]) + 86400
    date = datetime.fromtimestamp(at, timezone.utc)
    # Same saved history prefixes, not generated preference or purchase events.
    cases = []
    for i, uid in enumerate(chosen):
        history, _, _ = reference.store.state(uid, at)
        clicks = [reference.store.item_ids[x - 1] for x in history if x > 0][-3:] if i % 2 else []
        cases.append((uid, clicks, ["all", "men", "women"][i % 3]))
    # Include zero-history users in both no-session and session branches.
    cases[warmup] = ("onnx-new-user", [], "men")
    cases[warmup + 1] = ("onnx-new-user", cases[warmup + 1][1], "women")
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"hardware": {"platform": platform.platform(), "cpu": platform.processor(),
                           "logical_cpus": os.cpu_count()},
              "threads": cfg["threads"], "warmup": warmup, "requests": n, "top_n": top_n,
              "concurrency": 1, "at": date.isoformat(), "catalog_size": len(reference.store.item_ids),
              "scope": "CPU real models, Stage 1/2/final rank/Stage 3. API via in-process TestClient, not network.",
              "runs": {}, "parity": {}}
    collected = {}
    variants = [("torch", "torch", "0"), ("onnx", "onnx", "1")]
    if optimizations:
        variants = [("fp32_base", "onnx", "0"), ("fp32_reuse", "onnx", "1"),
                    ("int8_reuse", "onnx-int8", "1")]
    report["variants"] = variants
    # Both implementations use the same BLAS/OpenMP limits and request sequence.
    with threadpool_limits(limits=cfg["threads"]), tempfile.TemporaryDirectory(prefix="onnx-bench-") as tmp:
        for backend, engine, reuse in variants:
            os.environ["REC_INFERENCE_BACKEND"] = engine
            os.environ["REC_REQUEST_REUSE"] = reuse
            os.environ["REC_CATALOG_REUSE"] = reuse
            load_models.cache_clear()
            get_rerank_service.cache_clear()
            get_session_model.cache_clear()
            get_session.cache_clear()
            models = get_recommendation_models()
            get_rerank_service(models)
            pipeline._session_model(models, models.cfg)
            strategy = pipeline.MultiStageStrategy()
            elapsed, phase, results = [], [], []
            for i, (uid, clicks, audience) in enumerate(cases):
                start = time.perf_counter()
                response = strategy.recommend(uid, top_n, at=date, session_clicks=clicks, audience=audience)
                duration = (time.perf_counter() - start) * 1000
                if i >= warmup:
                    elapsed.append(duration)
                    phase.append(response.pipeline_latency.model_dump())
                    results.append([x.model_dump() for x in response.recommendations])
            report["runs"][backend] = {"pipeline": stats(elapsed),
                "phases": {k: stats([x[k] for x in phase]) for k in phase[0]}}
            collected[backend] = {"pipeline": results}
            print(backend, "pipeline", report["runs"][backend]["pipeline"], flush=True)

            # Actual recommend route, response serialization and SQLite registration.
            # Reset state to the same initial condition for each backend.
            get_rerank_service.cache_clear()
            os.environ["EVENT_LOG_PATH"] = str(Path(tmp) / f"{backend}.sqlite3")
            get_event_log.cache_clear()
            get_feature_store.cache_clear()
            features = get_feature_store()
            # Memory store is populated with the same real prefixes, without fabricating events.
            for i, (uid, clicks, _) in enumerate(cases):
                features._sessions[f"bench-{i}"] = clicks
            app = FastAPI()
            app.include_router(router, prefix="/api")
            durations, results, server = [], [], []
            with TestClient(app) as client:
                print(backend, "API initialized", flush=True)
                for i, (uid, _, audience) in enumerate(cases):
                    start = time.perf_counter()
                    response = client.get("/api/recommend", params={"user_id": uid, "top_n": top_n,
                        "at": date.isoformat(), "audience": audience, "session_id": f"bench-{i}"})
                    response.raise_for_status()
                    data = response.json()
                    duration = (time.perf_counter() - start) * 1000
                    if i >= warmup:
                        durations.append(duration)
                        server.append(data["pipeline_latency"]["total_ms"])
                        results.append(data["recommendations"])
            report["runs"][backend]["api_testclient"] = stats(durations)
            report["runs"][backend]["api_server_pipeline"] = stats(server)
            collected[backend]["api"] = results
            print(backend, "api", report["runs"][backend]["api_testclient"], flush=True)
    baseline = variants[0][0]
    for backend, _, _ in variants[1:]:
        for scope in ("pipeline", "api"):
            report["parity"][f"{backend}_vs_{baseline}_{scope}"] = compare_results(
                collected[baseline][scope], collected[backend][scope])
    report["model_files_bytes"] = {
        "original": {p.name: p.stat().st_size for p in [folder / "two_tower.pt",
                     folder / f"ranking_{reference.objective}.pt", folder / "final_ranker.pkl",
                     folder / "session_encoder.pt" if (folder / "session_encoder.pt").exists()
                     else model_path(reference.cfg)]},
        "onnx": {p.name: p.stat().st_size for p in (folder / "onnx").glob("*.onnx")}}
    if optimizations:
        report["model_files_bytes"]["int8"] = {p.name: p.stat().st_size for p in (folder / "onnx_int8").glob("*.onnx")}
    report["versions"] = json.loads((folder / "onnx/manifest.json").read_text())["versions"]
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    faulthandler.cancel_dump_traceback_later()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/onnx/benchmark.json"))
    parser.add_argument("--requests", type=int)
    parser.add_argument("--optimizations", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.model_dir, args.output, args.requests, args.optimizations), indent=2))

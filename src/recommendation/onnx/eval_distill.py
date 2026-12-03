"""Evaluate frozen student checkpoints once, after selection on valid only."""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.common.config import ROOT
from src.evaluation.metrics import hit_rate_at_k, ndcg_at_k
from src.evaluation.user_targets import load_user_targets
from src.recommendation import pipeline
from src.recommendation.onnx.benchmark import compare_results, stats
from src.recommendation.onnx.distill import measures, prepare
from src.recommendation.onnx.runtime import DeepFM, digest, session
from src.recommendation.reranking.stage2 import get_rerank_service
from src.serving.model_loader import RecommendationModels, get_recommendation_models, load_models


def run(folder: Path, out: Path) -> dict:
    done = json.loads((out / "training_complete.json").read_text(encoding="utf-8"))
    cfg = done["config"]
    for name, expected in done["teacher_sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"Teacher changed after distillation: {name}")
    torch_teacher = RecommendationModels(folder, "torch")
    test = prepare(torch_teacher, out, "test", cfg)
    report = {"selection": f"{cfg['training']['epochs']} fixed epochs, best valid AUC per variant; test never used for selection",
              "ranking_test": {"teacher": measures(test["label"], test["teacher"])},
              "user_test": {}, "parity": {}, "predeclared_gates": cfg["evaluation"]}
    for variant in ("supervised", "distilled"):
        ort = session(out / f"{variant}.onnx", cfg["threads"])
        scores = np.concatenate([ort.run(None, {"sparse": test["sparse"][i:i+4096],
                                              "dense": test["dense"][i:i+4096]})[0]
                                 for i in range(0, len(test["label"]), 4096)])
        report["ranking_test"][variant] = measures(test["label"], scores, test["teacher"])
    print("ranking_test", json.dumps(report["ranking_test"]), flush=True)
    source = Path(torch_teacher.store.metadata["source_data_dir"])
    source = source if source.is_absolute() else ROOT / source
    targets = load_user_targets(source, "test", torch_teacher.store.pmap)
    sample = np.sort(np.random.default_rng(cfg["seed"]).choice(len(targets), min(cfg["evaluation"]["user_sample"], len(targets)), replace=False))
    truth = [{torch_teacher.store.item_ids[x-1] for x in targets.truth[i]} for i in sample]
    report["user_test_total_eligible"] = len(targets)
    report["user_test_sample_sha256"] = __import__("hashlib").sha256("\n".join(targets.users[i] for i in sample).encode()).hexdigest()
    all_results = {}
    os.environ.update(REC_MODEL_DIR=str(folder), REC_INFERENCE_BACKEND="onnx", REC_REQUEST_REUSE="1", REC_CATALOG_REUSE="1")
    os.environ.pop("REC_DISTILLED_MODEL_DIR", None)
    with threadpool_limits(limits=cfg["threads"]):
        for variant in ("teacher", "supervised", "distilled"):
            load_models.cache_clear()
            get_rerank_service.cache_clear()
            models = get_recommendation_models()
            if variant != "teacher":
                models.ranker = DeepFM(out / f"{variant}.onnx", cfg["threads"])
            strategy = pipeline.MultiStageStrategy()
            ranked, records, durations = [], [], []
            for j, i in enumerate(sample):
                start = time.perf_counter()
                response = strategy.recommend(targets.users[i], cfg["evaluation"]["top_k"],
                    at=datetime.fromtimestamp(float(targets.at[i]), timezone.utc), session_clicks=[])
                durations.append((time.perf_counter()-start)*1000)
                ranked.append([x.product_id for x in response.recommendations])
                records.append([x.model_dump() for x in response.recommendations])
                if (j+1) % 250 == 0:
                    print(f"user-test {variant}: {j+1}/{len(sample)}", flush=True)
            report["user_test"][variant] = {
                "users": len(sample), "hit_rate_at_50": hit_rate_at_k(ranked, truth, 50),
                "ndcg_at_50": ndcg_at_k(ranked, truth, 50),
                "sample_coverage": len({x for row in ranked for x in row})/len(models.store.item_ids),
                "observed_pipeline_latency_including_first_load": stats(durations)}
            all_results[variant] = records
        for variant in ("supervised", "distilled"):
            report["parity"][variant] = compare_results(all_results["teacher"], all_results[variant])
    gate = cfg["evaluation"]
    teacher, student = report["user_test"]["teacher"], report["user_test"]["distilled"]
    report["quality_gates"] = {
        "auc": report["ranking_test"]["distilled"]["auc"] >= report["ranking_test"]["teacher"]["auc"]-gate["max_auc_drop"],
        "hit_rate": student["hit_rate_at_50"] >= teacher["hit_rate_at_50"]-gate["max_hit_rate_drop"],
        "ndcg": student["ndcg_at_50"] >= teacher["ndcg_at_50"]-gate["max_ndcg_drop"],
        "top50_overlap": report["parity"]["distilled"]["mean_set_overlap"] >= gate["min_top50_overlap"]}
    report["quality_gates_passed"] = all(report["quality_gates"].values())
    report["test_tuning_performed"] = False
    (out / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {"kind": "deepfm-distillation-v1", "teacher_sha256": done["teacher_sha256"],
                "student_sha256": digest(out / "distilled.onnx"), "precision": "float32",
                "quality_gates_passed": report["quality_gates_passed"], "experimental": True,
                "default_replacement": False}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.model_dir.resolve(), args.output.resolve()), indent=2))

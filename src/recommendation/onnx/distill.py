"""Binary-logit knowledge distillation of DeepFM; all other recommender models remain fixed."""
from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import log_loss, roc_auc_score
from torch.nn import functional as F

from src.common.config import load_config
from src.recommendation.onnx.export import write_graph
from src.recommendation.onnx.runtime import digest, session
from src.recommendation.ranking.deepfm import make_model
from src.recommendation.training import ranking_inputs
from src.serving.model_loader import RecommendationModels


def distillation_loss(student: torch.Tensor, teacher: torch.Tensor, labels: torch.Tensor, cfg: dict) -> torch.Tensor:
    """Bernoulli soft targets (not one-class softmax), plus labels and logit alignment."""
    temperature = cfg["temperature"]
    soft = F.binary_cross_entropy_with_logits(student / temperature, (teacher.detach() / temperature).sigmoid())
    hard = F.binary_cross_entropy_with_logits(student, labels)
    return (cfg["soft_weight"] * temperature ** 2 * soft + cfg["hard_weight"] * hard
            + cfg["logit_mse_weight"] * F.mse_loss(student, teacher.detach()))


def select_rows(data: dict, split: int, cap: int | None, seed: int) -> np.ndarray:
    rows = np.flatnonzero((data["split"] == split) & data["mature"])
    if cap is not None and len(rows) > cap:
        rows = np.sort(np.random.default_rng(seed).choice(rows, cap, replace=False))
    if not len(rows):
        raise ValueError(f"No mature rows for split {split}")
    return rows


@torch.inference_mode()
def logits(model: torch.nn.Module, sparse: np.ndarray, dense: np.ndarray, batch: int = 4096) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(sparse[i:i+batch]), torch.from_numpy(dense[i:i+batch])).numpy()
                           for i in range(0, len(sparse), batch)])


def measures(y: np.ndarray, scores: np.ndarray, teacher: np.ndarray | None = None) -> dict:
    p = torch.from_numpy(scores).sigmoid().numpy().astype(np.float64)
    p = np.clip(p, 1e-12, 1-1e-12)
    result = {"rows": len(y), "positives": int(y.sum()), "auc": float(roc_auc_score(y, p)),
              "log_loss": float(log_loss(y, p, labels=[0, 1]))}
    if teacher is not None:
        tp = torch.from_numpy(teacher).sigmoid().numpy()
        result.update(logit_rmse=float(np.sqrt(np.mean((scores-teacher)**2))),
                      probability_mae=float(np.mean(np.abs(p-tp))))
    return result


def prepare(models: RecommendationModels, out: Path, split: str, cfg: dict) -> dict:
    """Only read selected split rows into generated training features; preserve source NPZ."""
    source = models.folder / f"ranking_examples_{models.objective}.npz"
    fingerprint = {"source": digest(source), "teacher": digest(models.folder / f"ranking_{models.objective}.pt"),
                   "tower": digest(models.folder / "two_tower.pt"), "config": cfg, "split": split}
    meta_path, cache_path = out / f"{split}_features.json", out / f"{split}_features.npz"
    if meta_path.exists() and cache_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["fingerprint"] != fingerprint:
            raise ValueError("Feature cache inputs changed; use a new experiment directory")
        return dict(np.load(cache_path, allow_pickle=False))
    code = {"train": 0, "valid": 1, "test": 2}[split]
    with np.load(source, allow_pickle=False) as archive:
        selectors = {key: archive[key] for key in ("split", "mature")}
        rows = select_rows(selectors, code, cfg["train_rows"] if split == "train" else None, cfg["seed"])
        # Avoid retaining the full 3.8M x 50 history matrix in the training process.
        data = {key: archive[key][rows] for key in ("history", "length", "profile", "time", "target", "user", "label")}
    s_parts, d_parts, t_parts = [], [], []
    for start in range(0, len(rows), cfg["feature_chunk"]):
        ix = np.arange(start, min(start+cfg["feature_chunk"], len(rows)))
        s, d = ranking_inputs(models.cfg, models.store, models.tower, models.item_vectors, data, ix)
        s_parts.append(s); d_parts.append(d)
        t_parts.append(logits(models.ranker, s, d))
        print(f"features {split}: {start+len(ix)}/{len(rows)}", flush=True)
    result = {"sparse": np.concatenate(s_parts), "dense": np.concatenate(d_parts),
              "teacher": np.concatenate(t_parts), "label": data["label"], "source_rows": rows}
    np.savez_compressed(cache_path, **result)
    meta = {"fingerprint": fingerprint, "rows": len(rows), "positives": int(data["label"].sum()),
            "min_time": float(data["time"].min()), "max_time": float(data["time"].max())}
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return result


def train_variant(models: RecommendationModels, out: Path, cfg: dict, train: dict, valid: dict, kind: str) -> dict:
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    student_cfg = copy.deepcopy(models.cfg)
    student_cfg["ranking"].update(cfg["student"])
    student = make_model(models.store, student_cfg)
    optimizer = torch.optim.Adam(student.parameters(), lr=cfg["training"]["lr"])
    tc = cfg["training"]
    X, D, Y, T = [torch.from_numpy(train[k]) for k in ("sparse", "dense", "label", "teacher")]
    best, best_state, best_epoch = -float("inf"), None, 0
    logs = []
    for epoch in range(tc["epochs"]):
        student.train()
        order = rng.permutation(len(Y))
        total, start_time = 0.0, time.perf_counter()
        for start in range(0, len(order), tc["batch_size"]):
            ix = order[start:start+tc["batch_size"]]
            pred = student(X[ix], D[ix])
            loss = distillation_loss(pred, T[ix], Y[ix], tc) if kind == "distilled" else F.binary_cross_entropy_with_logits(pred, Y[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5)
            optimizer.step()
            total += loss.item() * len(ix)
        predictions = logits(student, valid["sparse"], valid["dense"])
        metrics = measures(valid["label"], predictions, valid["teacher"])
        row = {"epoch": epoch+1, "loss": total/len(Y), "seconds": time.perf_counter()-start_time, **metrics}
        logs.append(row)
        print(kind, json.dumps(row), flush=True)
        if metrics["auc"] > best:
            best, best_epoch = metrics["auc"], epoch+1
            best_state = copy.deepcopy(student.state_dict())
    student.load_state_dict(best_state)
    student.eval()
    torch.save(student.state_dict(), out / f"{kind}.pt")
    student_cfg_path = out / "student_config.json"
    student_cfg_path.write_text(json.dumps(student_cfg, indent=2), encoding="utf-8")
    sparse, dense = torch.from_numpy(valid["sparse"][:1]), torch.from_numpy(valid["dense"][:1])
    graph_path = out / f"{kind}.onnx"
    write_graph(student, (sparse, dense), ["sparse", "dense"], graph_path, load_config("onnx"))
    runtime = session(graph_path, cfg["threads"])
    for n in (1, 17, 1500):
        s, d = valid["sparse"][:n], valid["dense"][:n]
        actual = runtime.run(None, {"sparse": s, "dense": d})[0]
        np.testing.assert_allclose(actual, logits(student, s, d), atol=1e-5, rtol=1e-5)
    result = {"selected_epoch": best_epoch, "selection_metric": "valid_auc", "logs": logs,
              "parameters": sum(p.numel() for p in student.parameters()),
              "onnx_bytes": graph_path.stat().st_size,
              "valid": measures(valid["label"], logits(student, valid["sparse"], valid["dense"]), valid["teacher"])}
    (out / f"{kind}_training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train(folder: Path, out: Path) -> dict:
    if (out / "training_complete.json").exists():
        raise FileExistsError("Completed experiment exists; use a new output directory")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config("distillation")
    torch.set_num_threads(cfg["threads"])
    models = RecommendationModels(folder, "torch")
    # No test features or labels are accessed during training/checkpoint selection.
    training, valid = prepare(models, out, "train", cfg), prepare(models, out, "valid", cfg)
    result = {"config": cfg, "teacher_valid": measures(valid["label"], valid["teacher"]),
              "teacher_parameters": sum(p.numel() for p in models.ranker.parameters()), "variants": {}}
    for kind in ("supervised", "distilled"):
        result["variants"][kind] = train_variant(models, out, cfg, training, valid, kind)
    result["teacher_sha256"] = {name: digest(folder/name) for name in (
        "two_tower.pt", f"ranking_{models.objective}.pt", "final_ranker.pkl", "config.json")}
    (out / "training_complete.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train(args.model_dir.resolve(), args.output.resolve())

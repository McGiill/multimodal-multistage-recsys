"""Adapters preserving the serving interfaces and explicit bundle validation."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.common.config import env, load_config
from src.recommendation.onnx.request_cache import infer


def digest(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def backend_name() -> str:
    value = env("REC_INFERENCE_BACKEND", "torch")
    if value not in {"torch", "onnx", "onnx-int8"}:
        raise ValueError("REC_INFERENCE_BACKEND must be torch, onnx or onnx-int8")
    return value


def session(path: Path, threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    # Multiple models should not compete with one another while idle.
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def artifact_root(folder: Path, backend: str = "onnx") -> Path:
    return folder / {"onnx": "onnx", "onnx-int8": "onnx_int8"}[backend]


def validated_manifest(folder: Path, backend: str = "onnx") -> dict:
    root = artifact_root(folder, backend)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported ONNX manifest version")
    for name, expected in manifest["source_sha256"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"ONNX source changed: {name}; export this bundle again")
    for name, expected in manifest["onnx_sha256"].items():
        if digest(root / name) != expected:
            raise ValueError(f"ONNX artifact changed: {name}")
    return manifest


def array(value: torch.Tensor) -> np.ndarray:
    return value.detach().cpu().numpy()


class UserTower:
    def __init__(self, path: Path, threads: int) -> None:
        self.session = session(path, threads)

    def user(self, profile: torch.Tensor, history: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        inputs = {"profile": array(profile).astype(np.float32, copy=False),
                  "history": array(history).astype(np.int64, copy=False),
                  "length": array(length).astype(np.int64, copy=False)}
        result = infer(self, inputs, lambda: self.session.run(None, inputs)[0])
        return torch.from_numpy(result)


class DeepFM:
    def __init__(self, path: Path, threads: int) -> None:
        self.session = session(path, threads)

    def __call__(self, sparse: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        result = self.session.run(None, {"sparse": array(sparse).astype(np.int64),
                                        "dense": array(dense).astype(np.float32)})[0]
        return torch.from_numpy(result)


class SessionEncoder:
    def __init__(self, path: Path, threads: int) -> None:
        self.session = session(path, threads)

    def __call__(self, seq: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        inputs = {"seq": array(seq).astype(np.int64, copy=False), "length": array(length).astype(np.int64, copy=False)}
        result = infer(self, inputs, lambda: self.session.run(None, inputs)[0])
        return torch.from_numpy(result)


class FinalRanker:
    def __init__(self, root: Path, original: Any, count: int, threads: int) -> None:
        self.features, self.columns, self.meta = original.features, original.columns, original.meta
        self.sessions = [session(root / f"final_rank_{i}.onnx", threads) for i in range(count)]

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not len(X):
            return np.empty(0, np.float32)
        if self.columns is not None:
            X = X[:, self.columns]
        return np.mean([s.run(None, {"features": X.astype(np.float32)})[1][:, 1]
                        for s in self.sessions], axis=0).astype(np.float32)


def activate(models: Any) -> None:
    from src.recommendation.onnx.serving_data import read_data
    from src.recommendation.final_rank import FinalRanker as RankMetadata

    manifest = validated_manifest(models.folder, models.backend)
    metadata = read_data(models.folder)
    root = artifact_root(models.folder, models.backend)
    threads = int(load_config("onnx")["threads"])
    models.tower = UserTower(root / "user_tower.onnx", threads)
    models.ranker = DeepFM(root / "deepfm.onnx", threads)
    models.retriever.model = models.tower
    if (models.cfg.get("final_rank") or {}).get("enabled", False):
        count = manifest["final_estimators"]
        final = metadata.get("final_rank")
        if bool(count) != (final is not None):
            raise ValueError("Final ranker is enabled but its ONNX export is missing")
        if count:
            original = RankMetadata([], final["features"], final["meta"])
            models.final_ranker = FinalRanker(root, original, count, threads)


@lru_cache(maxsize=4)
def get_session(folder: str, source: str, backend: str = "onnx") -> Any:
    from src.recommendation.session.encoder import SessionModel, SessionConfig, ItemIndex
    from src.recommendation.onnx.serving_data import read_data

    root = artifact_root(Path(folder), backend)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if digest(Path(source)) != manifest.get("session_source_sha256"):
        raise ValueError("Session checkpoint differs from the ONNX export")
    if digest(root / "session.onnx") != manifest["onnx_sha256"]["session.onnx"]:
        raise ValueError("Session ONNX artifact changed")
    data = read_data(Path(folder), Path(source))["session"]
    index = ItemIndex(data["product_ids"])
    if list(index.product_ids) != data["product_ids"]:
        raise ValueError("Session item order changed")
    trained = np.zeros(len(index), dtype=bool)
    trained[data["trained"]] = True
    items = np.load(Path(folder) / "onnx_serving/session_items.npy", mmap_mode="r", allow_pickle=False)
    encoder = SessionEncoder(root / "session.onnx", int(load_config("onnx")["threads"]))
    return SessionModel.from_inference(encoder, index, SessionConfig(**data["config"]), items, trained)

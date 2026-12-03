"""Explicitly opted-in distilled DeepFM; no default replacement of the teacher."""
import json
from pathlib import Path
from typing import Any

from src.common.config import load_config
from src.recommendation.onnx.runtime import DeepFM, digest


def activate_distilled(models: Any, directory: Path) -> None:
    if models.backend != "onnx":
        raise ValueError("Distilled DeepFM requires REC_INFERENCE_BACKEND=onnx")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("kind") != "deepfm-distillation-v1":
        raise ValueError("Unsupported distilled artifact")
    for name, expected in manifest["teacher_sha256"].items():
        if digest(models.folder / name) != expected:
            raise ValueError(f"Distilled model belongs to another teacher: {name}")
    path = directory / "distilled.onnx"
    if digest(path) != manifest["student_sha256"]:
        raise ValueError("Distilled ONNX artifact changed")
    models.ranker = DeepFM(path, int(load_config("onnx")["threads"]))
    models.serving_version = models.folder.name + "-kd-" + manifest["student_sha256"][:12]

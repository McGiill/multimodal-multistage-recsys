"""Distillation boundaries: temporal split, teacher gradients and artifact isolation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from src.recommendation.onnx.distill import distillation_loss, select_rows
from src.recommendation.onnx.distill_runtime import activate_distilled
from src.recommendation.onnx.runtime import digest


def test_split_selection_excludes_validation_test_and_immature_rows():
    data = {"split": np.array([0, 0, 1, 2, 0, 0]), "mature": np.array([True, True, True, True, False, True])}
    np.testing.assert_array_equal(select_rows(data, 0, None, 42), [0, 1, 5])
    np.testing.assert_array_equal(select_rows(data, 1, None, 42), [2])
    np.testing.assert_array_equal(select_rows(data, 2, None, 42), [3])
    assert set(select_rows(data, 0, 2, 42)) <= {0, 1, 5}
    np.testing.assert_array_equal(select_rows(data, 0, 2, 42), select_rows(data, 0, 2, 42))


def test_binary_distillation_has_signal_and_does_not_train_teacher():
    cfg = {"temperature": 2., "soft_weight": .9, "hard_weight": .1, "logit_mse_weight": .1}
    student = torch.tensor([-3., -2.], requires_grad=True)
    teacher = torch.tensor([-7., 1.], requires_grad=True)
    y = torch.tensor([0., 1.])
    loss = distillation_loss(student, teacher, y, cfg)
    loss.backward()
    assert teacher.grad is None
    assert student.grad[0] > 0  # Gradient descent moves toward the lower teacher logit.
    assert student.grad[1] < 0
    assert torch.isfinite(student.grad).all()


def test_distilled_artifact_rejects_wrong_teacher_and_tampering(tmp_path, monkeypatch):
    teacher = tmp_path / "teacher"
    output = tmp_path / "student"
    teacher.mkdir(); output.mkdir()
    (teacher / "ranking_ctcvr.pt").write_bytes(b"teacher")
    (output / "distilled.onnx").write_bytes(b"student")
    manifest = {"kind": "deepfm-distillation-v1", "teacher_sha256": {"ranking_ctcvr.pt": digest(teacher / "ranking_ctcvr.pt")},
                "student_sha256": digest(output / "distilled.onnx")}
    (output / "manifest.json").write_text(json.dumps(manifest))
    models = SimpleNamespace(backend="onnx", folder=teacher)
    from src.recommendation.onnx import distill_runtime
    monkeypatch.setattr(distill_runtime, "DeepFM", lambda path, threads: path)
    activate_distilled(models, output)
    assert models.ranker == output / "distilled.onnx"
    assert "-kd-" in models.serving_version
    (teacher / "ranking_ctcvr.pt").write_bytes(b"another model")
    with pytest.raises(ValueError, match="another teacher"):
        activate_distilled(models, output)
    (teacher / "ranking_ctcvr.pt").write_bytes(b"teacher")
    (output / "distilled.onnx").write_bytes(b"changed")
    with pytest.raises(ValueError, match="artifact changed"):
        activate_distilled(models, output)
    models.backend = "torch"
    with pytest.raises(ValueError, match="requires"):
        activate_distilled(models, output)


def test_distilled_directory_is_part_of_serving_cache(tmp_path, monkeypatch):
    from src.serving import model_loader

    monkeypatch.setattr(model_loader, "RecommendationModels", lambda folder, backend, student=None: (folder, backend, student))
    model_loader.load_models.cache_clear()
    monkeypatch.setenv("REC_INFERENCE_BACKEND", "onnx")
    monkeypatch.delenv("REC_DISTILLED_MODEL_DIR", raising=False)
    assert model_loader.load_models("teacher")[2] is None
    for name in ("student-a", "student-b"):
        directory = str((tmp_path/name).resolve())
        monkeypatch.setenv("REC_DISTILLED_MODEL_DIR", directory)
        assert model_loader.load_models("teacher")[2] == directory
    monkeypatch.delenv("REC_DISTILLED_MODEL_DIR")
    assert model_loader.load_models("teacher")[2] is None
    model_loader.load_models.cache_clear()

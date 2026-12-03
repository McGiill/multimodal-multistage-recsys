"""Export regression tests use tiny synthetic weights, never private model artifacts."""
import json

import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from src.recommendation.candidate.two_tower import TwoTower
from src.recommendation.onnx.export import SessionExport, UserExport, write_graph
from src.recommendation.onnx.runtime import backend_name, digest, session, validated_manifest
from src.recommendation.session.encoder import SessionEncoder


@pytest.mark.parametrize("image_branch", [False, True])
def test_user_export_dynamic_lengths_and_padding(tmp_path, image_branch):
    torch.manual_seed(42)
    images = torch.randn(13, 8) if image_branch else None
    if images is not None:
        images[0] = 0
    tower = TwoTower(np.zeros((13, 2), np.int64), np.zeros((13, 2), np.float32),
                     [3, 3], 4, dim=8, image_vectors=images, image_projection_dim=3).eval()
    path = tmp_path / "user.onnx"
    cfg = {"opset": 17}
    write_graph(UserExport(tower), (torch.zeros(1, 4), torch.ones(1, 5, dtype=torch.long),
                                    torch.tensor([5])), ["profile", "history", "length"], path, cfg, "history")
    runtime = session(path, 1)
    for batch, width in [(1, 1), (3, 7), (2, 2)]:
        h = torch.randint(1, 13, (batch, width))
        lengths = torch.tensor([max(1, width - i) for i in range(batch)])
        h[0] = 0
        h[torch.arange(width)[None] >= lengths[:, None]] = 0
        p = torch.randn(batch, 4)
        with torch.inference_mode():
            expected = tower.user(p, h, lengths).numpy()
        result = runtime.run(None, {"profile": p.numpy(), "history": h.numpy(), "length": lengths.numpy()})[0]
        np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-5)


def test_session_export_different_hidden_width(tmp_path):
    torch.manual_seed(7)
    model = SessionEncoder(9, embedding_dim=4, hidden_dim=6).eval()
    path = tmp_path / "session.onnx"
    write_graph(SessionExport(model), (torch.ones(1, 4, dtype=torch.long), torch.tensor([4])),
                ["seq", "length"], path, {"opset": 17}, "seq")
    seq = torch.tensor([[1, 2, 3], [4, 0, 0], [2, 3, 0]])
    lengths = torch.tensor([3, 1, 2])
    with torch.inference_mode():
        expected = model(seq, lengths).numpy()
    result = session(path, 1).run(None, {"seq": seq.numpy(), "length": lengths.numpy()})[0]
    np.testing.assert_allclose(result, expected, atol=1e-6, rtol=1e-5)


def test_manifest_rejects_changed_checkpoint_and_graph(tmp_path):
    root = tmp_path / "onnx"
    root.mkdir()
    source, graph = tmp_path / "model.pt", root / "model.onnx"
    source.write_bytes(b"weights")
    graph.write_bytes(b"graph")
    manifest = {"schema_version": 1, "source_sha256": {source.name: digest(source)},
                "onnx_sha256": {graph.name: digest(graph)}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    assert validated_manifest(tmp_path) == manifest
    source.write_bytes(b"other weights")
    with pytest.raises(ValueError, match="source changed"):
        validated_manifest(tmp_path)
    source.write_bytes(b"weights")
    graph.write_bytes(b"changed graph")
    with pytest.raises(ValueError, match="artifact changed"):
        validated_manifest(tmp_path)


def test_backend_is_explicit_and_default_remains_torch(monkeypatch):
    monkeypatch.delenv("REC_INFERENCE_BACKEND", raising=False)
    assert backend_name() == "torch"
    monkeypatch.setenv("REC_INFERENCE_BACKEND", "onnx")
    assert backend_name() == "onnx"
    monkeypatch.setenv("REC_INFERENCE_BACKEND", "typo")
    with pytest.raises(ValueError, match="must be"):
        backend_name()


def test_backend_is_part_of_model_cache(monkeypatch):
    from src.serving import model_loader

    monkeypatch.setattr(model_loader, "RecommendationModels", lambda folder, backend: (folder, backend))
    model_loader.load_models.cache_clear()
    for backend in ("torch", "onnx", "onnx-int8"):
        monkeypatch.setenv("REC_INFERENCE_BACKEND", backend)
        assert model_loader.load_models("same-folder")[1] == backend
    model_loader.load_models.cache_clear()


def test_request_reuse_is_input_sensitive_and_not_shared(monkeypatch):
    from src.recommendation.onnx.request_cache import infer, request_scope

    monkeypatch.setenv("REC_REQUEST_REUSE", "1")
    calls = []
    owner = object()

    def compute():
        calls.append(1)
        return np.array([len(calls)], dtype=np.float32)

    @request_scope
    def recommend():
        inputs = {"history": np.array([1, 2]), "profile": np.array([1.0])}
        first = infer(owner, inputs, compute)
        first[:] = -100  # Returned views must not alter the retained result.
        assert infer(owner, inputs, compute)[0] == len(calls)
        inputs["profile"][0] = 2
        infer(owner, inputs, compute)
        inputs["history"][0] = 3
        infer(owner, inputs, compute)
        infer(object(), inputs, compute)
    recommend()
    assert len(calls) == 4
    recommend()
    assert len(calls) == 8
    infer(owner, {"history": np.array([1, 2])}, compute)
    infer(owner, {"history": np.array([1, 2])}, compute)
    assert len(calls) == 10


def test_request_reuse_reset_on_exception_and_thread_isolation(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from src.recommendation.onnx.request_cache import infer, request_scope, _cache

    monkeypatch.setenv("REC_REQUEST_REUSE", "1")
    owner, barrier = object(), Barrier(2)

    @request_scope
    def work(value):
        result = infer(owner, {"same": np.array([1])}, lambda: np.array([value]))
        barrier.wait(timeout=5)
        assert infer(owner, {"same": np.array([1])}, lambda: np.array([-1]))[0] == value
        return result[0]
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(work, value) for value in (10, 20)]
        assert [f.result() for f in futures] == [10, 20]

    @request_scope
    def fail():
        infer(owner, {"same": np.array([1])}, lambda: np.array([4]))
        raise RuntimeError("test")
    with pytest.raises(RuntimeError, match="test"):
        fail()
    assert _cache.get() is None


def test_request_reuse_can_be_disabled(monkeypatch):
    from src.recommendation.onnx.request_cache import infer, request_scope

    monkeypatch.setenv("REC_REQUEST_REUSE", "0")
    calls, owner = [], object()

    def compute():
        calls.append(1)
        return np.zeros(1)

    @request_scope
    def work():
        for _ in range(2):
            infer(owner, {"x": np.zeros(1)}, compute)
    work()
    assert len(calls) == 2


def test_catalog_filter_alignment_copy_and_model_reload():
    from types import SimpleNamespace
    import pandas as pd
    from src.recommendation.audience import CatalogAudienceMasks, audience_mask

    store = SimpleNamespace(item_ids=["B", "A", "C"], products=pd.DataFrame({
        "product_id": ["C", "A", "B"], "category_l1": ["Baby/Children", "Ladieswear", "Menswear"]}))
    cached = CatalogAudienceMasks(store)
    for group in ("men", "women", "kids"):
        np.testing.assert_array_equal(cached.get(group), audience_mask(store, group))
        changed = cached.get(group)
        changed[:] = True
        np.testing.assert_array_equal(cached.get(group), audience_mask(store, group))
        assert not cached.get(group)[0]
    for group in (None, "", "all"):
        assert cached.get(group) is None
    with pytest.raises(ValueError, match="audience"):
        cached.get("invalid")
    store.products.loc[store.products.product_id == "B", "category_l1"] = "Ladieswear"
    reloaded = CatalogAudienceMasks(store)
    assert not reloaded.get("men")[1]
    assert cached.get("men")[1]

"""Export existing weights only: python -m src.recommendation.onnx.export --model-dir ..."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.common.config import load_config
from src.recommendation.onnx.runtime import digest, session
from src.recommendation.session.encoder import SessionModel, model_path
from src.serving.model_loader import RecommendationModels


class UserExport(nn.Module):
    """A unidirectional GRU's output at length-1 equals its packed final hidden state."""
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, profile: torch.Tensor, history: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        seq = self.model.item(history)
        hidden, _ = self.model.gru(seq)
        idx = (length - 1).view(-1, 1, 1).expand(-1, 1, hidden.shape[-1])
        h = hidden.gather(1, idx).squeeze(1)
        last = seq.gather(1, idx).squeeze(1)
        return nn.functional.normalize(self.model.user_net(torch.cat([h, profile], -1)) + last, dim=-1)


class SessionExport(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, seq: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
        x = self.model.item_emb(seq)
        hidden, _ = self.model.gru(x)
        idx = (length - 1).view(-1, 1, 1)
        h = hidden.gather(1, idx.expand(-1, 1, hidden.shape[-1])).squeeze(1)
        last = x.gather(1, idx.expand(-1, 1, x.shape[-1])).squeeze(1)
        return nn.functional.normalize(self.model.out(h) + last, dim=-1)


def write_graph(model: nn.Module, args: tuple, names: list[str], path: Path, cfg: dict,
                sequence: str | None = None) -> None:
    import onnx

    axes: dict[str, dict[int, str]] = {name: {0: "batch"} for name in names + ["output"]}
    if sequence:
        axes[sequence][1] = "sequence"
    with torch.inference_mode():
        # Native GRU operator export; explicit dynamic batch and sequence are tested below.
        torch.onnx.export(model.eval(), args, str(path), dynamo=False,
                          input_names=names, output_names=["output"], dynamic_axes=axes,
                          opset_version=cfg["opset"], external_data=False)
    onnx.checker.check_model(str(path))


def compare(ort: Any, inputs: dict, expected: np.ndarray, atol: float) -> float:
    actual = ort.run(None, inputs)[0]
    error = float(np.max(np.abs(actual - expected)))
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=atol)
    return error


@torch.inference_mode()
def export(folder: Path, session_source: Path | None = None) -> dict:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType
    import onnx
    import onnxruntime

    cfg = load_config("onnx")
    models = RecommendationModels(folder, "torch")
    out = folder / "onnx"
    if (out / "manifest.json").exists():
        raise FileExistsError(f"Already exported: {out}; use a separate model bundle for another export")
    out.mkdir(exist_ok=True)
    store = models.store
    history_len = models.cfg["candidate"]["history_len"]
    profile_dim = store.metadata["profile_dim"]
    h = torch.ones((1, history_len), dtype=torch.long)
    p = torch.zeros((1, profile_dim), dtype=torch.float32)
    length = torch.tensor([history_len])
    write_graph(UserExport(models.tower), (p, h, length), ["profile", "history", "length"],
                out / "user_tower.onnx", cfg, "history")
    sparse = torch.zeros((1, len(models.ranker.embeddings)), dtype=torch.long)
    dense = torch.zeros((1, models.ranker.dense_factors.shape[0]), dtype=torch.float32)
    write_graph(models.ranker, (sparse, dense), ["sparse", "dense"], out / "deepfm.onnx", cfg)

    source = session_source or (folder / "session_encoder.pt" if (folder / "session_encoder.pt").exists()
                                else model_path(models.cfg))
    sm = SessionModel.load(source)
    seq = torch.ones((1, sm.config.max_len), dtype=torch.long)
    write_graph(SessionExport(sm.encoder), (seq, torch.tensor([sm.config.max_len])), ["seq", "length"],
                out / "session.onnx", cfg, "seq")

    errors = {"user_tower": 0.0, "deepfm": 0.0, "session": 0.0, "final_rank": 0.0}
    rng = np.random.default_rng(42)
    uort, dort, sort = [session(out / f"{name}.onnx", cfg["threads"])
                       for name in ("user_tower", "deepfm", "session")]
    # Unsorted lengths, batch changes, short/long history and all-padding unknown users.
    for batch in (1, 2, 7):
        for width in (1, 10, history_len):
            lengths = rng.integers(1, width + 1, size=batch, dtype=np.int64)
            history = rng.integers(1, len(store.item_ids) + 1, size=(batch, width), dtype=np.int64)
            history[np.arange(width)[None] >= lengths[:, None]] = 0
            history[0] = 0
            profile = rng.normal(size=(batch, profile_dim)).astype(np.float32)
            expected = models.tower.user(torch.from_numpy(profile), torch.from_numpy(history),
                                         torch.from_numpy(lengths)).numpy()
            errors["user_tower"] = max(errors["user_tower"], compare(uort, {
                "profile": profile, "history": history, "length": lengths}, expected, cfg["validation_atol"]))
            short = history % len(sm.index)
            expected = sm.encoder(torch.from_numpy(short), torch.from_numpy(lengths)).numpy()
            errors["session"] = max(errors["session"], compare(sort, {"seq": short, "length": lengths},
                                                                expected, cfg["validation_atol"]))
    for batch in (1, 17, 1500):
        s = np.column_stack([rng.integers(0, emb.num_embeddings, batch) for emb in models.ranker.embeddings]).astype(np.int64)
        d = rng.normal(size=(batch, dense.shape[1])).astype(np.float32)
        expected = models.ranker(torch.from_numpy(s), torch.from_numpy(d)).numpy()
        errors["deepfm"] = max(errors["deepfm"], compare(dort, {"sparse": s, "dense": d}, expected,
                                                         cfg["validation_atol"]))

    count = 0
    if models.final_ranker is not None:
        count = len(models.final_ranker.estimators)
        for i, estimator in enumerate(models.final_ranker.estimators):
            graph = convert_sklearn(estimator, initial_types=[("features", FloatTensorType([None, len(models.final_ranker.features)]))],
                                    options={id(estimator): {"zipmap": False}}, target_opset=cfg["opset"])
            path = out / f"final_rank_{i}.onnx"
            path.write_bytes(graph.SerializeToString())
            onnx.checker.check_model(str(path))
            inference = session(path, cfg["threads"])
            X = rng.normal(size=(1000, len(models.final_ranker.features))).astype(np.float32)
            actual = inference.run(None, {"features": X})[1][:, 1]
            expected = estimator.predict_proba(X)[:, 1]
            np.testing.assert_allclose(actual, expected, atol=cfg["validation_atol"], rtol=cfg["validation_atol"])
            errors["final_rank"] = max(errors["final_rank"], float(np.max(np.abs(actual - expected))))

    sources = ["config.json", "two_tower.pt", f"ranking_{models.objective}.pt", "index_ids.json", "features/metadata.json"]
    if count:
        sources.append("final_ranker.pkl")
    manifest = {"schema_version": 1, "precision": "float32", "final_estimators": count,
                "source_sha256": {name: digest(folder / name) for name in sources},
                "session_source_sha256": digest(source),
                "onnx_sha256": {p.name: digest(p) for p in sorted(out.glob("*.onnx"))},
                "validation_max_abs_error": errors, "versions": {"torch": torch.__version__,
                "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__}}
    from src.recommendation.onnx.serving_data import prepare
    prepare(folder, source)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--session-model", type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.model_dir.resolve(), args.session_model), indent=2))

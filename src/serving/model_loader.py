"""버전별 Stage 1/2 모델을 프로세스당 한 번 로드. live Redis 업데이트는 별도 단계."""

import json
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
import torch

from src.common.config import ROOT, env, load_config
from src.recommendation.candidate.prior import RetrievalPrior
from src.recommendation.candidate.retriever import Retriever
from src.recommendation.audience import CatalogAudienceMasks, audience_mask
from src.recommendation.final_rank import FinalRankContext, FinalRanker
from src.recommendation.ranking.deepfm import make_model
from src.recommendation.ranking.features import FeatureStore, rank_features
from src.recommendation.runtime_config import serving_version
from src.recommendation.training import load_bundle, seed


class RecommendationModels:
    def __init__(self, folder, backend="torch", distilled_dir=None):
        if backend not in {"torch", "onnx", "onnx-int8"}:
            raise ValueError("Unknown inference backend")
        self.backend = backend
        folder = Path(folder)
        self.folder = folder.resolve()
        self.serving_version = self.folder.name
        if backend.startswith("onnx"):
            self.cfg = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            seed(self.cfg)
            self.store = FeatureStore.load(folder / "features")
            self.tower = None  # ONNX adapter is installed below, before exposing this object.
        else:
            self.cfg, self.store, self.tower = load_bundle(folder)
        self._audiences = CatalogAudienceMasks(self.store) if backend.startswith("onnx") else None
        self.index = faiss.deserialize_index(
            np.fromfile(folder / "items.faiss", dtype=np.uint8)
        )
        if self.index.ntotal != len(self.store.item_ids):
            raise ValueError("Index count mismatch")
        if (
            json.loads((folder / "index_ids.json").read_text(encoding="utf-8"))
            != self.store.item_ids
        ):
            raise ValueError("Index ID mismatch")
        self.objective = self.cfg["ranking"].get("objective", "cvr")  # ctcvr: 노출 후 구매, ctr: 클릭, cvr: 조회 후 구매
        self.features = self.cfg["ranking"].get("features", 1)  # 2: Two-Tower 취향 점수·인기·경과일 등 추가 (rank_features)
        self.item_vectors = np.load(folder / "item_vectors.npy")
        self.ranker = None
        if backend == "torch":
            self.ranker = make_model(self.store, self.cfg)
            self.ranker.load_state_dict(
                torch.load(folder / f"ranking_{self.objective}.pt", map_location="cpu", weights_only=True)
            )
            self.ranker.eval()
        # Stage 1 검색 점수 보정 (candidate.retrieval_prior, 학습 때 설정을 묶음에 저장). 없는 이전 묶음은 Two-Tower만
        self.retriever = Retriever(self.tower, self.index, self.store, self.item_vectors,
                                   RetrievalPrior.from_config(self.cfg))
        # 최종 순위 (final_rank): 묶음에 학습 결과가 있고 설정이 켜져 있을 때만. 없으면 DeepFM 순서 (이전 동작)
        final_cfg = self.cfg.get("final_rank") or {}
        self.final_ranker = FinalRanker.load(folder) if backend == "torch" and final_cfg.get("enabled", False) else None
        if backend.startswith("onnx"):
            from src.recommendation.onnx.runtime import activate
            activate(self)
        self.final_context = FinalRankContext(self.store, self.item_vectors, final_cfg) if self.final_ranker else None
        if distilled_dir is not None:
            from src.recommendation.onnx.distill_runtime import activate_distilled
            activate_distilled(self, Path(distilled_dir))

    def allowed_mask(self, audience: str | None) -> np.ndarray | None:
        setting = env("REC_CATALOG_REUSE")
        enabled = load_config("onnx").get("catalog_reuse", True) if setting is None else setting == "1"
        if enabled and self._audiences is not None:
            return self._audiences.get(audience)
        return audience_mask(self.store, audience)

    @torch.inference_mode()
    def score(self, ids, state, at):
        h, length, p = state
        n = len(ids)
        if n == 0:
            return np.array([], dtype=np.float32)
        affinity = None
        if self.features >= 2:  # Two-Tower 취향 점수 = 사용자 벡터 · 상품 벡터 (학습 때와 같은 계산)
            q = self.tower.user(
                torch.from_numpy(p[None]), torch.from_numpy(h[None]), torch.tensor([length])
            ).numpy()[0]
            affinity = self.item_vectors[np.asarray(ids) - 1] @ q
        s, d = rank_features(
            self.store, ids, np.tile(h, (n, 1)), np.tile(p, (n, 1)), np.full(n, at), self.features, affinity
        )
        return self.ranker(torch.as_tensor(s), torch.as_tensor(d)).sigmoid().numpy()


@lru_cache(maxsize=4)
def _load_models(folder, backend, distilled_dir=None):
    if distilled_dir is not None:
        return RecommendationModels(folder, backend, distilled_dir)
    return RecommendationModels(folder, backend)


def load_models(folder):
    from src.recommendation.onnx.runtime import backend_name
    distilled = env("REC_DISTILLED_MODEL_DIR")
    return _load_models(folder, backend_name(), str(Path(distilled).resolve()) if distilled else None)


load_models.cache_clear = _load_models.cache_clear


def get_recommendation_models():
    override = env("REC_MODEL_DIR")
    if override:
        return load_models(str(Path(override).resolve()))
    cfg = load_config("recommend")
    version = env("MODEL_VERSION") or serving_version(cfg)
    if version in {"latest", "active"}:
        from src.ct.registry import resolve_model_version
        registered = resolve_model_version(version)
        if registered is not None:
            return load_models(str(registered.resolve()))
        if version == "active":
            raise FileNotFoundError("No validated active model in the registry")
        version = serving_version(cfg)
    return load_models(str((ROOT / cfg["paths"]["model_dir"] / version).resolve()))

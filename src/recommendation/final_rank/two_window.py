"""최종 순위 모델 두 기간 학습: 창 A 고객 + valid 고객으로 GBDT 하나를 학습한다 (서빙 모델을 만든 방식).

    python -m src.recommendation.final_rank.two_window   → <선택용 묶음>/final_ranker.pkl · final_ranker.json

한 기간 학습(final_rank.train, make train)과 다른 점
- 학습 고객이 약 2배: 창 A(train 마지막 9일) 고객은 창 A 전 묶음의 특징으로, valid 고객은 선택용 묶음의 특징으로 만든다.
  두 묶음 모두 자기 정답 기간을 학습에 쓰지 않았으므로 점수·특징이 서빙 때와 같은 조건이다.
- 2겹 교차 대신 전체 자료로 모델 하나를 학습한다. valid 고객을 전부 학습에 쓰므로 valid 교차 지표는 남기지 않는다.
- 음성: 고객마다 풀에서 정답이 아닌 상품 negatives개 무작위 (seed 고정), 고객 안에서 행 순서를 섞는다.

순서: 선택용 묶음 (candidate.train → candidate.build_index → ranking.train) → final_rank.pre_window → 이 모듈
      → refit (서빙 묶음을 만들면서 이 모델을 복사). 한 번에 돌리기: bash scripts/train_two_window.sh
서빙 묶음이 이미 있으면 --output 을 두 번 써서 두 묶음에 같이 저장한다.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.common.config import ROOT, data_dir, load_config
from src.evaluation.user_targets import load_user_targets
from src.recommendation.final_rank import (
    ARTIFACT,
    FEATURES,
    FinalRankContext,
    FinalRanker,
)
from src.recommendation.final_rank.pre_window import pre_window_version
from src.recommendation.final_rank.train import user_pool
from src.recommendation.runtime_config import resolve_runtime_config
from src.serving.model_loader import RecommendationModels

SEED_OFFSET = {"A": 1, "valid": 3}  # 음성 추출·섞기 seed = cfg seed + 이 값 (서빙 모델을 학습할 때 쓴 값)


def window_rows(folder: Path, root: Path, tag: str, limit: int | None = None, t0: float | None = None):
    """묶음 folder의 특징으로 root의 valid 고객 학습 행을 만든다. 반환: X, y, 고객 수, 묶음 설정."""
    t0 = time.perf_counter() if t0 is None else t0
    models = RecommendationModels(folder)
    cfg = resolve_runtime_config(models.cfg)
    fr = cfg.get("final_rank") or {}
    ctx = FinalRankContext(models.store, models.item_vectors, fr)
    negatives = int((fr.get("training") or {}).get("negatives", 400))
    targets = load_user_targets(root, "valid", models.store.pmap)
    n = len(targets) if limit is None else min(limit, len(targets))
    rng = np.random.default_rng(cfg["seed"] + SEED_OFFSET[tag])
    X, y = [], []
    for j in range(n):
        ids, _, Xu = user_pool(models, ctx, targets.users[j], targets.at[j])
        yu = np.isin(ids, targets.truth[j])
        neg = np.flatnonzero(~yu)
        keep = rng.permutation(np.r_[np.flatnonzero(yu), rng.choice(neg, min(negatives, len(neg)), replace=False)])
        X.append(Xu[keep])
        y.append(yu[keep])
        if (j + 1) % 2000 == 0:
            print(f"[two_window] {tag} rows {j + 1:,}/{n:,} ({time.perf_counter() - t0:.0f}s)", flush=True)
    print(f"[two_window] {tag}: {n:,} of {len(targets):,} users from {folder.name}", flush=True)
    return np.concatenate(X), np.concatenate(y), n, cfg


def train_two_window(selection: Path, pre: Path, root: Path, outputs: list[Path], overwrite: bool = False,
                     limit: int | None = None) -> dict:
    t0 = time.perf_counter()
    for folder in outputs:  # 긴 학습을 시작하기 전에 확인
        if (folder / ARTIFACT).exists() and not overwrite:
            raise FileExistsError(f"{folder / ARTIFACT} already exists; pass --overwrite to replace it")
    pre_root = pre.with_name(pre.name + "-data")
    XA, yA, nA, _ = window_rows(pre, pre_root, "A", limit, t0)
    XV, yV, nV, cfg = window_rows(selection, root, "valid", limit, t0)
    tr = (cfg.get("final_rank") or {}).get("training") or {}
    params = {k: tr[k] for k in ("max_iter", "learning_rate", "max_leaf_nodes", "l2_regularization") if k in tr}
    X, y = np.concatenate([XA, XV]), np.concatenate([yA, yV])
    del XA, XV
    est = HistGradientBoostingClassifier(early_stopping=True, validation_fraction=0.1, random_state=cfg["seed"],
                                         **params).fit(X, y)
    windows = {name: json.loads((r / "splits/meta.json").read_text(encoding="utf-8-sig"))["splits"]["valid"]
               for name, r in (("A", pre_root), ("valid", root))}
    meta = {"trained_on": "two windows: window A ({A[from]}~{A[to]}, {pre} features) + valid ({valid[from]}~{valid[to]}, "
                          "{sel} features)".format(pre=pre.name, sel=selection.name, **windows),
            "users": {"A": nA, "valid": nV}, "rows": len(y), "positives": int(y.sum()),
            "iterations": int(est.n_iter_), "features": list(FEATURES),
            "negatives_per_user": int(tr.get("negatives", 400)), "estimators": 1,
            "candidate_negative_ratio": cfg["candidate"].get("negative_ratio")}
    if limit is not None:
        meta["limit_users"] = limit  # 동작 확인용 실행 표시. 서빙에 쓰지 않는다
    for folder in outputs:
        folder.mkdir(parents=True, exist_ok=True)
        FinalRanker([est], FEATURES, meta).save(folder)
        (folder / "final_ranker.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[two_window] saved {folder / ARTIFACT}", flush=True)
    print(f"[two_window] {meta['iterations']} iterations, {meta['rows']:,} rows ({time.perf_counter() - t0:.0f}s)", flush=True)
    return meta


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, action="append",
                   help="저장할 묶음 폴더 (여러 번 가능. 기본: 선택용 묶음 model_dir/version)")
    p.add_argument("--overwrite", action="store_true", help="이미 있는 final_ranker.pkl을 바꾼다")
    p.add_argument("--data-dir", type=Path, default=None, help="공식 분할이 있는 데이터 폴더 (기본: data)")
    p.add_argument("--limit-users", type=int, default=None, help="동작 확인용: 기간마다 앞 N명만 쓴다")
    a = p.parse_args()
    cfg = load_config("recommend")
    models = ROOT / cfg["paths"]["model_dir"]
    selection = models / cfg["version"]
    train_two_window(selection, models / pre_window_version(cfg["version"]), a.data_dir or data_dir(),
                     a.output or [selection], a.overwrite, a.limit_users)


if __name__ == "__main__":
    main()

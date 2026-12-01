"""창 A 전 묶음: train 마지막 며칠(창 A) 전 기록만으로 Stage 1(Two-Tower)·Stage 2(DeepFM)를 한 번 더 학습한다.

    python -m src.recommendation.final_rank.pre_window   → artifacts/models/<창 A 전 묶음>/  (데이터 사본: <창 A 전 묶음>-data/)

최종 순위 모델 두 기간 학습(final_rank.two_window)의 준비 단계다.
- 창 A = train 기간의 마지막 window_days일 (기본 9일 = valid 길이. 지금 데이터에서는 03-05 ~ 03-13).
- 창 A 고객을 최종 순위 모델 학습에 쓰려면 그 고객의 Two-Tower·DeepFM 점수를 창 A를 본 적 없는 모델로 만들어야 한다.
  창 A를 이미 학습한 모델의 점수는 정답을 미리 본 셈이라 실제 서빙 때보다 좋게 나온다.
- 데이터 사본: train = 창 A 전에 시작한 train 세션, valid = 창 A 세션, test = 원래 valid. 공식 분할 파일은 바꾸지 않는다.
- 설정은 configs/recommend.yaml 그대로이고 version만 창 A 전 묶음 이름으로 바꾼다.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import pandas as pd

from src.common.config import ROOT, data_dir, load_config
from src.recommendation.training import build_index, train_candidate, train_ranking

WINDOW_DAYS = 9


def pre_window_version(version: str) -> str:
    """창 A 전 묶음 이름: stage12-neg32-v20261124 → stage12-preA-neg32-v20261124"""
    return version.replace("stage12-", "stage12-preA-", 1) if version.startswith("stage12-") else "preA-" + version


def build_pre_window_root(source: Path, destination: Path, window_days: int = WINDOW_DAYS) -> Path:
    meta = json.loads((source / "splits/meta.json").read_text(encoding="utf-8-sig"))
    train_to = pd.Timestamp(meta["splits"]["train"]["to"])
    cut = train_to - pd.Timedelta(days=window_days - 1)  # 창 A 첫날 00:00
    if window_days < 1 or cut <= pd.Timestamp(meta["splits"]["train"]["from"]):
        raise ValueError("window_days must leave training days before window A")
    (destination / "processed").mkdir(parents=True, exist_ok=True)
    (destination / "splits").mkdir(exist_ok=True)
    for name in ("users.parquet", "products.parquet"):
        shutil.copy2(source / "processed" / name, destination / "processed" / name)
    counts = {}
    for kind in ("events", "impressions"):
        train = pd.read_parquet(source / f"splits/train_{kind}.parquet")
        start = train.groupby("session_id")["timestamp"].transform("min")  # 세션을 쪼개지 않는다
        early = (start < cut).to_numpy()
        train[early].reset_index(drop=True).to_parquet(destination / f"splits/train_{kind}.parquet", index=False)
        train[~early].reset_index(drop=True).to_parquet(destination / f"splits/valid_{kind}.parquet", index=False)
        shutil.copy2(source / f"splits/valid_{kind}.parquet", destination / f"splits/test_{kind}.parquet")
        counts[kind] = {"kept_train": int(early.sum()), "window_a": int((~early).sum())}
    out = copy.deepcopy(meta)
    out["splits"]["train"]["to"] = (cut - pd.Timedelta(days=1)).date().isoformat()
    out["splits"]["valid"] = {**meta["splits"]["valid"], "from": cut.date().isoformat(), "to": train_to.date().isoformat()}
    out["splits"]["test"] = dict(meta["splits"]["valid"])
    out["pre_window"] = {"window_days": window_days, "source": str(source), "counts": counts,
                         "note": "train sessions starting in window A moved to valid; original valid copied as test; "
                                 "the other numbers under splits are the original split's and were not recounted"}
    (destination / "splits/meta.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return destination


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--window-days", type=int, default=WINDOW_DAYS, help="창 A 길이 (train 마지막 며칠)")
    a = p.parse_args()
    cfg = copy.deepcopy(load_config("recommend"))
    version = pre_window_version(cfg["version"])
    models = ROOT / cfg["paths"]["model_dir"]
    out, root = models / version, models / (version + "-data")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already exists; use a new version")
    print(f"[pre_window] data copy → {root}", flush=True)
    build_pre_window_root(data_dir(), root, a.window_days)
    cfg["version"] = version
    train_candidate(root, out, cfg)
    build_index(out)
    train_ranking(out, root)
    print(f"[pre_window] bundle ready: {out}", flush=True)


if __name__ == "__main__":
    main()

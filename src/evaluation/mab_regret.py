"""보너스 과제 4번: Thompson Sampling vs Epsilon-Greedy / UCB / 무작위 — 수렴 속도와 Regret 비교.

    python -m src.evaluation.mab_regret              # configs/mab_experiment.yaml 설정
    python -m src.evaluation.mab_regret --seeds 10   # 빠른 확인

환경 (Bernoulli bandit)
  arm = category_l2 (서빙의 reranking.mab.arm_field와 같음), 참 클릭률은 시나리오가 정한다
    log       : 노출 로그(home)의 arm별 클릭률 = 실제 상품 클릭 비율. 주 실험
    synthetic : 15% vs 3% 합성 arm 2개. 차이가 큰 경우의 보조 실험
  매 라운드 = 추천 요청 1건, 탐색 칸 1개(서빙 설정 exploration_slots: 1)에 선택기가 1순위로 고른 arm을 진열
  → 참 클릭률로 클릭 여부를 뽑아 record_feedback. 서빙과 같은 pick / record_feedback 코드를 그대로 쓴다.
  같은 seed에서는 알고리즘끼리 라운드별 난수를 공유해 (클릭 = 난수 < 클릭률) 운의 차이를 줄인다.

지표 (seed별 → 평균, 95% 신뢰구간)
  누적 Regret    = Σ (최고 arm 클릭률 − 고른 arm 클릭률). 최고 arm만 골랐을 때보다 놓친 기대 클릭 수
  수렴 라운드    = 최근 converge_window(시나리오별) 라운드의 최고 arm 선택 비율이 처음 converge_share 이상이 된 라운드
  최고 arm 찾음  = 마지막 converge_window 라운드에서 가장 많이 고른 arm이 최고 arm인 seed 비율
  클릭률         = 전체 클릭 / 라운드

결과: artifacts/metrics/mab_regret.json, artifacts/metrics/mab_regret_<시나리오>.png
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.common.config import artifact_dir, data_dir, load_config
from src.recommendation.reranking.items import Candidate
from src.recommendation.reranking.mab import (
    EpsilonGreedyExplorer,
    MabConfig,
    RandomCategoryExplorer,
    ThompsonExplorer,
    UCBExplorer,
)

# 그래프 색 (계열 순서 고정, dataviz 기본 팔레트 1~5번)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]

Factory = Callable[[MabConfig, int], Any]


def algorithms() -> dict[str, tuple[str, Factory]]:
    """이름 → (표시명, (MAB 설정, seed) → 선택기). 하이퍼파라미터는 recommend.yaml 의 reranking.mab."""
    def common(m: MabConfig, seed: int) -> dict[str, Any]:
        return dict(arm_field=m.arm_field, seed=seed)

    return {
        "random": ("Random", lambda m, s: RandomCategoryExplorer(category_field=m.arm_field, seed=s)),
        "epsilon_greedy_raw": ("ε-Greedy (보정 없음)", lambda m, s: EpsilonGreedyExplorer(
            epsilon=m.epsilon, ctr_prior=(0, 1), **common(m, s))),  # (0, 1) ≈ 클릭률 그대로 (테스트와 같은 정의)
        "epsilon_greedy": ("ε-Greedy (보정)", lambda m, s: EpsilonGreedyExplorer(
            epsilon=m.epsilon, ctr_prior=m.ctr_prior, **common(m, s))),
        "ucb": ("UCB1", lambda m, s: UCBExplorer(c=m.ucb_c, **common(m, s))),
        "thompson": ("Thompson", lambda m, s: ThompsonExplorer(prior=m.ts_prior, **common(m, s))),
    }


def log_ctr(split: str, source: str, min_shown: int, arm_field: str) -> dict[str, float]:
    """노출 로그에서 arm별 클릭률 = 클릭된 상품 수 / 노출된 상품 수."""
    imp = pd.read_parquet(data_dir() / "splits" / f"{split}_impressions.parquet",
                          columns=["source", "product_ids", "clicked_ids"])
    imp = imp[imp["source"] == source]
    arm_of = pd.read_parquet(data_dir() / "processed" / "products.parquet",
                             columns=["product_id", arm_field]).set_index("product_id")[arm_field]
    shown = imp.explode("product_ids").dropna(subset=["product_ids"])
    shown["clicked"] = [pid in set(c) for pid, c in zip(shown["product_ids"], shown["clicked_ids"])]
    shown["arm"] = shown["product_ids"].map(arm_of)
    g = shown.groupby("arm")["clicked"].agg(["size", "mean"])
    g = g[g["size"] >= min_shown].sort_values("mean", ascending=False)
    return {str(a): float(r["mean"]) for a, r in g.iterrows()}


def arm_candidates(arms: list[str], arm_field: str) -> list[Candidate]:
    """arm마다 후보 1개 (탐색 칸 1개 = arm 순위 1위가 진열됨)."""
    at = datetime(2026, 3, 31, tzinfo=timezone.utc)
    base = Candidate(product_id="", score=0.5, category_l1="x", category_l2="x", category_l3="x", created_at=at)
    return [replace(base, product_id=f"arm-{a}", **{arm_field: a}) for a in arms]


def run_one(explorer: Any, cands: list[Candidate], ctr: np.ndarray, index: dict[str, int],
            u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """라운드별 (고른 arm 번호, 클릭 여부)."""
    chosen = np.empty(len(u), dtype=np.int64)
    clicks = np.empty(len(u), dtype=bool)
    record = getattr(explorer, "record_feedback", None)
    field = getattr(explorer, "arm_field", None) or explorer.category_field
    for t in range(len(u)):
        arm = getattr(explorer.pick(cands, 1)[0], field)
        k = index[arm]
        clicked = bool(u[t] < ctr[k])
        if record is not None:
            record(arm, clicked)
        chosen[t], clicks[t] = k, clicked
    return chosen, clicks


def first_converged(is_best: np.ndarray, window: int, share: float) -> int | None:
    cs = np.concatenate([[0], np.cumsum(is_best)])
    rolling = (cs[window:] - cs[:-window]) / window   # rolling[i] = 라운드 i+1 ~ i+window
    hit = np.flatnonzero(rolling >= share)
    return int(hit[0] + window) if len(hit) else None


def mean_ci(x: np.ndarray) -> dict[str, float]:
    half = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return {"mean": float(x.mean()), "ci95": float(half)}


def run_scenario(name: str, true_ctr: dict[str, float], rounds: int, window: int, mab: MabConfig,
                 exp: dict[str, Any], n_seeds: int) -> dict[str, Any]:
    arms = list(true_ctr)
    ctr = np.array([true_ctr[a] for a in arms])
    best = int(ctr.argmax())
    index = {a: i for i, a in enumerate(arms)}
    cands = arm_candidates(arms, mab.arm_field)
    window = min(window, rounds)
    marks = np.unique(np.linspace(1, rounds, exp["curve_points"]).astype(int))

    rows: dict[str, Any] = {}
    for key, (label, make) in algorithms().items():
        regret_curves, share_curves = [], []
        final_regret, ctr_obs, conv, found = [], [], [], []
        for i in range(n_seeds):
            seed = exp["seed"] + i
            u = np.random.default_rng(seed).random(rounds)   # 알고리즘끼리 공유하는 라운드별 난수
            chosen, clicks = run_one(make(mab, seed), cands, ctr, index, u)
            regret = np.cumsum(ctr[best] - ctr[chosen])
            is_best = chosen == best
            cs = np.cumsum(is_best)
            rolling = np.array([(cs[t - 1] - (cs[t - 1 - window] if t > window else 0)) / min(t, window)
                                for t in marks])
            regret_curves.append(regret[marks - 1])
            share_curves.append(rolling)
            final_regret.append(regret[-1])
            ctr_obs.append(clicks.mean())
            conv.append(first_converged(is_best, window, exp["converge_share"]))
            found.append(np.bincount(chosen[-window:], minlength=len(arms)).argmax() == best)
        converged = np.array([c for c in conv if c is not None], dtype=float)
        rows[key] = {
            "label": label,
            "cum_regret": mean_ci(np.array(final_regret)),
            "ctr": mean_ci(np.array(ctr_obs)),
            "converged_ratio": len(converged) / n_seeds,
            "converge_round_median": float(np.median(converged)) if len(converged) else None,
            "found_best_ratio": float(np.mean(found)),
            "curve": {"round": marks.tolist(),
                      "cum_regret": np.mean(regret_curves, axis=0).round(3).tolist(),
                      "best_share": np.mean(share_curves, axis=0).round(4).tolist()},
        }
        print(f"[{name}] {label}: 누적 Regret {rows[key]['cum_regret']['mean']:.1f}, "
              f"수렴 {rows[key]['converged_ratio']:.0%}")
    return {"rounds": rounds, "converge_window": window, "true_ctr": true_ctr, "best_arm": arms[best],
            "oracle_ctr": float(ctr[best]), "algorithms": rows}


def plot(name: str, sc: dict[str, Any], exp: dict[str, Any], path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic") if f in installed][:1] \
        or ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="#fcfcfb")
    panels = [("cum_regret", "누적 Regret (놓친 기대 클릭 수)", None),
              ("best_share", f"최고 arm 선택 비율 (최근 {sc['converge_window']}라운드)", (0, 1.02))]
    for ax, (metric, title, ylim) in zip(axes, panels):
        ax.set_facecolor("#fcfcfb")
        for color, row in zip(COLORS, sc["algorithms"].values()):
            x, y = row["curve"]["round"], row["curve"][metric]
            ax.plot(x, y, color=color, linewidth=2, label=row["label"])
        if metric == "cum_regret":  # 선 끝 직접 라벨 (겹치지 않게 세로 간격 확보)
            ends = sorted((row["curve"][metric][-1], row["label"]) for row in sc["algorithms"].values())
            lo, hi = ax.get_ylim()
            gap, prev = (hi - lo) * 0.05, -np.inf
            for y_end, label in ends:
                prev = max(y_end, prev + gap)
                ax.annotate(label, (sc["rounds"], prev), xytext=(6, 0), textcoords="offset points",
                            fontsize=8, color="#3d3d3a", va="center")
        if metric == "best_share":
            ax.axhline(exp["converge_share"], color="#8a8985", linewidth=1, linestyle="--")
        ax.set_title(title, fontsize=11, color="#1f1f1e", loc="left")
        ax.set_xlabel("라운드 (추천 요청 수)", fontsize=9, color="#5f5e5a")
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", color="#e6e5e0", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#c3c2b7")
        ax.tick_params(colors="#5f5e5a", labelsize=8)
        ax.set_xlim(0, sc["rounds"] * (1.22 if metric == "cum_regret" else 1.0))
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"MAB 비교 - {name} (arm {len(sc['true_ctr'])}개, 최고 arm {sc['best_arm']} "
                 f"{sc['oracle_ctr']:.2%}, seed {exp['n_seeds']}개 평균)", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    exp = dict(load_config("mab_experiment"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=exp["n_seeds"], help="반복 실험 수")
    parser.add_argument("--scenario", choices=list(exp["scenarios"]), help="하나만 실행 (기본: 전부)")
    args = parser.parse_args()
    exp["n_seeds"] = args.seeds
    mab = MabConfig.from_recommend_config()

    out_dir = artifact_dir() / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "measured_at": datetime.now().isoformat(timespec="seconds"), "n_seeds": exp["n_seeds"],
        "mab": {"arm_field": mab.arm_field, "epsilon": mab.epsilon, "ctr_prior": list(mab.ctr_prior),
                "ucb_c": mab.ucb_c, "ts_prior": list(mab.ts_prior)},
        "experiment": {k: exp[k] for k in ("seed", "converge_share")},
        "scenarios": {},
    }
    for name, sc in exp["scenarios"].items():
        if args.scenario and name != args.scenario:
            continue
        true_ctr = (sc["true_ctr"] if "true_ctr" in sc
                    else log_ctr(sc["split"], sc["source"], sc["min_shown"], mab.arm_field))
        res = run_scenario(name, {str(k): float(v) for k, v in true_ctr.items()}, sc["rounds"],
                           sc["converge_window"], mab, exp, exp["n_seeds"])
        result["scenarios"][name] = res
        png = out_dir / f"mab_regret_{name}.png"
        plot(name, res, exp, png)

        print(f"\n### {name} - 라운드 {res['rounds']}, 최고 arm {res['best_arm']} ({res['oracle_ctr']:.2%})")
        print("| 알고리즘 | 누적 Regret (±95%) | 클릭률 | 수렴 seed 비율 | 수렴 라운드 (중앙값) | 최고 arm 찾음 |")
        print("|---|---|---|---|---|---|")
        for r in res["algorithms"].values():
            cr = r["converge_round_median"]
            print(f"| {r['label']} | {r['cum_regret']['mean']:.1f} ± {r['cum_regret']['ci95']:.1f} | "
                  f"{r['ctr']['mean']:.2%} | {r['converged_ratio']:.0%} | "
                  f"{'-' if cr is None else f'{cr:,.0f}'} | {r['found_best_ratio']:.0%} |")
        print(f"[mab_regret] 그래프 → {png}")

    out = out_dir / "mab_regret.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[mab_regret] 저장 → {out}")


if __name__ == "__main__":
    main()

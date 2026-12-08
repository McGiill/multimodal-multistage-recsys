# 보너스 과제 4번: Thompson Sampling MAB 리포트

Stage 3 Re-ranking의 탐색 칸(MAB)에 Thompson Sampling을 추가하고, Epsilon-Greedy·UCB1·무작위와 수렴 속도와 Regret을 비교했다.

## 1. 구현

| 항목 | 내용 |
| --- | --- |
| 위치 | `src/recommendation/reranking/mab.py` → `ThompsonExplorer` |
| arm | `category_l2` (서빙 탐색 칸과 같음) |
| 보상 | 탐색 칸에 진열된 상품의 클릭 여부 (0/1) |
| 추정 | arm마다 `Beta(1 + 클릭, 1 + 노출 − 클릭)`에서 표본 1개를 뽑아 큰 순서로 arm 순위 |
| 사전값 | `ts_prior: [1, 1]` = 클릭률을 전혀 모르는 상태 (0~100% 균등). 평균이 Epsilon-Greedy 보정 클릭률 `ctr_prior: [1, 2]`와 같아, 두 알고리즘의 차이는 "평균으로 고르기 vs 분포에서 뽑기"뿐이다 |
| 전환 | `configs/recommend.yaml` → `reranking.mab.algorithm: thompson`. Reranker·서빙·A/B 시뮬레이터 코드는 그대로 |

Epsilon-Greedy는 탐색 비율(ε=10%)을 따로 정해 무작위로 시험한다. Thompson은 노출이 적은 arm일수록 분포가 넓어 가끔 높게 뽑히므로, 탐색이 불확실성 안에 녹아 있어 별도 탐색 비율이 없다.

## 2. 실험 설정

스크립트 `src/evaluation/mab_regret.py`, 설정 `configs/mab_experiment.yaml`.

- **환경**: Bernoulli bandit. 1라운드 = 추천 요청 1건. 서빙 설정과 같이 탐색 칸은 1개(`exploration_slots: 1`)이고, 선택기가 1순위로 고른 arm을 진열한다. 참 클릭률로 클릭 여부를 뽑아 `record_feedback`으로 기록한다. 선택·기록 코드는 서빙과 같은 `pick` / `record_feedback`를 그대로 쓴다.
- **공정성**: 같은 seed에서는 알고리즘끼리 라운드별 난수를 공유한다 (클릭 = 난수 < 클릭률).
- **반복**: seed 42~141, 100회 평균. 오차는 95% 신뢰구간 (1.96 × 표준편차 / √100).
- **하이퍼파라미터**: `recommend.yaml`의 `reranking.mab` 값을 그대로 쓴다. ε = 0.1, `ctr_prior` = [1, 2], `ucb_c` = 2.0, `ts_prior` = [1, 1]. "ε-Greedy (보정 없음)"은 `ctr_prior` = [0, 1](클릭률을 거의 그대로 씀)이다.

### 시나리오

| 시나리오 | arm 참 클릭률 | 라운드 | 수렴 판정 창 |
| --- | --- | --- | --- |
| log (주 실험) | 노출 로그로 추정한 실제 클릭률, arm 10개 | 50,000 | 500 |
| synthetic (보조) | 합성 arm 2개, 15% vs 3% | 1,000 | 100 |

log 시나리오는 `data/splits/train_impressions.parquet` 중 `source == "home"`(추천 화면에 가장 가까운 홈 노출)에서 arm별 `클릭된 상품 수 / 노출된 상품 수`를 계산했다. 노출이 1,000건 미만인 arm(Bags 314건, Cosmetic 80건, Items 63건)은 추정이 불안정해 제외했다.

| arm (`category_l2`) | 노출 수 | 클릭률 |
| --- | ---: | ---: |
| Garment Upper body | 1,423,347 | **4.78%** |
| Garment Lower body | 733,008 | 4.30% |
| Shoes | 45,616 | 4.16% |
| Garment Full body | 361,554 | 3.90% |
| Unknown | 29,129 | 3.89% |
| Accessories | 88,664 | 3.60% |
| Socks & Tights | 60,398 | 3.31% |
| Underwear | 309,289 | 2.85% |
| Nightwear | 32,748 | 2.53% |
| Swimwear | 495,790 | 2.35% |

상위 3개 arm의 차이가 0.6%p 이내라서 구분하기 어려운 문제다.

### 지표

- **누적 Regret** = Σ (최고 arm 클릭률 − 고른 arm 클릭률). 매번 최고 arm만 골랐을 때보다 놓친 기대 클릭 수다. 낮을수록 좋다.
- **수렴 라운드** = 최근 (수렴 판정 창) 라운드의 최고 arm 선택 비율이 처음 80% 이상이 된 라운드. 수렴한 seed만으로 중앙값을 낸다.
- **수렴 seed 비율** = 끝까지 한 번이라도 수렴한 seed 비율.
- **최고 arm 찾음** = 마지막 (수렴 판정 창) 라운드에서 가장 많이 고른 arm이 최고 arm인 seed 비율.
- **클릭률** = 전체 클릭 / 라운드.

## 3. 결과

### log (주 실험, 50,000라운드)

| 알고리즘 | 누적 Regret (±95%) | 클릭률 | 수렴 seed 비율 | 수렴 라운드 (중앙값) | 최고 arm 찾음 |
| --- | --- | ---: | ---: | ---: | ---: |
| Random | 604.4 ± 0.3 | 3.56% | 0% | - | 8% |
| ε-Greedy (보정 없음) | 191.5 ± 24.2 | 4.39% | 81% | 3,408 | 74% |
| ε-Greedy (보정) | **178.4 ± 21.5** | 4.42% | 78% | 3,258 | 72% |
| UCB1 (c = 2.0) | 544.5 ± 1.2 | 3.68% | 0% | - | 32% |
| **Thompson** | 189.4 ± 10.8 | 4.39% | **88%** | 23,308 | **100%** |

라운드별 비교 (ε-Greedy 보정 vs Thompson):

| 라운드 | ε-Greedy Regret | Thompson Regret | 차이 | 최고 arm 선택 비율 (ε / Thompson) |
| ---: | ---: | ---: | ---: | --- |
| 10,000 | 54.5 | 74.1 | 19.5 | 47% / 40% |
| 30,000 | 123.9 | 150.0 | 26.1 | 61% / 67% |
| 40,000 | 152.8 | 172.6 | 19.7 | 63% / 75% |
| 50,000 | 178.4 | 189.4 | 11.1 | 66% / 80% |

![log 시나리오](../artifacts/metrics/mab_regret_log.png)

### synthetic (보조 실험, 1,000라운드)

| 알고리즘 | 누적 Regret (±95%) | 클릭률 | 수렴 seed 비율 | 수렴 라운드 (중앙값) | 최고 arm 찾음 |
| --- | --- | ---: | ---: | ---: | ---: |
| Random | 60.1 ± 0.4 | 9.07% | 0% | - | 46% |
| ε-Greedy (보정 없음) | 17.8 ± 3.2 | 13.29% | 99% | 139 | 100% |
| ε-Greedy (보정) | 7.9 ± 0.8 | 14.26% | 100% | 100 | 100% |
| UCB1 (c = 2.0) | 32.9 ± 0.5 | 11.80% | 100% | 508 | 100% |
| **Thompson** | **5.9 ± 0.4** | **14.43%** | 100% | 104 | 100% |

![synthetic 시나리오](../artifacts/metrics/mab_regret_synthetic.png)

## 4. 해석

1. **arm 차이가 크면 Thompson이 처음부터 가장 좋다** (synthetic). 누적 Regret 5.9로 ε-Greedy 보정(7.9)보다 25% 낮다. 수렴 속도는 비슷하고(약 100라운드), 수렴 후에는 ε-Greedy가 끝까지 10%를 무작위로 고르는 비용이 차이를 만든다.
2. **arm 차이가 작으면 초반에는 ε-Greedy, 장기로는 Thompson이 유리하다** (log).
   - ε-Greedy는 3,000라운드 안팎에서 빨리 정착하지만, 28%의 seed에서 마지막까지 최고 arm이 아닌 arm을 가장 많이 골랐다. 상위 arm끼리 클릭률 차이가 0.5~0.6%p뿐이라, 다른 상위 arm에 정착해도 초반 Regret은 낮다.
   - Thompson은 비슷한 arm들을 "아직 확신이 없다"며 계속 시험하므로 수렴이 느리다(중앙값 23,308라운드). 대신 100개 seed 모두에서 최고 arm을 찾았다.
   - 마지막 10,000라운드 동안 Regret 증가는 ε-Greedy 25.5, Thompson 16.9다. Thompson은 이미 손해가 덜 쌓이는 단계에 들어섰고, 50,000라운드에서 ε-Greedy와의 차이는 11.1까지 줄었다. 신뢰구간이 겹쳐(178.4 ± 21.5 vs 189.4 ± 10.8) 50,000라운드 시점의 Regret 차이는 유의하지 않다. 역전 시점(추세상 약 6만 라운드 전후)은 실행해 확인하지 않은 추정이다.
   - Thompson의 Regret 신뢰구간이 ε-Greedy의 절반 수준이다. 무작위 운에 덜 흔들린다.
3. **보정(사전값)은 ε-Greedy에 중요하다.** 보정 없이 클릭률을 그대로 쓰면 초반에 우연히 클릭 0번인 좋은 arm이 0%로 굳어 밀려난다. synthetic에서 Regret 17.8 → 7.9로 줄었다.
4. **UCB1은 c = 2.0에서 거의 무작위처럼 동작했다.** 가산점 `c·√(ln N / n)`이 클릭률(약 4%)보다 훨씬 커서 클릭률 차이가 순위에 거의 반영되지 않는다. c를 클릭률 규모에 맞게 조정하지 않았으므로, 이 결과는 UCB 자체의 한계가 아니라 설정값의 문제로 봐야 한다.

### 서빙 기본값

`recommend.yaml`의 `algorithm`은 `epsilon_greedy`로 유지했다. 실제 서비스처럼 arm 클릭률이 비슷하고 요청 수가 수만 건 이하인 구간에서는 ε-Greedy 보정의 누적 Regret이 더 낮았기 때문이다. 트래픽이 충분히 쌓이는 환경에서는 최고 arm을 확실히 찾고 손해 증가 속도가 느린 Thompson이 유리하며, 설정 한 줄로 바꿀 수 있다.

## 5. 재현

```bash
python -m src.evaluation.mab_regret              # configs/mab_experiment.yaml 전체 (약 25분)
python -m src.evaluation.mab_regret --seeds 10   # 빠른 확인
pytest tests/test_reranking.py                   # Thompson 포함 MAB 단위 테스트
```

- 결과: `artifacts/metrics/mab_regret.json`(지표와 곡선), `mab_regret_log.png`, `mab_regret_synthetic.png`
- 측정: 2026-12-04, AMD Ryzen 7 7800X3D (8코어), RAM 64GB, CPU only, Windows 11, Python 3.13.9 (numpy 2.3.5, pandas 2.3.3, matplotlib 3.10.6)

## 6. 한계

- 오프라인 시뮬레이션이다. 참 클릭률이 시간에 따라 변하지 않고, 사용자·상품별 차이 없이 arm 단위 평균만 쓴다.
- log 클릭률은 홈 노출 전체의 상품 클릭 비율이다. 진열 위치에 따른 클릭률 차이(위치 편향)는 보정하지 않았다.
- 실제 A/B 시뮬레이터(`src/abtest/simulate.py`)에서는 비교하지 않았다. 시뮬레이터는 arm의 참 클릭률을 알 수 없어 Regret을 계산할 수 없기 때문이다.

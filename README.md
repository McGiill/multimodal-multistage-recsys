# Multimodal Search & Multi-Stage Recommender

CLIP 기반 **멀티모달 검색**과 Two-Tower → DeepFM → Re-ranking(MAB) **Multi-Stage 추천**,
세션 기반 실시간 추천, A/B 테스트, Continuous Training까지 포함한 End-to-End 이커머스 시스템.

## 아키텍처

```mermaid
flowchart LR
    SIM[Simulator<br/>상품 5만 · 유저 1만 · 로그 100만] --> DATA[(data/)]
    DATA --> TRAIN[Offline Training<br/>CLIP · Two-Tower · DeepFM · GRU]
    TRAIN --> ART[(artifacts/<br/>models · FAISS)]
    SIM -- 실시간 이벤트 --> API
    subgraph Serving
      API[FastAPI :8000] <--> REDIS[(Redis<br/>Feature Store)]
      API --> S[/api/search<br/>CLIP → FAISS/]
      API --> R[/api/recommend<br/>Candidate → Ranking → Re-ranking+MAB/]
    end
    ART --> API
    DASH[Streamlit :8501] --> API
    CT[CT Monitor] --> TRAIN
```

## 빠른 시작

전체 서비스는 Docker로 실행합니다. 데이터(`data/`)와 모델·인덱스(`artifacts/`)는 Git에 없으므로 팀 공유본을 받아 넣거나 아래 `tools`로 만듭니다.

```bash
docker compose up --build   # redis, api(:8000), dashboard(:8501), simulator
docker compose down         # 종료
```

| 서비스 | 주소 |
|---|---|
| API docs | http://localhost:8000/docs |
| Dashboard | http://localhost:8501 |

포트가 겹치면 `API_HOST_PORT`, `DASHBOARD_HOST_PORT`, `REDIS_HOST_PORT`로 바꿉니다.

학습·평가·테스트도 같은 환경에서 실행합니다 (`tools` 서비스, `up`에는 포함되지 않음).

```bash
make docker-train                                   # 추천 모델 학습 → artifacts/models
make docker-eval                                    # 오프라인 평가
make docker-test                                    # 전체 테스트
docker compose run --rm tools make data             # 시뮬레이터 데이터 생성
docker compose run --rm tools make split            # 시간 기준 분할
docker compose run --rm tools make index            # 검색 인덱스 구축
```

라이브러리 버전은 `requirements/constraints.txt`로 고정되어 있습니다.

## API

- `POST /api/search` — `query_text`, `image`, `top_k` → `search_type`, `results[]`, `latency_ms`, `total_count`
- `GET /api/recommend?user_id=U1234&top_n=10` → `user_id`, `recommendations[]`, `pipeline_latency`, `session_context`
- `POST /api/events` — 클릭 이벤트 수신 (Redis 실시간 피처 갱신)
- `GET /api/products/{product_id}` — 상품 이름, 소분류, 색, 가격 (`/image`는 상품 사진)

응답 스키마: [`src/common/schemas.py`](src/common/schemas.py)

## 디렉토리 구조

```
configs/        설정 (하이퍼파라미터, 경로, 페르소나, 전략) — 코드 하드코딩 금지
data/           시뮬레이터 생성 데이터 (git 제외, make data 로 재생성)
artifacts/      모델 · FAISS 인덱스 (버전별, git 제외)
src/
  common/         공통 스키마 · 설정 로더 · 시드 · FAISS 유틸
  simulator/      고객 행동 시뮬레이터
  search/         CLIP 멀티모달 검색 + BM25 베이스라인
  recommendation/ candidate(Two-Tower) · ranking(DeepFM) · session(GRU) · reranking(MAB) · strategies
  serving/        FastAPI · Redis Feature Store
  evaluation/     metrics.py · 데이터 분할 · 평가 · latency 벤치마크
  abtest/         A/B 시뮬레이션 · 통계 검정
  ct/             모니터링 · 재학습 트리거 · 모델 레지스트리
dashboard/      Streamlit
docker/         Dockerfile (api / dashboard / simulator)
docs/           실험 리포트 · 아키텍처 · 팀 역할
```

## 목표 지표

| 영역 | 지표 | 목표 | 결과 |
|---|---|---|---|
| 검색 | MRR / NDCG@10 | ≥ 0.55 / ≥ 0.50 | 0.859 / 0.696 |
| Candidate | Recall@300 | ≥ 0.30 | 0.304 (오답 1:32로 학습, 명세 조건 1:4는 0.298) |
| Ranking | AUC | ≥ 0.70 | 0.779 |
| 추천 | HitRate@50 / NDCG@50 / Coverage | ≥ 0.20 / ≥ 0.08 / ≥ 0.20 | 0.5245 / 0.0804 / 0.210 |
| Latency (p95) | 검색 · 추천 / 후보 / 피처 | < 200ms / < 100ms / < 10ms | 141 · 75ms / 20ms / 0.3ms |

## Continuous Training

새 행동 로그가 1만 건 쌓이면 모델을 다시 학습하고, 검증을 통과하면 레지스트리에 등록합니다. 감시에서 성능 저하(HitRate@50 0.20 미만 또는 CTR 2% 미만)가 나오면 새 로그 1,000건부터 다시 학습합니다. 서빙 모델은 자동으로 바뀌지 않고 사람이 명령으로 바꿉니다. 구조: [docs/architecture.md](docs/architecture.md#8-continuous-training)

```bash
docker compose --profile ct up --build                                       # 지표 감시 + 재학습
docker compose run --rm tools python -m src.ct.registry list                 # 등록된 모델 보기
docker compose run --rm tools python -m src.ct.registry activate <version>   # 서빙 모델 교체
MODEL_VERSION=stage12-neg32-v20261124-refit docker compose up -d api         # 기존 모델로 되돌리기
```

2026-12-08에 시뮬레이션 고객 781명의 4주 치 로그 1만 건으로 전체 과정을 한 번 실행했습니다 (서빙 모델·데모 로그와 분리된 폴더).

| 단계 | 결과 |
|---|---|
| 트리거 | 5,000건에서는 대기, 10,000건에서 재학습 시작 |
| 재학습 | Two-Tower · DeepFM · 세션 모델, 약 1시간 25분 (CPU 4코어). GBDT는 서빙 모델에서 복사 |
| 검증 | Recall@300 0.891 (기준 0.30), AUC 0.845 (기준 0.70) → 통과, 등록 |
| 교체 | API를 다시 켜지 않아도 새 모델로 응답 (첫 요청만 약 4초), 기존 모델로 되돌리기 확인 |
| 감시 | CTR 8.8% (기준 2%), HitRate@50 0.5245 (기준 0.20) 정상. 마지막 평가가 7일을 넘었다는 알림 1건 |

- 이 검증값은 위 목표 지표와 비교할 수 없습니다. 새 로그의 클릭은 모두 우리 모델이 보여준 상품에서 나와 Recall이 높게 나오고, 같은 로그로 재면 기존 모델도 0.891입니다. AUC는 구매 13건으로 계산해 오차가 큽니다 (기존 모델 0.827). 그래서 서빙 모델은 바꾸지 않았습니다.
- 검증·테스트 기간마다 구매를 24시간 넘게 지켜봐야 해서, 실시간 로그는 약 10일 치가 쌓여야 재학습합니다. 그 전에는 `deferred`로 미룹니다.

2026-12-09에는 같은 폴더에 로그 4,501건을 더해 성능 저하 경로를 확인했습니다. 실제 기준으로 감시하면 저하가 없어(CTR 8.8%) 새 로그 1만 건을 기다렸습니다. CTR 기준을 시험용으로 10%로 올려 저하를 만들자 기준이 1,000건으로 낮아져 바로 재학습을 시작했고, 학습용 스냅샷까지 만든 것을 확인했습니다 (`--prepare-only`). 학습 단계는 위 실행과 같아 다시 돌리지 않았습니다.

## 보너스 과제

| 과제 | 결과 | 리포트 |
|---|---|---|
| 1. Query Understanding | 검색어에서 가격·색·종류 조건을 뽑아 후보를 거릅니다 (사전 규칙, 요청 시 LLM) | [report_search.md](docs/report_search.md) |
| 3. 모델 경량화 (ONNX) | 추천 API p95 89.5 → 54.7ms (−39%), 추천 결과 동일 | [report_onnx.md](docs/report_onnx.md) |
| 4. Thompson Sampling MAB | ε-Greedy·UCB1·무작위와 누적 Regret·수렴 속도 비교 | [report_mab_thompson.md](docs/report_mab_thompson.md) |

## 재현성

- `random_seed = 42` (시뮬레이터 · 분할 · 학습)
- 분할: train / valid / test = 8 / 1 / 1 (시간 기반)
- 상세: [docs/](docs/)

## 팀

[docs/team.md](docs/team.md)

## 브랜치 전략

- `main` (보호) ← `dev` ← `feat/<영역>-<내용>` (예: `feat/search-clip`, `feat/rec-two-tower`)
- PR 머지, 리뷰어는 `.github/CODEOWNERS` 로 자동 지정
- `src/common/schemas.py` 변경은 팀 전원 리뷰

## 옷장·콜드스타트

최신 60상품 데모 코드는 `src/closet/`에 있습니다. [실행 및 변경 안내](docs/closet/README.md).
시연 데이터는 팀 내부에서 별도로 공유합니다. [선택·저장 코디를 기존 상품 추천에 연결하는 방법](docs/closet/RECOMMENDATION_CONNECTION.md)도 포함되어 있습니다. 조회·구매 이력을 생성하지 않는 별도 취향 신호이며 실제 추천 실행에는 팀 학습 모델이 필요합니다.

```bash
python -m pip install -r requirements/closet.txt
python -m src.closet.run --data-root "../closet-demo-data-60"
```

# Multimodal Search & Multi-Stage Recommender

> **2026-10-26 Stage 1/2 연결:** 팀 공유 데이터 v20261022로 Two-Tower → FAISS → DeepFM CVR 학습·추천 API 검증을 완료했습니다. [실행 방법 및 구현 설명](docs/stage12_integration.md) · [실측 결과](docs/stage12_team_result.md) · [구현 검토 보고서 PDF](docs/Stage12_CVR_구현검토보고서.pdf). 공유 데이터를 받은 경우 아래 전체 데이터 생성 절차 대신 안내 문서의 `run_stage12.ps1 -Action demo`를 사용하세요. 아래 전체 아키텍처에는 아직 구현되지 않은 서비스 기능도 포함되어 있습니다.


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

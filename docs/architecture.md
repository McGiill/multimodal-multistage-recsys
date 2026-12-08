# 아키텍처

README 다이어그램의 상세 버전이다. 학습은 오프라인에서 끝내고, 서빙은 저장된 모델 묶음을 읽기만 한다.

## 1. 전체 구조

```mermaid
flowchart TB
    subgraph OFF[오프라인 학습]
      SIM[시뮬레이터<br/>고객 1만 명 · 90일 로그] --> SPLIT[시간 기준 분할<br/>8 / 1 / 1]
      SPLIT --> TT[Two-Tower]
      TT --> FM[DeepFM]
      FM --> GB[최종 순위 모델 GBDT]
      SPLIT --> GRU[세션 인코더 GRU]
      CAT["상품 5만 개<br/>이미지 · 텍스트"] --> CLIP[FashionCLIP 임베딩<br/>FAISS 인덱스]
    end
    GB --> ART[(artifacts/<br/>모델 묶음 · 검색 인덱스)]
    GRU --> ART
    CLIP --> ART
    subgraph ON[온라인 서빙]
      WEB["쇼핑몰 화면"] <--> API["FastAPI :8000"]
      API <--> REDIS[(Redis<br/>최근 조회 · 세션 클릭)]
      API --> LOG[(SQLite 이벤트 로그<br/>추천 · 노출 · 행동)]
    end
    ART --> API
    LOG --> CT["CT<br/>감시 · 재학습 · 버전 관리"]
    CT --> ART
    ART --> DASH["Streamlit 대시보드 :8501"]
```

## 2. 서비스

| 서비스 | 역할 | 실행 |
|---|---|---|
| `api` | 검색·추천·이벤트 API, 쇼핑몰 화면. CPU 4코어·메모리 16GB로 제한 (명세 최소 사양) | `docker compose up` |
| `redis` | 실시간 피처 저장소 (최대 1GB, `allkeys-lru`) | `docker compose up` |
| `dashboard` | 저장된 평가 결과를 보여주는 Streamlit 화면 | `docker compose up` |
| `simulator` | 가상 고객 트래픽. 추천을 받아 보고 초당 약 20건의 행동을 보낸다 | `docker compose up` |
| `monitor`, `retrainer` | CT: 지표 감시, 재학습 | `docker compose --profile ct up` |
| `tools` | 데이터 생성, 학습, 평가, 테스트 | `docker compose run --rm tools …` |

옷장·코디 기능(`src/closet`, 포트 8767)은 별도 서버다. 추천 API는 `CLOSET_PREFERENCE_URL`로 고객이 고른 코디 취향을 읽는다. 이 취향은 조회·구매 기록에 섞지 않고 순위에만 제한된 비중(최대 0.2)으로 반영한다.

## 3. 오프라인 학습

`bash scripts/train_two_window.sh` 한 번으로 아래 순서를 실행한다.

| 순서 | 단계 | 학습 자료 | 결과 |
|---|---|---|---|
| 1 | Two-Tower | train 기간 조회. 정답 1개당 무작위 오답 32개 | `two_tower.pt`, `item_vectors.npy` |
| 2 | FAISS 인덱스 | 상품 벡터 5만 개 | `items.faiss` |
| 3 | DeepFM | 노출 목록. 구매한 상품 1, 안 눌렀거나 누르고 안 산 상품 0 | `ranking_ctcvr.pt` |
| 4 | 세션 인코더 (GRU) | 한 방문 안의 조회 순서 | `session_encoder_v20261119.pt` |
| 5 | 창 A 전 묶음 | train 마지막 9일(창 A)을 뺀 기록으로 1~3을 한 번 더 | 6번의 특징 계산용 |
| 6 | 최종 순위 모델 (GBDT) | 창 A 고객 7,873명 + valid 고객 8,049명의 조회·장바구니·구매 | `final_ranker.pkl` |
| 7 | 서빙 묶음 | train + valid 앞 7일로 1~3을 다시 학습하고 6번 모델을 복사 | `<version>-refit/` |

- **정답을 미리 보지 않게 한다.** 5번이 있는 이유다. 창 A를 이미 학습한 모델의 점수로 창 A 고객의 특징을 만들면 정답이 새어 들어간다.
- 학습과 설정 선택은 train·valid로만 하고, test는 최종 평가에만 쓴다.
- 모델 묶음은 버전별 폴더(`artifacts/models/<version>/`)에 설정(`config.json`)과 함께 저장한다. 이미 있는 묶음은 덮어쓰지 않는다.

## 4. 온라인 추천: 요청 한 건의 흐름

```mermaid
sequenceDiagram
    participant W as 화면
    participant A as 추천 API
    participant R as Redis
    participant L as 이벤트 로그
    W->>A: GET /api/recommend (user_id, session_id)
    A->>R: 최근 조회 · 이번 방문 클릭
    A->>A: Stage 1 → Stage 2 → Stage 3
    A->>L: 추천 목록 등록
    A-->>W: 추천 상품, 단계별 처리 시간
    W->>A: POST /api/impressions (실제로 보인 목록)
    W->>A: POST /api/events (조회 · 장바구니 · 구매)
    A->>L: 노출 · 행동 저장
    A->>R: 최근 조회 · 세션 클릭 갱신
```

| 단계 | 하는 일 |
|---|---|
| Stage 1 후보 | User Tower 벡터(저장된 이력 + 최근 조회)로 FAISS 내적 검색. 점수에 최근 7일 인기와 관심 카테고리 비율을 더한다. 명세의 Recall@300은 앞 300개로 재고, 최종 순위에는 상위 1,000개를 넘긴다 |
| 후보 보강 | 관심 카테고리의 인기·신상품·저가 상품, 이번 방문 관심 상품 50개 |
| Stage 2 순위 | DeepFM 점수를 포함한 특징 48개 → GBDT 최종 점수. 이번 방문 클릭이 있으면 세션 점수를 20% 섞는다 |
| Stage 3 규칙 | 같은 디자인은 1개만, 같은 소분류 연속 3개 금지, 신상품 1칸, MAB 탐색 1칸(ε-greedy), 목록 끝 6%는 다른 고객에게 덜 나온 상품 |
| cold-start | 이력이 5개 미만이면 인기 상품과 트렌딩 상품을 번갈아 보여준다 |

추천을 계산했다고 노출로 세지 않는다. 화면이 실제로 보여준 목록만 `/api/impressions`로 확정하고, MAB 통계와 CTR도 이 기록으로 계산한다.

## 5. 검색

1. 검색어와 사진을 FashionCLIP으로 인코딩한다.
2. FAISS(HNSW)에서 후보 200개를 가져온다. 텍스트 검색은 BM25 상위 200개도 더한다.
3. 저장된 임베딩으로 후보를 다시 채점한다.
   - 텍스트: CLIP 0.6 + BM25 0.4
   - 사진: 이미지 유사도 + 사진에서 추정한 색·소분류 가점
   - 사진 + 텍스트: 텍스트 경로 0.7 + 이미지 경로 0.3
4. `black knit under $50` 같은 검색어는 색·종류·가격 조건을 뽑아 후보를 먼저 거른다. 기본은 사전 규칙이고, 요청할 때만 LLM(Qwen3-0.6B LoRA)을 쓴다.

## 6. Redis 피처 구조

| 키 | 형식 | 내용 | 만료 |
|---|---|---|---|
| `recent_views:{user_id}` | list | 최근 조회 상품 20개 (오래된 것 → 최근) | 없음 |
| `session_clicks:{session_id}` | list | 이번 방문에서 조회한 상품 | 마지막 조회 후 30분 |
| `feature_events:{session_id}` | set | 이미 반영한 `event_id` (중복 반영 방지) | 마지막 조회 후 30분 |

세 키는 Lua 스크립트 하나로 함께 갱신한다. 같은 이벤트를 다시 보내도 한 번만 반영된다.

## 7. 이벤트 로그

Redis는 빠른 조회용이고, 원본 기록은 SQLite(`artifacts/runtime/events.sqlite3`)에 남긴다. CTR 감시, MAB 통계, 재학습이 모두 이 기록을 쓴다.

| 테이블 | 내용 |
|---|---|
| `recommendations` | API가 돌려준 추천 목록과 모델 버전 |
| `impressions` | 화면에 실제로 보인 목록 |
| `events` | 조회·검색·장바구니·구매 |
| `bandit_stats`, `exploration_clicks` | MAB 탐색 칸의 노출·클릭 |

## 8. Continuous Training

```mermaid
flowchart LR
    LOG[(이벤트 로그)] --> MON[monitor<br/>1시간마다]
    EVAL[최근 평가 결과] --> MON
    MON -- "HitRate 0.20 미만<br/>CTR 0.02 미만" --> ALERT[알림 기록]
    LOG -- 새 로그 1만 건 --> TRN[retrainer<br/>스냅샷 분할 · 재학습]
    ALERT -- "성능 저하면<br/>새 로그 1,000건부터" --> TRN
    TRN --> VAL{"검증<br/>Recall 0.30 이상<br/>AUC 0.70 이상"}
    VAL -- 통과 --> REG[(모델 레지스트리)]
    VAL -- 미달 --> REJ[rejected로 기록]
    REG -- 사람이 activate --> API[추천 API]
```

- 새 로그가 1만 건 쌓이면 재학습한다. monitor가 성능 저하(HitRate@50 0.20 미만 또는 CTR 0.02 미만)를 기록했으면 1,000건부터 재학습한다. retrainer는 monitor가 남긴 마지막 결과(`artifacts/ct/monitor_latest.json`)를 읽고, 2시간보다 오래된 결과는 쓰지 않는다. 측정이 안 된 것(평가가 오래됨, 값 없음)은 성능 저하로 보지 않는다.
- 재학습은 기존 데이터에 새 로그를 더하고, 새 방문을 시간순 80/10/10으로 나눠 학습·검증한다. 검증·테스트 기간마다 구매를 24시간 넘게 지켜볼 수 있어야 하고, 그 전에는 `deferred`로 미룬다. 성능 저하로 기준이 낮아져도 이 조건은 같다.
- Two-Tower, DeepFM, 세션 인코더를 다시 학습한다. 최종 순위 모델(GBDT)은 서빙 묶음을 만들 때처럼 기존 모델을 복사한다. 새 로그 1만 건만으로는 GBDT를 다시 학습할 고객 수가 부족하다.
- 검증을 통과해도 자동으로 바꾸지 않는다. `python -m src.ct.registry activate <version>`으로 사람이 바꾸고, 이전 버전은 남겨 되돌릴 수 있다.

## 9. A/B 실험

`python -m src.abtest.simulate`는 가상 고객 1만 명을 무작위로 반씩 나눠, 한쪽에는 인기 상품을, 다른 쪽에는 Multi-Stage 추천을 30일 동안 보여준다. 고객의 숨은 취향은 반응을 만드는 데만 쓰고 추천 모델에는 주지 않는다. Redis와 이벤트 로그는 건드리지 않는다. 결과는 [report_abtest.md](report_abtest.md)에 있다.

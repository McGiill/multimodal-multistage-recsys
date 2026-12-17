# 보너스 과제 3번: 모델 경량화 (ONNX) 리포트

추천에 쓰는 모델 4개를 ONNX로 바꿔 ONNX Runtime으로 서빙하고, PyTorch와 응답시간·결과를 비교했다. 추천 API p95는 89.5ms에서 54.7ms로 39% 줄었고, 상위 50개 추천 목록은 100건 모두 순서까지 같았다.

## 1. 구현

| 항목 | 내용 |
| --- | --- |
| 변환 대상 | User Tower(GRU), DeepFM(Stage 2), 세션 인코더(GRU), 최종 순위 모델(GBDT). FAISS 검색, 특징 계산, Stage 3 규칙은 그대로다 |
| 변환 | `src/recommendation/onnx/export.py`. PyTorch 모델은 `torch.onnx.export`(opset 17), GBDT는 skl2onnx로 바꾼다. 요청 수와 이력 길이가 달라도 되게 내보낸다 |
| 변환 검증 | 변환 직후 무작위 입력(배치 1~1,500, 이력 길이 1~50, 이력 없는 고객 포함)으로 원래 모델과 출력을 비교한다. 허용 오차 1e-5 |
| 버전 확인 | 원본 가중치와 ONNX 파일의 SHA-256을 `onnx/manifest.json`에 적는다. 모델을 다시 학습해 원본이 바뀌면 서빙이 ONNX 파일을 쓰지 않고 다시 변환하라는 오류를 낸다 |
| 서빙 | `REC_INFERENCE_BACKEND=onnx`이면 모델 객체를 같은 사용법의 ONNX Runtime 래퍼로 바꿔 끼운다 (`runtime.py`). 기본값은 PyTorch다 |
| ONNX 경로의 추가 최적화 | ① 같은 요청 안에서 입력이 같은 User Tower·세션 인코더 계산을 한 번만 한다 (`request_cache.py`). ② 남성·여성 상품 필터를 시작할 때 한 번 만든다. PyTorch 경로는 요청마다 만든다 (`audience.py`). ③ 세션 상품 벡터 등을 미리 저장해 서빙에서 학습 체크포인트를 읽지 않는다 (`serving_data.py`) |
| INT8 (실험) | User Tower·DeepFM·세션 인코더 가중치를 8비트로 줄인다 (동적 양자화, `quantize.py`). GBDT는 그대로 둔다. `REC_INFERENCE_BACKEND=onnx-int8`일 때만 쓴다 |

## 2. 실험 설정

- **모델**: 서빙 묶음 `stage12-neg32-v20261124-refit`
- **환경**: Apple M1 Max(10코어, 64GB)의 Docker. 컨테이너를 CPU 4코어·메모리 16GB(명세 최소 사양)로 제한했다. Linux aarch64, Python 3.12.16, PyTorch 2.14.1(CPU), ONNX Runtime 1.32.0, onnx 1.23.2, scikit-learn 1.7.2, skl2onnx 1.20.0. 추론 스레드 4개 (`configs/onnx.yaml`)
- **요청**: seed 42로 고른 고객 110명. 앞 10건은 warm-up이고 나머지 100건으로 잰다. 11번째 요청은 이력이 없는 새 고객이다. 상위 50개, 동시 요청 1개. 고객층 필터는 전체·남성·여성을 번갈아 쓴다. 요청 시각은 학습 기간 다음 날(2026-03-24)이다
- **측정 1, HTTP** (`benchmark_http.py`): 같은 컨테이너에서 실제 API 서버(uvicorn, worker 1개)를 띄우고 HTTP로 부른다. 추천 기록 저장까지 포함한다. 이번 방문 클릭은 없고, Redis 대신 메모리 피처 저장소를 쓴다. PyTorch를 먼저 잰 경우와 ONNX를 먼저 잰 경우를 모두 돌렸다
- **측정 2, 파이프라인** (`benchmark.py`): 서버 없이 추천 함수와 API 처리를 직접 부른다. 요청의 절반은 이번 방문 클릭 3개를 넣어 세션 인코더까지 쓴다. 단계별 시간을 같이 본다
- **결과 비교**: 같은 요청에서 나온 상위 50개 목록의 순서와 점수

README의 추천 API p95(75.4ms)는 PyTorch로, Redis를 붙이고 고객층 필터 없이 시험 고객 한 명에게 이번 방문 클릭 20개를 넣어 잰 값이다. 이 리포트와 조건이 달라 수치를 바로 비교할 수 없다.

## 3. 결과

### 3.1 추천 API 응답시간 (HTTP)

| 방식 | p50 | p95 | 최대 | p95 변화 |
| --- | ---: | ---: | ---: | ---: |
| PyTorch | 67.6ms | 89.5ms | 104.6ms | - |
| **ONNX** | **40.0ms** | **54.7ms** | 76.5ms | **−39%** |

ONNX를 먼저 잰 측정에서도 PyTorch 93.2ms → ONNX 57.6ms(−38%)로 같은 결과였다. 서버 안에서 잰 추천 처리 시간(p95)은 83.0ms → 48.5ms다.

### 3.2 어디서 빨라졌나 (HTTP)

| 방식 | p50 | p95 | 추천 결과 |
| --- | ---: | ---: | --- |
| PyTorch | 67.6ms | 89.5ms | 기준 |
| ONNX FP32, 추가 최적화 없음 | 52.3ms | 72.5ms | 100건 모두 같음 |
| ONNX FP32 + 추가 최적화 ①② (서빙 기본 ONNX 설정) | 39.7ms | 59.5ms | 100건 모두 같음 |
| ONNX INT8 + 추가 최적화 ①② (실험) | 31.3ms | 44.9ms | 순서까지 같은 목록 8%, 상품 겹침 97.4%, 점수 차이 최대 0.051 |

PyTorch 행은 3.1의 측정이고 나머지 세 행은 같은 조건의 다른 측정이다. 같은 기본 ONNX 설정이 두 측정에서 p95 54.7ms, 59.5ms로 나와, 측정마다 5ms 안팎의 차이가 있다.

### 3.3 단계별 시간 (파이프라인, 절반은 이번 방문 클릭 3개)

| p95 | PyTorch | ONNX |
| --- | ---: | ---: |
| 후보 생성 (Stage 1) | 62.6ms | 34.6ms |
| 순위 (Stage 2, DeepFM + 최종 순위 모델) | 72.6ms | 52.1ms |
| 재정렬 (Stage 3) | 6.3ms | 5.8ms |
| 추천 함수 전체 | 103.4ms | 71.5ms |
| API 처리 포함 | 103.5ms | 75.9ms |

단계별 p95를 더한 값은 전체 p95와 다르다 (요청마다 더한 시간의 p95). 100건 모두 상위 50개의 순서가 같았고, 점수 차이는 추천 함수에서 최대 0.0000008, API에서 최대 0.0004였다.

### 3.4 변환 오차와 파일 크기

| 모델 | 변환 오차 (최대 절대값) | PyTorch 원본 | ONNX FP32 | ONNX INT8 |
| --- | ---: | ---: | ---: | ---: |
| User Tower | 1.2e-7 | 15.8MB (`two_tower.pt`) | 15.8MB | 5.8MB |
| DeepFM | 1.5e-5 (logit) | 0.77MB | 0.77MB | 0.22MB |
| 세션 인코더 | 1.3e-7 | 14.2MB | 12.9MB | 3.3MB |
| 최종 순위 모델 (GBDT) | 4.7e-7 (확률) | 4.4MB (`final_ranker.pkl`) | 2.8MB | 2.8MB (FP32 유지) |
| 합계 | | 35.1MB | 32.3MB | 12.2MB |

## 4. 해석

1. **ONNX로 추천 API p95가 39% 줄었고, 추천 결과는 바뀌지 않았다.** 보너스 목표인 100ms 이내를 이번 방문 클릭이 섞인 측정에서도 만족한다 (3.3, API 처리 포함 75.9ms). 같은 측정에서 PyTorch는 103.5ms로 목표를 조금 넘는다.
2. **줄어든 시간의 절반쯤은 ONNX Runtime, 나머지는 중복 계산 제거와 필터 재사용이다.** 실행 엔진만 바꿔도 p95가 89.5 → 72.5ms(−19%)로 줄고, ①②를 더해 59.5ms가 된다. ①②는 지금 ONNX 경로에만 켜져 있어 PyTorch 경로에 넣어도 일부는 빨라진다. 그래서 3.1의 차이를 모두 ONNX 덕으로 볼 수는 없다.
3. **빨라진 곳은 모델을 바꾼 단계다.** 후보 생성(User Tower)과 순위(DeepFM·GBDT)가 줄었다. Stage 3은 그대로라 재정렬 시간은 같다.
4. **INT8은 더 빠르지만 추천 결과가 달라져 기본값으로 쓰지 않는다.** p95가 FP32보다 25% 짧고 파일은 3분의 1이다. 하지만 순서까지 같은 목록이 8%뿐이고 추천 품질(HitRate 등)을 다시 재지 않았으므로 실험 설정으로 남겼다.

## 5. 재현

모델 묶음과 ONNX 파일은 Git에 없다. 묶음을 받은 뒤 변환을 한 번 실행한다.

```bash
docker build -f docker/onnx.Dockerfile -t capstone-onnx:verify .
docker run --rm --cpus 4 --memory 16g \
  -v "$PWD/src:/app/src:ro" -v "$PWD/configs:/app/configs:ro" \
  -v "$PWD/data:/app/data:ro" -v "$PWD/artifacts:/app/artifacts" \
  capstone-onnx:verify sh -c '
    M=artifacts/models/stage12-neg32-v20261124-refit
    python -m src.recommendation.onnx.export --model-dir $M      # onnx/, onnx_serving/ 생성 + 변환 검증
    python -m src.recommendation.onnx.quantize --model-dir $M    # onnx_int8/ (실험)
    pip install httpx==0.28.1                                    # HTTP 측정에 필요 (이미지에 없음)
    python -m src.recommendation.onnx.benchmark_http --model-dir $M --output artifacts/onnx/http.json
    python -m src.recommendation.onnx.benchmark_http --model-dir $M --optimizations --output artifacts/onnx/optimizations.json
    python -m src.recommendation.onnx.benchmark --model-dir $M --output artifacts/onnx/pipeline.json'

docker compose -f docker-compose.yml -f docker-compose.onnx.yml up --build api   # ONNX로 API 실행
```

- 결과: `artifacts/metrics/onnx_http_20261209.json`(3.1), `onnx_http_reverse_20261209.json`(순서를 바꾼 측정), `onnx_optimizations_20261209.json`(3.2), `onnx_pipeline_20261209.json`(3.3), `onnx_export_manifest_20261209.json`·`onnx_int8_manifest_20261209.json`(3.4)
- 측정: 2026-12-09

## 6. 한계

- 컴퓨터 한 대에서 잰 값이다. 같은 설정으로 다시 재도 p95가 몇 ms씩 달라진다.
- HTTP 측정은 Redis 대신 메모리 피처 저장소를 쓰고 이번 방문 클릭이 없다. 클릭이 있는 경우는 서버 없이 잰 파이프라인 측정으로만 봤다.
- 학습은 그대로 PyTorch로 한다. 모델을 다시 학습하면 다시 변환해야 한다.
- INT8의 추천 품질(HitRate·NDCG) 변화는 재지 않았다.
- 지식 증류로 더 작은 순위 모델을 만드는 실험 코드(`distill*.py`)도 있지만 이 리포트에서는 다루지 않았다.

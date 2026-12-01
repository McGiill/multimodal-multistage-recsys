#!/usr/bin/env bash
# 서빙 모델과 같은 방식으로 추천 모델을 처음부터 학습한다 (최종 순위 모델 = 두 기간 학습).
#
# make train과 다른 곳은 5·6번뿐이다. make train은 최종 순위 모델을 valid 한 기간으로 학습하고 (final_rank.train),
# 이 스크립트는 창 A 전 묶음을 따로 만든 뒤 창 A + valid 두 기간으로 학습한다.
#
# 준비: data/processed · data/splits (make data, make split 또는 팀 공유본)
#       configs/recommend.yaml의 version이 아직 없는 묶음 이름일 것 (이미 있는 묶음은 덮어쓰지 않고 멈춘다)
# 실행: bash scripts/train_two_window.sh                                          (로컬)
#       docker compose run --rm --build tools bash scripts/train_two_window.sh    (Docker)
# Two-Tower를 세 번(선택용·창 A 전·서빙 묶음) 학습하므로 여러 시간이 걸린다.
set -euo pipefail

python -m src.recommendation.candidate.train          # 1. 선택용 묶음: Two-Tower (train 기간만)
python -m src.recommendation.candidate.build_index    # 2. FAISS 인덱스
python -m src.recommendation.ranking.train            # 3. DeepFM
python -m src.recommendation.session.train            # 4. 세션 인코더 (session.model_file을 다시 학습해 덮어쓴다. 이미 있으면 빼도 된다)
python -m src.recommendation.final_rank.pre_window    # 5. 창 A 전 묶음: 창 A 전 기록으로 Two-Tower → FAISS → DeepFM
python -m src.recommendation.final_rank.two_window    # 6. 최종 순위 모델 두 기간 학습 → 선택용 묶음에 저장
python -m src.recommendation.refit                    # 7. 서빙 묶음: train + valid 앞 7일로 재학습, 최종 순위 모델 복사

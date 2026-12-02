# Amazon Top-K 제출 및 검증 재현

## 제출본별 코드와 방법

| 제출 파일 | Kaggle 점수 | 모델과 방법 | 코드 |
|---|---:|---|---|
| `time_position_submission.csv` | 0.07403 | 기존 저장순서 재정렬기에 시간 특징 13개와 위치 특징 16개를 추가했다. 시간은 사용자의 활동 기간과 상품 리뷰 기간의 분위수, 겹침 길이, 기간 간 거리 등을 사용한다. 위치는 리뷰 파일에서 사용자의 첫 등장 순서를 기준으로 직전·직후 리뷰어까지의 거리 및 ±3·10·30·100·300·1,000명 범위 안의 리뷰어 수와 기대 대비 밀도를 사용한다. | [제출 생성](time_position_submission.py), [시간 특징](active_period_rerank.py), [위치 특징](time_position_rerank.py) |
| `submission_bigmodel_time_position.csv` | 0.07757 | 팀원의 `submission_v3_3_bigmodel.csv`와 `time_position_submission.csv`를 **70:30**으로 결합한다. 각 사용자에게 두 목록의 합집합을 만들고, 상품의 점수를 `0.7/(10+bigmodel 순위) + 0.3/(10+time_position 순위)`로 계산한다. 순위는 1부터 시작하고 목록에 없는 상품의 해당 항은 0이다. 이미 리뷰한 상품을 제외하고 상위 20개를 선택한다. | [CSV 혼합](blend_team_submissions.py) |
| `hybrid_latent_submission.csv` | 0.07476 | **TruncatedSVD 기반 후보 생성**을 사용했다. 상품별 사용자 상호작용 벡터와 상품명·카테고리 TF-IDF를 결합하고, TF-IDF 블록에 0.8을 곱했다. TF-IDF는 단어 1~2그램과 최소 문서 빈도 2를 사용한다. SVD는 192차원, 반복 5회, 시드 2026이다. 사용자 이력의 상품 벡터를 합한 뒤 L2 정규화하고, 기존 목록 밖에서 코사인 유사도 상위 50개를 추가한다. 기존 후보와 추가 후보를 HGB로 재정렬한다. | [SVD 및 후보 특징](hybrid_latent_retrieval.py), [제출 생성](hybrid_latent_submission.py) |
| `submission.csv` | 0.02292 | 전체 `train.csv`에서 상품별 고유 리뷰어 수를 센다. 리뷰어 수 내림차순, 동률은 상품 ID 오름차순으로 정렬한다. 사용자별로 이미 리뷰한 상품을 제외하고 20개를 선택한다. | [인기순 제출 생성](run.py) |

시간·위치 및 잠재벡터 모델의 기본 후보는 EASE, 아이템 협업 필터링, 제목 유사도, 그래프 기반 아이템 후보 및 저장순서 후보의 합집합이다. 두 모델의 HGB 설정은 반복 135회, 최대 리프 23개, 학습률 0.08, 리프 최소 표본 100개, L2 2다. 학습에는 시드 42 분할의 후보 정답과 무작위 오답 65만 개를 사용하고, 제출 후보와 시간·위치 특징은 전체 대회 학습 기록으로 다시 계산한다.

시간·위치 제출의 최종 점수는 HGB 순위 점수 75%와 기존 RRF 순위 점수 25%다. 잠재벡터 제출은 HGB 75%, 기존 RRF 12.5%, 잠재벡터 유사도 순위 12.5%를 합친다. 이 단계의 순위 점수는 `1/(20+순위)`다. 잠재벡터 전용 후보의 기존 RRF 항은 0이다. 잠재벡터 제출 생성에는 별도로 실험한 BPR이나 LightGCN이 들어가지 않는다. 팀원의 `bigmodel`은 혼합의 입력 CSV이며 생성 코드가 이 묶음에 제공되지 않았다.

## 실행

Python 3.12와 아래 패키지 버전을 사용했다. 이 디렉터리에서 실행한다.

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
```

대회에서 제공한 `train.csv`, `test.csv`, `sample_submission.csv`, `train_reviews.jsonl`, `item_meta.jsonl`을 `data/`에 둔다. 상품 메타데이터는 `item_meta.zip` 그대로도 읽을 수 있다. 다른 위치의 입력은 `--data`, `--meta`, `--reviews`로 지정한다. 원본 데이터 및 팀원의 예측 파일은 묶음에 포함하지 않았다. 혼합 실행 시 팀원의 `submission_v3_3_bigmodel.csv`를 별도로 준비한다.

```bash
python run.py popularity
python run.py time-position
python run.py hybrid-latent

python blend_team_submissions.py \
  data/submission_v3_3_bigmodel.csv outputs/time_position_submission.csv \
  data/sample_submission.csv data/train.csv outputs/submission_bigmodel_time_position.csv
```

결과는 기본적으로 `outputs/`에 생성된다. 시간·위치와 잠재벡터 생성기는 시드 42 분할과 중간 특징을 필요할 때 다시 계산하므로 기존 캐시가 필요 없다. 두 생성기와 순서 모델 검증은 전체 데이터에서 특징을 계산하므로 수 분 이상 걸릴 수 있다.

## 저장순서 재정렬 검증

```bash
python run.py split --seed 42
python run.py split --seed 43
python run.py order-eval --seed 42
python run.py order-eval --seed 43
```

`order-eval`은 해당 시드의 분할도 생성한다. 두 `split` 명령은 분할 CSV만 별도로 만들 때 쓴다. 사용자별 상품 ID를 중복 제거하고 정렬한 뒤, Python `Random(seed)`로 약 10%를 가린다. 분할 CSV는 `outputs/seed42/`와 `outputs/seed43/`에 기록한다.

검증 코드는 [ordering_rerank_local.py](ordering_rerank_local.py)다. 대회 제공 리뷰 파일의 첫 등장 위치를 사용하며, 숨긴 사용자–상품 쌍은 저장순서와 모델 특징 계산에서 제외한다. NumPy 시드 2026으로 사용자를 75:25로 나누고, 재정렬 학습에 사용하지 않은 9,011명에서 평가한다. Recall@20은 사용자별 적중 수의 합을 `sum(min(20, 숨긴 상품 수))`로 나눈 값이다. 두 분할의 평가 분모는 14,817이다.

| 방식 | 시드 42 | 시드 43 |
|---|---:|---:|
| 기존 재정렬 | 928 / 14,817 = 0.062631 | 897 / 14,817 = 0.060539 |
| 기존 후보 + 저장순서 특징 | 948 / 14,817 = 0.063981 | 942 / 14,817 = 0.063576 |
| 기존 후보 + 저장순서 특징 및 후보 | 1,071 / 14,817 = 0.072282 | 1,041 / 14,817 = 0.070257 |

기존 실험 로그는 [시드 42](ordering_rerank_work_results.txt), [시드 43](ordering_rerank_review_seed43_results.txt)에 있다. 사용자 등장 순서를 활용하는 특징은 이 대회의 파일 저장 방식에 의존한다.

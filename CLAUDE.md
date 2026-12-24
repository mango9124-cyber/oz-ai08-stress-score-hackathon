# 팀 규칙 (스트레스 지수 예측 해커톤, 회귀, Metric=MAE)

DACON 해커톤(2026.12.16~12.24). 3인 팀이 같은 `src/` 파이프라인 위에서 각자 노트북으로 실험한다.

## 데이터 (추측 금지)
- data/train.csv 3000×18, test.csv 3000×17, sample_submission.csv 3000행. 원본 CSV 수정·이동·재생성 금지.
- 원본 CSV는 git에 없음(팀 채널에서 받아 `data/`에 넣음). git에는 `data/folds.csv`만 있고 **다시 만들지 않는다**.
- ID 컬럼 `ID`(대문자), 타겟 `stress_score`(소문자, 0~1, 0.01 단위). 예측은 항상 0~1 clip.
- ID는 피처로 절대 사용 금지(행 순서에 가짜 패턴 있음).
- 수치 9: age, height, weight, cholesterol, systolic_blood_pressure, diastolic_blood_pressure, glucose, bone_density, mean_working
- 범주 7: gender, activity, smoke_status, medical_history, family_medical_history, sleep_pattern, edu_level
- 제출: 컬럼 ["ID","stress_score"], 3000행, sample_submission과 ID 순서 동일. 팀 전체 하루 4회.
- 모든 상수·경로는 src/config.py에서만 정의(상대경로 Path("data") 금지).

## 팀 전처리 (src/preprocess.py apply_team_rules, 행 단위만)
- bone_density < 0 → 0 (행 삭제 안 함)
- mean_working 결측은 NaN 유지(0·중앙값 대치 금지). 결측 = 18세 이하/66세 이상.
- working_age = mean_working 값 있으면 1, 없으면 0
- medical_history, family_medical_history 결측 → "none" / edu_level 결측 → "unknown"
- 범주형 최빈값 대치 금지. smoke_status는 범주형(트리 Ordinal, 선형 OneHot).
- 행 삭제(dropna, drop_duplicates) 금지. train·test 항상 3000행.

## 쌍둥이 (src/twins.py)
- TWIN_COLS 8개(수치 중 mean_working 제외), train 평균·표준편차(ddof=0) 표준화, 거리 0.3
- train 771쌍(1542행), 쌍끼리 stress_score 동일. test 1450행이 train에 짝 있음.
- 제출(Hybrid) = train 짝 있으면 짝의 정답, 없으면 모델 예측.
- TwinLookup.fit은 train(또는 학습 fold)만. test·검증 fold는 predict만.
- 금지: test끼리 짝 찾기, test 쌍 예측 평균, train+test 합쳐 그룹·군집 만들기.

## 코드 구조 (src/)
데이터 흐름: `read_csv` → `basic_clean`(헤더 순서 assert, ID 정렬, 범주 문자열 strip/빈값→NaN) → `load_folds`(train에 twin_group_id·fold_hybrid·fold_group merge) → `apply_team_rules`. 이 흐름은 `experiment.load_data()`가 한 번에 해준다.
- `experiment.run_two_track(train, feature_fn, model_fn, exp_id, ...)`: `run_cv`를 hybrid(KFold)·group(GroupKFold) 두 모드로 돌린다. fold마다 `model_fn()`으로 새 모델 fit, `TwinLookup`을 학습 fold로 fit해 검증 fold에서 짝 있으면 짝 정답으로 덮어쓴다. 결과로 mae/std/lookup_rate/model_only_mae와 experiments용 마크다운 한 줄을 출력한다.
- `experiment.make_submission(...)`: train 전체로 fit → test 예측 + 짝 조회 → `submission/{exp_id}.csv`. 형식(컬럼, 3000행, ID 순서, NaN, 0~1)을 assert로 검사한다.
- `_make_features`가 feature_fn 결과에서 행 수 변화와 금지 컬럼(ID, stress_score, twin_group_id, fold_*)을 막는다.
- 기준선: `baseline_features`(수치9+범주7+working_age) + `baseline_model`(OrdinalEncoder + HistGBR loss=absolute_error).
- `train.py`/`predict.py`는 기준선만 돌리는 CLI다. 개인 실험은 노트북에서 `run_two_track`/`make_submission`을 직접 부른다.

## 실험 노트북 (notebooks/<이름>/)
- `exp00_template.ipynb`를 `expNN_한줄설명.ipynb`로 복사. 수정하는 곳은 `[여기를 고치세요 ①②③]` 표시가 있는 셀 3개뿐이다: EXP_ID 등 실험 정보, `my_features(df)`, `my_model()`.
  - 템플릿 설명의 "셀 3/4/5/6" 번호는 실제 셀 순서와 하나씩 어긋난다(빈 셀이 하나 있음). 번호 말고 표시를 보고 찾는다.
- `my_features(df)`: 행 단위 계산만 한다. 여러 행을 보는 값(평균·순위·분위)은 `my_model()` Pipeline 안에 넣어야 fold별로 fit된다.
- `my_model()`: fit하지 않은 새 estimator를 반환한다. 범주형은 문자열로 들어오므로 모델에 맞게 인코딩한다(CatBoost cat_features, 나머지는 Pipeline+Encoder).
- 첫 셀이 위로 올라가며 `src/`가 있는 폴더를 찾아 sys.path에 넣는다. 그 셀은 건드리지 않는다.
- 개인 헬퍼는 같은 폴더의 `my_utils.py`, 산출물은 `outputs/`(git 제외)에 둔다.
- 기록: 셀 출력의 마크다운 한 줄을 `experiments/<이름>.md` 표 맨 아래에 붙인다(표 헤더는 experiments/README.md 참고). 제출했으면 LB_Public을 채운다.

## 팀원
| 이름 | 폴더 | 접두사 | 브랜치 |
| 김민우 | notebooks/kim_minwoo | K | exp/kim-minwoo |
| 최민주 | notebooks/choi_minju | C | exp/choi-minju |
| 이예림 | notebooks/lee_yerim | L | exp/lee-yerim |
- 기준선 EXP00. 실험은 notebooks/<이름>/에서만, 기록은 experiments/<이름>.md에만.
- src/는 PR 없이 수정 금지. 다른 사람 폴더 수정 금지. main 직접 push 금지.
- 커밋 태그: feat / fix / refactor / docs / chore. PR은 팀원 1명 이상 리뷰 후 merge.

## 평가·선정
- 최종 선정: Hybrid_MAE(KFold) 최저. 차이 0.003 미만이면 동점 → Group_MAE(GroupKFold) 낮은 쪽.
- EXP00 기준선: Hybrid 0.1496 ± 0.0085, Group 0.2525 ± 0.0076, lookup_rate 0.409.
- 누수 금지: concat(train,test) 후 fit, fold 밖에서 여러 행을 보는 피처, 피처에 ID/stress_score/fold_*/twin_group_id.

## 실행 (.venv, Python 3.11)
- 셋업: `python3.11 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && nbstripout --install`
  - catboost는 Python 3.10~3.12가 아니면 설치가 실패한다. 버전은 requirements.txt에 고정되어 있다(pandas 3.x).
- `python -m src.train --exp-id EXP00`: 투트랙 CV를 돌리고 `models/EXP00_cv_metrics.json`, `models/model.pkl`을 저장한다.
- `python -m src.predict --exp-id EXP00`: `submission/EXP00.csv`를 만들고 `submission/submission.csv`로 복사한다.
- `python -m src.make_folds`: 쌍 수·test hit 수를 assert로 검증한 뒤 folds.csv를 다시 쓴다. 평소에는 실행하지 않는다.
- 반드시 프로젝트 루트에서 `-m`으로 실행한다(`src.` 절대 import). 테스트 스위트·린터는 없다. 각 함수 안의 assert가 검증을 대신한다.

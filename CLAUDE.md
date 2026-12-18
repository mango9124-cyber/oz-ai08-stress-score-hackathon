# 팀 규칙 (스트레스 지수 예측 해커톤, 회귀, Metric=MAE)

## 데이터 (추측 금지)
- data/train.csv 3000×18, test.csv 3000×17, sample_submission.csv 3000행. 원본 CSV 수정·이동·재생성 금지.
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

## 팀원
| 이름 | 폴더 | 접두사 | 브랜치 |
| 김민우 | notebooks/kim_minwoo | K | exp/kim-minwoo |
| 최민주 | notebooks/choi_minju | C | exp/choi-minju |
| 이예림 | notebooks/lee_yerim | L | exp/lee-yerim |
- 기준선 EXP00. 실험은 notebooks/<이름>/에서만, 기록은 experiments/<이름>.md에만.
- src/는 PR 없이 수정 금지. 다른 사람 폴더 수정 금지. main 직접 push 금지.

## 평가·선정
- 최종 선정: Hybrid_MAE(KFold) 최저. 차이 0.003 미만이면 동점 → Group_MAE(GroupKFold) 낮은 쪽.
- 누수 금지: concat(train,test) 후 fit, fold 밖에서 여러 행을 보는 피처, 피처에 ID/stress_score/fold_*/twin_group_id.

## 실행 (.venv)
- python -m src.make_folds / python -m src.train --exp-id EXP00 / python -m src.predict --exp-id EXP00

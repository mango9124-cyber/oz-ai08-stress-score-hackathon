# 이예림 실험 기록

| Exp_ID | Date | Notebook | Model | Feature/Preprocess | Hybrid_MAE | Hybrid_std | Group_MAE | Group_std | LB_Public | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP00 | 2026-12-18 | src/train.py | HistGBR | 스켈레톤 기본 피처 (수치 9 + 범주 7 + working_age) | 0.1496 | 0.0085 | 0.2525 | 0.0076 | - | 팀 공용 기준선, lookup 0.409, model_only 0.2193 |
| L01 | 2026-12-18 | (추후 업로드) | LightGBM(MAE, n_estimators=200, 시드 3개 평균) + 짝 조회 | mean_working 단독(결측 0) | 0.1443 | 0.0070 | 0.2444 | 0.0040 | 0.12580 | 기록값 Hybrid_추정 0.1261 / Group 0.2443. 팀 KFold 재측정은 LightGBM 실행 불가(libomp 없음)로 HistGBR(MAE, 200회, 시드 3개) 대체 |
| L02 | 2026-12-18 | (추후 업로드) | Ridge(alpha=1.0) + 짝 조회 | mean_working → work_band 4구간 원핫 | 0.1441 | 0.0073 | 0.2441 | 0.0050 | 0.12558 | 기록값 Hybrid_추정 0.1258 / Group 0.2442. 현재 최고 Public |
| L03 | 2026-12-19 | (추후 업로드) | LightGBM(1차와 동일) + 짝 조회 | 1차 피처 + 짝 판정 변경(범주형 7개 일치 + 나이 제외 수치 7개, 거리 0.3) | 0.1438 | 0.0071 | 0.2439 | 0.0042 | 0.12569 | 기록값 Hybrid_추정 0.1259 / Group 0.2443. test 짝 1452행(+2행). ⚠️ 추가 2행과 거리 기준(최대 0.212 vs 다음 후보 0.91)을 test 데이터로 확인해 정함 → test 정보가 규칙 결정에 쓰인 데이터 누수 위험, 최종 후보에서 제외 권장. 재측정은 HistGBR 대체 |
| L04 | 2026-12-21 | notebooks/lee_yerim/exp04_tabicl.ipynb | TabICLRegressor + 짝 조회 | 사전학습 TabICL v2, 기본 피처(수치 9 + 범주 7 + working_age), n_estimators=8 | 0.1454 | 0.0075 | 0.2462 | 0.0056 | - | Hybrid_추정 0.1265. model_only 0.1923은 쌍둥이 베끼기 효과. 2차보다 나빠 미제출 |

## 한눈에 보기 (L01~L04)

| Exp_ID | Hybrid_MAE (±std) | Group_MAE (±std) | LB_Public |
|---|---|---|---|
| L01 | 0.1443 ± 0.0070 | 0.2444 ± 0.0040 | 0.12580 |
| L02 | 0.1441 ± 0.0073 | 0.2441 ± 0.0050 | **0.12558** |
| L03 | **0.1438** ± 0.0071 | **0.2439** ± 0.0042 | 0.12569 |
| L04 | 0.1454 ± 0.0075 | 0.2462 ± 0.0056 | 미제출 |

- L01~L03은 Hybrid 차이 0.0005 이내로 동점(기준 0.003 미만). L04(TabICL)만 확실히 나쁨.
- L03은 짝 판정 규칙을 test 데이터로 확인해 정해서 누수 위험이 있음 → 최종 후보는 L02 권장.
- 현재 최고 Public: L02 (0.12558)

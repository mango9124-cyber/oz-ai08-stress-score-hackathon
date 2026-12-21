# 이예림 실험 기록

| Exp_ID | Date | Notebook | Model | Feature/Preprocess | Hybrid_MAE | Hybrid_std | Group_MAE | Group_std | LB_Public | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP00 | 2026-12-18 | src/train.py | HistGBR | 스켈레톤 기본 피처 (수치 9 + 범주 7 + working_age) | 0.1496 | 0.0085 | 0.2525 | 0.0076 | - | 팀 공용 기준선, lookup 0.409, model_only 0.2193 |
| L01 | 2026-12-18 | notebooks/lee_yerim/exp01_lgbm_mw_twin.py | LightGBM(MAE, n_estimators=200, 시드 3개 평균) + 짝 조회(v1) | mean_working 단독(결측 0) | 0.1443 | 0.0070 | 0.2444 | 0.0040 | 0.12580 | 원본 스크립트: Hybrid_추정 0.1261 / Group 0.2443. 팀 KFold 재측정은 LightGBM 실행 불가(libomp 없음)로 HistGBR(MAE, 200회, 시드 3개) 대체. ⚠️ 결측 0 대치는 팀 규칙(mean_working 0 대치 금지)과 다름 |
| L02 | 2026-12-18 | notebooks/lee_yerim/exp02_ridge_band_twin.py | Ridge(alpha=1.0) + 짝 조회(v1) | mean_working → work_band 4구간 원핫 | 0.1441 | 0.0073 | 0.2441 | 0.0050 | 0.12558 | 원본 스크립트 재실행 확인: Group 0.2442, 하이브리드 KFold(매칭률 48.3%) 0.1261, test 짝 1450행. 현재 최고 Public·최종 후보 |
| L03 | 2026-12-19 | notebooks/lee_yerim/exp03_lgbm_mw_twin_v2.py | LightGBM(1차와 동일) + 짝 조회(v2) | 1차 피처 + 짝 판정 변경(범주형 7개 일치 + 나이 제외 수치 7개, 거리 0.3) | 0.1438 | 0.0071 | 0.2439 | 0.0042 | 0.12569 | 원본 스크립트: Hybrid_추정 0.1259 / Group 0.2443, test 짝 1452행(+2행). ⚠️ 규칙 위반 소지: 추가 2행과 거리 기준(최대 0.212 vs 다음 후보 0.91)을 test 데이터로 확인해 확정 → 최종 후보 제외. 재측정은 HistGBR 대체 |
| L04 | 2026-12-21 | notebooks/lee_yerim/exp04_tabicl.ipynb | TabICLRegressor + 짝 조회 | 사전학습 TabICL v2, 기본 피처(수치 9 + 범주 7 + working_age), n_estimators=8 | 0.1454 | 0.0075 | 0.2462 | 0.0056 | - | Hybrid_추정 0.1265. model_only 0.1923은 쌍둥이 베끼기 효과. 2차보다 나빠 미제출 |

## 한눈에 보기 (L01~L04)

| Exp_ID | Hybrid_MAE (±std) | Group_MAE (±std) | LB_Public |
|---|---|---|---|
| L01 | 2026-12-18 | notebooks/lee_yerim/exp01_lgbm_mw_twin.py | LightGBM(MAE, n_estimators=200, 시드 3개 평균) + 짝 조회(v1) | mean_working 단독(결측 0) | 0.1443 | 0.0070 | 0.2444 | 0.0040 | 0.12580 | 원본 스크립트: Hybrid_추정 0.1261 / Group 0.2443. 팀 KFold 재측정은 LightGBM 실행 불가(libomp 없음)로 HistGBR(MAE, 200회, 시드 3개) 대체. ⚠️ 결측 0 대치는 팀 규칙(mean_working 0 대치 금지)과 다름 |
| L02 | 2026-12-18 | notebooks/lee_yerim/exp02_ridge_band_twin.py | Ridge(alpha=1.0) + 짝 조회(v1) | mean_working → work_band 4구간 원핫 | 0.1441 | 0.0073 | 0.2441 | 0.0050 | 0.12558 | 원본 스크립트 재실행 확인: Group 0.2442, 하이브리드 KFold(매칭률 48.3%) 0.1261, test 짝 1450행. 현재 최고 Public·최종 후보 |
| L03 | 2026-12-19 | notebooks/lee_yerim/exp03_lgbm_mw_twin_v2.py | LightGBM(1차와 동일) + 짝 조회(v2) | 1차 피처 + 짝 판정 변경(범주형 7개 일치 + 나이 제외 수치 7개, 거리 0.3) | 0.1438 | 0.0071 | 0.2439 | 0.0042 | 0.12569 | 원본 스크립트: Hybrid_추정 0.1259 / Group 0.2443, test 짝 1452행(+2행). ⚠️ 규칙 위반 소지: 추가 2행과 거리 기준(최대 0.212 vs 다음 후보 0.91)을 test 데이터로 확인해 확정 → 최종 후보 제외. 재측정은 HistGBR 대체 |
| L04 | 0.1454 ± 0.0075 | 0.2462 ± 0.0056 | 미제출 |

- L01~L03은 Hybrid 차이 0.0005 이내로 동점(기준 0.003 미만). L04(TabICL)만 확실히 나쁨.
- L03은 짝 판정 규칙을 test 데이터로 확인해 정해서 누수 위험이 있음 → 최종 후보는 L02 권장.
- 현재 최고 Public: L02 (0.12558)

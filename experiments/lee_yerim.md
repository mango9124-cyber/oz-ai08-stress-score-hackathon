# 이예림 실험 기록

| Exp_ID | Date | Notebook | Model | Feature/Preprocess | Hybrid_MAE | Hybrid_std | Group_MAE | Group_std | LB_Public | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP00 | 2026-12-18 | src/train.py | HistGBR | 스켈레톤 기본 피처 (수치 9 + 범주 7 + working_age) | 0.1496 | 0.0085 | 0.2525 | 0.0076 | - | 팀 공용 기준선, lookup 0.409, model_only 0.2193 |
| L01 | 2026-12-18 | notebooks/lee_yerim/exp01_lgbm_mw_twin.py | LightGBM(MAE, n_estimators=200, 시드 3개 평균) + 짝 조회(v1) | mean_working 단독(결측 0) | 0.1443 | 0.0070 | 0.2443 | 0.0043 | 0.12580 | 원본 스크립트: Hybrid_추정 0.1261 / Group 0.2443. 팀 KFold는 LightGBM 실측(sklearn 내장 libomp 연결). ⚠️ 결측 0 대치는 팀 규칙(mean_working 0 대치 금지)과 다름 |
| L02 | 2026-12-18 | notebooks/lee_yerim/exp02_ridge_band_twin.py | Ridge(alpha=1.0) + 짝 조회(v1) | mean_working → work_band 4구간 원핫 | 0.1441 | 0.0073 | 0.2441 | 0.0050 | 0.12558 | 원본 스크립트 재실행 확인: Group 0.2442, 하이브리드 KFold(매칭률 48.3%) 0.1261, test 짝 1450행. 현재 최고 Public·최종 후보 |
| L03 | 2026-12-19 | notebooks/lee_yerim/exp03_lgbm_mw_twin_v2.py | LightGBM(1차와 동일) + 짝 조회(v2) | 1차 피처 + 짝 판정 변경(범주형 7개 일치 + 나이 제외 수치 7개, 거리 0.3) | 0.1438 | 0.0071 | 0.2438 | 0.0045 | 0.12569 | 원본 스크립트: Hybrid_추정 0.1259 / Group 0.2443, test 짝 1452행(+2행). ⚠️ 규칙 위반 소지: 추가 2행과 거리 기준(최대 0.212 vs 다음 후보 0.91)을 test 데이터로 확인해 확정 → 최종 후보 제외. 팀 KFold는 LightGBM 실측 |
| L04 | 2026-12-21 | notebooks/lee_yerim/exp04_tabicl.ipynb | TabICLRegressor + 짝 조회 | 사전학습 TabICL v2, 기본 피처(수치 9 + 범주 7 + working_age), n_estimators=8 | 0.1454 | 0.0075 | 0.2462 | 0.0056 | - | Hybrid_추정 0.1265. model_only 0.1923은 쌍둥이 베끼기 효과. 2차보다 나빠 미제출 |
| L05 | 2026-12-21 | notebooks/lee_yerim/exp05_tabicl_workband.ipynb | TabICLRegressor + 짝 조회 | mean_working → work_band(숫자 4구간) 단독. 후보 6개(NaN/NaN+working_age/0대치/work_band 숫자·문자/NaN+work_band) 중 최고 | 0.1441 | 0.0073 | 0.2441 | 0.0051 | - | Hybrid_추정 0.1256(같은 방식 L02 0.1257). L04 대비 Group −0.0021. Ridge와 동점 → 미제출 |
| L06 | 2026-12-21 | notebooks/lee_yerim/exp06_tabpfn_v2_workband.ipynb | TabPFNRegressor v2(평균 예측) + 짝 조회 | mean_working → work_band(숫자 4구간) 단독. 후보 12개(전처리 6 × 평균/중앙값) 중 최고 | 0.1440 | 0.0073 | 0.2441 | 0.0048 | - | Hybrid_추정 0.1255(L05 0.1256, L02 0.1257과 동점). 누수 점검 통과. 미제출 |

## 한눈에 보기 (L01~L06)

| Exp_ID | 모델 · 피처 | Hybrid_MAE (±std) | Group_MAE (±std) | Hybrid_추정 | LB_Public |
|---|---|---|---|---|---|
| L01 | LightGBM · mean_working(결측 0) | 0.1443 ± 0.0070 | 0.2443 ± 0.0043 | 0.1261 | 0.12580 |
| L02 | Ridge · work_band 원핫 | 0.1441 ± 0.0073 | 0.2441 ± 0.0050 | 0.1257 | **0.12558** |
| L03 ⚠️ | LightGBM · 짝 판정 v2 | **0.1438** ± 0.0071 | **0.2438** ± 0.0045 | 0.1259 | 0.12569 |
| L04 | TabICL · 전체 피처 | 0.1454 ± 0.0075 | 0.2462 ± 0.0056 | 0.1265 | 미제출 |
| L05 | TabICL · work_band 단독 | 0.1441 ± 0.0073 | 0.2441 ± 0.0051 | 0.1256 | 미제출 |
| L06 | TabPFN v2 · work_band 단독 | 0.1440 ± 0.0073 | 0.2441 ± 0.0048 | **0.1255** | 미제출 |

- Hybrid/Group: 팀 공용 파이프라인(folds.csv, TwinLookup). L01·L03은 LightGBM 실측.
- Hybrid_추정: (1 − test 짝 매칭률 48.3%) × 짝 없는 행의 GroupKFold 오차 — 팀 folds 기준 같은 방식(Public과 거의 일치). L03은 원본 스크립트 기록값.
- L01·L02·L05·L06은 Hybrid 차이 0.003 미만으로 모두 동점. L04(전체 피처)만 확실히 나쁨 → 피처는 mean_working 하나가 최선.
- 모델(Ridge·TabICL·TabPFN)을 바꿔도 같은 결과: 피처가 4구간뿐이라 구간별 대표값만 예측 → 사전학습 모델 이득 없음.
- L03은 짝 판정 규칙을 test 데이터로 확인해 정해서 규칙 위반 소지 → 최종 후보 제외.
- 현재 최종 후보: L02 (Public 0.12558). L06은 CV상 근소 우위지만 차이가 오차 범위.

---

## 🧪 6차 실험 보고 (L06)

**모델**: 사전학습 모델 TabPFN v2(`ModelVersion.V2`, 평균 예측) + 쌍둥이 짝 조회 하이브리드
- 짝이 있으면 train 짝의 정답, 없으면 TabPFN 예측 (짝 조회는 train으로만 fit)

**변경 사항**
- 모델을 TabICL(5차) → TabPFN v2로 변경. 입력은 5차와 같이 mean_working 하나 → work_band 4구간(숫자)
- 후보 12개(전처리 6 × 평균/중앙값 예측) 비교 → 팀 규칙(Hybrid 최저 → Group)으로 **평균 + work_band 숫자** 선택. 12개 모두 차이 0.0004 이내
- 누수 점검: test를 순서 섞기/일부/1행씩 예측해도 결과 동일(차이 0 ~ 8e-5, 계산 정밀도 수준)

**CV MAE**
- 6-A Hybrid(KFold): **0.1440 ± 0.0073**
- 6-B GroupKFold: **0.2441 ± 0.0048**
- Hybrid_추정(비매칭 51.7% × 짝 없는 행 오차 0.2430): **0.1255**

**Public MAE**: 미제출 (예상 ≈ 0.1255~0.1256, L02와 동급)

### 6개 실험 비교

| Exp_ID | 모델 · 피처 | Hybrid_MAE | Group_MAE | Hybrid_추정 | Public |
|---|---|---|---|---|---|
| L01 | LightGBM · mean_working(결측 0) | 0.1443 | 0.2443 | 0.1261 | 0.12580 |
| L02 | Ridge · work_band 원핫 | 0.1441 | 0.2441 | 0.1257 | **0.12558** |
| L03 ⚠️ | LightGBM · 짝 판정 v2 | 0.1438 | 0.2438 | 0.1259 | 0.12569 |
| L04 | TabICL · 전체 피처 | 0.1454 | 0.2462 | 0.1265 | 미제출 |
| L05 | TabICL · work_band | 0.1441 | 0.2441 | 0.1256 | 미제출 |
| L06 | TabPFN v2 · work_band | 0.1440 | 0.2441 | **0.1255** | 미제출 |

→ L04를 뺀 나머지는 모두 동점(차이 0.003 미만). L03은 규칙 위반 소지로 제외. **최종 후보는 L02 유지**.

### 💡 6차까지 발견한 인사이트

1. **핵심 피처는 mean_working 하나 + work_band(4구간)**
   - 전체 피처 TabICL(L04) Group 0.2462 → mean_working만(L05) 0.2441. 다른 변수는 잡음.
   - 시간 그대로(0.2444)보다 work_band(0.2441)가 근소하게 좋음: 같은 구간 안에서는 점수가 평평(4~6h 0.28~0.32, 7~10h 0.46~0.48)해서, 구간으로 묶으면 사람이 적은 시간대(4h 5명, 16h 2명)의 흔들림이 줄어듦.

2. **승부처는 7~10시간 구간**
   - 짝 없는 행의 예측은 사실상 "구간별 대표값 4개 고르기" (0 비근로자 0.49 / 4~6h 0.31 / 7~10h 0.47 / 11h+ 0.65).
   - 7~10시간은 train의 55%(1,652행)로 가장 커서 모델 간 차이가 대부분 여기서 발생. TabPFN이 이 구간 대표값을 0.484로 잡아 오차 0.2592 → 0.2586.
   - 단, 차이(짝 없는 행 0.0003)가 fold 간 흔들림(0.005~0.007)보다 훨씬 작아 **우연 범위**.

3. **사전학습 모델(TabICL·TabPFN)도 Ridge와 같은 답**
   - 입력이 4구간뿐이면 어떤 모델이든 대표값 4개만 예측 → 모델 교체 이득 없음.
   - TabICL의 낮은 model_only(0.1923, L04)는 train 안 쌍둥이를 베낀 효과일 뿐, 짝 없는 사람에게는 오히려 나쁨.

4. **평균 > 중앙값 (재확인)**
   - TabPFN도 평균 예측이 중앙값 예측보다 근소하게 좋음.
   - LightGBM-MAE(중앙값)는 fold마다 예측값이 0.0117 흔들려 Ridge(0.0051)의 2배 → 점수가 고르게 퍼진 분포에서는 평균이 더 안정적.

5. **11시간 vs 12시간 이상은 다를 수 있음 (참고)**
   - 11h 평균 0.60, 12h 이상 0.64~0.78. 5구간으로 나누면 Group 0.2441 → 0.2439.
   - 하지만 12h 이상은 77명뿐이고 차이가 흔들림보다 작아 채택하지 않음.

6. **결론: 짝 없는 행 오차 0.243~0.244는 근로시간 하나로 갈라낼 수 있는 한계**
   - 모델·전처리·구간을 바꿔도 0.0005 이내. 추가 개선은 같은 구간 안에서 점수를 가르는 새 신호가 있어야 가능.

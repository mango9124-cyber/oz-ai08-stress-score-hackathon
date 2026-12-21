# 실험 기록 규칙

1. 각자 자기 파일(`kim_minwoo.md` / `choi_minju.md` / `lee_yerim.md`)에만 행을 추가한다. (머지 충돌 방지)
2. Exp_ID는 접두사 + 번호로 쓴다. (김민우 K01, 최민주 C01, 이예림 L01 …, 팀 기준선은 EXP00)
3. Hybrid_MAE와 Group_MAE를 둘 다, fold 표준편차와 함께 기록한다. (템플릿 셀 6 출력을 그대로 붙여넣기)
4. 최종 선정은 Hybrid_MAE가 가장 낮은 실험이다.
5. Hybrid_MAE 차이가 0.003 미만이면 동점이고, Group_MAE가 낮은 쪽을 고른다.
   - 근거: fold 표준편차 약 0.008, 5-fold 평균 오차 ≈ 0.008/√5 ≈ 0.0036
6. 리더보드는 public, 팀 전체 하루 4회 제출. 제출하면 LB_Public 칸을 채운다.
7. 금지:
   - ID를 피처로 사용
   - concat(train, test) 후 fit
   - test끼리 짝 찾기나 test 쌍 예측 평균
   - 행 삭제 (dropna, drop_duplicates)
   - 범주형 최빈값 대치
   - mean_working 0 대치·중앙값 대치
   - my_features에서 여러 행을 보는 계산 (전체 평균·순위·분위 구간 등)

## 표 헤더
| Exp_ID | Date | Notebook | Model | Feature/Preprocess | Hybrid_MAE | Hybrid_std | Group_MAE | Group_std | LB_Public | Notes |

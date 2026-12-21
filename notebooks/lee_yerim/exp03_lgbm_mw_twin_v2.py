"""
[3차 실험] 짝 판정 개선(범주형 일치 + 나이 제외) + LightGBM + 쌍둥이 짝 조회(1-NN) 하이브리드

- 모델: 1차와 동일 (LightGBM, objective=MAE, n_estimators=200, 시드 3개 평균, mean_working 하나)
- 짝 판정(v2): 범주형 7개(성별 포함)가 모두 같은 train 행 중, 나이를 뺀 수치 7개를
              train 기준 표준화한 거리로 최근접, 거리 < 0.3
  근거(train 내부 분석): 쌍둥이끼리 범주형 7개는 100% 같고, 나이(69% 쌍)·근로시간(87% 쌍)에만 잡음.
                       새 규칙으로 train 771쌍 → 774쌍, 짝끼리 점수 일치 100%, 오매칭 0건.
- 예측: test 행에 train 짝이 있으면 그 정답, 없으면 LightGBM 예측
- Public MAE: 0.12569 (0.1256883058)

⚠️ 규칙 위반 소지(데이터 누수 위험): 새 짝 판정으로 늘어난 test 2행(TEST_0358, TEST_1518)과
   거리 기준(매칭 최대 0.212 vs 다음 후보 0.91)을 test 데이터를 보고 확인해 확정했음.
   test 정보가 규칙 결정에 쓰였으므로 최종 후보에서 제외한다.

실행: python exp03_lgbm_mw_twin_v2.py
"""
import numpy as np

from exp_common import (TARGET, TwinMatcherV2, load_data, parse_args, predict_hybrid,
                        run_cv, save_all, train_twin_pairs)
from exp01_lgbm_mw_twin import fit_models, fit_predict, predict_models

EXP = 'exp03_lgbm_mw_twin_v2'


def main():
    args = parse_args(__doc__)
    train, test, sample = load_data(args)
    y = train[TARGET].to_numpy(float)

    matcher = TwinMatcherV2().fit(train)
    pair = train_twin_pairs(train, matcher)
    n_pairs = (pair > np.arange(len(pair))).sum()
    same = np.mean(y[pair >= 0] == y[pair[pair >= 0]])
    print(f'train 쌍둥이 쌍: {n_pairs}, 짝끼리 점수 일치율: {same:.3f}')

    cv = run_cv(train, pair, fit_predict, hybrid_target=0.484)
    models = fit_models(train, y)
    pred, matched = predict_hybrid(matcher, test, predict_models(models, test))

    metrics = {**cv, 'train_twin_pairs': int(n_pairs), 'train_twin_score_agreement': float(same),
               'test_matched_rows': int(matched.sum()),
               'hybrid_estimate_from_groupkfold': round(cv['groupkfold_mae'] * (1 - matched.mean()), 5),
               'public_mae': 0.1256883058}
    artifacts = {'models': models, 'matcher': matcher, 'features': ['mean_working (결측=0)'],
                 'distance_threshold': 0.3}
    save_all(EXP, args.out_dir, sample, pred, artifacts, metrics)


if __name__ == '__main__':
    main()

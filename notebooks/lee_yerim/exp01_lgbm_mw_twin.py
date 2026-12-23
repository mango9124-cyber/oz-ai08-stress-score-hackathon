"""
[1차 실험] mean_working 단독 + LightGBM + 쌍둥이 짝 조회(1-NN) 하이브리드

- 모델: LightGBM(objective=MAE, n_estimators=200), 시드 3개 평균, 예측 0~1 clip
- 입력: mean_working 하나 (결측은 0 = 비근로자)
- 짝 판정(v1): 수치 8개(나이 포함)를 train 기준 표준화 → 같은 성별 중 최근접, 거리 < 0.3
- 예측: test 행에 train 짝이 있으면 그 정답, 없으면 LightGBM 예측
- Public MAE: 0.12580

실행: python exp01_lgbm_mw_twin.py   (데이터 경로가 다르면 --train --test --sample 지정)
"""
import lightgbm as lgb
import numpy as np

from exp_common import (TARGET, TwinMatcherV1, load_data, parse_args, predict_hybrid,
                        run_cv, save_all, train_twin_pairs)

EXP = 'exp01_lgbm_mw_twin'
SEEDS = (0, 1, 2)


def features(df):
    return df[['mean_working']].fillna(0)


def fit_models(df_tr, y_tr):
    return [lgb.LGBMRegressor(objective='l1', n_estimators=200, random_state=s, verbose=-1)
            .fit(features(df_tr), y_tr) for s in SEEDS]


def predict_models(models, df):
    return np.mean([m.predict(features(df)) for m in models], axis=0)


def fit_predict(df_tr, y_tr, df_va):
    return predict_models(fit_models(df_tr, y_tr), df_va)


def main():
    args = parse_args(__doc__)
    train, test, sample = load_data(args)
    y = train[TARGET].to_numpy(float)

    matcher = TwinMatcherV1().fit(train)
    pair = train_twin_pairs(train, matcher)
    print(f'train 쌍둥이 쌍: {(pair > np.arange(len(pair))).sum()}')

    cv = run_cv(train, pair, fit_predict)
    models = fit_models(train, y)                                # train 전체로 최종 학습
    pred, matched = predict_hybrid(matcher, test, predict_models(models, test))

    metrics = {**cv, 'test_matched_rows': int(matched.sum()),
               'hybrid_estimate_from_groupkfold': round(cv['groupkfold_mae'] * (1 - matched.mean()), 5),
               'public_mae': 0.12580}
    artifacts = {'models': models, 'matcher': matcher, 'features': ['mean_working (결측=0)'],
                 'distance_threshold': 0.3}
    save_all(EXP, args.out_dir, sample, pred, artifacts, metrics)


if __name__ == '__main__':
    main()

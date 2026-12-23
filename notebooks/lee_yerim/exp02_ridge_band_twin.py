"""
[2차 실험] mean_working 단독(work_band 변환) + Ridge + 쌍둥이 짝 조회(1-NN) 하이브리드

- 모델: Ridge(alpha=1.0), 예측 0~1 clip
- 입력: mean_working을 work_band 4구간으로 변환 후 원핫
        (결측 / 4~6시간 / 7~10시간 / 11시간 이상)  ← 변수정의서 D2
- 짝 판정(v1): 1차와 동일 (수치 8개 + 같은 성별, 거리 < 0.3)
- 예측: test 행에 train 짝이 있으면 그 정답, 없으면 Ridge 예측
- Public MAE: 0.12558 (0.1255812667)

실행: python exp02_ridge_band_twin.py
"""
import numpy as np
from sklearn.linear_model import Ridge

from exp_common import (TARGET, TwinMatcherV1, load_data, parse_args, predict_hybrid,
                        run_cv, save_all, train_twin_pairs)

EXP = 'exp02_ridge_band_twin'
BAND_EDGES = '결측=0, ≤6h=1, 7~10h=2, ≥11h=3'


def band_onehot(df):
    m = df['mean_working']
    band = np.select([m.isna(), m <= 6, m <= 10], [0, 1, 2], 3)   # 경계는 고정값(train 분석으로 확정)
    return np.eye(4)[band]


def fit_model(df_tr, y_tr):
    return Ridge(alpha=1.0).fit(band_onehot(df_tr), y_tr)


def fit_predict(df_tr, y_tr, df_va):
    return fit_model(df_tr, y_tr).predict(band_onehot(df_va))


def main():
    args = parse_args(__doc__)
    train, test, sample = load_data(args)
    y = train[TARGET].to_numpy(float)

    matcher = TwinMatcherV1().fit(train)
    pair = train_twin_pairs(train, matcher)
    print(f'train 쌍둥이 쌍: {(pair > np.arange(len(pair))).sum()}')

    cv = run_cv(train, pair, fit_predict)
    model = fit_model(train, y)                                  # train 전체로 최종 학습
    pred, matched = predict_hybrid(matcher, test, model.predict(band_onehot(test)))

    metrics = {**cv, 'test_matched_rows': int(matched.sum()),
               'hybrid_estimate_from_groupkfold': round(cv['groupkfold_mae'] * (1 - matched.mean()), 5),
               'public_mae': 0.1255812667}
    artifacts = {'model': model, 'matcher': matcher, 'features': f'work_band 원핫 ({BAND_EDGES})',
                 'distance_threshold': 0.3}
    save_all(EXP, args.out_dir, sample, pred, artifacts, metrics)


if __name__ == '__main__':
    main()

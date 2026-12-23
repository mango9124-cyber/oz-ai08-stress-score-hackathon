"""
[L07 제출 파일 생성] Ridge + work_band 원핫 + 쌍둥이 짝 조회 하이브리드 (검증만 층화 fold였던 실험)

참고: 층화 KFold / 층화 GroupKFold는 '평가'에만 쓰인다. 최종 모델은 train 전체로 학습하므로
      이 제출 파일은 2차(L02, Ridge + work_band 원핫)와 같은 예측을 낸다.

test 정보 사용 여부 (운영진 확인용)
- 모델(Ridge + 원핫 인코더): train의 work_band와 정답으로만 fit.
- work_band: 근로시간 고정 경계(결측 / 4~6h / 7~10h / 11h+)로 행마다 계산. 다른 행·test 통계 사용 없음.
- 짝 조회(TwinLookup): train으로만 fit(표준화 평균·표준편차도 train). test는 각 행이 train에서 최근접 이웃만 찾음.
  test끼리 비교하지 않음. 짝 기준(수치 8개, 거리 0.3)은 train 내부 거리 분포로 정함
  (0.3 미만 1,542행 짝끼리 점수 100% 일치, 0.3~0.5는 13행뿐인 빈 구간).
- test 짝 비율·test 행 수 같은 test에서 나온 숫자는 쓰지 않음(검사는 sample_submission 형식만).

실행: python notebooks/lee_yerim/exp07_submit.py   (프로젝트 루트에서)
결과: notebooks/lee_yerim/outputs/L07_submission.csv  (.gitignore 대상)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

from sklearn.linear_model import Ridge                  # noqa: E402
from sklearn.pipeline import Pipeline                   # noqa: E402
from sklearn.preprocessing import OneHotEncoder         # noqa: E402

from my_utils import add_work_band                      # noqa: E402
from src.config import ID_COL, SAMPLE_SUB_PATH, TARGET_COL  # noqa: E402
from src.experiment import load_data                    # noqa: E402
from src.twins import TwinLookup                        # noqa: E402

OUT = HERE / "outputs" / "L07_submission.csv"


def features(df):
    return add_work_band(df)[["work_band"]]


def main():
    train, test = load_data()                           # 행 단위 팀 전처리만 적용
    y = train[TARGET_COL].to_numpy(dtype=float)

    model = Pipeline([("onehot", OneHotEncoder(handle_unknown="ignore")), ("ridge", Ridge(alpha=1.0))])
    model.fit(features(train), y)                       # train만
    model_pred = model.predict(features(test))

    lookup = TwinLookup().fit(train, y)                 # train만
    hit, value = lookup.predict(test)                   # test 행마다 train 최근접 이웃 조회
    pred = np.clip(np.where(hit, value, model_pred), 0, 1)

    sample = pd.read_csv(SAMPLE_SUB_PATH)
    sub = sample[[ID_COL]].merge(pd.DataFrame({ID_COL: test[ID_COL].to_numpy(), TARGET_COL: pred}),
                                 on=ID_COL, how="left")
    assert list(sub.columns) == [ID_COL, TARGET_COL]
    assert len(sub) == len(sample) and sub[ID_COL].tolist() == sample[ID_COL].tolist()
    assert sub[TARGET_COL].notna().all() and sub[TARGET_COL].between(0, 1).all()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(OUT, index=False)
    print(f"저장: {OUT}")


if __name__ == "__main__":
    main()

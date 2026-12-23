"""
[L06 제출 파일 생성] TabPFN v2 + work_band 단독 + 쌍둥이 짝 조회 하이브리드

test 정보 사용 여부 (운영진 확인용)
- 모델(TabPFN v2): train의 work_band와 정답으로만 fit. 사전학습 가중치는 고정, test로 학습하지 않음.
- work_band: 근로시간 고정 경계(결측 / 4~6h / 7~10h / 11h+)로 행마다 계산. 다른 행·test 통계 사용 없음.
- 짝 조회(TwinLookup): train으로만 fit(표준화 평균·표준편차도 train). test는 각 행이 train에서 최근접 이웃만 찾음.
  test끼리 비교하지 않음.
- 짝 판정 기준(수치 8개, 거리 0.3)은 train 내부 거리 분포로 정함:
  거리 0.3 미만 1,542행은 짝끼리 점수 100% 일치, 0.3~0.5 구간은 13행뿐인 빈 구간,
  기준을 0.5·0.8로 올리면 일치율 99.5%·84%로 하락.
- test 짝 비율·test 행 수 같은 test에서 나온 숫자는 이 스크립트에서 쓰지 않음(검사는 sample_submission 형식만).

사전학습 모델 출처
- Built with PriorLabs-TabPFN
- 가중치: Prior-Labs/TabPFN-v2-reg (tabpfn-v2-regressor.ckpt), Prior Labs License 1.1 (Apache 2.0 + 출처 표기)
  https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/main/LICENSE.txt
- 코드: tabpfn 10.5.0 (Apache-2.0)
- 논문: Hollmann et al., "Accurate predictions on small data with a tabular foundation model", Nature (2025)

실행: python notebooks/lee_yerim/exp06_submit.py   (프로젝트 루트에서)
결과: notebooks/lee_yerim/outputs/L06_submission.csv  (.gitignore 대상)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE)]

from tabpfn import TabPFNRegressor                      # noqa: E402
from tabpfn.constants import ModelVersion               # noqa: E402

from my_utils import add_work_band                      # noqa: E402
from src.config import ID_COL, SAMPLE_SUB_PATH, TARGET_COL  # noqa: E402
from src.experiment import load_data                    # noqa: E402
from src.twins import TwinLookup                        # noqa: E402

OUT = HERE / "outputs" / "L06_submission.csv"


def features(df):
    return add_work_band(df)[["work_band"]]


def main():
    train, test = load_data()                           # 행 단위 팀 전처리만 적용
    y = train[TARGET_COL].to_numpy(dtype=float)

    model = TabPFNRegressor.create_default_for_version(ModelVersion.V2, random_state=42)
    model.fit(features(train), y)                       # train만
    model_pred = model.predict(features(test), output_type="mean")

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

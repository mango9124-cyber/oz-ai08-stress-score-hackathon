"""내 노트북에서 여러 번 쓰는 함수를 여기 모아두세요. 노트북에서 `from my_utils import 함수명`으로 불러옵니다.
(노트북과 같은 폴더라 경로 설정이 필요 없습니다.) src/는 팀 공용이니 수정하지 마세요.
"""
import numpy as np
import pandas as pd


def add_work_band(df: pd.DataFrame) -> pd.DataFrame:
    """mean_working 구간을 행 단위로 추가해 반환 (원본 df는 바꾸지 않음).

    결측(근로 대상 아님) → 0, 4~6시간 → 1, 7~10시간 → 2, 11시간 이상 → 3
    구간 경계가 고정값이라 다른 행을 보지 않으므로 누수가 없습니다.
    """
    out = df.copy()
    mw = out["mean_working"]
    band = np.select([mw.isna(), mw >= 11, mw >= 7, mw >= 4], [0, 3, 2, 1], default=1)
    out["work_band"] = band.astype(int)
    return out

"""데이터 정리(basic_clean)와 팀 합의 전처리(apply_team_rules).

두 함수 모두 행 단위 처리만 한다(다른 행·다른 파일을 보지 않음) → fold 밖에서 실행해도 누수 없음.
"""
import numpy as np
import pandas as pd

from src.config import CAT_COLS, ID_COL, TARGET_COL, TEST_COLUMNS, TRAIN_COLUMNS


def _is_text(s: pd.Series) -> bool:
    """pandas 버전에 따라 object / str / string dtype 모두 문자열로 취급."""
    return pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)


def _to_object_with_nan(s: pd.Series) -> pd.Series:
    """문자열 컬럼을 object dtype으로 바꾸고 strip, 빈 문자열·결측은 np.nan으로 통일."""
    out = s.astype(object)
    out = out.map(lambda v: v.strip() if isinstance(v, str) else v)
    out = out.map(lambda v: np.nan if (v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)) or v == "") else v)
    return out.astype(object)


def basic_clean(df: pd.DataFrame, is_train: bool) -> pd.DataFrame:
    df = df.copy()
    expected = TRAIN_COLUMNS if is_train else TEST_COLUMNS
    assert list(df.columns) == expected, (
        f"CSV 헤더가 명세와 다릅니다.\n기대: {expected}\n실제: {list(df.columns)}"
    )
    if is_train:
        assert TARGET_COL in df.columns, f"train에 {TARGET_COL} 컬럼이 없습니다."
    df[ID_COL] = df[ID_COL].astype(object)
    df = df.sort_values(ID_COL).reset_index(drop=True)
    for col in CAT_COLS:
        df[col] = _to_object_with_nan(df[col])
    return df


def apply_team_rules(df: pd.DataFrame) -> pd.DataFrame:
    """변수정의서 v0 결정 사항. 원본 df는 바꾸지 않고 새 df 반환. 행 삭제 없음."""
    out = df.copy()
    n = len(out)
    # C3: 골밀도 음수 → 0 (행 삭제 안 함)
    out["bone_density"] = out["bone_density"].clip(lower=0)
    # C2/D1: mean_working은 NaN 유지, working_age = 값 있으면 1
    out["working_age"] = out["mean_working"].notna().astype(int)
    # 병력 결측 → "none", 학력 결측 → "unknown" (최빈값 대치 금지)
    for col in ["medical_history", "family_medical_history"]:
        out[col] = out[col].astype(object).where(out[col].notna(), "none")
    out["edu_level"] = out["edu_level"].astype(object).where(out["edu_level"].notna(), "unknown")
    assert len(out) == n, "apply_team_rules에서 행 수가 바뀌었습니다."
    return out

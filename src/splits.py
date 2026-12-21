"""fold 생성·저장·불러오기와 평가 지표."""
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

from src.config import (FOLDS_PATH, GROUP_COL, ID_COL, N_SPLITS, RANDOM_STATE, TRAIN_PATH)

FOLD_COLS = ["fold_hybrid", "fold_group"]


def _check_sorted(df: pd.DataFrame) -> None:
    ids = df[ID_COL].astype(str).tolist()
    if ids != sorted(ids):
        raise ValueError("입력 df가 ID 오름차순이 아닙니다. basic_clean을 먼저 적용하세요.")


def make_folds(df: pd.DataFrame, mode: str) -> np.ndarray:
    _check_sorted(df)
    folds = np.full(len(df), -1, dtype=int)
    if mode == "hybrid":
        splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
        split_iter = splitter.split(df)
    elif mode == "group":
        if GROUP_COL not in df.columns:
            raise ValueError(f"group 모드에는 {GROUP_COL} 컬럼이 필요합니다.")
        splitter = GroupKFold(n_splits=N_SPLITS)
        split_iter = splitter.split(df, groups=df[GROUP_COL])
    else:
        raise ValueError(f"mode는 'hybrid' 또는 'group'이어야 합니다: {mode}")
    for k, (_, va_idx) in enumerate(split_iter):
        folds[va_idx] = k
    assert (folds >= 0).all()
    return folds


def save_folds() -> pd.DataFrame:
    from src.preprocess import apply_team_rules, basic_clean
    from src.twins import make_groups

    train = apply_team_rules(basic_clean(pd.read_csv(TRAIN_PATH), is_train=True))
    train[GROUP_COL] = make_groups(train)
    out = pd.DataFrame({
        ID_COL: train[ID_COL],
        GROUP_COL: train[GROUP_COL],
        "fold_hybrid": make_folds(train, "hybrid"),
        "fold_group": make_folds(train, "group"),
    })
    out.to_csv(FOLDS_PATH, index=False)
    return out


def load_folds(df: pd.DataFrame) -> pd.DataFrame:
    if not FOLDS_PATH.exists():
        raise FileNotFoundError(f"{FOLDS_PATH}가 없습니다. python -m src.make_folds 먼저 실행하세요.")
    folds = pd.read_csv(FOLDS_PATH)
    folds[ID_COL] = folds[ID_COL].astype(object)
    out = df.merge(folds[[ID_COL, GROUP_COL] + FOLD_COLS], on=ID_COL, how="left", validate="one_to_one")
    if len(out) != len(df):
        raise ValueError(f"load_folds 후 행 수가 바뀌었습니다: {len(df)} → {len(out)}")
    if out[[GROUP_COL] + FOLD_COLS].isna().any().any():
        raise ValueError("folds.csv에 없는 ID가 있습니다. python -m src.make_folds를 다시 실행하세요.")
    return out


def eval_mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))

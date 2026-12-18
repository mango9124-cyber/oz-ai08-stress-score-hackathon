"""팀원 노트북과 train.py/predict.py가 공통으로 쓰는 실험 함수 모음."""
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.config import (CAT_COLS, GROUP_COL, ID_COL, MEMBERS, N_TEST, N_TEST_LOOKUP, N_TRAIN,
                        NUM_COLS, RANDOM_STATE, SAMPLE_SUB_PATH, SUBMISSION_COLUMNS, SUBMISSION_DIR,
                        TARGET_COL, TEST_PATH, TRAIN_PATH)
from src.preprocess import apply_team_rules, basic_clean
from src.splits import eval_mae, load_folds
from src.twins import TwinLookup

MODES = {"hybrid": "fold_hybrid", "group": "fold_group"}


def load_data():
    train = basic_clean(pd.read_csv(TRAIN_PATH), is_train=True)
    train = apply_team_rules(load_folds(train))
    test = apply_team_rules(basic_clean(pd.read_csv(TEST_PATH), is_train=False))
    assert len(train) == N_TRAIN, f"train 행 수 {len(train)} != {N_TRAIN}"
    assert len(test) == N_TEST, f"test 행 수 {len(test)} != {N_TEST}"
    return train, test


def baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    return df[NUM_COLS + CAT_COLS + ["working_age"]].copy()


def baseline_model():
    ct = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT_COLS)],
        remainder="passthrough",
    )
    return Pipeline([
        ("ct", ct),
        ("reg", HistGradientBoostingRegressor(loss="absolute_error", random_state=RANDOM_STATE)),
    ])


def _make_features(df: pd.DataFrame, feature_fn) -> pd.DataFrame:
    X = feature_fn(df)
    if len(X) != len(df):
        raise ValueError(f"feature_fn이 행 수를 바꿨습니다: {len(df)} → {len(X)} (행 삭제 금지)")
    banned = [c for c in X.columns
              if c in (ID_COL, TARGET_COL, GROUP_COL) or str(c).startswith("fold_")]
    if banned:
        raise ValueError(f"피처에 금지 컬럼이 있습니다(누수): {banned}")
    return X


def run_cv(train: pd.DataFrame, feature_fn, model_fn, mode: str) -> dict:
    fold_col = MODES[mode]
    X = _make_features(train, feature_fn)
    y = train[TARGET_COL].to_numpy(dtype=float)
    folds = train[fold_col].to_numpy()

    oof = np.full(len(train), np.nan)
    model_oof = np.full(len(train), np.nan)
    hits = np.zeros(len(train), dtype=bool)
    fold_maes = []
    for k in sorted(np.unique(folds)):
        tr, va = folds != k, folds == k
        model = model_fn()
        model.fit(X[tr], y[tr])
        pred = np.asarray(model.predict(X[va]), dtype=float).ravel()
        model_oof[va] = np.clip(pred, 0, 1)

        lookup = TwinLookup().fit(train[tr], y[tr])
        hit, value = lookup.predict(train[va])
        pred = np.clip(np.where(hit, value, pred), 0, 1)
        oof[va] = pred
        hits[va] = hit
        fold_maes.append(eval_mae(y[va], pred))

    assert len(oof) == N_TRAIN and not np.isnan(oof).any(), "oof에 NaN이 있거나 행 수가 다릅니다."
    return {
        "mae": eval_mae(y, oof),
        "fold_maes": [float(m) for m in fold_maes],
        "std": float(np.std(fold_maes)),
        "lookup_rate": float(hits.mean()),
        "model_only_mae": eval_mae(y, model_oof),
        "oof": oof,
    }


def _check_exp_id(exp_id: str) -> None:
    prefixes = list(MEMBERS.values()) + ["EXP"]
    if not any(exp_id.startswith(p) for p in prefixes):
        warnings.warn(f"exp_id '{exp_id}'의 접두사가 {prefixes} 중 하나가 아닙니다.")


def run_two_track(train, feature_fn, model_fn, exp_id, notebook="", model_name="", memo="") -> dict:
    _check_exp_id(exp_id)
    res = {mode: run_cv(train, feature_fn, model_fn, mode) for mode in MODES}
    h, g = res["hybrid"], res["group"]

    print(f"[{exp_id}] Hybrid_MAE {h['mae']:.4f} ± {h['std']:.4f} | "
          f"Group_MAE {g['mae']:.4f} ± {g['std']:.4f} | "
          f"lookup_rate hybrid {h['lookup_rate']:.3f} / group {g['lookup_rate']:.3f} | "
          f"model_only_mae hybrid {h['model_only_mae']:.4f} / group {g['model_only_mae']:.4f}")
    notes = f"lookup {h['lookup_rate']:.3f}, model_only {h['model_only_mae']:.4f}"
    row = (f"| {exp_id} | {date.today().isoformat()} | {notebook or '-'} | {model_name or '-'} | "
           f"{memo or '-'} | {h['mae']:.4f} | {h['std']:.4f} | {g['mae']:.4f} | {g['std']:.4f} | - | {notes} |")
    print("\n# experiments/<내이름>.md 표 맨 아래에 붙여넣기:")
    print(row)
    return {"exp_id": exp_id, "hybrid": h, "group": g, "markdown_row": row}


def make_submission(train, test, feature_fn, model_fn, exp_id) -> Path:
    _check_exp_id(exp_id)
    X_tr = _make_features(train, feature_fn)
    X_te = _make_features(test, feature_fn)
    y = train[TARGET_COL].to_numpy(dtype=float)

    model = model_fn()
    model.fit(X_tr, y)
    pred = np.asarray(model.predict(X_te), dtype=float).ravel()
    lookup = TwinLookup().fit(train, y)
    hit, value = lookup.predict(test)
    pred = np.clip(np.where(hit, value, pred), 0, 1)

    sample = pd.read_csv(SAMPLE_SUB_PATH)
    sub = pd.DataFrame({ID_COL: test[ID_COL].to_numpy(), TARGET_COL: pred})
    sub = sample[[ID_COL]].merge(sub, on=ID_COL, how="left")

    assert list(sub.columns) == SUBMISSION_COLUMNS, f"제출 컬럼 오류: {list(sub.columns)}"
    assert len(sub) == N_TEST, f"제출 행 수 {len(sub)} != {N_TEST}"
    assert sub[ID_COL].tolist() == sample[ID_COL].tolist(), "제출 ID 순서가 sample_submission과 다릅니다."
    assert not sub[TARGET_COL].isna().any(), "제출에 NaN이 있습니다."
    assert sub[TARGET_COL].between(0, 1).all(), "제출 값이 0~1 범위를 벗어났습니다."

    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    path = SUBMISSION_DIR / f"{exp_id}.csv"
    sub.to_csv(path, index=False)
    print(f"저장: {path}")
    print(f"lookup hit: {int(hit.sum())} / {N_TEST} (예상 {N_TEST_LOOKUP})")
    print("안내: 리더보드 제출은 팀 전체 하루 4회 제한입니다.")
    return path

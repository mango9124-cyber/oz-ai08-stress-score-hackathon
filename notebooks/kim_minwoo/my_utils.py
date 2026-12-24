"""내 노트북에서 여러 번 쓰는 함수를 여기 모아두세요. 노트북에서 `from my_utils import 함수명`으로 불러옵니다.
(노트북과 같은 폴더라 경로 설정이 필요 없습니다.) src/는 팀 공용이니 수정하지 마세요.

[목차]
1. 피처 (행 단위, 누수 없음)      add_work_band, add_work_status, add_overwork, add_working_age, mw_filled
2. 모델 (템플릿 셀 5의 my_model용)  lgbm_model, catboost_model, HourMedianRegressor,
                                   ExaoneBandRegressor, RidgeExaoneBlend (K08·K09)
3. 짝 관련 (train 안에서만 사용)    twin_lookup, make_twin_groups
4. 점검·기록                       mae, check_submission, public_from_nonmatch, per_hour_table

[주의] test 행끼리 비교하는 함수(예: test 안에서 짝 찾기)는 누수 판정을 받았으므로 넣지 않았습니다.
"""
import numpy as np
import pandas as pd

PAIR_CAT = ["gender", "activity", "smoke_status", "medical_history",
            "family_medical_history", "sleep_pattern", "edu_level"]
PAIR_NUM = ["age", "height", "weight", "cholesterol", "systolic_blood_pressure",
            "diastolic_blood_pressure", "glucose", "bone_density"]


# =============================================================================
# 1. 피처 — 전부 "한 행만 보고" 계산하므로 my_features() 안에서 써도 누수 없음
# =============================================================================
def mw_filled(df: pd.DataFrame) -> pd.Series:
    """mean_working 결측(미성년·은퇴 = 근로 대상 아님)을 0으로 채운 Series.

    load_data()는 NaN을 유지하므로, 원본 실험(K01~K03)을 재현할 때 사용합니다.
    """
    return df["mean_working"].fillna(0)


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


def add_work_status(df: pd.DataFrame) -> pd.DataFrame:
    """나이로 근로 상태를 추가 (범주형 문자열). K01·K02에서 사용.

    18세 이하 → "minor", 66세 이상 → "retired", 그 외 → "working"
    mean_working 결측 행과 정확히 일치합니다 (minor 54 + retired 978 = 결측 1,032행).
    """
    out = df.copy()
    out["work_status"] = np.select([out["age"] <= 18, out["age"] >= 66],
                                   ["minor", "retired"], default="working")
    return out


def add_overwork(df: pd.DataFrame, threshold: float = 11) -> pd.DataFrame:
    """근무시간이 threshold 이상이면 1 (기본 11시간 ≈ 주 55시간, WHO/ILO 기준). K01·K02에서 사용."""
    out = df.copy()
    out["overwork"] = (mw_filled(out) >= threshold).astype(int)
    return out


def add_working_age(df: pd.DataFrame) -> pd.DataFrame:
    """근무시간 > 0 이면 1. K03에서 사용.

    참고: load_data()가 이미 working_age를 추가해 주므로, 템플릿에서는 보통 다시 만들 필요 없습니다.
    """
    out = df.copy()
    out["working_age"] = (mw_filled(out) > 0).astype(int)
    return out


# =============================================================================
# 2. 모델 — 템플릿 셀 5의 my_model()에서 "새 모델"을 돌려줄 때 사용 (fit은 run_two_track이 함)
# =============================================================================
def lgbm_model(cat_cols=(), **params):
    """LightGBM + 범주형 숫자 변환을 Pipeline으로 묶어 반환.

    예) return lgbm_model(["work_status"], num_leaves=4, min_child_samples=100,
                          learning_rate=0.02, n_estimators=225)
    objective를 안 주면 LightGBM 기본값(L2). MAE로 하려면 objective="mae".
    """
    from lightgbm import LGBMRegressor
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OrdinalEncoder

    params = {"random_state": 42, "verbose": -1, **params}
    reg = LGBMRegressor(**params)
    if not cat_cols:
        return reg
    enc = ColumnTransformer([("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                              unknown_value=-1), list(cat_cols))], remainder="passthrough")
    return Pipeline([("enc", enc), ("reg", reg)])


def catboost_model(cat_cols=(), **params):
    """CatBoost (범주형을 글자 그대로 받음). 기본 손실 MAE.

    예) return catboost_model(["work_status"], depth=4, iterations=142)
    my_features에서 범주형 컬럼을 바꾸면 cat_cols도 같이 맞춰야 합니다.
    """
    from catboost import CatBoostRegressor

    params = {"loss_function": "MAE", "learning_rate": 0.03, "random_seed": 42,
              "verbose": 0, "allow_writing_files": False, **params}
    if cat_cols:
        params["cat_features"] = list(cat_cols)
    return CatBoostRegressor(**params)


class HourMedianRegressor:
    """근무시간별 정답 중앙값을 그대로 예측하는 가장 단순한 모델 (MAE에서 이론상 최적인 형태).

    우리 실험 결론: 이 데이터에서는 이 모델이 트리 모델과 거의 같거나 더 좋았음.
    fold마다 학습 데이터로만 중앙값 표를 만드므로 누수 없음.
    예) def my_model(): return HourMedianRegressor()
    """

    def __init__(self, col: str = "mean_working"):
        self.col = col

    def fit(self, X, y):
        hours = pd.Series(np.asarray(X[self.col].fillna(0)))
        self.table_ = pd.Series(np.asarray(y)).groupby(hours.values).median()
        self.global_ = float(np.median(y))   # 학습에 없던 근무시간이 나오면 전체 중앙값
        return self

    def predict(self, X):
        hours = pd.Series(np.asarray(X[self.col].fillna(0)))
        return hours.map(self.table_).fillna(self.global_).values

    def get_params(self, deep=True):   # sklearn 호환 (clone 등)
        return {"col": self.col}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self


# --- EXAONE Tabular (K08·K09) ------------------------------------------------
# 사전학습 모델 EXAONE Tabular 1.0 (LG AI Research). `pip install exaonetabular` 필요.
# 처음 쓸 때 가중치(약 85MB)를 허깅페이스에서 내려받음. 가중치 라이선스 EXAONE 1.2-NC (비상업, 출처 표기).
# 입력은 work_band(0~3) 한 열만 가정: 구간별 예측값 4개를 한 번 계산해 표로 두고 각 행에 붙임.
# → 한 행의 예측이 다른 예측 대상 행의 영향을 받지 않음 (누수 없음).
N_BANDS = 4          # add_work_band의 구간 수 (결측·4~6·7~10·11+)
_EXAONE_NET = None
_EXAONE_CACHE = {}   # 같은 학습 데이터면 다시 계산하지 않음 (K08·K09 비교 시간 절약)


def _exaone_net():
    """가중치는 한 번만 불러와 재사용 (fold마다 fit으로 학습 데이터만 새로 넣음). Mac은 CPU."""
    global _EXAONE_NET
    if _EXAONE_NET is None:
        from exaonetabular import EXAONETabularRegressor
        _EXAONE_NET = EXAONETabularRegressor.from_pretrained(device="cpu", compute_dtype="float32")
    return _EXAONE_NET


def exaone_band_table(X, y) -> np.ndarray:
    """학습 데이터(X: work_band 한 열, y: 정답)로 EXAONE을 맞추고 구간별 예측값 4개를 반환 (0~1 clip).

    설정은 공식 기본값 그대로 (앙상블 8, seed 0, 분위수 평균 예측).
    """
    X_, y_ = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    key = (X_.tobytes(), y_.tobytes())
    if key not in _EXAONE_CACHE:
        reg = _exaone_net()
        reg.fit(X_, y_, categorical_mask=np.array([True]))
        bands = np.arange(N_BANDS, dtype=float).reshape(-1, 1)
        _EXAONE_CACHE[key] = np.clip(reg.predict(bands), 0, 1)
    return _EXAONE_CACHE[key]


def _band_index(X) -> np.ndarray:
    return np.asarray(X)[:, 0].astype(int)


class ExaoneBandRegressor:
    """K08: work_band 구간별 EXAONE 예측값을 그대로 돌려주는 모델.

    예) def my_features(df): return add_work_band(df)[["work_band"]]
        def my_model(): return ExaoneBandRegressor()
    결과 (2026-12-23): Hybrid 0.1441 · Group 0.2441 — 팀원 2차 Ridge·6차 TabPFN과 사실상 같음.
    """

    def fit(self, X, y):
        self.table_ = exaone_band_table(X, y)
        self.n_features_in_ = 1
        return self

    def predict(self, X):
        return self.table_[_band_index(X)]

    def get_params(self, deep=True):
        return {}

    def set_params(self, **p):
        return self


class RidgeExaoneBlend:
    """K09: Ridge(구간 원핫, alpha=1, 팀원 2차 설정) 50% + EXAONE 50%. 입력은 work_band 한 열.

    결과 (2026-12-23): K08과 점수 동일. 구간별 값 차이가 0.006 이하라 섞는 효과 없음.
    ridge_table_·exaone_table_·table_로 구간별 값을 비교할 수 있음.
    """

    def __init__(self, alpha: float = 1.0, weight: float = 0.5):
        self.alpha = alpha
        self.weight = weight      # EXAONE 비중

    def fit(self, X, y):
        from sklearn.linear_model import Ridge

        onehot = np.eye(N_BANDS)
        self.ridge_table_ = (Ridge(alpha=self.alpha)
                             .fit(onehot[_band_index(X)], np.asarray(y, dtype=float))
                             .predict(onehot))
        self.exaone_table_ = exaone_band_table(X, y)
        self.table_ = np.clip((1 - self.weight) * self.ridge_table_
                              + self.weight * self.exaone_table_, 0, 1)
        self.n_features_in_ = 1
        return self

    def predict(self, X):
        return self.table_[_band_index(X)]

    def get_params(self, deep=True):
        return {"alpha": self.alpha, "weight": self.weight}

    def set_params(self, **p):
        for k, v in p.items():
            setattr(self, k, v)
        return self


# =============================================================================
# 3. 짝 관련 — 분석용. ref는 반드시 학습(train) 데이터여야 함
#    (팀 공용 run_two_track이 같은 일을 하므로, 따로 분석할 때만 사용)
# =============================================================================
def twin_lookup(ref: pd.DataFrame, ref_y, query: pd.DataFrame, threshold: float = 0.3):
    """query 각 행의 짝을 ref(train)에서 찾아 정답을 반환. 짝이 없으면 NaN.

    짝 기준: 범주형 7개 일치 + 수치 8개(ref 통계로 표준화, ddof=0)의 최대 차이 < threshold
    거리 기준값(0.3)·표준화(ddof=0)는 팀 규칙(src/twins.py)과 같음.
    단, 팀 공용은 범주형 조건 없이 유클리드 거리를 쓰므로 결과가 완전히 같지는 않음 (분석용).
    query 행은 한 행씩 독립적으로 처리 (다른 query 행을 보지 않음).
    """
    ref_y = np.asarray(ref_y)
    mu, sd = ref[PAIR_NUM].mean(), ref[PAIR_NUM].std(ddof=0)
    zr = ((ref[PAIR_NUM] - mu) / sd).values
    zq = ((query[PAIR_NUM] - mu) / sd).values
    kr = ref[PAIR_CAT].fillna("NA").astype(str).agg("|".join, axis=1).values
    kq = query[PAIR_CAT].fillna("NA").astype(str).agg("|".join, axis=1).values
    index = {}
    for i, k in enumerate(kr):
        index.setdefault(k, []).append(i)
    out = np.full(len(query), np.nan)
    for j, k in enumerate(kq):
        cand = index.get(k)
        if not cand:
            continue
        d = np.abs(zr[cand] - zq[j]).max(axis=1)
        if d.min() < threshold:
            out[j] = ref_y[np.array(cand)[d < threshold]].mean()
    return out


def make_twin_groups(df: pd.DataFrame, threshold: float = 0.3) -> np.ndarray:
    """train 안에서 짝끼리 같은 번호를 붙인 배열 (GroupKFold의 groups로 사용). train에만 쓰세요.

    거리 기준값(0.3)·표준화(ddof=0)는 팀 규칙과 같음. 범주형 일치 + 최대 차이 기준이라
    팀 공용(유클리드 거리)과 묶이는 결과가 조금 다를 수 있음 (분석용).
    """
    z = ((df[PAIR_NUM] - df[PAIR_NUM].mean()) / df[PAIR_NUM].std(ddof=0)).values
    key = df[PAIR_CAT].fillna("NA").astype(str).agg("|".join, axis=1)
    parent = np.arange(len(df))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for idx in df.groupby(key).indices.values():
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if np.abs(z[idx[a]] - z[idx[b]]).max() < threshold:
                    parent[root(idx[a])] = root(idx[b])
    return np.array([root(i) for i in range(len(df))])


# =============================================================================
# 4. 점검·기록
# =============================================================================
def mae(y_true, y_pred) -> float:
    """평균 절대 오차 (대회 평가 지표)."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def check_submission(sub: pd.DataFrame, sample: pd.DataFrame) -> None:
    """제출 파일 형식 점검: 3,000행, 열 이름, ID 순서, 결측, 0~1 범위. 문제 있으면 에러."""
    assert list(sub.columns) == ["ID", "stress_score"], f"열 이름 확인: {list(sub.columns)}"
    assert len(sub) == len(sample) == 3000, f"행 수 확인: {len(sub)}"
    assert (sub["ID"].values == sample["ID"].values).all(), "ID 순서가 sample_submission과 다름"
    assert sub["stress_score"].notna().all(), "결측값 있음"
    assert sub["stress_score"].between(0, 1).all(), "0~1 범위를 벗어난 값 있음"
    print("제출 파일 점검 통과: 3000행 · ID 순서 일치 · 결측 0 · 범위 0~1")


def public_from_nonmatch(nonmatch_mae: float, nonmatch_ratio: float = 1548 / 3000) -> float:
    """짝이 없는 행의 MAE(GroupKFold 점수 등)로 퍼블릭을 대략 환산.

    짝 1,452행은 오차 0이라 가정 → 퍼블릭 ≈ 0.516 × 짝 없는 행 MAE
    주의: 퍼블릭은 1,500행 표본이라 운에 따라 표준편차 약 0.004 흔들림.
    """
    return nonmatch_mae * nonmatch_ratio


def per_hour_table(df: pd.DataFrame, y=None, pred=None) -> pd.DataFrame:
    """근무시간별 인원·정답 중앙값(·예측 평균)을 표로. 모델이 근무시간을 어떻게 쓰는지 볼 때 사용."""
    hours = mw_filled(df)
    data = {"인원": hours.groupby(hours).size()}
    if y is not None:
        data["정답 중앙값"] = pd.Series(np.asarray(y), index=df.index).groupby(hours).median()
    if pred is not None:
        data["예측 평균"] = pd.Series(np.asarray(pred), index=df.index).groupby(hours).mean()
    return pd.DataFrame(data).round(3)

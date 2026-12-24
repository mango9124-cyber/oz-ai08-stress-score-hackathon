# -*- coding: utf-8 -*-
"""
==========================================================================================
 스트레스 지수 예측 해커톤 - 팀 최종 제출 코드
 팀원: 이예림 · 최민주 · 김민우
 채택 모델: 실험 L06 (원본 실험: notebooks/lee_yerim/exp06_tabpfn_v2_workband.ipynb)
 TabPFN v2(사전학습 모델) + work_band 단독 피처 + 쌍둥이 짝 조회(train 최근접 이웃) 하이브리드
 Public MAE 0.1251149094
==========================================================================================

[1] 개발 환경 (Score 재현에 사용한 환경)
    - OS     : macOS 26.6.2 (Apple Silicon, arm64)
    - 연산 장치: Apple GPU (MPS) - TabPFN device="auto"가 MPS를 선택
    - Python : 3.11.16
    - 라이브러리: tabpfn==10.5.0, torch==2.16.0, scikit-learn==1.9.1, numpy==2.4.6, pandas==3.1.2
      설치: pip install tabpfn==10.5.0 torch==2.16.0 scikit-learn==1.9.1 numpy==2.4.6 pandas==3.1.2

[2] 재현 관련 값
    - Random Seed : RANDOM_STATE = 42 (TabPFN random_state)
    - TabPFN 하이퍼파라미터: 버전 V2 기본값, n_estimators="auto"(이 데이터에서 8로 결정),
      inference_precision="auto", output_type="mean"(예측 분포의 평균)
    - 짝 조회: 수치 8개 표준화(train 평균·표준편차, ddof=0), 최근접 1개, 거리 < 0.3
    - 연산 장치 차이: CPU에서 실행하면 행별 예측이 최대 6.4e-4(평균 1.6e-4) 달라질 수 있음
      (부동소수점 연산 차이, CPU 자체는 실행할 때마다 동일). MPS에서는 제출 파일과 완전히 동일.

[3] 사용한 사전학습 모델 (Built with PriorLabs-TabPFN)
    - 모델  : TabPFN v2 회귀 모델 (tabpfn-v2-regressor.ckpt, 44,390,977 bytes)
    - 다운로드: https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor.ckpt
      (tabpfn 라이브러리가 첫 실행 시 자동으로 받음, 로그인 불필요)
      SHA-256: 2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736
    - 논문  : Hollmann, N. et al. "Accurate predictions on small data with a tabular foundation model."
              Nature 637, 319-326 (2025). https://doi.org/10.1038/s41586-024-08328-6
    - 코드  : https://github.com/PriorLabs/TabPFN (Apache-2.0)
    - 라이선스: Prior Labs License 1.1 (Apache 2.0 + 출처 표기 조항)
              https://huggingface.co/Prior-Labs/TabPFN-v2-reg/blob/main/LICENSE.txt
    - 사전학습 가중치는 고정해서 사용했고, 대회 데이터로 가중치를 다시 학습하지 않음(in-context 학습).
    - 외부 데이터는 사용하지 않음(대회 제공 train.csv만 사용).

[4] Data Leakage 점검 (test 데이터는 볼 수 없다는 전제)
    - 모든 fit(TabPFN, 짝 조회 표준화·최근접 이웃)은 train으로만 수행. test는 predict만.
    - 전처리·파생변수는 모두 행 단위(다른 행 정보 사용 없음):
        bone_density 음수 → 0, work_band = 근로시간 고정 경계(결측 / 4~6 / 7~10 / 11시간 이상)
    - work_band 경계 근거(train만): train 평균 점수가 6시간 0.315 → 7시간 0.466,
      10시간 0.468 → 11시간 0.596으로 크게 바뀜.
    - 짝 거리 기준 0.3 근거(train만): train 내부 최근접 거리 0.3 미만 1,542행은 짝끼리 점수 100% 일치,
      0.3~0.5는 13행뿐인 빈 구간.
    - test끼리 비교·평균·그룹화 없음, test의 행 개수·index·통계·짝 비율을 사용하지 않음.
      TabPFN은 test 행마다 독립적으로 예측함(행 순서를 섞거나 한 행씩 예측해도 결과 동일 확인).
    - ID는 피처로 사용하지 않음(train 행 순서 고정용 정렬·제출 ID 순서 맞추기에만 사용, test는 정렬 안 함).

[5] 실행 방법
    폴더 구성:  ./data/train.csv, ./data/test.csv, ./data/sample_submission.csv
    실행     :  python final_submission.py   (data 폴더가 있는 위치에서 실행)
                저장소 안에서는 루트에서: python final/final_submission.py
    결과     :  ./data/submission.csv
==========================================================================================
"""

# ------------------------------------------------------------------------------------------
# 0. 라이브러리 불러오기
# ------------------------------------------------------------------------------------------
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from tabpfn import TabPFNRegressor
from tabpfn.constants import ModelVersion

# ------------------------------------------------------------------------------------------
# 1. 경로와 상수 (데이터 입·출력 경로: ./data)
# ------------------------------------------------------------------------------------------
# 실행 위치 기준 ./data 폴더 (팀 저장소의 final/ 안에서 실행했을 때는 한 단계 위 ../data)
DATA_DIR = Path("./data") if Path("./data").exists() else Path("../data")

TRAIN_PATH = DATA_DIR / "train.csv"                    # 입력
TEST_PATH = DATA_DIR / "test.csv"                      # 입력
SAMPLE_PATH = DATA_DIR / "sample_submission.csv"       # 입력(제출 양식)
OUTPUT_PATH = DATA_DIR / "submission.csv"               # 출력(제출 파일)

RANDOM_STATE = 42
ID_COL, TARGET_COL = "ID", "stress_score"
TWIN_COLS = ["age", "height", "weight", "cholesterol", "systolic_blood_pressure",
             "diastolic_blood_pressure", "glucose", "bone_density"]  # 짝 조회용 수치 8개
TWIN_DIST_THRESHOLD = 0.3


# ------------------------------------------------------------------------------------------
# 2. 데이터 불러오기 + 행 단위 전처리
# ------------------------------------------------------------------------------------------
def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")
    df["bone_density"] = df["bone_density"].clip(lower=0)              # 음수 → 0 (행 단위)
    return df


def add_work_band(df: pd.DataFrame) -> pd.DataFrame:
    """mean_working → 4구간(고정 경계, 행 단위). 결측(18세 이하·66세 이상) 0 / 4~6h 1 / 7~10h 2 / 11h+ 3"""
    mw = df["mean_working"]
    band = np.select([mw.isna(), mw >= 11, mw >= 7, mw >= 4], [0, 3, 2, 1], default=1)
    return pd.DataFrame({"work_band": band.astype(int)}, index=df.index)


# ------------------------------------------------------------------------------------------
# 3. 쌍둥이 짝 조회: train으로만 fit, test는 행마다 train 최근접 이웃만 찾음
# ------------------------------------------------------------------------------------------
class TwinLookup:
    def fit(self, train_df: pd.DataFrame, y: np.ndarray) -> "TwinLookup":
        X = train_df[TWIN_COLS].to_numpy(dtype=float)
        self.mean_ = X.mean(axis=0)                                     # train 평균
        self.std_ = np.where(X.std(axis=0, ddof=0) == 0, 1.0, X.std(axis=0, ddof=0))  # train 표준편차
        self.y_ = np.asarray(y, dtype=float)
        self.nn_ = NearestNeighbors(n_neighbors=1).fit((X - self.mean_) / self.std_)
        return self

    def predict(self, query_df: pd.DataFrame):
        Q = (query_df[TWIN_COLS].to_numpy(dtype=float) - self.mean_) / self.std_
        dist, idx = self.nn_.kneighbors(Q, n_neighbors=1)
        hit = dist[:, 0] < TWIN_DIST_THRESHOLD                          # 짝 있음
        return hit, self.y_[idx[:, 0]]


# ------------------------------------------------------------------------------------------
# 4. 학습 → 추론 → 제출 파일 저장
# ------------------------------------------------------------------------------------------
def main():
    train = load(TRAIN_PATH).sort_values(ID_COL).reset_index(drop=True)  # train만 ID순 정렬(학습 행 순서 고정용)
    test = load(TEST_PATH)                                                # test는 파일 그대로(정렬 안 함)
    y = train[TARGET_COL].to_numpy(dtype=float)

    # 4-1. TabPFN v2: train의 work_band와 정답으로만 fit
    #      ignore_pretraining_limits=True: GPU가 없는 PC(CPU)에서도 3,000행을 오류 없이 실행하기 위한 설정
    model = TabPFNRegressor.create_default_for_version(
        ModelVersion.V2, random_state=RANDOM_STATE, device="auto", ignore_pretraining_limits=True)
    model.fit(add_work_band(train), y)
    model_pred = model.predict(add_work_band(test), output_type="mean")

    # 4-2. 하이브리드: train에 짝이 있으면 짝의 정답, 없으면 TabPFN 예측
    hit, twin_value = TwinLookup().fit(train, y).predict(test)
    pred = np.clip(np.where(hit, twin_value, model_pred), 0, 1)

    # 4-3. sample_submission의 ID 순서에 맞춰 저장
    sample = pd.read_csv(SAMPLE_PATH, encoding="utf-8")
    sub = sample[[ID_COL]].merge(pd.DataFrame({ID_COL: test[ID_COL], TARGET_COL: pred}), on=ID_COL, how="left")
    assert sub[ID_COL].tolist() == sample[ID_COL].tolist(), "제출 ID 순서 불일치"
    assert sub[TARGET_COL].notna().all() and sub[TARGET_COL].between(0, 1).all(), "예측값 오류"
    sub.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print(f"저장 완료: {OUTPUT_PATH}  (사용 장치: {model.devices_})")


if __name__ == "__main__":
    main()

"""
exp_common.py — 1~3차 실험 공통 함수

구성
- 데이터 불러오기 / 실행 인자
- 쌍둥이(짝) 판정: v1(1·2차), v2(3차)
- 검증: GroupKFold(쌍둥이를 같은 fold로 묶음), 하이브리드 KFold 시뮬레이션
- 제출 파일·모델·지표 저장

데이터 누수 방지 원칙
- 표준화 평균·표준편차, 인코더, 모델은 모두 train에만 fit합니다.
- test 행은 자기 값으로 train에서만 최근접 이웃을 찾습니다(test끼리 비교하지 않음).
- 짝 판정 규칙과 거리 기준 0.3은 train 내부 쌍둥이 분석으로 정했습니다.

저장 위치
- 결과(제출 csv, 모델 .joblib, 지표 json)는 이 파일 옆 outputs/에 저장합니다.
  notebooks/*/outputs/는 .gitignore 대상이라 git에 올라가지 않습니다(팀 규칙).
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

TARGET = 'stress_score'
NUM8 = ['height', 'weight', 'glucose', 'cholesterol',
        'systolic_blood_pressure', 'diastolic_blood_pressure', 'bone_density', 'age']
NUM7 = NUM8[:-1]                      # 나이 제외
CATS = ['gender', 'activity', 'smoke_status', 'medical_history',
        'family_medical_history', 'sleep_pattern', 'edu_level']
DIST_THRESHOLD = 0.3                  # train 쌍둥이 분석으로 확정한 거리 기준
OUT_DIR = Path(__file__).resolve().parent / 'outputs'   # git 제외 폴더


# ---------------------------------------------------------------- 데이터
def find_root() -> Path:
    """data 폴더가 있는 프로젝트 루트를 찾습니다."""
    p = Path.cwd()
    for cand in [p, *p.parents]:
        if (cand / 'data').exists():
            return cand
    return p


def parse_args(description: str):
    root = find_root()
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument('--train', default=str(root / 'data' / 'train.csv'))
    ap.add_argument('--test', default=str(root / 'data' / 'test.csv'))
    ap.add_argument('--sample', default=str(root / 'data' / 'sample_submission.csv'))
    ap.add_argument('--out_dir', default=str(OUT_DIR))
    return ap.parse_args()


def load_data(args):
    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    sample = pd.read_csv(args.sample)
    assert (sample['ID'].values == test['ID'].values).all(), 'sample_submission과 test의 ID 순서가 다릅니다'
    return train, test, sample


# ---------------------------------------------------------------- 짝 판정
class TwinMatcherV1:
    """1·2차 규칙: 수치 8개(나이 포함)를 train 기준으로 표준화 → 같은 성별 중 최근접, 거리 < 0.3"""
    name = 'v1_num8_gender'

    def fit(self, train: pd.DataFrame):
        self.mu, self.sd = train[NUM8].mean(), train[NUM8].std()      # train 통계만
        self.Z = self._z(train)
        self.key = train['gender'].astype(str).to_numpy(object)
        self.y = train[TARGET].to_numpy(float)
        return self

    def _z(self, df):
        return ((df[NUM8] - self.mu) / self.sd).to_numpy(float)

    def nearest(self, df, exclude_self=False):
        Zq, kq = self._z(df), df['gender'].astype(str).to_numpy(object)
        idx, dist = np.full(len(df), -1), np.full(len(df), np.inf)
        for k in np.unique(kq):
            q = np.where(kq == k)[0]; c = np.where(self.key == k)[0]
            if len(c) == 0:
                continue
            d = np.sqrt(((Zq[q, None, :] - self.Z[None, c, :]) ** 2).sum(-1))
            if exclude_self:
                d[q[:, None] == c[None, :]] = np.inf
            j = d.argmin(1); idx[q] = c[j]; dist[q] = d[np.arange(len(q)), j]
        return idx, dist


class TwinMatcherV2:
    """3차 규칙: 범주형 7개(성별 포함)가 모두 같은 train 행 중, 나이를 뺀 수치 7개 거리로 최근접, 거리 < 0.3
    근거(train 내부): 쌍둥이끼리 범주형은 100% 같고, 나이·근로시간에만 잡음이 있음 → 774쌍, 점수 일치 100%"""
    name = 'v2_cat_equal_num7'

    def fit(self, train: pd.DataFrame):
        self.mu, self.sd = train[NUM7].mean(), train[NUM7].std()      # train 통계만
        self.Z = self._z(train)
        self.key = self._key(train)
        self.y = train[TARGET].to_numpy(float)
        self.groups = {}
        for i, k in enumerate(self.key):
            self.groups.setdefault(k, []).append(i)
        self.groups = {k: np.array(v) for k, v in self.groups.items()}
        return self

    def _z(self, df):
        return ((df[NUM7] - self.mu) / self.sd).to_numpy(float)

    @staticmethod
    def _key(df):
        return df[CATS].fillna('NA').astype(str).agg('|'.join, axis=1).to_numpy(object)

    def nearest(self, df, exclude_self=False):
        Zq, kq = self._z(df), self._key(df)
        idx, dist = np.full(len(df), -1), np.full(len(df), np.inf)
        for i in range(len(df)):
            c = self.groups.get(kq[i])
            if c is None:
                continue
            d = np.sqrt(((self.Z[c] - Zq[i]) ** 2).sum(1))
            if exclude_self:
                d[c == i] = np.inf
            j = d.argmin(); idx[i], dist[i] = c[j], d[j]
        return idx, dist


def train_twin_pairs(train, matcher, thr=DIST_THRESHOLD):
    """train 내부 쌍둥이: pair[i] = 짝의 행 번호(없으면 -1)"""
    idx, dist = matcher.nearest(train, exclude_self=True)
    pair = np.where(dist < thr, idx, -1)
    return pair


def twin_groups(pair):
    n = len(pair)
    return np.where(pair >= 0, np.minimum(np.arange(n), pair), np.arange(n))


# ---------------------------------------------------------------- 검증
def group_folds(groups, k=5, seed=0):
    """GroupKFold(무작위 그룹 배정): 쌍둥이는 항상 같은 fold → 검증 행은 모두 '짝 없는 행'과 같은 조건"""
    ug, inv = np.unique(groups, return_inverse=True)
    f = np.random.default_rng(seed).permutation(len(ug)) % k
    return f[inv]


def hybrid_folds(pair, k=5, target=0.483, seed=0):
    """하이브리드 KFold: 쌍둥이 일부를 다른 fold로 갈라놓아 검증 매칭률을 target에 맞춤.
    target은 검증 설계용 값이며 예측값에는 쓰이지 않습니다."""
    n = len(pair); rng = np.random.default_rng(seed); fold = -np.ones(n, int)
    pairs = [(i, p) for i, p in enumerate(pair) if p > i]; rng.shuffle(pairs)
    n_split = int(round(target * n / 2))
    for c, (a, b) in enumerate(pairs):
        fa = rng.integers(k)
        if c < n_split:
            fold[a] = fa; fold[b] = (fa + rng.integers(1, k)) % k
        else:
            fold[a] = fold[b] = fa
    rest = np.where(fold < 0)[0]
    fold[rest] = rng.permutation(np.arange(len(rest)) % k)
    return fold


def run_cv(train, pair, fit_predict, seeds=(0, 1, 2), k=5, hybrid_target=0.483):
    """fit_predict(df_tr, y_tr, df_va) -> 예측값.  예측은 0~1로 자릅니다."""
    y = train[TARGET].to_numpy(float); groups = twin_groups(pair)
    gk, hy_unm, hy_tot, hy_ratio = [], [], [], []
    for s in seeds:
        # GroupKFold
        f = group_folds(groups, k, s); p = np.zeros(len(y))
        for j in range(k):
            t, v = f != j, f == j
            p[v] = fit_predict(train[t], y[t], train[v])
        gk.append(np.abs(np.clip(p, 0, 1) - y).mean())
        # 하이브리드 KFold: 짝이 학습 fold에 있으면 그 정답을 사용, 없으면 모델
        f = hybrid_folds(pair, k, hybrid_target, s); p = np.zeros(len(y)); mt = np.zeros(len(y), bool)
        for j in range(k):
            t = f != j; v = np.where(f == j)[0]
            m = (pair[v] >= 0) & (f[np.clip(pair[v], 0, None)] != j)
            mt[v[m]] = True; p[v[m]] = y[pair[v[m]]]
            u = v[~m]; p[u] = fit_predict(train[t], y[t], train.iloc[u])
        e = np.abs(np.clip(p, 0, 1) - y)
        hy_unm.append(e[~mt].mean()); hy_tot.append(e.mean()); hy_ratio.append(mt.mean())
    return {
        'groupkfold_mae': float(np.mean(gk)), 'groupkfold_sd': float(np.std(gk)),
        'hybrid_unmatched_mae': float(np.mean(hy_unm)),
        'hybrid_total_mae': float(np.mean(hy_tot)), 'hybrid_total_sd': float(np.std(hy_tot)),
        'hybrid_match_ratio': float(np.mean(hy_ratio)), 'seeds': list(seeds),
    }


# ---------------------------------------------------------------- 제출·저장
def predict_hybrid(matcher, test, model_pred):
    """test 행마다 train에서 최근접 이웃을 찾아 거리 < 0.3이면 그 정답, 아니면 모델 예측"""
    idx, dist = matcher.nearest(test)
    matched = dist < DIST_THRESHOLD
    pred = np.where(matched, matcher.y[np.clip(idx, 0, None)], model_pred)
    return np.clip(pred, 0, 1), matched


def save_all(exp_name, out_dir, sample, pred, artifacts, metrics):
    out = Path(out_dir) / exp_name; out.mkdir(parents=True, exist_ok=True)
    sub = sample.copy(); sub[TARGET] = pred
    sub.to_csv(out / f'{exp_name}_submission.csv', index=False)
    joblib.dump(artifacts, out / f'{exp_name}_model.joblib')
    with open(out / f'{exp_name}_metrics.json', 'w', encoding='utf-8') as fp:
        json.dump(metrics, fp, ensure_ascii=False, indent=2)
    print(f'\n저장 위치: {out}')
    for k, v in metrics.items():
        print(f'  {k}: {v}')

"""쌍둥이(복제 쌍) 그룹 만들기와 train 짝 조회. train(또는 학습 fold)만 fit에 사용한다."""
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.config import TWIN_COLS, TWIN_DIST_THRESHOLD


def _standardize(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    std = np.where(std == 0, 1.0, std)
    return (values - mean) / std


def make_groups(train_df: pd.DataFrame) -> np.ndarray:
    """train만 입력. 표준화(ddof=0) 후 반경 TWIN_DIST_THRESHOLD 안의 이웃을 union-find로 묶는다."""
    X = train_df[TWIN_COLS].to_numpy(dtype=float)
    Z = _standardize(X, X.mean(axis=0), X.std(axis=0, ddof=0))
    nn = NearestNeighbors(radius=TWIN_DIST_THRESHOLD).fit(Z)
    neighbors = nn.radius_neighbors(Z, return_distance=False)

    parent = np.arange(len(Z))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, nbrs in enumerate(neighbors):
        for j in nbrs:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)

    roots = np.array([find(i) for i in range(len(Z))])
    _, groups = np.unique(roots, return_inverse=True)  # 0..G-1 연속 번호
    return groups.astype(int)


class TwinLookup:
    """train(또는 학습 fold)로 fit, 다른 데이터에서는 predict만."""

    def fit(self, train_df: pd.DataFrame, y) -> "TwinLookup":
        X = train_df[TWIN_COLS].to_numpy(dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0, ddof=0)
        self.y_ = np.asarray(y, dtype=float)
        self.nn_ = NearestNeighbors(n_neighbors=1).fit(_standardize(X, self.mean_, self.std_))
        return self

    def predict(self, query_df: pd.DataFrame):
        Q = _standardize(query_df[TWIN_COLS].to_numpy(dtype=float), self.mean_, self.std_)
        dist, idx = self.nn_.kneighbors(Q, n_neighbors=1)
        hit = dist[:, 0] < TWIN_DIST_THRESHOLD
        value = np.where(hit, self.y_[idx[:, 0]], np.nan)
        return hit, value

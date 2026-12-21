"""실행: python -m src.make_folds — 쌍둥이 그룹 검증 후 data/folds.csv 저장."""
import pandas as pd

from src.config import (FOLDS_PATH, GROUP_COL, N_TEST_LOOKUP, N_TWIN_PAIRS, N_TWIN_ROWS,
                        TARGET_COL, TEST_PATH, TRAIN_PATH)
from src.preprocess import apply_team_rules, basic_clean
from src.splits import save_folds
from src.twins import TwinLookup, make_groups


def main():
    train = apply_team_rules(basic_clean(pd.read_csv(TRAIN_PATH), is_train=True))
    test = apply_team_rules(basic_clean(pd.read_csv(TEST_PATH), is_train=False))

    groups = make_groups(train)
    sizes = pd.Series(groups).value_counts()
    multi = sizes[sizes >= 2]
    n_rows = int(multi.sum())
    print(f"쌍둥이 그룹(크기≥2): {len(multi)}개, {n_rows}행")
    assert len(multi) == N_TWIN_PAIRS, f"그룹 수 {len(multi)} != {N_TWIN_PAIRS}"
    assert n_rows == N_TWIN_ROWS, f"그룹 행 수 {n_rows} != {N_TWIN_ROWS}"
    nunique = train.groupby(groups)[TARGET_COL].nunique()
    assert (nunique == 1).all(), "같은 그룹 안의 stress_score가 다릅니다."
    print("같은 그룹 안 stress_score 동일: OK")

    folds = save_folds()
    print(f"저장: {FOLDS_PATH}")

    split_group = int((folds.groupby(GROUP_COL)["fold_group"].nunique() > 1).sum())
    print(f"(a) group 모드에서 다른 fold로 갈라진 그룹 수: {split_group}")
    assert split_group == 0

    multi_ids = set(multi.index)
    in_multi = folds[folds[GROUP_COL].isin(multi_ids)]
    split_hybrid = int((in_multi.groupby(GROUP_COL)["fold_hybrid"].nunique() > 1).sum())
    print(f"(b) hybrid 모드에서 갈라진 쌍 수(정보용): {split_hybrid} / {len(multi)}")

    print("(c) 모드별 fold 행 수")
    for col in ["fold_hybrid", "fold_group"]:
        print(f"    {col}: {folds[col].value_counts().sort_index().to_dict()}")

    hit, _ = TwinLookup().fit(train, train[TARGET_COL]).predict(test)
    print(f"(d) train 전체로 fit한 TwinLookup의 test hit 수: {int(hit.sum())}")
    assert int(hit.sum()) == N_TEST_LOOKUP, f"hit {int(hit.sum())} != {N_TEST_LOOKUP}"


if __name__ == "__main__":
    main()

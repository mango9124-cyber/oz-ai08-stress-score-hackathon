"""실행: python -m src.predict --exp-id EXP00 — 제출 파일 생성."""
import argparse
import shutil

from src.config import SUBMISSION_DIR
from src.experiment import baseline_features, baseline_model, load_data, make_submission


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", default="EXP00")
    args = parser.parse_args()

    train, test = load_data()
    path = make_submission(train, test, baseline_features, baseline_model, args.exp_id)
    dst = SUBMISSION_DIR / "submission.csv"
    shutil.copyfile(path, dst)
    print(f"복사: {dst}")


if __name__ == "__main__":
    main()

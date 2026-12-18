"""실행: python -m src.train --exp-id EXP00 — 투트랙 CV 후 지표와 전체 학습 모델 저장."""
import argparse
import json

import joblib

from src.config import MODELS_DIR, TARGET_COL
from src.experiment import baseline_features, baseline_model, load_data, run_two_track
from src.twins import TwinLookup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", default="EXP00")
    args = parser.parse_args()

    train, _ = load_data()
    result = run_two_track(train, baseline_features, baseline_model, args.exp_id,
                           notebook="src/train.py", model_name="HistGBR", memo="스켈레톤 기본 피처")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {"exp_id": args.exp_id, "markdown_row": result["markdown_row"]}
    for mode in ["hybrid", "group"]:
        metrics[mode] = {k: v for k, v in result[mode].items() if k != "oof"}
    metrics_path = MODELS_DIR / f"{args.exp_id}_cv_metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    y = train[TARGET_COL]
    model = baseline_model().fit(baseline_features(train), y)
    lookup = TwinLookup().fit(train, y)
    joblib.dump({"model": model, "lookup": lookup, "exp_id": args.exp_id}, MODELS_DIR / "model.pkl")
    print(f"저장: {metrics_path}, {MODELS_DIR / 'model.pkl'}")


if __name__ == "__main__":
    main()

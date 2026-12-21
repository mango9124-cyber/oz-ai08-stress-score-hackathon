"""팀 공용 상수. 모든 경로·컬럼명·숫자는 여기서만 정의한다."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
SUBMISSION_DIR = ROOT / "submission"
EXPERIMENTS_DIR = ROOT / "experiments"
FOLDS_PATH = DATA_DIR / "folds.csv"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SAMPLE_SUB_PATH = DATA_DIR / "sample_submission.csv"

ID_COL = "ID"
TARGET_COL = "stress_score"
GROUP_COL = "twin_group_id"

RANDOM_STATE = 42
N_SPLITS = 5
TWIN_DIST_THRESHOLD = 0.3
TIE_THRESHOLD = 0.003

NUM_COLS = [
    "age", "height", "weight", "cholesterol", "systolic_blood_pressure",
    "diastolic_blood_pressure", "glucose", "bone_density", "mean_working",
]
CAT_COLS = [
    "gender", "activity", "smoke_status", "medical_history", "family_medical_history",
    "sleep_pattern", "edu_level",
]
TWIN_COLS = [
    "age", "height", "weight", "cholesterol", "systolic_blood_pressure",
    "diastolic_blood_pressure", "glucose", "bone_density",
]

# 원본 CSV 헤더 (순서 포함)
TEST_COLUMNS = [
    ID_COL, "gender", "age", "height", "weight", "cholesterol", "systolic_blood_pressure",
    "diastolic_blood_pressure", "glucose", "bone_density", "activity", "smoke_status",
    "medical_history", "family_medical_history", "sleep_pattern", "edu_level", "mean_working",
]
TRAIN_COLUMNS = TEST_COLUMNS + [TARGET_COL]
SUBMISSION_COLUMNS = [ID_COL, TARGET_COL]

N_TRAIN = 3000
N_TEST = 3000
N_TWIN_PAIRS = 771
N_TWIN_ROWS = 1542
N_TEST_LOOKUP = 1450

MEMBERS = {"kim_minwoo": "K", "choi_minju": "C", "lee_yerim": "L"}

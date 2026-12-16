# 🧠 스트레스 지수 예측 AI 해커톤

> 오즈코딩스쿨 AI 헬스케어 8기 Final Project – AI Hackathon (Theme 1)

---

## 📌 프로젝트 개요

개인의 신체 정보와 생활 습관 데이터(수면 패턴, 활동량 등)를 활용하여 AI가 **스트레스 지수(stress_score)를 예측하는 회귀 모델**을 개발합니다.

### 배경
- 스트레스는 현대인이 가장 흔하게 경험하는 건강 문제 중 하나이며, 지속될 경우 신체적·정신적 건강에 부정적인 영향을 줍니다.
- 많은 사람들이 자신의 스트레스 수준을 객관적으로 인식하거나 적절한 시점에 관리하지 못합니다.
- 웨어러블 기기와 헬스케어 기술의 발전으로 심박수, 수면 패턴, 활동량 등 다양한 생체 데이터를 수집할 수 있게 되었고, 이를 활용한 AI 기반 건강 관리가 가능해졌습니다.

### 목표
- 신체 정보와 생활 패턴 데이터를 분석하여 개인의 스트레스 점수를 **정확하게 예측하는 AI 모델** 개발
- 맞춤형 건강 관리 및 예방 중심 헬스케어 서비스로의 **활용 가능성 제시**

---

## 📊 데이터 & 평가 지표

| 항목 | 내용 |
| --- | --- |
| Feature 수 (ID 제외) | 17 |
| Target | `stress_score` (스트레스 점수) |
| Train 데이터 수 | 3,000 |
| Test 데이터 수 | 3,000 |
| Task 유형 | Regression (회귀) |
| 평가 지표 | **MAE** (Mean Absolute Error, 낮을수록 좋음) |

> 💡 데이터가 3,000건으로 많지 않으므로 **교차검증(K-Fold CV)** 을 꼭 활용하고, **과적합**에 주의합니다.

---

## 👥 팀 구성

| 이름 | 역할 | 담당 영역 | 주요 산출물 |
| --- | --- | --- | --- |
| 이예림 | 팀장 | EDA · 베이스라인/파이프라인 · 발표 · 레포 관리 | `eda.ipynb`, `src/` 파이프라인, 발표 진행 |
| 최민주 | 팀원 | 피처 엔지니어링 · 모델링 · 실험 기록 · PPT 총괄 | `feature_engineering.ipynb`, 실험 로그, 발표 자료 |
| 김민우 | 팀원 | 전처리 지원 · 모델 해석 · 시연 | 피처 중요도/오차 분석, 시연 준비, 발표 준비 |

> 작업은 다 함께, 최종 결정과 Merge는 각 영역 담당자가 합니다.
---

## 🗓️ 일정

| 구분 | 일정 |
| --- | --- |
| 진행 기간 | 2026.12.16 (수) ~ 12.24 (목) |
| 제출 마감 | 12.24 (목) 23:59 |
| 발표 | 12.24 (목) 13:00 |
| 결과 발표 | 추후 공개 |

### 세부 계획 (예시)

| 날짜 | 할 일 |
| --- | --- |
| 12/16 ~ 12/17 | 데이터 확인, EDA, 협업 환경 세팅 (GitHub / Notion) |
| 12/18 ~ 12/19 | 전처리 및 베이스라인 모델 제출 |
| 12/20 ~ 12/22 | Feature Engineering, 모델 실험 및 튜닝 |
| 12/23 | 앙상블, 최종 모델 선정, 발표 자료 작성 |
| 12/24 | 발표 및 최종 제출 |

---

## 📦 제출물

- [ ] 최종 코드 (Final Code)
- [ ] 발표 자료 (PPT)
- [ ] GitHub Repository 링크

---

## 🛠️ 기술 스택

- **Language**: Python
- **Data**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Modeling**: scikit-learn, LightGBM, XGBoost, CatBoost
- **Tuning**: Optuna
- **Collaboration**: GitHub, Notion, DACON

---

## 📁 폴더 구조

```
.
├── data/                # 원본 데이터 (※ GitHub에 올리지 않음, .gitignore 처리)
│   ├── train.csv
│   ├── test.csv
│   └── sample_submission.csv
├── notebooks/           # EDA 및 실험용 노트북 (이름_주제.ipynb)
├── src/                 # 공통 코드
│   ├── preprocess.py    # 전처리 / 파생변수
│   ├── train.py         # 학습 및 교차검증
│   └── inference.py     # 예측 및 제출 파일 생성
├── submissions/         # 제출 파일 (날짜_모델명_CV점수.csv)
├── docs/                # 발표 자료, 실험 기록
├── requirements.txt
└── README.md
```

---

## 🚀 실행 방법

```bash
# 1. 저장소 클론
git clone <REPOSITORY_URL>
cd <REPOSITORY_NAME>

# 2. 패키지 설치
pip install -r requirements.txt

# 3. data/ 폴더에 DACON에서 받은 데이터 넣기

# 4. 학습 및 예측
python src/train.py
python src/inference.py
```

---

## 🧪 실험 기록 (Experiment Log)

> 실험할 때마다 한 줄씩 추가합니다. CV 점수와 Public 점수를 함께 기록해 과적합 여부를 확인합니다.

| 날짜 | 담당 | 모델 | 주요 변경 사항 | CV MAE | Public MAE |
| --- | --- | --- | --- | --- | --- |
| 12/18 | 이예림 | LightGBM (baseline) | 기본 전처리, 5-Fold | - | - |
|  |  |  |  |  |  |

---

## 🤝 협업 규칙

1. `main` 브랜치에는 직접 push하지 않기. (`feat` → `main`, Pull Request로 병합)
2. 새로운 작업은 feature 브랜치에서 하기
3. 모르는 게 있다면 꼭! 물어보고 다같이 고민 & 해결하기
4. PR은 **팀원 1명 이상 리뷰** 후 merge하기
5. 데이터 파일(`.csv`)과 대용량 파일은 GitHub에 올리지 않기
6. 실험 결과는 그날그날 **Experiment Log**에 기록하기
7. 이전 대회 코드를 그대로 가져오거나 일부만 수정해서 쓰지 않기 (DACON 규정 준수)

### 🌿 브랜치 전략

```
main          ← 최종 제출용 (항상 실행 가능한 상태 유지)
 └─ feat/eda-minwoo
 └─ feat/preprocess
 └─ feat/lgbm-tuning
```

- 브랜치 이름: `feat/작업내용` 또는 `feat/작업내용-이름`

### ✍️ 커밋 메시지 규칙

| 태그 | 의미 | 예시 |
| --- | --- | --- |
| `feat` | 새로운 기능 / 모델 추가 | `feat: LightGBM 베이스라인 추가` |
| `fix` | 버그 수정 | `fix: 결측치 처리 오류 수정` |
| `refactor` | 코드 구조 개선 | `refactor: 전처리 함수 분리` |
| `docs` | 문서 수정 | `docs: README 실험 기록 업데이트` |
| `chore` | 설정, 패키지 등 기타 | `chore: requirements.txt 추가` |

---

## 🏁 최종 결과

| 항목 | 결과 |
| --- | --- |
| 최종 모델 | (작성 예정) |
| CV MAE | (작성 예정) |
| Public / Private MAE | (작성 예정) |
| 순위 | (작성 예정) |

### 회고
- 잘한 점: (작성 예정)
- 아쉬운 점: (작성 예정)
- 다음에 시도해볼 것: (작성 예정)
 
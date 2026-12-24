# 🧠 스트레스 지수 예측 AI 해커톤

> 오즈코딩스쿨 AI 헬스케어 8기 Final Project – AI Hackathon (Theme 1)

팀 규칙 요약은 [CLAUDE.md](CLAUDE.md), 실험 기록 규칙은 [experiments/README.md](experiments/README.md)를 보세요.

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
| Feature 수 (ID 제외) | 16 (수치 9 + 범주 7) |
| Target | `stress_score` (0~1, 0.01 단위) |
| Train 데이터 수 | 3,000 |
| Test 데이터 수 | 3,000 |
| Task 유형 | Regression (회귀) |
| 평가 지표 | **MAE** (Mean Absolute Error, 낮을수록 좋음) |

- `ID`는 피처로 사용하지 않습니다(행 순서에 따른 가짜 패턴이 있음).
- `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`는 git에 없습니다. 팀 채널에서 받아 `data/`에 넣으세요.
- `data/folds.csv`는 git에 있으니 **다시 만들지 않습니다.**

---

## 👥 팀 구성

| 이름 | 역할 | 담당 영역 | 주요 산출물 |
| --- | --- | --- | --- |
| 이예림 | 팀장 | EDA · 베이스라인/파이프라인 · 발표 · 레포 관리 | `eda.ipynb`, `src/` 파이프라인, 발표 진행 |
| 최민주 | 팀원 | 피처 엔지니어링 · 모델링 · 실험 기록 · PPT 총괄 | `feature_engineering.ipynb`, 실험 로그, 발표 자료 |
| 김민우 | 팀원 | 전처리 지원 · 모델 해석 · 시연 | 피처 중요도/오차 분석, 시연 준비, 발표 준비 |

> 작업은 다 함께, 최종 결정과 Merge는 각 영역 담당자가 합니다.

### 팀원별 실험 폴더·접두사·브랜치

| 이름 | 폴더 | 실험 ID 접두사 | 브랜치 |
|---|---|---|---|
| 김민우 | `notebooks/kim_minwoo/` | K (K01, K02…) | `exp/kim-minwoo` |
| 최민주 | `notebooks/choi_minju/` | C (C01, C02…) | `exp/choi-minju` |
| 이예림 | `notebooks/lee_yerim/` | L (L01, L02…) | `exp/lee-yerim` |

스켈레톤 기준선의 실험 ID는 `EXP00`입니다.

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

- **Language**: Python 3.11
- **Data**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Modeling**: scikit-learn, LightGBM, XGBoost, CatBoost
- **Tuning**: Optuna
- **Collaboration**: GitHub, Notion, DACON

---

## 📁 폴더 구조

```
.
├── data/                 # 원본 CSV(git 제외) + folds.csv(git 포함)
├── models/               # 학습 산출물 (git 제외)
├── notebooks/
│   ├── baseline_model.ipynb   # 팀 공용 기준선 확인
│   ├── eda.ipynb, feature_engineering.ipynb
│   ├── kim_minwoo/  choi_minju/  lee_yerim/   # 개인 실험 폴더 (템플릿, my_utils.py, outputs/)
├── src/                  # 팀 공용 코드 (PR 없이 수정 금지)
│   ├── config.py         # 모든 상수·경로
│   ├── preprocess.py     # 정리 + 팀 합의 전처리
│   ├── twins.py          # 쌍둥이 그룹·짝 조회
│   ├── splits.py         # fold 생성/불러오기, MAE
│   ├── experiment.py     # 투트랙 CV, 제출 파일 생성
│   ├── make_folds.py, train.py, predict.py
├── experiments/          # 팀원별 실험 기록 (각자 자기 파일에만)
├── submission/           # 제출 파일 (git 제외)
├── CLAUDE.md, requirements.txt, README.md
```

---

## 🚀 실행 방법

### 1. 환경
- Python **3.11** (`.python-version`). 팀 전원 같은 버전을 사용합니다.
- ⚠️ Python 3.10~3.12가 아니면 `catboost` 설치가 실패할 수 있습니다.
- `.env` 파일은 필요 없습니다.

### 2. 셋업
```bash
python3.11 -m venv .venv

# 활성화 — Mac/Linux
source .venv/bin/activate
# 활성화 — Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
nbstripout --install      # 노트북 출력이 git에 올라가지 않게 함
```
VSCode: 노트북 오른쪽 위 **커널 선택 → Python 환경 → `.venv`** 를 고릅니다.

### 3. 스크립트 실행 (기준선)
```bash
python -m src.make_folds              # folds.csv 재생성 — 평소에는 실행하지 않음
python -m src.train --exp-id EXP00    # 투트랙 CV + models/ 저장
python -m src.predict --exp-id EXP00  # submission/EXP00.csv, submission/submission.csv
```

### 4. 실험 시작
```bash
git checkout -b exp/내이름
```
1. `notebooks/내폴더/exp00_template.ipynb`를 복사해 `expNN_한줄설명.ipynb`로 이름 변경
2. 셀 3(실험 정보)·셀 4(피처)·셀 5(모델)만 수정
3. 전체 실행 → 셀 6의 마크다운 한 줄을 `experiments/내이름.md`에 붙여넣기

---

## 🧪 평가 방식 (투트랙)

- 쌍둥이: train에 원본에 작은 잡음을 넣은 복제 쌍 771쌍(1,542행). 수치 8개를 표준화한 거리 0.3 이내로 판정하며, 쌍끼리 `stress_score`가 같습니다. test 중 1,450행은 train에 짝이 있습니다.
- **Hybrid** = 짝 조회 + 모델. KFold로 평가하며 **제출 모델 선정 기준**입니다.
- **Group** = 같은 방식을 GroupKFold(쌍을 같은 fold에)로 평가. 짝이 없는 새 사람에 대한 실력을 보여주며 발표·동점 판정에 씁니다.
- Hybrid_MAE 차이가 0.003 미만이면 동점 → Group_MAE가 낮은 쪽을 선택합니다.

| 기준선 EXP00 | Hybrid_MAE | Group_MAE | lookup_rate (hybrid) |
|---|---|---|---|
| HistGBR, 기본 피처 | 0.1496 ± 0.0085 | 0.2525 ± 0.0076 | 0.409 |

실험 기록은 `experiments/<내이름>.md`에 남깁니다. CV 점수와 Public 점수를 함께 기록해 과적합 여부를 확인합니다.

### 누수 방지 핵심
- `fit`은 train(또는 학습 fold)에서만, test에는 `transform`/`predict`만 합니다.
- 금지 목록은 [experiments/README.md](experiments/README.md)를 참고하세요.

---

## 🤝 협업 규칙

1. `main` 브랜치에는 직접 push하지 않기. (작업 브랜치 → `main`, Pull Request로 병합)
2. 실험은 각자 `exp/내이름` 브랜치와 `notebooks/내폴더/`에서 하기. 다른 사람 폴더 파일은 수정하지 않기
3. 실험 중 `src/` 수정 금지. 최종 우승 모델만 PR로 `src/`에 반영
4. 모르는 게 있다면 꼭! 물어보고 다같이 고민 & 해결하기
5. PR은 **팀원 1명 이상 리뷰** 후 merge하기
6. 데이터 파일(`.csv`)과 대용량 파일은 GitHub에 올리지 않기 (`data/folds.csv`만 예외)
7. 실험 결과는 그날그날 `experiments/<내이름>.md`에 기록하기
8. 이전 대회 코드를 그대로 가져오거나 일부만 수정해서 쓰지 않기 (DACON 규정 준수)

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
| 최종 모델 | **L02**: 짝 조회 + Ridge (근로시간 4구간). `notebooks/lee_yerim/exp02_ridge_band_twin.py` |
| CV MAE | Hybrid 0.1441 ± 0.0073 / Group 0.2441 ± 0.0050 |
| Public MAE | **0.12558** (베이스라인 0.21586 대비 약 42% 감소). Public이 test 전체로 채점되어 Private 점수는 따로 없음 |
| 순위 | (작성 예정) |

### 예측 방식
1. test 행과 거의 같은 행(짝)이 train에 있으면 그 짝의 정답을 사용합니다.
2. 짝이 없으면 근로시간을 4구간(결측 / 6 이하 / 7~10 / 11 이상)으로 나눠 Ridge로 예측합니다.

### 주요 실험 비교

| ID | 모델 | Hybrid_MAE | Group_MAE | Public | 비고 |
| --- | --- | --- | --- | --- | --- |
| C01 | LightGBM, 원본 피처 16개 | 0.1500 | 0.2511 | 0.21586 | 베이스라인 (짝 조회 없이 제출) |
| L01 | 짝 조회 + LightGBM, 근로시간 | 0.1443 | 0.2443 | 0.12580 | |
| C02 | 짝 조회 + LightGBM, 근로시간·결측 여부 2개 | 0.1441 | 0.2445 | 0.12567 | L02와 동점 |
| **L02** | **짝 조회 + Ridge, 근로시간 4구간** | **0.1441** | **0.2441** | **0.12558** | **최종** |
| L04 | 짝 조회 + TabICL, 전체 피처 | 0.1454 | 0.2462 | 미제출 | 사전학습 모델 |
| L06 | 짝 조회 + TabPFN v2, 근로시간 4구간 | 0.1440 | 0.2441 | 미제출 | 사전학습 모델 |

- **선정 이유:** 후보들의 점수가 사실상 동점이라, 가장 단순하고 설명하기 쉬운 모델을 골랐습니다.
- 자세한 실험 과정은 [최민주 실험 정리](notebooks/choi_minju/README.md)와 [이예림 실험 기록](experiments/lee_yerim.md)에 있습니다.

### 한계
- Public 점수가 좋아진 것은 대부분 짝 조회 덕분입니다. 처음 보는 사람에 대한 오차는 약 0.244로, 중앙값만 예측했을 때(0.2496)보다 약 2% 나은 수준입니다.
- 뚜렷한 신호가 근로시간 하나뿐이라, 모델을 바꿔도 0.244 근처에서 멈췄습니다.

### 회고
- 잘한 점: KFold 점수만 믿지 않고 GroupKFold로 처음 보는 사람에 대한 실력을 따로 쟀습니다. 점수가 가장 좋았던 모델(Public 0.12436)도 다른 test 행의 정보를 쓴 것을 확인하고 제외했습니다.
- 아쉬운 점: 데이터 구조(짝)를 늦게 파악해 초기 전처리 비교를 다시 해야 했습니다.
- 다음에 시도해볼 것: 모델링 전에 중복·유사 행부터 확인하고, 수면·심박변이도(HRV)·반복 측정처럼 개인의 변화를 볼 수 있는 데이터를 더해 보겠습니다.

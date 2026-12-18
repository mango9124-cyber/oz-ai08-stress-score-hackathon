# oz-ai08-stress-score-hackathon
스트레스 지수 예측 AI 해커톤 — 회귀, 평가 지표 MAE(낮을수록 좋음)

- 입력: 수치 9개 + 범주 7개 피처 (`ID`는 피처로 사용 금지)
- 타겟: `stress_score` (0~1, 0.01 단위)
- 데이터: Train 3,000행 / Test 3,000행
- 진행 기간: 2026-12-16(수) ~ 2026-12-24(목) 발표

팀 규칙 요약은 [CLAUDE.md](CLAUDE.md), 실험 기록 규칙은 [experiments/README.md](experiments/README.md)를 보세요.

---

## 1. 환경
- Python **3.11** (`.python-version`). 팀 전원 같은 버전을 사용합니다.
- ⚠️ Python 3.10~3.12가 아니면 `catboost` 설치가 실패할 수 있습니다.
- `.env` 파일은 필요 없습니다.

## 2. 셋업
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

## 3. 데이터
- `data/train.csv`, `data/test.csv`, `data/sample_submission.csv`는 git에 없습니다. 팀 채널에서 받아 `data/`에 넣으세요.
- `data/folds.csv`는 git에 있으니 **다시 만들지 않습니다.**

## 4. 팀원별 폴더·접두사·브랜치
| 이름 | 폴더 | 실험 ID 접두사 | 브랜치 |
|---|---|---|---|
| 김민우 | `notebooks/kim_minwoo/` | K (K01, K02…) | `exp/kim-minwoo` |
| 최민주 | `notebooks/choi_minju/` | C (C01, C02…) | `exp/choi-minju` |
| 이예림 | `notebooks/lee_yerim/` | L (L01, L02…) | `exp/lee-yerim` |

스켈레톤 기준선의 실험 ID는 `EXP00`입니다.

## 5. 실험 시작
```bash
git checkout -b exp/내이름
```
1. `notebooks/내폴더/exp00_template.ipynb`를 복사해 `expNN_한줄설명.ipynb`로 이름 변경
2. 셀 3(실험 정보)·셀 4(피처)·셀 5(모델)만 수정
3. 전체 실행 → 셀 6의 마크다운 한 줄을 `experiments/내이름.md`에 붙여넣기

## 6. 스크립트 실행 (기준선)
```bash
python -m src.make_folds              # folds.csv 재생성 — 평소에는 실행하지 않음
python -m src.train --exp-id EXP00    # 투트랙 CV + models/ 저장
python -m src.predict --exp-id EXP00  # submission/EXP00.csv, submission/submission.csv
```

## 7. 브랜치 규칙
- `main`에 직접 push 금지
- 실험 중 `src/` 수정 금지. 최종 우승 모델만 PR로 `src/`에 반영
- 다른 사람 폴더의 파일은 수정하지 않음

## 8. 투트랙 평가 요약
- 쌍둥이: train에 원본에 작은 잡음을 넣은 복제 쌍 771쌍(1,542행). 수치 8개를 표준화한 거리 0.3 이내로 판정하며, 쌍끼리 `stress_score`가 같습니다. test 중 1,450행은 train에 짝이 있습니다.
- **Hybrid** = 짝 조회 + 모델. KFold로 평가하며 **제출 모델 선정 기준**입니다.
- **Group** = 같은 방식을 GroupKFold(쌍을 같은 fold에)로 평가. 짝이 없는 새 사람에 대한 실력을 보여주며 발표·동점 판정에 씁니다.
- Hybrid_MAE 차이가 0.003 미만이면 동점 → Group_MAE가 낮은 쪽을 선택합니다.

| 기준선 EXP00 | Hybrid_MAE | Group_MAE | lookup_rate (hybrid) |
|---|---|---|---|
| HistGBR, 기본 피처 | 0.1496 ± 0.0085 | 0.2525 ± 0.0076 | 0.409 |

## 9. 누수 방지 핵심
- `fit`은 train(또는 학습 fold)에서만, test에는 `transform`/`predict`만 합니다.
- 금지 목록은 [experiments/README.md](experiments/README.md)를 참고하세요.

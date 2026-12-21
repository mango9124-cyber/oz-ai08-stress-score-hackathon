# 김민우 실험 폴더 (`notebooks/kim_minwoo/`)

- 실험 ID 접두사: **K** (K01, K02, …)
- 내 브랜치: `exp/kim-minwoo`
- 내 실험 기록 파일: `experiments/kim_minwoo.md`

## 사용법
1. `exp00_template.ipynb`를 복사해 `expNN_한줄설명.ipynb`로 이름을 바꾼다. (예: `exp01_catboost_base.ipynb`)
2. 셀 3(실험 정보)·셀 4(피처)·셀 5(모델)만 수정한다.
3. 위에서부터 끝까지 전체 실행한다.
4. 셀 6에 나온 마크다운 한 줄을 `experiments/kim_minwoo.md` 표 맨 아래에 붙여넣는다.

## 참고
- `outputs/`에 저장한 파일(그림, 중간 결과 등)은 git에 올라가지 않는다.
- 자주 쓰는 함수는 `my_utils.py`에 모아두고 `from my_utils import 함수명`으로 불러온다.
- `src/`는 팀 공용이므로 수정하지 않는다. 다른 사람 폴더의 파일도 수정하지 않는다.

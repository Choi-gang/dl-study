# dl-study

Deep Learning Specialization(Course 1–5) 겨울방학 학습 저장소 (2026.12 – 2027.02)
일정과 진행 방식은 [docs/winter_plan_2026_최강.md](docs/winter_plan_2026_최강.md)

## 진행 현황

| 주 | 기간 | 강의 | 요약 문서 | 과제 | 상태 |
|---|---|---|---|---|---|
| 1 | 12/21–12/27 | C1 W1–W2 | [01](notes/01-intro.md), [02](notes/02-logistic-regression.md) | [00-numpy-warmup](src/assignments/00-numpy-warmup/notes.md), [01-logistic-regression](src/assignments/01-logistic-regression/notes.md) | 완료 |

## 구조

```
docs/                과제 명세와 계획 문서
notes/               Week별 요약 문서 (01–17)
src/
├── utils/           여러 과제가 같이 쓰는 코드 (grad_check.py 등)
└── assignments/     과제별 폴더 (00-numpy-warmup, 01-logistic-regression, ...)
```

## 환경

```bash
conda create -n lab-dl python=3.12
conda activate lab-dl          # 프롬프트 앞에 (lab-dl) 이 붙습니다
pip install -r requirements.txt
```

# 사각 스핀아이스의 블록 고리: 계산 코드와 결과

사각 스핀아이스에서 섬을 줄 단위로 빼면, 단단한 블록 k개가 고리로 이어집니다. k가 홀수이면 어긋난 벽이 반드시 하나 생기고, 이 벽은 섬을 뺀 줄(절단선)에 묶입니다. 그래서 바닥상태의 수를 2k처럼 정해진 값으로 설계할 수 있습니다. 이 저장소는 그 계산 코드와 결과를 모은 곳입니다. 투고 전 자료입니다.

## 폴더

| 폴더 | 내용 |
| --- | --- |
| `src/` | 증명의 검산, 병렬 템퍼링과 동역학 프로그램, 미세자기 계산 |
| `scripts/` | 큰 계산을 돌리는 스크립트. 끊겨도 이어서 돕니다 |
| `tests/` | 큰 계산 전에 통과해야 하는 시험 |
| `data/` | 결과 요약표(CSV). 실행마다의 원자료(NPZ)는 용량이 커서 넣지 않았습니다 |

## 실행

Python 3, numpy, scipy, g++가 필요합니다.

```
make                                   # C++ 프로그램 컴파일
python src/proof_2k_check.py           # 2k 정리의 검산 (수십 초)
python src/phases_check.py 100         # 모든 결합비의 바닥상태 식을 무작위 배치 100개에서 검산 (약 1분)
python tests/test_stage4.py            # 시험 5개
python scripts/run_equilibrium.py      # 평형 상태 (병렬 템퍼링, 코어 4개로 몇 시간)
python scripts/run_kinetics.py         # 한 섬씩 뒤집는 동역학
python scripts/run_host.py             # 바깥 격자에 넣은 고리
python scripts/run_micromag.py         # 실제 섬 치수의 결합 세기
```

## 주요 파일

| 파일 | 역할 |
| --- | --- |
| `src/proof_2k_check.py` | 증명의 각 단계와 바닥상태 수를 작은 배치에서 정확히 확인 |
| `src/phases_check.py` | a/b < 1 전체에서 바닥상태 수, 에너지, 첫 들뜬 상태의 식을 확인 |
| `src/block_ring_predictions.py`, `src/block_ring_symmetry.py` | 예측식과 대칭성 표의 계산 |
| `src/stage4_expected.py` | 계산에 쓴 배치와 정확한 기준값 |
| `src/ringpt.cpp`, `src/ringkmc.cpp`, `src/ringlib.py` | 병렬 템퍼링, 기각 없는 동역학 몬테카를로, 입출력 |
| `src/micromag.py` | 유한차분 미세자기 계산 (교환, 정자기 에너지) |

## 모형과 단위

섬은 끝에 자하가 놓인 막대로 봅니다. 길이 l은 격자 간격을 1로 둔 값이고, l = 0은 점쌍극자입니다. 일직선으로 마주 보는 두 섬의 결합 a를 2로 맞추며, 온도도 같은 단위입니다. b는 직각으로 만나는 두 섬의 결합입니다.

## 라이선스

MIT

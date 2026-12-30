# 사각 스핀아이스의 블록 고리: 계산 코드와 결과

사각 스핀아이스에서 섬을 줄 단위로 빼면, 단단한 블록 k개가 고리로 이어집니다. k가 홀수이면 어긋난 벽이 반드시 하나 생기고, 이 벽은 섬을 뺀 줄(절단선)에 묶입니다. 그래서 바닥상태의 수를 2k처럼 정해진 값으로 설계할 수 있습니다. 이 저장소는 그 계산 코드와 결과를 모은 곳입니다. 투고 전 자료입니다.

## 폴더

| 폴더 | 내용 |
| --- | --- |
| `src/` | 증명의 검산, 병렬 템퍼링과 동역학 프로그램, 미세자기 계산 |
| `scripts/` | 큰 계산을 돌리는 스크립트. 끊겨도 이어서 돕니다 |
| `tests/` | 큰 계산 전에 통과해야 하는 시험 |
| `figures/` | `scripts/`의 그림 스크립트가 `data/`의 표로 그린 그림 |
| `data/` | 결과 요약표(CSV). 실행마다의 원자료(NPZ)는 용량이 커서 넣지 않았습니다 |

## 실행

Python 3, numpy, scipy, g++가 필요합니다.

```
make                                   # C++ 프로그램 컴파일
python src/proof_2k_check.py           # 2k 정리의 검산 (수십 초)
python src/phases_check.py 100         # 모든 결합비의 바닥상태 식을 무작위 배치 100개에서 검산 (몇 분)
python tests/test_stage4.py            # 시험 5개
python tests/test_micromag.py          # 미세자기 계산의 시험
python scripts/run_equilibrium.py      # 평형 상태 (병렬 템퍼링, 코어 4개로 몇 시간)
python scripts/run_equilibrium.py long # 논문 그림 2(d), 4(c), 4(d)에 쓰는 세 배 긴 계산 (1시간 반쯤)
python scripts/run_kinetics.py         # 한 섬씩 뒤집는 동역학 (절단선이 모서리에서 세 칸 이상; all을 붙이면 처음 배치)
python scripts/run_host.py             # 바깥 격자에 넣은 고리
python scripts/run_micromag.py         # 실제 섬 치수의 결합 세기
python scripts/micromag_mesh.py        # 얇은 섬을 2.5 nm 격자로 다시 계산한 확인
python scripts/wall_cost.py            # 벽을 블록 안으로 옮기는 에너지 (온도 0)
python scripts/wall_sum.py             # 같은 에너지의 n에 따른 기울기를 격자 합으로 구한 값
python scripts/length_window.py        # 상태가 2k개로 남는 섬 길이의 한계 (온도 0)
python scripts/analyse.py              # 원자료를 data/의 표로 요약
python scripts/figure_equilibrium.py   # figures/equilibrium.png
python scripts/figure_kinetics.py      # figures/kinetics.png
python scripts/figure_window.py        # figures/length_window.png
python scripts/figure_ratio.py         # figures/ground_states_by_ratio.png
python scripts/paper_counts.py         # 논문 그림 1~3의 정확한 값 (data/paper_*.csv, 약 1분)
python scripts/paper_wall_curve.py     # 논문 그림 4(b)의 곡선 (data/paper_wall_curve.csv)
python scripts/paper_fig1.py           # 논문 그림 1: 설계와 바닥상태의 수 (figures/paper/, PDF와 PNG)
python scripts/paper_fig2.py           # 논문 그림 2: 축퇴는 대칭이 아니라 섬의 수에서 온다
python scripts/paper_fig3.py           # 논문 그림 3: 결합비 a/b에 따른 정확한 바닥상태
python scripts/paper_fig4.py           # 논문 그림 4: 섬의 길이와 온도의 한계
python scripts/paper_fig5.py           # 논문 그림 5: 벽의 움직임과 실제 섬
```

## 주요 파일

| 파일 | 역할 |
| --- | --- |
| `src/proof_2k_check.py` | 증명의 각 단계와 바닥상태 수를 작은 배치에서 정확히 확인 |
| `src/phases_check.py` | a/b < 1 전체에서 바닥상태 수, 에너지, 첫 들뜬 상태까지의 갭의 식을 확인 |
| `src/block_ring_predictions.py`, `src/block_ring_symmetry.py` | 예측식과 대칭성 표의 계산 |
| `src/stage4_expected.py` | 계산에 쓴 배치와 정확한 기준값 |
| `src/ringpt.cpp`, `src/ringkmc.cpp`, `src/ringlib.py` | 병렬 템퍼링, 기각 없는 동역학 몬테카를로, 입출력 |
| `src/micromag.py` | 유한차분 미세자기 계산 (교환, 정자기 에너지) |

## 결과 표

| 표 | 내용 |
| --- | --- |
| `data/equilibrium.csv`, `data/wall_energy.csv` | 온도마다 벽의 자리, 유한 온도에서 잰 벽 에너지 |
| `data/wall_cost.csv` | 벽을 블록 안으로 옮기는 온도 0의 에너지 |
| `data/wall_sum.csv` | 그 에너지가 n이 1 늘 때 커지는 양: 무한한 벽의 격자 합과 고리에서 잰 값 |
| `data/length_window.csv`, `data/length_limits.csv` | 섬 길이에 따른 바닥상태와 그 한계 |
| `data/kinetics.csv`, `data/activation.csv`, `data/freezing.csv` | 벽이 옮겨 가는 시간, 활성화 에너지, 얼어붙는 온도 (model의 mid는 모든 절단선이 모서리에서 세 칸 이상, all은 두 곳이 한 칸 떨어진 배치) |
| `data/host_levels.csv`, `data/host.csv` | 바깥 격자에 넣은 고리의 온도 0 준위와 온도에 따른 벽의 자리 |
| `data/paper_sizes.csv`, `data/paper_blocks.csv`, `data/paper_weak_cuts.csv`, `data/paper_levels.csv`, `data/paper_ratio.csv`, `data/paper_wall_curve.csv` | 논문 그림에 쓴 값: 크기, 블록 수, 섬이 하나 모자란 절단선, 장거리 준위, 결합비, 벽 에너지 곡선 |
| `data/micromag.csv`, `data/micromag_mesh.csv` | 실제 섬의 결합 세기와 꼭짓점 에너지, 더 잘게 나눈 격자의 확인 |

## 모형과 단위

섬은 끝에 자하가 놓인 막대로 봅니다. 길이 l은 격자 간격을 1로 둔 값이고, l = 0은 점쌍극자입니다. 일직선으로 마주 보는 두 섬의 결합 a를 2로 맞추며, 온도도 같은 단위입니다. b는 직각으로 만나는 두 섬의 결합입니다.

## 라이선스

MIT

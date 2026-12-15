# Project P3: BNN (Binary Neural Network) - Python -> Verilog -> ModelSim

## 목표
- MNIST용 작은 BNN을 학습/바이너리 변환하고
- XNOR-popcount 기반 정수 추론 RTL을 구현한 뒤
- Python golden과 ModelSim 결과를 비교 검증한다.

## 현재 상태
- [x] 프로젝트 폴더/README 생성
- [x] Python BNN 학습 스크립트 (`python/train.py`)
- [x] BNN weight/threshold export 스크립트 (`python/export_bnn.py`)
- [x] golden 생성 스크립트 (`python/make_golden_bnn.py`)
- [x] demo golden 생성 스크립트 (`python/make_demo_bnn_golden.py`, TF 없이 RTL bring-up용)
- [x] RTL 구현 (`rtl/top_bnn.v`)
- [x] TB/ModelSim 스크립트 (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 demo golden PASS (`pass_count=10`, `fail_count=0`)
- [ ] 실제 MNIST 학습/export/golden 후 검증
- [ ] 100샘플 회귀 검증

## 아키텍처 (현재 RTL/golden 기준)
- Input: 28x28 MNIST -> 784 bits (pixel >= 0.5 이면 1, 아니면 0)
- FC1: 784 -> 128 (binary weight, XNOR-popcount + integer threshold)
- FC2: 128 -> 64
- FC3: 64 -> 10 (integer score, argmax)

## 표현 규칙
- bit 값 `1` = +1, `0` = -1
- XNOR-popcount:
  - `pop = popcount(xnor(x, w))`
  - `dot = 2*pop - N`
- hidden layer:
  - `y = 1 if (dot + bias) >= 0 else 0`
- output layer:
  - `score = dot + bias`
  - `pred = argmax(score)`

## 데이터 포맷
- `input.mem`: 샘플당 98바이트(784bit, MSB-first packing)
- `expected_label.mem`: 샘플당 1줄 예측 라벨
- `params/fc*_w.mem`: 바이너리 가중치 bit-pack
- `params/fc*_b.mem`: int32 bias/threshold (hex)
- `bnn_meta.json`: shape/packing 규칙

## 재현 명령

### A) RTL bring-up (TensorFlow 없이, 현재 검증됨)
`project_bnn_p3/python`에서:
```bat
python make_demo_bnn_golden.py --num-samples 10
```
`project_bnn_p3/sim`에서:
```tcl
cd C:/Users/Administrator/Desktop/MNIST_TFLite_Int8_FPGA_GUIDE/project_bnn_p3/sim
do run.do
```
기대 결과: `P3 BNN TB RESULT ... pass_count=10 fail_count=0 TEST PASS`

```
do run.do
# Modifying modelsim.ini
# Model Technology ModelSim ALTERA vlog 10.1d Compiler 2012.11 Nov  2 2012
# -- Compiling module top_bnn
# 
# Top level modules:
# 	top_bnn
# Model Technology ModelSim ALTERA vlog 10.1d Compiler 2012.11 Nov  2 2012
# -- Compiling module tb_top
# 
# Top level modules:
# 	tb_top
# vsim -voptargs=+acc work.tb_top 
# Loading work.tb_top
# Loading work.top_bnn
# ========================================
# P3 BNN TB RESULT
# samples   = 10
# pass_count= 10
# fail_count= 0
# ========================================
# TEST PASS
# ** Note: $finish    : ../tb/tb_top.v(70)
#    Time: 10959145 ns  Iteration: 1  Instance: /tb_top
# 1
# Break in Module tb_top at ../tb/tb_top.v line 70
# Simulation Breakpoint: 1
# Break in Module tb_top at ../tb/tb_top.v line 70
# MACRO ./run.do PAUSED at line 34
```

### B) 실제 MNIST 학습/export/golden 경로
`project_bnn_p3/python`에서:
```bat
python train.py
python export_bnn.py
python make_golden_bnn.py --num-samples 10
```
`project_bnn_p3/sim`에서:
```tcl
cd C:/Users/Administrator/Desktop/MNIST_TFLite_Int8_FPGA_GUIDE/project_bnn_p3/sim
do run.do
```

## ModelSim 검증 결과 (demo golden, 확인됨)
- `samples = 10`
- `pass_count = 10`
- `fail_count = 0`
- `TEST PASS` 출력 확인

참고: `$finish` 이후 GUI에서 `Break ... tb_top.v line 70`, `MACRO ./run.do PAUSED ...`가 보일 수 있으나 정상 종료/일시정지 표시이며 실패가 아니다.

## 100샘플 회귀 검증 방법
1. `make_demo_bnn_golden.py --num-samples 100` 또는 `make_golden_bnn.py --num-samples 100`
2. `tb/tb_top.v`의 `localparam integer NUM_SAMPLES = 10;`을 `100`으로 변경
3. `sim`에서 `do run.do` 재실행

## 주의
- BNN 학습은 STE(straight-through estimator) 기반 단순 구현이다.
- export/golden은 BN fold 근사와 bit-pack/XNOR-popcount 규칙을 기준으로 한다.
- 먼저 Python-export 규칙과 RTL의 bit-exact 일치를 맞추는 것이 우선이며, 최종 정확도는 실제 MNIST 경로에서 별도 확인한다.
- `data/`의 현재 golden은 demo golden이며, 실제 MNIST 학습 결과로 교체하려면 위 B) 명령을 실행해야 한다.

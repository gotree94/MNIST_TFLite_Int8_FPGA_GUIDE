# Project P2: Small CNN (LeNet-5 스타일, fixed-point) - Python -> Verilog -> ModelSim

## 목표
- MNIST(28x28) 작은 CNN을 학습하고, fixed-point(int8/int32)로 export한 뒤
- Verilog RTL과 Python golden을 비교 검증한다.

## 현재 상태
- [x] Python 학습 스크립트 (`python/train.py`)
- [x] Fixed-point export (`python/export_fixedpoint_from_keras.py`)
- [x] Fixed-point golden 생성 (`python/make_golden_fixedpoint.py`)
- [x] `data/` 산출물 생성 완료 (현재 10샘플 golden, `accuracy_vs_true_labels=0.9`)
- [x] RTL 초안 (`rtl/top_cnn.v`, 순차 FSM)
- [x] TB/ModelSim 스크립트 (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 PASS 확인 (`pass_count=10`, `fail_count=0`)
- [ ] 100샘플 회귀 검증

## 아키텍처 (현재 export 기준)
- Input: 28x28x1 (int8)
- Conv1: 5x5, 6ch, valid -> 24x24x6 + ReLU + shift(8) + sat
- AvgPool1: 2x2 -> 12x12x6
- Conv2: 5x5, 16ch, valid -> 8x8x16 + ReLU + shift(8) + sat
- AvgPool2: 2x2 -> 4x4x16
- FC1: 256 -> 120 + ReLU + shift(8) + sat
- FC2: 120 -> 84 + ReLU + shift(8) + sat
- FC3: 84 -> 10 (argmax)

## 재현 명령 (Python)
`project_cnn_lenet_p2/python`에서:

```bat
python train.py
python export_fixedpoint_from_keras.py
python make_golden_fixedpoint.py --num-samples 10
```

## ModelSim 실행
`project_cnn_lenet_p2/sim`에서:

```tcl
do run.do
```

### 10샘플 검증 결과 (확인됨)
- `samples = 10`
- `pass_count = 10`
- `fail_count = 0`
- `TEST PASS` 출력 확인

참고: `$finish` 이후 ModelSim GUI에서 `Break ... tb_top.v line 85`, `MACRO ./run.do PAUSED ...`가 보일 수 있는데, 이는 시뮬레이션 정상 종료/일시정지 표시이지 실패가 아니다.

## 100샘플 회귀 검증 방법
1. `project_cnn_lenet_p2/python`에서 golden 재생성
   ```bat
   python make_golden_fixedpoint.py --num-samples 100
   ```
2. `project_cnn_lenet_p2/tb/tb_top.v`의 샘플 수를 golden과 맞춤
   - `localparam integer NUM_SAMPLES = 10;` -> `100`
3. `project_cnn_lenet_p2/sim`에서 다시 실행
   ```tcl
   do run.do
   ```

## 주의
- 현재 golden은 fixed-point Python reference 기준이다 (TFLite bit-exact 아님).
- `expected_label.mem`은 fixed-point 모델 예측 라벨이다.
- `make_golden_fixedpoint.py`는 `fixedpoint_meta.json`의 layer shape를 사용해 자동 reshape한다.
- export된 모델이 32x32 입력 기준이면 스크립트가 28x28 MNIST를 32x32로 zero-pad해서 golden을 만든다.

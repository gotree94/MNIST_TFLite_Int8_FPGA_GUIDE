# Project P3: BNN (Binary Neural Network) - Python -> Verilog -> ModelSim

## 목표
- MNIST용 작은 BNN을 학습/바이너리 변환하고
- XNOR-popcount 기반 정수 추론 RTL을 구현한 뒤
- Python golden과 ModelSim 결과를 비교 검증한다.

## 수정 이력 (실제 MNIST 재실행 전 확인)
- `export_bnn.py`가 Keras 커스텀 레이어 deserialize 오류로 실패하던 문제 수정
  - 원인: `BinaryDense.__init__`가 Keras 3가 넣는 `trainable`, `dtype` kwargs를 받지 못함
  - 조치: 모든 커스텀 레이어의 `__init__(**kwargs)` + `from_config()` 처리
  - 조치: export는 `.keras` 대신 `data/bnn_weights.npz`를 읽음 → TensorFlow 불필요
- 학습 정확도가 10% 수준이던 문제 수정
  - 원인: 입력 0~1에 `sign()`을 적용하면 0도 `+1`이 되어 모든 픽셀이 `+1`로 binarize됨
  - 조치: `BinarizeInput(threshold=0.5)`을 첫 레이어로 추가해 `pixel>=thr -> +1`, else `-1`
  - 조치: BN/tanh 제거, hidden은 hard sign + STE로 단순화
- export/golden 규칙을 RTL과 일치시킴
  - bias는 float → int32로 round
  - BN fold 제거, `bnn_meta.json`에 threshold 명시

## 현재 상태
- [x] 프로젝트 폴더/README 생성
- [x] Python BNN 학습 스크립트 (`python/train.py`) 수정 완료
- [x] BNN weight/threshold export 스크립트 (`python/export_bnn.py`) 수정 완료
- [x] golden 생성 스크립트 (`python/make_golden_bnn.py`) 수정 완료
- [x] demo golden 생성 스크립트 (`python/make_demo_bnn_golden.py`, TF 없이 RTL bring-up용)
- [x] RTL 구현 (`rtl/top_bnn.v`)
- [x] TB/ModelSim 스크립트 (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 demo golden PASS (`pass_count=10`, `fail_count=0`)
- [ ] 실제 MNIST 학습/export/golden 후 검증 (수정된 스크립트로 재실행 필요)
- [ ] 100샘플 회귀 검증

## 아키텍처 (현재 RTL/golden 기준)
- Input: 28x28 MNIST -> 784 bits (`pixel >= threshold` 이면 1, 아니면 0)
- FC1: 784 -> 128 (binary weight, XNOR-popcount + int bias)
- Sign1: hidden bit
- FC2: 128 -> 64
- Sign2: hidden bit
- FC3: 64 -> 10 (integer score, argmax)

## 표현 규칙
- bit 값 `1` = +1, `0` = -1
- XNOR-popcount:
  - `pop = popcount(xnor(x, w))`
  - `dot = 2*pop - N`
- hidden layer:
  - `y = 1 if (dot + bias_int) >= 0 else 0`
- output layer:
  - `score = dot + bias_int`
  - `pred = argmax(score)`

## 데이터 포맷
- `input.mem`: 샘플당 98바이트(784bit, MSB-first packing)
- `expected_label.mem`: 샘플당 1줄 예측 라벨
- `expected_score.mem`: 샘플당 10개 int32 hex
- `params/fc*_w.mem`: 바이너리 가중치 bit-pack
- `params/fc*_b.mem`: int32 bias (hex)
- `bnn_weights.npz`: 학습된 float weight/bias (export 입력/source of truth)
- `bnn_meta.json`: shape/threshold/packing 규칙

## 재현 명령

### A) RTL bring-up (TensorFlow 없이, 검증됨)
`project_bnn_p3/python`에서:
```bat
python make_demo_bnn_golden.py --num-samples 10
```
`project_bnn_p3/sim`에서:
```tcl
do run.do
```
기대 결과: `P3 BNN TB RESULT ... pass_count=10 fail_count=0 TEST PASS`

### B) 실제 MNIST 학습/export/golden 경로 (수정 후 재실행)
`project_bnn_p3/python`에서:
```bat
python train.py --epochs 40
python export_bnn.py
python make_golden_bnn.py --num-samples 10
```
`project_bnn_p3/sim`에서:
```tcl
do run.do
```

주의: 이전에 생성된 `bnn_train.keras`, `bnn_meta.json`, `data/params/*`, golden 파일은 새 스크립트 결과로 덮어써야 한다. 특히 `train.py` 실행 후 `bnn_weights.npz`가 반드시 생성되어야 `export_bnn.py`가 동작한다.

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

## 사용자 실행 경로로 복사
이 저장본은 `C:\Users\Administrator\Desktop\project_bnn_p3`에 있다.
사용자가 실행 중인 `C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3`에 반영하려면:

```bat
copy /Y C:\Users\Administrator\Desktop\project_bnn_p3\python\train.py C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\python\train.py
copy /Y C:\Users\Administrator\Desktop\project_bnn_p3\python\export_bnn.py C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\python\export_bnn.py
copy /Y C:\Users\Administrator\Desktop\project_bnn_p3\python\make_golden_bnn.py C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\python\make_golden_bnn.py
copy /Y C:\Users\Administrator\Desktop\project_bnn_p3\README.md C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\README.md
```

## 주의
- 학습이 여전히 10% 수준이면 입력 threshold/architecture가 맞는지 `train_meta.json`의 `input_threshold`와 `bnn_meta.json`의 threshold가 같은지 확인한다.
- export/golden은 RTL과 bit-exact 규칙을 맞추기 위한 것이며, float 학습 forward와 완전히 같지 않을 수 있다.
- `data/`의 현재 demo golden은 RTL bring-up용이며, 실제 MNIST 학습 결과로 교체하려면 위 B) 명령을 실행해야 한다.

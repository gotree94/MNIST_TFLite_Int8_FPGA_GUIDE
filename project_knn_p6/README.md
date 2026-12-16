# Project P6: k-NN (Mini Prototype Set) - Python -> Verilog -> ModelSim

## 목표
- MNIST용 mini k-NN(최근접 이웃) 분류기를 Python으로 정리하고
- L1 거리 기반 정수 추론 RTL을 구현한 뒤
- Python golden과 ModelSim 결과를 비교 검증한다.

## 범위 (P6-mini)
- 알고리즘: `k=1` nearest neighbor
- 거리: L1 / Manhattan distance (`sum(abs(x - p))`)
- 입력: raw MNIST pixel `uint8` (0~255), 784 bytes/sample
- 프로토타입: 총 50개 (클래스당 5개)
- tie-break: 거리가 더 작은 프로토타입 선택, 동률이면 **더 작은 prototype index 유지** (`strict <`)
- 우선 검증: 10샘플 demo golden PASS
- 후속: 실제 MNIST prototype/golden 생성 후 100샘플 회귀

## 현재 상태
- [x] 프로젝트 폴더/스크립트/RTL/TB/run.do 생성
- [x] Python demo golden 생성기 (`python/make_demo_knn_golden.py`, TF 없음)
- [x] Python 실제 MNIST prototype 선택 스크립트 (`python/train.py`)
- [x] Python 실제 MNIST golden 생성기 (`python/make_golden_knn.py`)
- [x] RTL 구현 (`rtl/top_knn.v`)
- [x] TB/ModelSim 스크립트 (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 demo golden PASS (`pass_count=10`, `fail_count=0`)
- [ ] 실제 MNIST prototype + golden 생성 후 검증 (사용자 TF 환경 필요)
- [ ] 100샘플 회귀 검증

## 아키텍처
- 입력 샘플 1개(784 bytes)와 prototype 50개를 순차 비교
- 각 prototype마다 784픽셀 L1 거리 누적 (`dist_acc`, 32-bit)
- 최소 거리 prototype의 label을 예측값으로 선택
- golden의 `expected_label`과 `expected_dist`를 함께 비교해 bit-exact 확인

## 데이터 포맷
- `data/input.mem`: 샘플당 784줄, 각 줄 2-hex-digit byte (`00`~`ff`)
  - sample `i` 시작 = `i * 784`
- `data/prototypes.mem`: prototype당 784줄, 각 줄 2-hex-digit byte
  - prototype `j` 시작 = `j * 784`
- `data/prototype_labels.mem`: prototype당 1줄, 1-hex-digit label (`0`~`9`)
- `data/expected_label.mem`: 샘플당 1줄, 1-hex-digit 예측 label
- `data/expected_dist.mem`: 샘플당 1줄, 8-hex-digit 거리값 (lowercase)
- `data/golden_meta.json`: 생성 모드/샘플 수/예측/거리/인덱스 메타데이터

## 재현 명령

### A) RTL bring-up (TensorFlow 없이, 검증됨)
`project_knn_p6/python`에서:
```bat
python make_demo_knn_golden.py
```

`project_knn_p6/sim`에서:
```tcl
do run.do
```

기대 결과:
- `P6 KNN TB RESULT`
- `samples   = 10`
- `pass_count= 10`
- `fail_count= 0`
- `TEST PASS`

### B) 실제 MNIST prototype/golden 경로
`project_knn_p6/python`에서:
```bat
python train.py
python make_golden_knn.py --num-samples 10
```

`project_knn_p6/sim`에서:
```tcl
do run.do
```

주의:
- `train.py`와 `make_golden_knn.py`는 TensorFlow(`keras.datasets.mnist`)가 필요하므로 사용자 conda 환경에서 실행한다.
- `tb/tb_top.v`의 `NUM_SAMPLES`와 golden 샘플 수를 맞춰야 한다.

## ModelSim 검증 결과 (demo golden, 확인됨)
- `samples = 10`
- `pass_count = 10`
- `fail_count = 0`
- `TEST PASS` 출력 확인

참고: `$finish` 이후 GUI에서 `Break ... tb_top.v line ...`, `MACRO ./run.do PAUSED ...`가 보일 수 있으나 정상 종료/일시정지 표시이며 실패가 아니다.

## 100샘플 회귀 검증 방법
1. demo 경로: `python make_demo_knn_golden.py` 후 `NUM_SAMPLES`를 10으로 유지하거나, 실제 MNIST 경로에서 `python make_golden_knn.py --num-samples 100`
2. `tb/tb_top.v`의 `localparam integer NUM_SAMPLES = 10;`을 `100`으로 변경
3. `rtl/top_knn.v`의 기본 `NUM_SAMPLES`도 동일하게 맞추거나 TB 파라미터 override를 사용
4. `sim`에서 `do run.do` 재실행

## 사용자 실행 경로로 복사
이 저장본은 `C:\Users\Administrator\Desktop\project_knn_p6`에 있다.
사용자가 실행 중인 `C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_knn_p6`에 반영하려면:

```bat
xcopy /E /I /Y C:\Users\Administrator\Desktop\project_knn_p6 C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_knn_p6
```

또는 Python 파일만 갱신:

```bat
copy /Y C:\Users\Administrator\Desktop\project_knn_p6\python\golden_sim.py C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_knn_p6\python\golden_sim.py
copy /Y C:\Users\Administrator\Desktop\project_knn_p6\python\make_demo_knn_golden.py C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_knn_p6\python\make_demo_knn_golden.py
copy /Y C:\Users\Administrator\Desktop\project_knn_p6\python\train.py C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_knn_p6\python\train.py
copy /Y C:\Users\Administrator\Desktop\project_knn_p6\python\make_golden_knn.py C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_knn_p6\python\make_golden_knn.py
copy /Y C:\Users\Administrator\Desktop\project_knn_p6\README.md C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_knn_p6\README.md
```

## 주의
- P6-mini는 전체 MNIST(60k) k-NN이 아니라 50개 prototype으로 줄인 교육용 축소판이다.
- 실제 정확도는 prototype 선택 품질에 크게 좌우된다. 현재 `train.py`는 클래스당 첫 5개 학습 샘플을 사용한다.
- label mem은 1-hex-digit 형식이어야 한다 (`0a` 같은 2자리 형식은 ModelSim `$readmemh`에서 4-bit 메모리 경고를 유발할 수 있음).
- $finish 후 GUI에서 pause가 보이는 것은 정상 종료 동작이다.

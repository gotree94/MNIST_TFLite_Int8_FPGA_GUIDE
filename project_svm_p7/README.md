# Project P7: 선형 SVM 스타일 분류기 (정수) - Python -> Verilog -> ModelSim

## 목표
- 정수 MAC 기반 선형 분류기 추론을 Verilog로 구현하고
- Python golden과 bit-exact 비교 검증한다.

## 현재 범위 (bring-up)
- 입력 양자화: `x_q = int8((pixel >> 1) - 64)` (범위 -64..63)
- 점수: `score[c] = dot(W[c], x_q) + bias[c]`
- 예측: `argmax(score)`
- 파라미터:
  - `data/params/weights.mem`: int8 hex, class-major
  - `data/params/bias.mem`: int32 hex
- demo golden 생성기: `python/make_demo_svm_golden.py` (TF 없음)

## 상태
- [x] demo golden 생성
- [x] RTL (`rtl/top_svm.v`)
- [x] TB/ModelSim (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 PASS
- [ ] 실제 MNIST 선형 SVM 학습/export 경로 추가
- [ ] RBF 커널 근사 버전 확장 (선택)
- [ ] 100샘플 회귀

## 실행
`python/`:
```bat
python make_demo_svm_golden.py
```
`sim/`:
```tcl
do run.do
```

## 검증 결과 (demo golden)
- `P7 SVM TB RESULT`
- `samples=10 pass_count=10 fail_count=0`
- `TEST PASS`

## 주의
- 현재는 RBF SVM이 아닌 선형 정수 분류기 bring-up입니다 (MAC/argmax/메모리 포맷 검증 목적).
- RBF는 support vector/LUT 또는 근사식 설계가 추가로 필요합니다.

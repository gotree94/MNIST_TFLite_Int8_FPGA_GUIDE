# Project P5: LUT 기반 분류기 - Python -> Verilog -> ModelSim

## 목표
- LUT lookup 기반 정수 추론 경로를 만들고
- Python golden과 Verilog RTL을 bit-exact로 비교 검증한다.

## 현재 범위 (bring-up)
- 입력: `pixel >> 4`로 양자화한 4-bit nibble (0..15), 784개/sample
- 점수: `score[c] = sum_i LUT[c, i, x_q_i] + bias[c]`
- 예측: `argmax(score)`
- 파라미터:
  - `data/params/lut.mem`: class-major, pixel-major, level-major (int32 hex)
  - `data/params/bias.mem`: class bias (int32 hex)
- demo golden 생성기: `python/make_demo_lut_golden.py` (TF 없음)

## 상태
- [x] demo golden 생성
- [x] RTL (`rtl/top_lut.v`)
- [x] TB/ModelSim (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 PASS
- [ ] 실제 MNIST 학습/양자화/LUT export 경로 추가
- [ ] 100샘플 회귀

## 실행
`python/`:
```bat
python make_demo_lut_golden.py
```
`sim/`:
```tcl
do run.do
```

## 검증 결과 (demo golden)
- `P5 LUT TB RESULT`
- `samples=10 pass_count=10 fail_count=0`
- `TEST PASS`

## 주의
- 현재는 LUT 메모리 포맷/누적/argmax RTL 검증용 demo golden입니다.
- 실제 MNIST용 LUT는 별도 학습/근사 정책이 필요합니다.

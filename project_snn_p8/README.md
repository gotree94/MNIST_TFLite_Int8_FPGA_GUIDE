# Project P8: SNN (간단 LIF) - Python -> Verilog -> ModelSim

## 목표
- 간단한 rate-coded SNN(LIF) 정수 추론을 구현하고
- Python golden과 Verilog RTL을 bit-exact로 비교 검증한다.

## 현재 범위 (bring-up)
- 입력 인코딩: `spike_in(pixel,t)=1 if pixel > t*16 else 0`, `t=0..15`
- 뉴런: LIF (leak + integrate + threshold + subtract reset)
- 규칙:
  - `mem = mem - (mem >> leak_shift) + dot(W, spikes_t) + bias`
  - `if mem >= threshold: spike_count++; mem -= threshold`
- 예측: `argmax(spike_count)`
- demo golden 생성기: `python/make_demo_snn_golden.py` (TF 없음)

## 상태
- [x] demo golden 생성
- [x] RTL (`rtl/top_snn.v`)
- [x] TB/ModelSim (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 PASS
- [ ] 실제 MNIST 학습/가중치 export 경로 추가
- [ ] timestep/membrane trace 디버그 출력 확장
- [ ] 100샘플 회귀

## 실행
`python/`:
```bat
python make_demo_snn_golden.py
```
`sim/`:
```tcl
do run.do
```

## 검증 결과 (demo golden)
- `P8 SNN TB RESULT`
- `samples=10 pass_count=10 fail_count=0`
- `TEST PASS`

## 주의
- 현재는 SNN 파이프라인/상태 업데이트/bit-exact 검증용 demo golden입니다.
- 실제 MNIST 정확도는 학습된 가중치와 인코딩 파라미터 튜닝 후 평가해야 합니다.

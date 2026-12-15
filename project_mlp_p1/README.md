# P1 - 단층 MLP (MNIST) : Python int8 → Verilog → ModelSim

## 목적
- MNIST 단층 MLP를 학습(float32)하고 int8(TFLite PTQ)로 변환
- Python에서 golden(기대 출력) 생성/테스트벡터 export
- Verilog RTL + ModelSim 시뮬레이션으로 golden 대비 일치 검증

## 구조
- `python/train.py` : 학습/평가/baseline 정확도
- `python/quantize_export.py` : int8 TFLite 변환, 양자화 정확도, 파라미터/스케일 export
- `python/golden_sim.py` : 테스트벡터(input/expected) 생성 + TFLite int8 golden 추론
- `rtl/top_mlp.v` : P1 MLP top (FSM + 순차 MAC 기반)
- `tb/tb_top.v` : self-checking testbench
- `sim/run.do` : ModelSim compile/run 스크립트
- `data/` : mem/config/expected 출력

## 실행 순서 (예정)
```bash
cd project_mlp_p1/python
python train.py
python quantize_export.py
python golden_sim.py --num-samples 10
```

ModelSim:
```tcl
cd project_mlp_p1/sim
do run.do
```

## DoD (완료 조건)
- [ ] 1샘플 golden 일치 확인
- [ ] 10샘플 mismatch 0
- [ ] 100샘플 확장 검증
- [ ] baseline_acc / quantized_acc / 결과서 기록

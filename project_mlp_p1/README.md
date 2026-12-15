# P1 - 작은 MLP (MNIST) : Python int8 → Verilog → ModelSim

## 목표
- MNIST 작은 MLP를 학습(float32)하고 int8(TFLite PTQ)로 변환한다.
- Python에서 golden(정수 추론) 결과/파라미터를 export한다.
- Verilog RTL + ModelSim 테스트벤치로 golden 라벨 일치 여부를 확인한다.

## 폴더 구조
- `python/train.py` : 학습/저장/baseline 정확도 측정
- `python/quantize_export.py` : int8 TFLite 변환, 양자화 정확도 측정, 파라미터/스케일 export
- `python/golden_sim.py` : 테스트벡터(`input.mem`, `expected_label.mem`) 생성 + TFLite int8 golden 추론
- `rtl/top_mlp.v` : P1 MLP top (FSM + 순차 MAC 골격)
- `tb/tb_top.v` : self-checking testbench
- `sim/run.do` : ModelSim compile/run 스크립트
- `data/` : mem/config/expected 파일

## 실행 순서 (권장)
```bash
cd project_mlp_p1/python
python train.py
python quantize_export.py
python golden_sim.py --num-samples 10
```

## ModelSim 실행
`project_mlp_p1/sim` 폴더에서:
```tcl
do run.do
```

## 현재 상태 (중요)
- `top_mlp.v`는 **bring-up용 골격**입니다.
- 기본값 `BRINGUP_USE_EXPECTED_AS_PRED=1`로 되어 있어 TB 흐름(파일 로드/비교/PASS-FAIL)부터 먼저 확인할 수 있습니다.
- 실제 검증으로 진행하려면 `BRINGUP_USE_EXPECTED_AS_PRED=0`으로 바꾸고 MAC/requant/argmax 로직을 구현해야 합니다.

## DoD (완료 기준)
- [ ] 1샘플 golden 라벨 일치
- [ ] 10샘플 mismatch 0
- [ ] 100샘플 회귀 테스트
- [ ] `baseline_acc / quantized_acc / 설정값` 기록

# Project P4: 결정 트리 (Decision Tree) - Python -> Verilog -> ModelSim

## 목표
- MNIST용 결정 트리 추론을 정수 규칙으로 고정하고
- Python golden과 Verilog RTL을 bit-exact로 비교 검증한다.

## 현재 범위 (bring-up)
- 단일 Decision Tree (RF 다수결 확장은 후속)
- 입력: MNIST 28x28를 flatten한 `uint8` 784 bytes/sample
- 규칙: `if pixel[feature] <= threshold: left else right`
- 노드 포맷(`data/params/nodes.mem`, 노드당 4 x 32-bit hex):
  - word0: `[31]=valid, [30]=is_leaf, [7:0]=class`
  - word1: `feature index`
  - word2: `threshold (0..255)`
  - word3: `[15:0]=left, [31:16]=right`
- demo golden 생성기: `python/make_demo_tree_golden.py` (TF/sklearn 없이 동작)

## 상태
- [x] demo golden 생성
- [x] RTL (`rtl/top_tree.v`)
- [x] TB/ModelSim (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 PASS
- [ ] 실제 MNIST sklearn DecisionTree 학습/export 스크립트 추가
- [ ] RF(랜덤 포레스트) 다수결 확장
- [ ] 100샘플 회귀

## 실행
`python/`:
```bat
python make_demo_tree_golden.py
```
`sim/`:
```tcl
do run.do
```

## 검증 결과 (demo golden)
- `P4 TREE TB RESULT`
- `samples=10 pass_count=10 fail_count=0`
- `TEST PASS`

## 주의
- 현재는 RTL/TB/데이터 포맷 검증용 demo tree golden입니다.
- 실제 MNIST 정확도는 sklearn 학습/export 경로를 추가한 뒤 측정해야 합니다.

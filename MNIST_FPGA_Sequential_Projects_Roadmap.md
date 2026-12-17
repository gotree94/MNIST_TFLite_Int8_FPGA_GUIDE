# MNIST FPGA 모델 순차 구현 로드맵 (Python int8 → Verilog → ModelSim)

이 문서는 **작은 MLP부터 SNN까지 8개 모델**을 한 번에 병렬로 하지 않고, **순차적으로 1개씩** 완성하는 실행 계획이다.  
기본 흐름은 각 프로젝트마다 동일하게 유지한다.

- 참고 기존 문서: `PC_MNIST_to_TFLite_실습.md` (같은 폴더)
- 권장 시작점: **P1. 작은 MLP**

---

## 1. 공통 목표

- Python에서 MNIST 분류 모델을 만들고 검증한다.
- 모델을 **int8 또는 정수(fixed-point/bit) 표현**으로 변환한다.
- Verilog RTL로 추론 경로를 구현한다.
- ModelSim에서 Python golden 결과와 비교해 검증한다.
- 프로젝트마다 재사용 가능한 템플릿(데이터 포맷, testbench, run 스크립트)을 누적한다.

## 2. 공통 원칙 (중요)

- [ ] **순차 진행**: P1 완료(DoD 충족) 후 P2 시작.
- [ ] **Golden 기준은 정수 모델**: float32 결과가 아니라 RTL과 동일 규칙의 정수 연산 결과와 비교.
- [ ] **규칙 고정**: rounding / saturation / shift / clip / 데이터 순서를 Python-RTL에서 동일하게 사용.
- [ ] **작게 검증 후 확장**: 1샘플 → 10샘플 → 100샘플.
- [ ] **디버그 포인트 저장**: 최종 라벨뿐 아니라 중간 값(score/feature/trace)도 일부 저장.

## 3. 권장 진행 순서

| 순서 | 프로젝트 | 왜 이 순서인가 | 재사용 산출물 |
|---|---|---|---|
| P1 | 작은 MLP | 가장 단순, 공통 검증 인프라 구축 | MAC, argmax, mem load, TB, run.do |
| P2 | 작은 CNN / LeNet-5 | P1 인프라 재사용 + CNN 구조 확장 | line buffer, window, conv, pool |
| P3 | BNN | FPGA 친화적(비트 연산), 검증 템플릿 재사용 | XNOR-popcount, bit-pack 포맷 |
| P4 | 결정트리 / 랜덤 포레스트 | NN과 다른 분기형 구조 분리 경험 | node table, tree walker, vote |
| P5 | LUT 기반 신경망 | LUT/ROM 기반 추론 구조 실습 | LUT ROM, addr gen, accumulator |
| P6 | k-NN | 구현 단순, 메모리/연산량 이슈 확인 | distance unit, top-k/min selector |
| P7 | SVM (RBF) | RBF 근사(지수)로 난이도 상승 | fixed-point kernel approx |
| P8 | SNN | 시간축 상태/스파이크 모델링 (가장 상이) | timestep FSM, LIF neuron |

> P6~P8은 필요 시 순서 조정 가능. 단, **P1~P3 선행**을 권장.

## 4. 공통 프로젝트 템플릿 (모든 모델 공통)

### 4.1 폴더 구조
```text
project_<model_name>/
  python/
    train.py                 # 학습/평가 (float baseline)
    quantize_export.py       # int8/정수화 + 파라미터 export
    golden_sim.py            # RTL과 동일 규칙의 정수 golden 시뮬레이터
    make_vectors.py          # 테스트 벡터(.mem) 생성
  data/
    input.mem
    expected_label.mem
    expected_score.mem       # 선택 (디버그용)
    config.txt               # shape/bit-width/scale/zero-point
    params/                  # weight/bias/lut/tree table 등
  rtl/
    top.v
    (model specific modules...)
  tb/
    tb_top.v
  sim/
    run.do
  README.md
```

### 4.2 공통 데이터 포맷 (권장)
- [ ] `input.mem` : 샘플 입력 (hex, 1줄=1값 또는 1줄=1샘플 규칙을 README에 명시)
- [ ] `expected_label.mem` : 샘플별 정답 라벨
- [ ] `expected_score.mem` : (선택) argmax 전 점수/누적값
- [ ] `params/*.mem` : 가중치/바이어스/threshold/LUT/노드테이블
- [ ] `config.txt` : 차원, bit-width, scale/zp, rounding 모드

### 4.3 공통 워크플로우 (각 프로젝트 반복)
1. **Python baseline**
   - [ ] MNIST 로드/전처리
   - [ ] 모델 학습/평가 (`baseline_acc` 기록)
2. **정수화 (int8/정수)**
   - [ ] 모델 유형에 맞는 방식 적용
   - [ ] 정수화 정확도 기록 (`quantized_acc`)
3. **Golden reference 생성**
   - [ ] RTL과 동일한 정수 연산 규칙으로 Python golden 시뮬레이터 작성
   - [ ] `*.mem` 테스트벡터 생성
4. **Verilog RTL 구현**
   - [ ] FSM + datapath + memory 구조로 분리
   - [ ] `$readmemh`로 파라미터/입력 로드
5. **ModelSim 검증**
   - [ ] self-checking testbench 작성
   - [ ] 1 → 10 → 100 샘플 순서로 검증
6. **완료 정리**
   - [ ] mismatch 원인/해결 기록
   - [ ] 재사용 모듈/스크립트 정리

### 4.4 공통 완료 기준 (DoD)
- [ ] Python golden과 RTL 결과가 정의한 기준으로 일치 (라벨 또는 점수)
- [ ] 10샘플 이상 회귀 테스트 통과
- [ ] `run.do`로 재현 가능
- [ ] README에 정확도/설정/이슈/다음 개선점 기록

## 5. 모델별 "정수화" 해석 가이드 (혼동 방지)

| 모델 | 권장 정수화 방식 | 비고 |
|---|---|---|
| 작은 MLP | TFLite int8 PTQ (또는 fixed-point) | 가장 먼저 수행 |
| 작은 CNN/LeNet-5 | TFLite int8 PTQ | Conv/Pool/FC 포함 |
| BNN | 1-bit weight/activation + 정수 threshold | 실질적으로 binary quantization |
| 결정트리/랜덤포레스트 | feature/threshold 정수 스케일링 + 정수 node table | 신경망 양자화와 방식 다름 |
| LUT 기반 신경망 | LUT 입력/출력 bit-width 고정 (정수 인덱스/값) | 메모리-정확도 trade-off |
| k-NN | 입력/거리 정수화 (L1 권장) | 데이터셋 크기 축소 권장 |
| SVM (RBF) | fixed-point 파라미터 + RBF 근사(LUT/구간선형) | 근사 오차 관리 필요 |
| SNN | fixed-point membrane/weight + integer timestep | 시간축 시뮬레이션 필수 |

---

## 6. 지금 시작할 프로젝트: P1. 작은 MLP (권장 시작점)

### 6.1 P1 목표
- MNIST용 작은 MLP를 int8/fixed-point로 추론 가능하게 만들고,
- Verilog 순차 MAC 구조로 1개 샘플 추론을 정확히 재현한 뒤,
- 10~100개 샘플로 확장 검증한다.

### 6.2 P1 범위 (처음에는 작게)
- [ ] 입력: MNIST 28x28 (784)
- [ ] 구조(초기 권장): `784 -> 64 -> 32 -> 10` (또는 `784 -> 128 -> 64 -> 10`)
- [ ] 활성화: ReLU (은닉층), 출력은 argmax
- [ ] 양자화: TFLite int8 PTQ 우선
- [ ] RTL: **순차 MAC 1개/소수 개**로 시작 (병렬화는 나중)

### 6.3 P1 단계별 체크리스트

#### A. Python 학습/기준선
- [ ] `python/train.py` 작성
- [ ] MNIST 학습/테스트 정확도 확인
- [ ] 모델 저장 (`.h5` 또는 SavedModel)
- [ ] `baseline_acc` 기록

#### B. int8 변환 + 파라미터 추출
- [ ] `python/quantize_export.py` 작성
- [ ] TFLite int8 모델 생성 (`.tflite`)
- [ ] TFLite interpreter로 정수화 정확도 확인 (`quantized_acc`)
- [ ] 텐서 양자화 파라미터(scale, zero-point) 확인/기록
- [ ] weight/bias를 레이어별 `.mem` 또는 `.hex`로 export

#### C. RTL용 Golden 시뮬레이터 (핵심)
- [ ] `python/golden_sim.py` 작성
- [ ] Python에서 정수 연산 규칙(예: accumulator, requant shift/round/saturate) 명시
- [ ] TFLite/int8 기준 샘플에 대해 golden 출력 생성
- [ ] `data/input.mem`, `data/expected_label.mem` 생성 (최소 10개)

#### D. Verilog RTL 구현 (P1 최소 구성)
- [ ] `rtl/rom_weights.v` 또는 공통 mem loader 방식 결정
- [ ] `rtl/mac_unit.v` (곱셈+누적)
- [ ] `rtl/relu.v` (또는 조건 처리)
- [ ] `rtl/argmax.v`
- [ ] `rtl/top_mlp.v` (FSM: load/input -> layer1 -> layer2 -> output)
- [ ] 파라미터를 `config.txt`/`parameter`로 정리

#### E. ModelSim 테스트벤치/실행
- [ ] `tb/tb_top.v` 작성 (입력 로드, 클럭/리셋, done 신호 감지)
- [ ] expected_label 비교 및 PASS/FAIL 출력
- [ ] `sim/run.do` 작성 (compile/run/wave)
- [ ] 1샘플 파형으로 FSM/MAC 동작 확인

#### F. P1 완료 기준 (DoD)
- [ ] 1샘플: golden과 동일 라벨
- [ ] 10샘플: golden과 동일 라벨 100%
- [ ] 100샘플: 회귀 테스트 수행 (mismatch 0 목표)
- [ ] `README.md`에 아래 기록
  - baseline_acc / quantized_acc
  - 테스트 샘플 수 / mismatch 수
  - bit-width, scale/zp 처리 방식
  - ModelSim 실행 방법

### 6.4 P1에서 반드시 남겨야 하는 재사용 자산
- [ ] 공통 testbench 템플릿 (`tb_top.v` 패턴)
- [ ] 공통 `run.do` 템플릿
- [ ] 공통 데이터 포맷 (`input.mem`, `expected_label.mem`, params)
- [ ] 정수 연산 규칙 문서(반올림/포화/쉬프트)

## 7. P2~P8 진행 시 체크 포인트 (모델별)

### P2. 작은 CNN / LeNet-5
- [ ] Conv/Pool/FC 데이터 흐름 분해
- [ ] line buffer/window generator 검증
- [ ] 중간 feature map 일부를 golden과 비교
- [ ] 패딩/stride/채널 순서 문서화

### P3. BNN
- [ ] 이진화 규칙(±1 또는 {0,1}) 고정
- [ ] bit-pack 순서(LSB/MSB) 고정
- [ ] XNOR + popcount + threshold golden 비교

### P4. 결정트리 / 랜덤 포레스트
- [ ] 노드 테이블 포맷(`feature`, `threshold`, `left/right`, `leaf`) 정의
- [ ] DT 1개 먼저 검증 후 RF 다수결 확장
- [ ] 노드 방문 trace 로그 비교

### P5. LUT 기반 신경망
- [ ] LUT 주소 비트폭/데이터 비트폭 결정
- [ ] LUT 생성 스크립트와 ROM 초기화 파일 일치 확인
- [ ] LUT 정밀도 vs 정확도 기록

### P6. k-NN
- [ ] 기준 샘플 개수 축소(실습용) 결정
- [ ] 거리 함수(L1 권장) 고정
- [ ] 거리값/최근접 인덱스/최종 라벨 비교

### P7. SVM (RBF)
- [ ] 지원벡터 수 제한(작게 시작)
- [ ] RBF 근사 방식(LUT/구간선형 등) 선택
- [ ] kernel 근사 오차 허용치 설정

### P8. SNN
- [ ] 입력 인코딩(rate coding 등)과 timestep 수 고정
- [ ] LIF 파라미터(누설/임계값/리셋) 정수화
- [ ] timestep별 membrane/spike 로그 비교

## 8. ModelSim 검증 체크리스트 (공통)

- [ ] `run.do` 한 번으로 compile + simulate 실행 가능
- [ ] TB가 샘플 수 / PASS / FAIL / 첫 mismatch index 출력
- [ ] mismatch 시 `sample_id`, `expected`, `actual`, `cycle/time` 출력
- [ ] reset 후 샘플 간 상태 누수 없음
- [ ] 동일 입력 재실행 시 결과 동일(재현성)

## 9. 프로젝트 운영 규칙 (순차 진행용)

- [ ] 한 번에 **한 모델만** 진행 (WIP 1개)
- [ ] 각 모델 시작 시 목표/범위/DoD를 먼저 확정
- [ ] 막히면 "정수화 규칙 불일치"부터 점검 (Python vs RTL)
- [ ] 완료 후 다음 모델로 넘어가기 전에 템플릿 정리

## 10. 바로 다음 액션 (오늘 할 일)

1. [ ] `project_mlp_p1/` 폴더를 위 템플릿으로 생성
2. [ ] P1용 `train.py`부터 작성/실행해 baseline 정확도 확보
3. [ ] TFLite int8 변환 후 `quantized_acc` 확인
4. [ ] 10개 샘플 golden(`input.mem`, `expected_label.mem`) 추출
5. [ ] Verilog top/FSM/MAC/argmax 최소 골격 작성 후 ModelSim에서 1샘플 검증 시작

---

### 메모
- 이 로드맵은 "구현 가능성 + 검증 가능성"을 우선으로 설계했다.
- 성능 최적화(병렬 MAC, 파이프라인, BRAM 최적화)는 각 프로젝트의 **기본 검증 완료 후** 진행한다.

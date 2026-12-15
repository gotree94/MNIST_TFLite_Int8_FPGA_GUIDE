# MNIST FPGA 순차 프로젝트 로드맵 (Python int8 → Verilog → ModelSim)

이 문서는 **단층 MLP부터 SNN까지 8개 모델**을 한 번에 다하려 하지 않고, **우선순위 1단계**부터 차근차근 완성하기 위한 로드맵입니다.  
각 단계는 끝까지 완결된 형태로 만드는 것을 목표로 합니다.

- 선행 참고 문서: `PC_MNIST_to_TFLite_가이드.md` (로컬 환경)
- 현재 최우선: **P1. 단층 MLP**

---

## 1. 핵심 목표

- Python에서 MNIST 모델 학습 및 평가를 수행합니다.
- 모델을 **int8 양자화 및 고정소수점(fixed-point/bit) 모델**로 변환합니다.
- Verilog RTL로 하드웨어 모델을 구현합니다.
- ModelSim에서 Python golden 기준과 일치하는지 검증합니다.
- 끝까지 동작하는 최소 기능 제품(디렉터리 구조, testbench, run 스크립트)을 남깁니다.

## 2. 공통 원칙 (전체)

- [ ] **단계별 완료**: P1 완성(DoD 충족) 후 P2로 진행합니다.
- [ ] **Golden 기준 고정 후 구현**: float32가 아닌 실제 RTL과 동일한 연산 기준의 golden 출력을 먼저 만듭니다.
- [ ] **정밀도 일치**: rounding / saturation / shift / clip / 부호 처리가 Python-RTL 간에 일치해야 합니다.
- [ ] **단계적 검증 및 확장**: 1샘플 → 10샘플 → 100샘플.
- [ ] **재현성 및 추적 가능성**: 입력 벡터와 기준 출력 및 로그(score/feature/trace)를 남길 수 있어야 합니다.

## 3. 전체 모델 로드맵

| 단계 | 모델 종류 | 선행 단계 및 전제 조건 | 핵심 구현 요소 |
|---|---|---|---|
| P1 | 단층 MLP | 선행 없음, 기본 개발 환경 구축 | MAC, argmax, mem load, TB, run.do |
| P2 | 합성곱 CNN / LeNet-5 | P1 구조 검증 완료 + CNN 연산 이해 | line buffer, window, conv, pool |
| P3 | BNN | FPGA 자원(메모리 등), 이진 연산 개념 이해 | XNOR-popcount, bit-pack 변환 |
| P4 | 의사결정나무 / 랜덤 포레스트 | NN과 다른 분기 구조 이해 및 설계 | node table, tree walker, vote |
| P5 | LUT 기반 분류기 | LUT/ROM 기반 추론 구조 이해 | LUT ROM, addr gen, accumulator |
| P6 | k-NN | 거리 계산, 정렬/최솟값 탐색 구조 이해 | distance unit, top-k/min selector |
| P7 | SVM (RBF) | RBF 커널(지수)의 고정소수점 근사 이해 | fixed-point kernel approx |
| P8 | SNN | 스파이크 인코딩/누적 모델 이해 (추후 확장) | timestep FSM, LIF neuron |

> P6~P8은 추후 확장 및 심화 단계입니다. 우선, **P1~P3 완성**에 집중합니다.

## 4. 표준 디렉터리 구조 (전 단계 공통)

### 4.1 디렉터리 트리
```text
project_<model_name>/
  python/
    train.py                 # 학습/평가 (float baseline)
    quantize_export.py       # int8/양자화 + 파라미터 export
    golden_sim.py            # RTL과 동일한 연산 기준 golden 생성기
    make_vectors.py          # 테스트 벡터(.mem) 생성
  data/
    input.mem
    expected_label.mem
    expected_score.mem       # 선택 (디버깅용)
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

### 4.2 데이터 파일 규칙 (권장)
- [ ] `input.mem` : 입력 샘플 (hex, 1줄=1픽셀 또는 1줄=1샘플 규칙은 README에 명시)
- [ ] `expected_label.mem` : 정답 레이블 목록
- [ ] `expected_score.mem` : (선택) argmax 전 점수/로짓
- [ ] `params/*.mem` : 가중치/바이어스/threshold/LUT/트리테이블
- [ ] `config.txt` : 형상, bit-width, scale/zp, rounding 규칙

### 4.3 공통 작업흐름 (각 단계별 반복)
1. **Python baseline**
   - [ ] MNIST 학습/평가
   - [ ] 모델 저장 (`.h5` 또는 SavedModel)
   - [ ] 기준 정확도 확인 (`baseline_acc` 기록)
2. **양자화 (int8/이진)**
   - [ ] 모델 양자화 및 변환 수행
   - [ ] 양자화 모델 정확도 확인 (`quantized_acc`)
3. **Golden reference 생성**
   - [ ] RTL과 연산 순서 및 포맷을 맞춘 Python golden 시뮬레이터 구현
   - [ ] `*.mem` 테스트벡터 생성
4. **Verilog RTL 구현**
   - [ ] FSM + datapath + memory 인터페이스 구성
   - [ ] `$readmemh`로 파라미터/입력 로드
5. **ModelSim 시뮬레이션**
   - [ ] self-checking testbench 구성
   - [ ] 1 → 10 → 100 샘플 순차 검증
6. **결과 정리**
   - [ ] mismatch 원인/해결 기록
   - [ ] 다음 단계 반영/개선사항 정리

### 4.4 단계 완료 조건 (DoD)
- [ ] Python golden과 RTL 출력이 기대 범위 내에서 일치 (불일치 원인 설명 가능)
- [ ] 10샘플 이상 검증 시나리오 통과
- [ ] `run.do`로 재현 가능
- [ ] README에 목적/구조/실행법/결과 요약 기록

## 5. 단계별 "양자화" 접근 방식 (참고 기준)

| 단계 | 모델 양자화 방식 | 비고 |
|---|---|---|
| 단층 MLP | TFLite int8 PTQ (또는 fixed-point) | 기준 파이프라인 확립 |
| 합성곱 CNN/LeNet-5 | TFLite int8 PTQ | Conv/Pool/FC 연계 |
| BNN | 1-bit weight/activation + 임계값 threshold | 극단적 binary quantization |
| 의사결정나무/랜덤포레스트 | feature/threshold 양자화 및 노드 테이블화 | 학습 파이프라인 별도 구성 |
| LUT 기반 분류기 | LUT 주소/출력 bit-width 설계 (정밀도 vs 면적) | 메모리-정확도 trade-off |
| k-NN | 특징/거리 양자화 (L1 거리) | 거리계산 병렬화 구조 검토 |
| SVM (RBF) | fixed-point 내적 + RBF 커널(LUT/다항식 등) | 연산 복잡도 관리 필요 |
| SNN | fixed-point membrane/weight + integer timestep | 시간축 누적모델 적용 |

---

## 6. 상세 실행 가이드: P1. 단층 MLP (최우선 목표)

### 6.1 P1 목적
- MNIST용 단층 MLP를 int8/fixed-point로 양자화 변환 파이프라인을 만들고,
- Verilog 기반 MAC 연산으로 1샘플 추론 동작을 검증한 뒤,
- 10~100개 샘플로 확장 검증합니다.

### 6.2 P1 사양 (초기 기준)
- [ ] 입력: MNIST 28x28 (784)
- [ ] 구조(예시 권장): `784 -> 64 -> 32 -> 10` (또는 `784 -> 128 -> 64 -> 10`)
- [ ] 활성화: ReLU (은닉층), 출력은 argmax
- [ ] 양자화: TFLite int8 PTQ 기준
- [ ] RTL: **순차 MAC 1개/소수 개**로 구성 (초기 단순화)

### 6.3 P1 세부 체크리스트

#### A. Python 학습/평가
- [ ] `python/train.py` 작성
- [ ] MNIST 학습/평가 파이프라인 동작 확인
- [ ] 모델 저장 (`.h5` 또는 SavedModel)
- [ ] `baseline_acc` 기록

#### B. int8 양자화 + 파라미터 추출
- [ ] `python/quantize_export.py` 작성
- [ ] TFLite int8 모델 변환 (`.tflite`)
- [ ] TFLite interpreter로 양자화 정확도 확인 (`quantized_acc`)
- [ ] 각 레이어 양자화 파라미터(scale, zero-point) 확인/기록
- [ ] weight/bias를 정수로 변환해 `.mem` 또는 `.hex`로 export

#### C. RTL용 Golden 시뮬레이터 (핵심)
- [ ] `python/golden_sim.py` 작성
- [ ] Python에서 실제 하드웨어 연산 모사(accumulator, requant shift/round/saturate) 구현
- [ ] TFLite/int8 모델 추론 결과와 golden 일치 확인
- [ ] `data/input.mem`, `data/expected_label.mem` 생성 (최소 10개)

#### D. Verilog RTL 구현 (P1 최소 구성)
- [ ] `rtl/rom_weights.v` 또는 메모리 로더 모듈 구성
- [ ] `rtl/mac_unit.v` (곱셈+누적)
- [ ] `rtl/relu.v` (음수 클리핑 등)
- [ ] `rtl/argmax.v`
- [ ] `rtl/top_mlp.v` (FSM: load/input -> layer1 -> layer2 -> output)
- [ ] 파라미터는 `config.txt`/`parameter`로 정합

#### E. ModelSim 시뮬레이션/검증
- [ ] `tb/tb_top.v` 작성 (클럭 생성, 리셋/시작, done 신호 대기)
- [ ] expected_label 비교 및 PASS/FAIL 출력
- [ ] `sim/run.do` 작성 (compile/run/wave)
- [ ] 1샘플 단위에서 FSM/MAC 파형 확인

#### F. P1 완료 조건 (DoD)
- [ ] 1샘플: golden과 출력 일치
- [ ] 10샘플: golden과 일치율 100%
- [ ] 100샘플: 전체 파이프라인 동작 (mismatch 0 목표)
- [ ] `README.md`에 결과 기록
  - baseline_acc / quantized_acc
  - 테스트 샘플 수 / mismatch 수
  - bit-width, scale/zp 요약 기록
  - ModelSim 실행 방법

### 6.4 P1에서 반드시 남길 최소 산출물 체크리스트
- [ ] 동작 testbench 파일 (`tb_top.v` 등)
- [ ] 동작 `run.do` 스크립트
- [ ] 샘플 테스트 벡터 (`input.mem`, `expected_label.mem`, params)
- [ ] 간단 요약 문서(목적/구조/실행법)

## 7. P2~P8 방향 및 주요 체크포인트 (요약)

### P2. 합성곱 CNN / LeNet-5
- [ ] Conv/Pool/FC 계층별 연산 분리 설계
- [ ] line buffer/window generator 구현
- [ ] 중간 feature map 출력을 golden과 비교
- [ ] 패딩/stride/채널 정렬 규칙 일치

### P3. BNN
- [ ] 양자화 값({-1, +1} 또는 {0, 1}) 정의
- [ ] bit-pack 순서(LSB/MSB) 통일
- [ ] XNOR + popcount + threshold golden 검증

### P4. 의사결정나무 / 랜덤 포레스트
- [ ] 트리 노드 테이블(`feature`, `threshold`, `left/right`, `leaf`) 정의
- [ ] DT 1개 단일 추론 후 RF 다수결 확장
- [ ] 노드 방문 trace 디버깅 지원

### P5. LUT 기반 분류기
- [ ] LUT 입력 특징/해상도 설계 및 검증
- [ ] LUT 크기 산정과 ROM 초기화 파일 생성 및 확인
- [ ] LUT 크기 vs 정확도 비교

### P6. k-NN
- [ ] 특징 벡터 저장 방식 설계(메모리)
- [ ] 거리 계산(L1 등) 구현
- [ ] 최솟값/상위-k 선택/투표 로직 구현

### P7. SVM (RBF)
- [ ] 지원벡터 및 계수 고정소수점화
- [ ] RBF 커널 근사(LUT/다항식 등) 구현
- [ ] kernel 연산 결과 수치 검증

### P8. SNN
- [ ] 스파이크 인코딩(rate coding 등) 및 timestep 수 설정
- [ ] LIF 미분방정식(누설/임계값/리셋) 이산화 구현
- [ ] timestep별 membrane/spike 상태 추적

## 8. ModelSim 검증 체크리스트 (공통)

- [ ] `run.do` 한 번으로 compile + simulate 재현 가능
- [ ] TB에서 전체 PASS / FAIL / 총 mismatch index 출력
- [ ] mismatch 시 `sample_id`, `expected`, `actual`, `cycle/time` 기록
- [ ] reset 및 재시작 시 상태 초기화 확인
- [ ] 불일치 발생 원인 분석 및 기록(정밀도/인덱스)

## 9. 프로젝트 관리 원칙 (실행 가이드)

- [ ] 한 번에 **한 단계**만 집중 (WIP 1개)
- [ ] 한 단계 끝날 때 결과/이슈/DoD를 문서에 기록
- [ ] 막히면 "원인 가설 세우기"부터 시작 (Python vs RTL)
- [ ] 과도한 최적화보다 먼저 돌아가는 전체 흐름 확보

## 10. 즉시 실행 순서 (오늘 할 일)

1. [ ] `project_mlp_p1/` 폴더 및 하위 구조 생성
2. [ ] P1용 `train.py`?? 학습/평가 baseline 정확도 확보
3. [ ] TFLite int8 변환 및 `quantized_acc` 확인
4. [ ] 10개 샘플 golden(`input.mem`, `expected_label.mem`) 생성
5. [ ] Verilog top/FSM/MAC/argmax 뼈대 작성 및 ModelSim에서 1샘플 동작 확인

---

### 메모
- 이 문서는 "작업 기준 + 진행 관리"로 계속 업데이트하면서 씁니다.
- 하드웨어 아키텍처(병렬 MAC, 파이프라인, BRAM 배치)는 각 단계에서 **작동 확인 후 점진적**으로 확장합니다.

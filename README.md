# MNIST TFLite Int8 모델의 FPGA 구현 가이드

> **목표**: PC에서 학습하고 STM32F411에서 구동을 확인한 MNIST TFLite Int8 모델을 FPGA로 구현하여 손글씨 인식을 수행한다.
> 모델 구조(RTL)는 고정하고, 가중치·bias·양자화 상수는 별도 파일로 분리해 주입하는 방식을 다룬다.
> 이어서 MLP·CNN 및 FPGA에 적합한 다른 모델들을 비교한다.

---

## 목차

1. [현재 모델 분석: MLP이며 CNN이 아니다](#1-현재-모델-분석-mlp이며-cnn이-아니다)
2. [TFLite Int8 연산 원리](#2-tflite-int8-연산-원리)
3. [전체 구현 흐름과 파라미터 주입 방식](#3-전체-구현-흐름과-파라미터-주입-방식)
4. [파라미터 추출 (Python)](#4-파라미터-추출-python)
5. [골든 모델 (bit-exact numpy)](#5-골든-모델-bit-exact-numpy)
6. [RTL 구조](#6-rtl-구조)
7. [메모리 용량 확인](#7-메모리-용량-확인)
8. [MLP와 CNN 비교](#8-mlp와-cnn-비교)
9. [CNN 계열과 다른 신경망 계열](#9-cnn-계열과-다른-신경망-계열)
10. [FPGA 친화도와 추천 모델: 작은 CNN](#10-fpga-친화도와-추천-모델-작은-cnn)
11. [비교 가능한 모델 후보](#11-비교-가능한-모델-후보)
12. [진행 순서](#12-진행-순서)
13. [프로젝트 구현 현황 (최종)](#13-프로젝트-구현-현황-최종)

---

## 1. 현재 모델 분석: MLP이며 CNN이 아니다

`PC_MNIST_to_TFLite_실습.md`의 모델은 Dense 층만으로 구성된 **MLP(다층 퍼셉트론)** 이다.

```python
InputLayer(28, 28, 1)
Flatten()                      # 28×28 → 784
Dense(128, relu)
Dense(64, relu)
Dense(10, softmax)
```

`Conv2D`, `MaxPooling2D` 같은 합성곱·풀링 층은 없다.

| 항목 | 값 |
|---|---|
| 구조 | 784 → 128 → 64 → 10 |
| MAC 횟수 | 784×128 + 128×64 + 64×10 = **109,184회** |
| 가중치 (int8) | 109,184 bytes |
| bias (int32) | 202개 = 808 bytes |
| 정확도 | 약 97% |

Conv나 복잡한 연산이 없어 FPGA 구현이 단순하다.

---

## 2. TFLite Int8 연산 원리

TFLite Int8 추론은 정수 연산만으로 이루어진다. 하드웨어도 이 식을 그대로 구현하면 된다.

```
acc  = bias + Σ (x_q − x_zp) · w_q          ← int32 누산
y_q  = clamp( round(acc · M) + y_zp )        ← M = (s_x · s_w) / s_y
```

- `M`은 실수이므로 **정수 `M0`(Q31)와 비트 시프트**로 바꿔 저장한다 (gemmlowp 방식). FPGA에는 실수 연산이 없다.
- **ReLU**는 clamp 하한을 `y_zp`로 두면 된다.
- **Softmax**는 하드웨어에서 생략하고 마지막 FC의 int8 출력에서 **argmax**만 수행한다. softmax가 단조 함수라 결과가 같다.
- 입력 scale이 1/255, zero-point가 −128이면 `x_q − x_zp`는 **원래 픽셀값(0~255)** 이다. 입력단은 픽셀을 그대로 곱하면 된다. (실제 값은 4장 스크립트 출력으로 확인한다.)
- 1층 누산 범위: 784 × 255 × 127 ≈ 2,500만 → 32bit 누산기로 충분하다.

---

## 3. 전체 구현 흐름과 파라미터 주입 방식

```
[Python] .tflite → 정수 파라미터 추출 → w0/w1/w2.mem, b*.mem, params.vh
            └→ numpy 정수 연산 "골든 모델"(TFLite와 bit-exact)
[RTL]    범용 FC 레이어 모듈 (IN, OUT, ZX, ZY, M0, SHIFT는 parameter)
            └→ $readmemh로 .mem 로드 → BRAM
[검증]   골든 모델의 중간/최종 출력 = 테스트벤치 기대값
[보드]   UART로 784바이트 수신(실습 자료의 패킷 프로토콜 재사용) → 결과 1바이트 송신
```

### 파라미터를 별도로 설정하는 두 가지 방법

| 방식 | 설명 | 특징 |
|---|---|---|
| **합성 시 초기화** | `$readmemh`(또는 `.mif`/`.coe`)로 BRAM 초기값 지정 | 모델 교체 시 .mem만 바꾸고 비트스트림 재생성. **처음엔 이 방식을 권장** |
| **런타임 로드** | ROM 대신 쓰기 가능한 RAM을 두고 UART/SPI/AXI로 가중치 다운로드 | 같은 구조의 다른 모델을 비트스트림 재생성 없이 교체 |

구조(레이어 수, 차원)가 바뀌면 RTL parameter를 바꿔 다시 합성해야 한다.

---

## 4. 파라미터 추출 (Python)

`mnist_int8_quantized.tflite`에서 레이어별 정수 파라미터를 뽑는 스크립트이다. `_get_ops_details()`는 비공개 API라 TF 버전에 따라 달라질 수 있다.

```python
import numpy as np, tensorflow as tf, math

interp = tf.lite.Interpreter(model_path='mnist_int8_quantized.tflite')
interp.allocate_tensors()
det = {d['index']: d for d in interp.get_tensor_details()}
fcs = [op for op in interp._get_ops_details() if op['op_name'] == 'FULLY_CONNECTED']

def qp(i):
    q = det[i]['quantization_parameters']
    return q['scales'], q['zero_points']

def quant_multiplier(m):
    mant, exp = math.frexp(m)              # m = mant * 2**exp, mant in [0.5,1)
    q = int(round(mant * (1 << 31)))
    if q == (1 << 31): q //= 2; exp += 1
    return q, exp                          # exp<=0 → 오른쪽 시프트 = -exp

layers = []
for n, op in enumerate(fcs):
    x, w, b = op['inputs'][:3]; y = op['outputs'][0]
    (sx,), (zx,) = qp(x); sw, _ = qp(w); (sy,), (zy,) = qp(y)
    assert len(sw) == 1, "per-channel 양자화: 출력 채널마다 M0/SHIFT 테이블 필요"
    W = interp.get_tensor(w)               # int8  [out, in]
    B = interp.get_tensor(b)               # int32 [out]
    m0, e = quant_multiplier(sx * sw[0] / sy)
    layers.append(dict(W=W, B=B, zx=int(zx), zy=int(zy), m0=m0, shift=e,
                       relu=(n < len(fcs) - 1)))
    open(f'w{n}.mem', 'w').write(''.join(f'{int(v)&0xFF:02x}\n' for v in W.flatten()))
    open(f'b{n}.mem', 'w').write(''.join(f'{int(v)&0xFFFFFFFF:08x}\n' for v in B))
    print(f'L{n}: in={W.shape[1]} out={W.shape[0]} ZX={zx} ZY={zy} M0={m0} shift={e}')
```

- 가중치는 `[out][in]` 순서로 펼친다. 뉴런 하나의 784개 가중치가 연속 주소에 놓이므로 카운터 하나로 순차 읽기가 가능하다.
- 마지막 FC 출력(softmax 이전)이 argmax 대상이 된다.

---

## 5. 골든 모델 (bit-exact numpy)

RTL을 쓰기 전에 TFLite 출력과 **비트 단위로 일치하는** 정수 numpy 모델을 먼저 만든다. 이후 RTL 디버깅의 기준이 된다.

```python
def srdhm(a, b):                           # SaturatingRoundingDoublingHighMul
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else (1 - (1 << 30))
    t = ab + nudge
    return t // (1 << 31) if t >= 0 else -((-t) // (1 << 31))   # 0 방향 절삭

def rdivpot(x, e):                         # RoundingDivideByPOT
    mask = (1 << e) - 1
    rem, thr = x & mask, (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if rem > thr else 0)

def requant(acc, m0, shift):
    ls, rs = (shift, 0) if shift > 0 else (0, -shift)
    return rdivpot(srdhm(acc << ls, m0), rs)

def fc(x_q, L):
    acc = (x_q.astype(np.int64) - L['zx']) @ L['W'].astype(np.int64).T + L['B']
    y = np.array([requant(int(a), L['m0'], L['shift']) for a in acc]) + L['zy']
    return np.clip(y, L['zy'] if L['relu'] else -128, 127).astype(np.int8)

def golden(img_u8):                        # img_u8: 784개 uint8
    x = (img_u8.astype(np.int16) - 128).astype(np.int8)   # 입력 zp 기준 (실제 값으로 확인)
    for L in layers: x = fc(x, L)
    return int(np.argmax(x)), x
```

**검증**: MNIST 테스트 10,000장에서 `golden()`의 argmax와 TFLite interpreter의 argmax를 비교한다. 일치율이 거의 100%여야 한다.

---

## 6. RTL 구조

### 6.1 1단계 (권장): MAC 1개 시분할 직렬 구조

- 109,184 사이클 ≈ 100MHz에서 약 1.1ms. 손글씨 인식 데모에는 충분하다.
- DSP 1개와 BRAM 몇 개로 구현된다.
- 이후 **P개 뉴런 병렬**로 확장한다. BRAM 폭을 `P×8bit`로 넓히고 가중치를 P뉴런씩 인터리브해 저장하면 사이클 수가 약 1/P로 줄어든다.

### 6.2 한 레이어의 개념 골격

> **주의**: BRAM 1클럭 읽기 지연은 생략한 개념 골격이다. 실제로는 파이프라인 한 단을 추가해야 하며, 합성·시뮬레이션은 검증하지 않았다.

```verilog
module fc_serial #(
  parameter IN = 784, OUT = 128,
  parameter signed [8:0]  ZX = -128, ZY = -128,
  parameter signed [31:0] M0 = 32'sd0,      // params 출력값으로 교체
  parameter integer RSHIFT = 8,             // = -shift
  parameter RELU = 1,
  parameter WFILE = "w0.mem", BFILE = "b0.mem"
)(
  input clk, rst, start, output reg done,
  output reg [$clog2(IN)-1:0]  x_addr, input signed [7:0] x_data,
  output reg [$clog2(OUT)-1:0] y_addr, output reg signed [7:0] y_data, output reg y_we
);
  reg signed [7:0]  wrom [0:IN*OUT-1];
  reg signed [31:0] brom [0:OUT-1];
  initial begin $readmemh(WFILE, wrom); $readmemh(BFILE, brom); end

  localparam IDLE=0, MAC=1, REQ=2;
  reg [1:0] st; reg [$clog2(IN*OUT)-1:0] waddr; reg signed [31:0] acc;

  // 재양자화: acc*M0 → 상위 32bit(반올림) → 2^RSHIFT로 반올림 나눗셈 → +ZY → clamp
  function signed [7:0] requant(input signed [31:0] a);
    reg signed [63:0] ab; reg signed [31:0] hm, rem, thr, mask, r;
    begin
      ab = a * M0;
      ab = ab + ((ab >= 0) ? 64'sd1073741824 : (64'sd1 - 64'sd1073741824));
      hm = (ab >= 0) ? (ab >>> 31) : -((-ab) >>> 31);        // 0 방향 절삭
      mask = (32'sd1 <<< RSHIFT) - 1;
      rem = hm & mask;
      thr = (mask >>> 1) + ((hm < 0) ? 1 : 0);
      r = (hm >>> RSHIFT) + ((rem > thr) ? 1 : 0) + ZY;
      requant = (r > 127) ? 8'sd127 : (r < (RELU ? ZY : -128)) ? (RELU ? ZY[7:0] : 8'h80) : r[7:0];
    end
  endfunction

  always @(posedge clk) if (rst) begin st<=IDLE; done<=0; y_we<=0; end else begin
    y_we <= 0;
    case (st)
      IDLE: if (start) begin y_addr<=0; x_addr<=0; waddr<=0; acc<=brom[0]; done<=0; st<=MAC; end
      MAC: begin
        acc   <= acc + (x_data - ZX) * wrom[waddr];          // 핵심: 9bit × 8bit MAC
        waddr <= waddr + 1;
        if (x_addr == IN-1) begin x_addr <= 0; st <= REQ; end else x_addr <= x_addr + 1;
      end
      REQ: begin
        y_data <= requant(acc); y_we <= 1;
        if (y_addr == OUT-1) begin done <= 1; st <= IDLE; end
        else begin y_addr <= y_addr + 1; acc <= brom[y_addr+1]; st <= MAC; end
      end
    endcase
  end
endmodule
```

### 6.3 전체 연결

- 위 모듈 3개를 직렬 연결하고, 레이어 사이에 활성값 버퍼(784/128/64/10 byte)를 둔다.
- 마지막 단 출력에 **argmax 비교기**를 붙인다.
- 입력: UART 수신 → 입력 버퍼. 출력: argmax 1바이트 → UART 송신.
- PC 쪽은 실습 자료의 `serial_send_mnist.py`를 거의 그대로 재사용할 수 있다.

---

## 7. 메모리 용량 확인

가중치 109KB는 약 **0.87Mbit** 이다.

- 보드 FPGA의 내부 BRAM이 수백 Kbit급(Cyclone II 계열 등)이면 들어가지 않는다.
- 해결 방법
  - 모델을 줄인다. 예: `784→32→10`이면 가중치 약 25KB (정확도는 약간 하락).
  - 외부 메모리(SRAM/SDRAM)에 가중치를 두고 스트리밍한다.
  - CNN으로 바꾼다 (가중치 약 5KB, 10장 참고).
- KV260처럼 BRAM/URAM이 수 Mbit 이상인 보드는 그대로 들어간다.
- **보유 보드의 BRAM 용량은 직접 확인한다.**

---

## 8. MLP와 CNN 비교

| 구분 | MLP (현재 모델) | CNN |
|---|---|---|
| 입력 처리 | 28×28을 784개 일렬로 펴서 처리 | 2D 구조를 유지한 채 처리 |
| 연산 | 모든 입력과 모든 뉴런이 연결된 행렬곱 | 작은 필터(예: 3×3)를 이미지 위에서 슬라이딩하며 MAC |
| 가중치 | 층마다 큰 행렬 (784×128 등) | 작은 필터를 위치마다 재사용 (파라미터 수 적음) |
| 공간 정보 | 픽셀의 위치 관계를 따로 활용하지 않음 | 인접 픽셀의 지역 패턴(선, 모서리)을 학습 |
| MNIST 정확도 | 약 97% | 보통 99% 안팎 |

CNN으로 바꾸는 예:

```python
Conv2D(8, 3, activation='relu')    # 26×26×8
MaxPooling2D(2)                    # 13×13×8
Flatten()                          # 1352
Dense(10, softmax)
```

CNN을 FPGA로 구현하려면 라인 버퍼, 슬라이딩 윈도우, 필터 가중치 재사용, 풀링, 채널별 누산이 필요하다. 가중치 메모리는 작아지지만 제어 로직은 복잡해진다.

---

## 9. CNN 계열과 다른 신경망 계열

**ResNet은 CNN과 비교 대상이 아니라 CNN의 한 종류**이다 (합성곱 층 + skip connection).

### 9.1 CNN 계열 안에서의 구조

| 모델 | 특징 | 규모 | MCU/FPGA 적합성 |
|---|---|---|---|
| **LeNet-5** (1998) | Conv 2개 + FC 3개의 원조 MNIST 모델 | 약 6만 파라미터 | **매우 좋음** (MNIST 입문 표준) |
| AlexNet | 깊은 CNN으로 딥러닝 붐을 연 모델 | 약 6천만 | 너무 큼 |
| VGG | 3×3 Conv를 단순하게 깊이 쌓음 | 1억 3천만 이상 | 너무 큼 |
| **ResNet** | 입력을 출력에 더하는 skip connection | ResNet-18은 약 1,100만 | 큼. 분기·덧셈 처리 필요 |
| **MobileNet** | Depthwise Separable Conv로 연산량 감소 | 수백만 | 엣지용으로 설계됨 |
| EfficientNet | 깊이·너비·해상도를 균형 있게 확장 | 수백만~ | 엣지~서버 |

### 9.2 CNN과 다른 계열

| 계열 | 핵심 아이디어 | 주 용도 |
|---|---|---|
| **MLP** | 전부 연결된 Dense 층 | 단순 분류, 표 데이터 |
| **RNN / LSTM / GRU** | 시간 순서를 상태로 기억하며 순차 처리 | 시계열, 음성, 센서 |
| **Transformer** (ViT 포함) | Attention으로 입력 요소 간 관계 계산 | 언어, 최신 비전 모델 |
| **TCN** | 시간축에 1D 합성곱 | 시계열 (CNN의 변형) |
| **SNN** (스파이킹 신경망) | 스파이크 기반 이벤트 구동 | 초저전력, 뉴로모픽 |
| **오토인코더 / GAN** | 압축·복원, 생성 | 이상 탐지, 이미지 생성 |

### 9.3 정리

- 이미지(2D 패턴)는 CNN 계열이 기본이다.
- 센서·시계열은 1D CNN, TCN, GRU가 임베디드에서 자주 쓰인다.
- FPGA 구현 난이도: **MLP < 작은 CNN(LeNet) < MobileNet < ResNet**.
- ResNet은 skip connection 때문에 중간 활성값을 따로 보관하고 덧셈 시 양자화 scale을 맞춰야 해서 제어가 복잡하다.

---

## 10. FPGA 친화도와 추천 모델: 작은 CNN

FPGA 타겟이면 ResNet·Transformer보다 **작은 CNN(LeNet 계열)** 을 권장한다. 선택 기준은 정확도보다 "하드웨어로 얼마나 단순하게 매핑되는가"이다.

### 10.1 연산별 FPGA 친화도

| 요소 | 친화도 | 이유 |
|---|---|---|
| 3×3 Conv, Dense | 매우 좋음 | MAC 반복이라 DSP와 BRAM에 그대로 대응 |
| ReLU, MaxPool | 매우 좋음 | 비교기와 clamp만 필요 |
| BatchNorm | 좋음 | 학습 후 Conv에 **흡수(folding)** 되어 추론 때는 사라짐 |
| Depthwise Conv | 보통 | 연산량은 적지만 데이터 이동이 많아 효율 저하 |
| Skip connection (ResNet) | 번거로움 | 중간 활성값 보관과 덧셈 시 scale 정렬 필요 |
| Softmax, Attention, LayerNorm | 나쁨 | exp, 나눗셈, 큰 행렬 연산 필요 (Softmax는 argmax로 대체 가능) |

### 10.2 추천 모델

```python
Conv2D(8, 3, activation='relu')     # 28×28×1 → 26×26×8
MaxPooling2D(2)                      # → 13×13×8
Conv2D(16, 3, activation='relu')    # → 11×11×16
MaxPooling2D(2)                      # → 5×5×16
Flatten()                            # 400
Dense(10)                            # 출력(softmax 생략, argmax 사용)
```

| 항목 | MLP (현재) | 작은 CNN |
|---|---|---|
| 가중치 | 약 109KB | **약 5KB** (약 5,200개 + bias) |
| MAC 횟수 | 약 109k | 약 192k |
| 정확도(MNIST) | 약 97% | 약 98.5~99% 기대 |

> 위 수치는 구조로부터 계산한 근사치이며 정확도는 기대값이다. 실제로는 학습해서 측정해야 한다.

- 가중치가 5KB 정도라 BRAM이 작은 FPGA에도 들어간다 (7장의 용량 문제 해결).
- 활성값 버퍼가 필요하다 (최대 26×26×8 ≈ 5.4KB).
- 연산량은 늘지만 병렬화하기 쉽다.

### 10.3 하드웨어 구조 개요

```
입력(28×28) → [라인버퍼 + 3×3 윈도우] → [MAC ×8 (필터 8개 병렬)] → requant+ReLU
           → [MaxPool 2×2] → 버퍼 → 2번째 Conv (MAC ×16) → ... → FC → argmax
```

- 필터를 병렬(8개, 16개)로 계산하고 필터 내부의 곱(9개 또는 72개)은 직렬로 돌리면 DSP 8~16개로 구현된다.
- 추론은 대략 1.5~2만 사이클(100MHz에서 약 0.2ms)로 추정된다.
- 레이어 간은 int8, 재양자화는 2장의 `acc × M0 >> shift` 방식을 그대로 사용한다.

### 10.4 MLP 때와 달라지는 점

1. **Conv 가중치는 보통 채널별(per-channel) 양자화**된다. `M0`와 `shift`를 출력 채널마다 테이블로 가져야 한다. (4장 스크립트의 `assert len(sw)==1` 부분을 채널별로 확장)
2. 가중치 배치는 `[출력채널][행][열][입력채널]`, 활성값은 NHWC이다. `.mem` 내보내기 순서를 RTL 주소 생성과 맞춘다.
3. 패딩은 `valid`(패딩 없음)로 학습하면 zero-point 패딩 처리를 피할 수 있다. 위 구조가 이에 해당한다.
4. 골든 모델(numpy)을 먼저 만들어 TFLite와 bit-exact로 맞추는 순서는 동일하다.

---

## 11. 비교 가능한 모델 후보

MNIST와 FPGA 조합에서는 **연산 방식이 다른 모델**과 **같은 모델의 정밀도(비트폭)를 바꾼 버전**을 함께 비교하는 것이 좋다.

> 아래 정확도와 크기는 대략적인 경험치·논문 보고 수준이다. 실제로는 직접 학습해서 측정한다.

### 11.1 모델 후보

| 모델 | 핵심 연산 | 가중치 규모 | MNIST 정확도(대략) | FPGA 자원 특성 |
|---|---|---|---|---|
| **소프트맥스 회귀** (784→10) | MAC | 약 7.8k | 약 92% | 최소 기준선(baseline) |
| **작은 MLP** (784→32→10) | MAC | 약 25k | 약 96~97% | BRAM 작음, DSP 소량 |
| MLP (현재, 784→128→64→10) | MAC | 약 109k | 약 97% | BRAM 큼 |
| **LeNet-5** | Conv MAC | 약 62k | 약 99% | 표준 비교 대상 |
| 작은 CNN (10장 제안) | Conv MAC | 약 5k | 약 98.5~99% | BRAM 최소, 제어 복잡 |
| **이진 신경망 (BNN/XNOR)** | XNOR + popcount | 1bit | 약 96~98% | **DSP 0개, LUT만 사용**, 가장 빠르고 작음 |
| **LUT 기반 신경망** (LogicNets, NeuraLUT, DWN 등) | 뉴런 = 진리표 | LUT 내용 | 논문별 약 96~98% | 곱셈 자체가 없음, 전체가 조합논리 |
| 결정트리 / 랜덤 포레스트 | 비교기 | 노드 임계값 | 단일 트리 약 88%, 포레스트 약 96~97% | 곱셈기 없이 비교기 트리 |
| SVM (RBF) | 커널 계산 | 서포트 벡터 수천 개 이상 | 약 98% | 서포트 벡터 저장량이 커서 비효율 |
| k-NN | 거리 계산 | 학습 이미지 전체 | 약 97% | 메모리 폭발, 비추천 |
| 스파이킹 신경망 (SNN) | 이벤트 누산 | 가변 | 약 97~98% | 저전력 연구용, 구현 복잡 |

### 11.2 정밀도 축 (같은 모델, 비트폭만 변경)

- **float32 → int8 → int4 → ternary(−1,0,+1) → binary(±1)**
- 비트폭이 줄수록 DSP가 LUT로 대체되고 BRAM 사용량이 줄며 속도가 올라간다. 정확도는 조금씩 떨어진다.
- int8까지는 TFLite 그대로 가능하다. int4 이하는 QKeras, Brevitas 같은 양자화 인식 학습(QAT) 도구가 필요하다.

### 11.3 추천 비교 세트

1. **소프트맥스 회귀**: 기준선. 은닉층의 효과를 보여준다.
2. **MLP (int8)**: 현재 모델.
3. **작은 CNN 또는 LeNet (int8)**: 공간 정보 활용 효과를 보여준다.
4. **BNN**: 곱셈기 없는 FPGA 네이티브 구조.

비교 지표는 **정확도, LUT/FF/DSP/BRAM 사용량, 추론 지연시간, 전력**으로 통일한다.

### 11.4 참고

LUT 기반 신경망과 BNN은 신경망을 논리합성·기술 매핑 문제로 바꿔 푸는 접근이다. FPGA의 LUT 구조에 직접 맞추는 방식이라 EDA 연구 소재로도 흥미롭다. 다만 학습 도구(Brevitas, LogicNets 등)가 TFLite 흐름과 달라서, 이 문서의 "TFLite → 파라미터 추출 → RTL" 파이프라인을 그대로 쓰기 어렵고 별도 흐름이 필요하다.

---

## 12. 진행 순서

1. 4장으로 `.mem`과 파라미터를 추출하고, 5장 골든 모델이 TFLite와 일치하는지 확인한다.
2. `fc_serial` 1개를 만들어 테스트벤치로 검증한다 (레이어 0의 골든 출력 128개와 비교).
3. 레이어 3개와 argmax를 연결해 시뮬레이션으로 10~100장을 통과시킨다.
4. UART 인터페이스를 붙여 보드에 올린다 (PC는 `serial_send_mnist.py` 재사용).
5. 병렬 MAC 확장 또는 런타임 가중치 로더를 추가한다.
6. 작은 CNN으로 같은 파이프라인에 Conv 엔진을 추가한다.
7. 11장의 비교 세트(소프트맥스 회귀·MLP·CNN·BNN)로 자원·지연·정확도 표를 만든다.

### 자동화 도구 (참고)

KV260 환경이라면 hls4ml(Vitis HLS 백엔드), FINN, Vitis AI 등을 활용할 수 있다. 다만 교육용으로는 RTL을 직접 작성하는 편이 양자화 연산이 하드웨어로 내려오는 과정을 이해하기 좋다.


## 13. 프로젝트 구현 현황 (최종)

모든 프로젝트를 `Python golden 생성 -> Verilog RTL/TB -> ModelSim 시뮬레이션` 흐름으로 bring-up 검증했다. 기준은 각 프로젝트 `sim/`에서 `do run.do` 실행 후 10샘플 demo golden PASS 확인이다.

| P | 프로젝트 | 구현 범위(현재) | ModelSim (10샘플) | 상태/메모 |
|---|---|---|---:|---|
| P1 | 작은 MLP (`project_mlp_p1`) | 정수 고정소수점 MLP 추론 RTL + golden | 10/10 PASS | 완료 |
| P2 | 작은 CNN / LeNet-5 (`project_cnn_lenet_p2`) | 고정소수점 CNN 추론 RTL + golden | 10/10 PASS | 10샘플 PASS, 사용자 100샘플 회귀 확인(기존) |
| P3 | BNN / XNOR-popcount (`project_bnn_p3`) | XNOR-popcount BNN RTL + demo golden | 10/10 PASS | demo bring-up PASS. 실제 MNIST TF 학습/export/golden은 TF 환경에서 재실행 필요 |
| P4 | Decision Tree (`project_tree_p4`) | 단일 DT 노드 테이블 워커 RTL + demo golden | 10/10 PASS | demo bring-up 완료. RF(랜덤 포레스트) 다수결/실제 MNIST sklearn export는 후속 |
| P5 | LUT 기반 분류기 (`project_lut_p5`) | 4-bit nibble LUT lookup + argmax RTL + demo golden | 10/10 PASS | demo bring-up 완료. 실제 MNIST LUT 학습/양자화/export는 후속 |
| P6 | k-NN mini (`project_knn_p6`) | L1 distance, k=1, 50-prototype mini RTL + demo golden | 10/10 PASS | mini bring-up PASS. 실제 MNIST prototype/golden(TF) 경로는 TF 환경 실행 필요 |
| P7 | 선형 SVM 스타일 (`project_svm_p7`) | 정수 선형 분류기(`int8 dot + int32 bias + argmax`) RTL + demo golden | 10/10 PASS | linear bring-up PASS. RBF 커널 근사 버전은 후속 |
| P8 | SNN / LIF (`project_snn_p8`) | rate-coded LIF(누적/누설/발화/리셋) RTL + demo golden | 10/10 PASS | demo bring-up PASS. 실제 MNIST 학습 가중치/인코딩 튜닝은 후속 |

### 공통 확인 명령 (ModelSim)

각 프로젝트 `sim/` 디렉터리에서:

```tcl
do run.do
```

PowerShell 예시:

```powershell
Set-Location -LiteralPath "D:\github\MNIST_TFLite_Int8_FPGA_GUIDE\project_tree_p4\sim"
& "C:\altera\13.1\modelsim_ase\win32aloem\vsim.exe" -c -do "do run.do; quit -f"
```

### 참고 / 제한

- P4/P5/P6(mini)/P7/P8은 현재 **RTL/데이터 포맷/정수 규칙 검증용 demo golden bring-up** 상태다. 실제 MNIST 정확도는 학습/양자화/export 후 별도 측정이 필요하다.
- P7은 로드맵 명칭(SVM RBF) 대비 현재 구현이 **선형 정수 분류기 bring-up**이다 (RBF 근사 미구현).
- P4는 단일 Decision Tree bring-up이며 랜덤 포레스트 앙상블은 미구현이다.
- 이 작업 환경에는 TensorFlow가 없어 TF 의존 스크립트는 직접 실행하지 못했다 (`numpy`, `sklearn`은 사용 가능).
- ModelSim에서 `$finish` 후 `run.do`가 pause 되는 메시지는 정상 종료 흐름에서 나타날 수 있다. 배치 확인 시 `quit -f` 사용.

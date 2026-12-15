# Project P3: BNN (Binary Neural Network) - Python -> Verilog -> ModelSim

## 목표
- MNIST용 작은 BNN을 학습/바이너리 변환하고
- XNOR-popcount 기반 정수 추론 RTL을 구현한 뒤
- Python golden과 ModelSim 결과를 비교 검증한다.

## 현재 상태
- [x] 프로젝트 폴더/README 생성
- [x] Python BNN 학습 스크립트 (`python/train.py`)
- [x] BNN weight/threshold export 스크립트 (`python/export_bnn.py`)
- [x] golden 생성 스크립트 (`python/make_golden_bnn.py`)
- [x] demo golden 생성 스크립트 (`python/make_demo_bnn_golden.py`, TF 없이 RTL bring-up용)
- [x] RTL 구현 (`rtl/top_bnn.v`)
- [x] TB/ModelSim 스크립트 (`tb/tb_top.v`, `sim/run.do`)
- [x] ModelSim 10샘플 demo golden PASS (`pass_count=10`, `fail_count=0`)
- [ ] 실제 MNIST 학습/export/golden 후 검증
- [ ] 100샘플 회귀 검증

## 아키텍처 (현재 RTL/golden 기준)
- Input: 28x28 MNIST -> 784 bits (pixel >= 0.5 이면 1, 아니면 0)
- FC1: 784 -> 128 (binary weight, XNOR-popcount + integer threshold)
- FC2: 128 -> 64
- FC3: 64 -> 10 (integer score, argmax)

## 표현 규칙
- bit 값 `1` = +1, `0` = -1
- XNOR-popcount:
  - `pop = popcount(xnor(x, w))`
  - `dot = 2*pop - N`
- hidden layer:
  - `y = 1 if (dot + bias) >= 0 else 0`
- output layer:
  - `score = dot + bias`
  - `pred = argmax(score)`

## 데이터 포맷
- `input.mem`: 샘플당 98바이트(784bit, MSB-first packing)
- `expected_label.mem`: 샘플당 1줄 예측 라벨
- `params/fc*_w.mem`: 바이너리 가중치 bit-pack
- `params/fc*_b.mem`: int32 bias/threshold (hex)
- `bnn_meta.json`: shape/packing 규칙

## 재현 명령

### A) RTL bring-up (TensorFlow 없이, 현재 검증됨)
`project_bnn_p3/python`에서:
```bat
python make_demo_bnn_golden.py --num-samples 10
```
`project_bnn_p3/sim`에서:
```tcl
cd C:/Users/Administrator/Desktop/MNIST_TFLite_Int8_FPGA_GUIDE/project_bnn_p3/sim
do run.do
```
기대 결과: `P3 BNN TB RESULT ... pass_count=10 fail_count=0 TEST PASS`

```
do run.do
# Modifying modelsim.ini
# Model Technology ModelSim ALTERA vlog 10.1d Compiler 2012.11 Nov  2 2012
# -- Compiling module top_bnn
# 
# Top level modules:
# 	top_bnn
# Model Technology ModelSim ALTERA vlog 10.1d Compiler 2012.11 Nov  2 2012
# -- Compiling module tb_top
# 
# Top level modules:
# 	tb_top
# vsim -voptargs=+acc work.tb_top 
# Loading work.tb_top
# Loading work.top_bnn
# ========================================
# P3 BNN TB RESULT
# samples   = 10
# pass_count= 10
# fail_count= 0
# ========================================
# TEST PASS
# ** Note: $finish    : ../tb/tb_top.v(70)
#    Time: 10959145 ns  Iteration: 1  Instance: /tb_top
# 1
# Break in Module tb_top at ../tb/tb_top.v line 70
# Simulation Breakpoint: 1
# Break in Module tb_top at ../tb/tb_top.v line 70
# MACRO ./run.do PAUSED at line 34
```

### B) 실제 MNIST 학습/export/golden 경로
`project_bnn_p3/python`에서:
```bat
python train.py
python export_bnn.py
python make_golden_bnn.py --num-samples 10
```

```
(base) C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\python>python train.py
2026-12-15 21:50:15.291810: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2026-12-15 21:50:16.616175: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
train: (60000, 784), test: (10000, 784)
2026-12-15 21:50:21.211603: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
WARNING:tensorflow:From C:\ProgramData\anaconda3\Lib\site-packages\keras\src\backend\tensorflow\core.py:232: The name tf.placeholder is deprecated. Please use tf.compat.v1.placeholder instead.

Model: "bnn_mlp_small"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ input_bits_float (InputLayer)        │ (None, 784)                 │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ fc1 (BinaryDense)                    │ (None, 128)                 │         100,480 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ bn1 (BatchNormalization)             │ (None, 128)                 │             512 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ act1 (Activation)                    │ (None, 128)                 │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ fc2 (BinaryDense)                    │ (None, 64)                  │           8,256 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ bn2 (BatchNormalization)             │ (None, 64)                  │             256 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ act2 (Activation)                    │ (None, 64)                  │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ fc3 (BinaryDense)                    │ (None, 10)                  │             650 │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 110,154 (430.29 KB)
 Trainable params: 109,770 (428.79 KB)
 Non-trainable params: 384 (1.50 KB)
Epoch 1/15
211/211 - 2s - 11ms/step - accuracy: 0.0992 - loss: 13.0766 - val_accuracy: 0.1045 - val_loss: 16.5915
Epoch 2/15
211/211 - 1s - 4ms/step - accuracy: 0.1008 - loss: 9.3202 - val_accuracy: 0.1113 - val_loss: 7.1831
Epoch 3/15
211/211 - 1s - 4ms/step - accuracy: 0.0993 - loss: 8.9523 - val_accuracy: 0.1050 - val_loss: 9.0859
Epoch 4/15
211/211 - 1s - 4ms/step - accuracy: 0.1010 - loss: 8.5410 - val_accuracy: 0.1045 - val_loss: 8.1587
Epoch 5/15
211/211 - 1s - 5ms/step - accuracy: 0.1015 - loss: 8.4963 - val_accuracy: 0.1000 - val_loss: 16.7248
[baseline-bnn-train] test_loss=7.307460 test_acc=0.102800
saved model: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\data\bnn_train.keras
saved meta: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\data\train_meta.json

(base) C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\python>python export_bnn.py
2026-12-15 21:50:31.028249: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2026-12-15 21:50:32.156916: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
Traceback (most recent call last):
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\ops\operation.py", line 256, in from_config
    return cls(**config)
           ^^^^^^^^^^^^^
TypeError: BinaryDense.__init__() got an unexpected keyword argument 'trainable'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\saving\serialization_lib.py", line 718, in deserialize_keras_object
    instance = cls.from_config(inner_config)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\ops\operation.py", line 258, in from_config
    raise TypeError(
TypeError: Error when deserializing class 'BinaryDense' using config={'name': 'fc1', 'trainable': True, 'dtype': 'float32', 'units': 128, 'use_bias': True}.

Exception encountered: BinaryDense.__init__() got an unexpected keyword argument 'trainable'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\saving\serialization_lib.py", line 718, in deserialize_keras_object
    instance = cls.from_config(inner_config)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\models\model.py", line 651, in from_config
    return functional_from_config(
           ^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\models\functional.py", line 560, in functional_from_config
    process_layer(layer_data)
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\models\functional.py", line 527, in process_layer
    layer = serialization_lib.deserialize_keras_object(
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\saving\serialization_lib.py", line 720, in deserialize_keras_object
    raise TypeError(
TypeError: <class 'train.BinaryDense'> could not be deserialized properly. Please ensure that components that are Python object instances (layers, models, etc.) returned by `get_config()` are explicitly deserialized in the model's `from_config()` method.

config={'module': None, 'class_name': 'BinaryDense', 'config': {'name': 'fc1', 'trainable': True, 'dtype': {'module': 'keras', 'class_name': 'DTypePolicy', 'config': {'name': 'float32'}, 'registered_name': None}, 'units': 128, 'use_bias': True}, 'registered_name': 'BinaryDense', 'build_config': {'input_shape': [None, 784]}, 'name': 'fc1', 'inbound_nodes': [{'args': [{'class_name': '__keras_tensor__', 'config': {'shape': [None, 784], 'dtype': 'float32', 'keras_history': ['input_bits_float', 0, 0]}}], 'kwargs': {}}]}.

Exception encountered: Error when deserializing class 'BinaryDense' using config={'name': 'fc1', 'trainable': True, 'dtype': 'float32', 'units': 128, 'use_bias': True}.

Exception encountered: BinaryDense.__init__() got an unexpected keyword argument 'trainable'

During handling of the above exception, another exception occurred:

Traceback (most recent call last):
  File "C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\python\export_bnn.py", line 168, in <module>
    main()
  File "C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\python\export_bnn.py", line 83, in main
    model = tf.keras.models.load_model(MODEL_PATH, custom_objects={"BinaryDense": __import__("train").BinaryDense})
            ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\saving\saving_api.py", line 189, in load_model
    return saving_lib.load_model(
           ^^^^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\saving\saving_lib.py", line 370, in load_model
    return _load_model_from_fileobj(
           ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\saving\saving_lib.py", line 447, in _load_model_from_fileobj
    model = _model_from_config(
            ^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\saving\saving_lib.py", line 436, in _model_from_config
    model = deserialize_keras_object(
            ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\ProgramData\anaconda3\Lib\site-packages\keras\src\saving\serialization_lib.py", line 720, in deserialize_keras_object
    raise TypeError(
TypeError: <class 'keras.src.models.functional.Functional'> could not be deserialized properly. Please ensure that components that are Python object instances (layers, models, etc.) returned by `get_config()` are explicitly deserialized in the model's `from_config()` method.

config={'module': 'keras.src.models.functional', 'class_name': 'Functional', 'config': {}, 'registered_name': 'Functional', 'build_config': {'input_shape': None}, 'compile_config': {'optimizer': {'module': 'keras.optimizers', 'class_name': 'Adam', 'config': {'name': 'adam', 'learning_rate': 0.0010000000474974513, 'weight_decay': None, 'clipnorm': None, 'global_clipnorm': None, 'clipvalue': None, 'use_ema': False, 'ema_momentum': 0.99, 'ema_overwrite_frequency': None, 'loss_scale_factor': None, 'gradient_accumulation_steps': None, 'beta_1': 0.9, 'beta_2': 0.999, 'epsilon': 1e-07, 'amsgrad': False}, 'registered_name': None}, 'loss': {'module': 'keras.losses', 'class_name': 'SparseCategoricalCrossentropy', 'config': {'name': 'sparse_categorical_crossentropy', 'reduction': 'sum_over_batch_size', 'from_logits': True, 'ignore_class': None}, 'registered_name': None}, 'loss_weights': None, 'metrics': ['accuracy'], 'weighted_metrics': None, 'run_eagerly': False, 'steps_per_execution': 1, 'jit_compile': False}}.

Exception encountered: <class 'train.BinaryDense'> could not be deserialized properly. Please ensure that components that are Python object instances (layers, models, etc.) returned by `get_config()` are explicitly deserialized in the model's `from_config()` method.

config={'module': None, 'class_name': 'BinaryDense', 'config': {'name': 'fc1', 'trainable': True, 'dtype': {'module': 'keras', 'class_name': 'DTypePolicy', 'config': {'name': 'float32'}, 'registered_name': None}, 'units': 128, 'use_bias': True}, 'registered_name': 'BinaryDense', 'build_config': {'input_shape': [None, 784]}, 'name': 'fc1', 'inbound_nodes': [{'args': [{'class_name': '__keras_tensor__', 'config': {'shape': [None, 784], 'dtype': 'float32', 'keras_history': ['input_bits_float', 0, 0]}}], 'kwargs': {}}]}.

Exception encountered: Error when deserializing class 'BinaryDense' using config={'name': 'fc1', 'trainable': True, 'dtype': 'float32', 'units': 128, 'use_bias': True}.

Exception encountered: BinaryDense.__init__() got an unexpected keyword argument 'trainable'

(base) C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_bnn_p3\python>python make_golden_bnn.py --num-samples 10
2026-12-15 21:50:40.830618: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2026-12-15 21:50:41.852084: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
saved BNN golden for 10 samples
slice accuracy (vs true labels): 2/10 = 0.2000
```

`project_bnn_p3/sim`에서:
```tcl
cd C:/Users/Administrator/Desktop/MNIST_TFLite_Int8_FPGA_GUIDE/project_bnn_p3/sim
do run.do
```

## ModelSim 검증 결과 (demo golden, 확인됨)
- `samples = 10`
- `pass_count = 10`
- `fail_count = 0`
- `TEST PASS` 출력 확인

참고: `$finish` 이후 GUI에서 `Break ... tb_top.v line 70`, `MACRO ./run.do PAUSED ...`가 보일 수 있으나 정상 종료/일시정지 표시이며 실패가 아니다.

## 100샘플 회귀 검증 방법
1. `make_demo_bnn_golden.py --num-samples 100` 또는 `make_golden_bnn.py --num-samples 100`
2. `tb/tb_top.v`의 `localparam integer NUM_SAMPLES = 10;`을 `100`으로 변경
3. `sim`에서 `do run.do` 재실행

## 주의
- BNN 학습은 STE(straight-through estimator) 기반 단순 구현이다.
- export/golden은 BN fold 근사와 bit-pack/XNOR-popcount 규칙을 기준으로 한다.
- 먼저 Python-export 규칙과 RTL의 bit-exact 일치를 맞추는 것이 우선이며, 최종 정확도는 실제 MNIST 경로에서 별도 확인한다.
- `data/`의 현재 golden은 demo golden이며, 실제 MNIST 학습 결과로 교체하려면 위 B) 명령을 실행해야 한다.

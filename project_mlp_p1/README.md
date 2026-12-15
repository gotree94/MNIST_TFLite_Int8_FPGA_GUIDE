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

```bash
(base) C:\Users\user\Desktop\project_mlp_p1\python>python train.py
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797321458.400696    9924 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797321462.057500    9924 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
train: (60000, 28, 28, 1), test: (10000, 28, 28, 1)
I0000 00:00:1797321466.131894    9924 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 AVX_VNNI FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
Model: "sequential"
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━┓
┃ Layer (type)                         ┃ Output Shape                ┃         Param # ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━┩
│ flatten (Flatten)                    │ (None, 784)                 │               0 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense1 (Dense)                       │ (None, 64)                  │          50,240 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ dense2 (Dense)                       │ (None, 32)                  │           2,080 │
├──────────────────────────────────────┼─────────────────────────────┼─────────────────┤
│ output (Dense)                       │ (None, 10)                  │             330 │
└──────────────────────────────────────┴─────────────────────────────┴─────────────────┘
 Total params: 52,650 (205.66 KB)
 Trainable params: 52,650 (205.66 KB)
 Non-trainable params: 0 (0.00 B)
Epoch 1/15
422/422 - 1s - 3ms/step - accuracy: 0.8746 - loss: 0.4373 - val_accuracy: 0.9540 - val_loss: 0.1724
Epoch 2/15
422/422 - 1s - 1ms/step - accuracy: 0.9479 - loss: 0.1822 - val_accuracy: 0.9653 - val_loss: 0.1274
Epoch 3/15
422/422 - 1s - 1ms/step - accuracy: 0.9607 - loss: 0.1366 - val_accuracy: 0.9705 - val_loss: 0.1105
Epoch 4/15
422/422 - 1s - 1ms/step - accuracy: 0.9682 - loss: 0.1102 - val_accuracy: 0.9717 - val_loss: 0.1017
Epoch 5/15
422/422 - 1s - 1ms/step - accuracy: 0.9735 - loss: 0.0927 - val_accuracy: 0.9735 - val_loss: 0.0955
Epoch 6/15
422/422 - 1s - 2ms/step - accuracy: 0.9771 - loss: 0.0793 - val_accuracy: 0.9742 - val_loss: 0.0913
Epoch 7/15
422/422 - 1s - 2ms/step - accuracy: 0.9801 - loss: 0.0684 - val_accuracy: 0.9743 - val_loss: 0.0898
Epoch 8/15
422/422 - 1s - 1ms/step - accuracy: 0.9828 - loss: 0.0596 - val_accuracy: 0.9745 - val_loss: 0.0878
Epoch 9/15
422/422 - 1s - 1ms/step - accuracy: 0.9851 - loss: 0.0524 - val_accuracy: 0.9743 - val_loss: 0.0879
Epoch 10/15
422/422 - 1s - 1ms/step - accuracy: 0.9872 - loss: 0.0462 - val_accuracy: 0.9750 - val_loss: 0.0889
Epoch 11/15
422/422 - 1s - 1ms/step - accuracy: 0.9891 - loss: 0.0411 - val_accuracy: 0.9747 - val_loss: 0.0910
Epoch 12/15
422/422 - 1s - 1ms/step - accuracy: 0.9907 - loss: 0.0360 - val_accuracy: 0.9748 - val_loss: 0.0924
Epoch 13/15
422/422 - 1s - 1ms/step - accuracy: 0.9919 - loss: 0.0317 - val_accuracy: 0.9762 - val_loss: 0.0950
Epoch 14/15
422/422 - 1s - 1ms/step - accuracy: 0.9932 - loss: 0.0279 - val_accuracy: 0.9755 - val_loss: 0.0983
Epoch 15/15
422/422 - 1s - 1ms/step - accuracy: 0.9946 - loss: 0.0246 - val_accuracy: 0.9740 - val_loss: 0.1050
[baseline] test_loss=0.094394 test_acc=0.972900
saved model: C:\Users\user\Desktop\project_mlp_p1\data\mlp_fp32.keras
saved meta: C:\Users\user\Desktop\project_mlp_p1\data\train_meta.json
```

```bash
(base) C:\Users\user\Desktop\project_mlp_p1\python>python quantize_export.py
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797321485.561706   17456 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797321488.304558   17456 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
I0000 00:00:1797321491.033274   17456 cpu_feature_guard.cc:227] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 AVX_VNNI FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
Saved artifact at 'C:\Users\user\AppData\Local\Temp\tmpy1j999rg'. The following endpoints are available:

* Endpoint 'serve'
  args_0 (POSITIONAL_ONLY): TensorSpec(shape=(None, 28, 28, 1), dtype=tf.float32, name='input')
Output Type:
  TensorSpec(shape=(None, 10), dtype=tf.float32, name=None)
Captures:
  2670733141600: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2670733022944: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2670732550192: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2670732551632: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2670732551392: TensorSpec(shape=(), dtype=tf.resource, name=None)
  2670732551152: TensorSpec(shape=(), dtype=tf.resource, name=None)
C:\Users\user\anaconda3\Lib\site-packages\tensorflow\lite\python\convert.py:960: UserWarning: Statistics for quantized inputs were expected, but not specified; continuing anyway.
  warnings.warn(
W0000 00:00:1797321491.398011   17456 tf_tfl_flatbuffer_helpers.cc:425] Ignored output_format.
W0000 00:00:1797321491.398075   17456 tf_tfl_flatbuffer_helpers.cc:428] Ignored drop_control_dependency.
I0000 00:00:1797321491.399787   17456 reader.cc:83] Reading SavedModel from: C:\Users\user\AppData\Local\Temp\tmpy1j999rg
I0000 00:00:1797321491.400251   17456 reader.cc:52] Reading meta graph with tags { serve }
I0000 00:00:1797321491.400291   17456 reader.cc:147] Reading SavedModel debug info (if present) from: C:\Users\user\AppData\Local\Temp\tmpy1j999rg
I0000 00:00:1797321491.403246   17456 mlir_graph_optimization_pass.cc:437] MLIR V1 optimization pass is not enabled
I0000 00:00:1797321491.403476   17456 loader.cc:237] Restoring SavedModel bundle.
I0000 00:00:1797321491.421883   17456 loader.cc:221] Running initialization op on SavedModel bundle at path: C:\Users\user\AppData\Local\Temp\tmpy1j999rg
I0000 00:00:1797321491.425465   17456 loader.cc:484] SavedModel load for tags { serve }; Status: success: OK. Took 25833 microseconds.
I0000 00:00:1797321491.450116   17456 dump_mlir_util.cc:269] disabling MLIR crash reproducer, set env var `MLIR_CRASH_REPRODUCER_DIRECTORY` to enable.
fully_quantize: 0, inference_type: 6, input_inference_type: INT8, output_inference_type: INT8
W0000 00:00:1797321491.702333   17456 flatbuffer_export.cc:4171] Skipping runtime version metadata in the model. This will be generated by the exporter.
saved tflite: C:\Users\user\Desktop\project_mlp_p1\data\mlp_int8.tflite (58952 bytes)
C:\Users\user\anaconda3\Lib\site-packages\tensorflow\lite\python\interpreter.py:468: UserWarning:     Warning: tf.lite.Interpreter is deprecated and is scheduled for deletion in
    TF 2.20. Please use the LiteRT interpreter from the ai_edge_litert package.
    See the [migration guide](https://ai.google.dev/edge/litert/migration)
    for details.

  warnings.warn(_INTERPRETER_DELETION_WARNING)
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
[quantized] tflite_int8_acc=0.972500
saved meta: C:\Users\user\Desktop\project_mlp_p1\data\quant_meta.json
```

```bash
(base) C:\Users\user\Desktop\project_mlp_p1\python>python golden_sim.py --num-samples 10
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797321495.138800   14208 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1797321497.822863   14208 port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
C:\Users\user\anaconda3\Lib\site-packages\tensorflow\lite\python\interpreter.py:468: UserWarning:     Warning: tf.lite.Interpreter is deprecated and is scheduled for deletion in
    TF 2.20. Please use the LiteRT interpreter from the ai_edge_litert package.
    See the [migration guide](https://ai.google.dev/edge/litert/migration)
    for details.

  warnings.warn(_INTERPRETER_DELETION_WARNING)
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
Traceback (most recent call last):
  File "C:\Users\user\Desktop\project_mlp_p1\python\golden_sim.py", line 154, in <module>
    main()
    ~~~~^^
  File "C:\Users\user\Desktop\project_mlp_p1\python\golden_sim.py", line 144, in main
    (DATA_DIR / f"{prefix}golden_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                                                        ~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "C:\Users\user\anaconda3\Lib\json\__init__.py", line 242, in dumps
    **kw).encode(obj)
          ~~~~~~^^^^^
  File "C:\Users\user\anaconda3\Lib\json\encoder.py", line 202, in encode
    chunks = self.iterencode(o, _one_shot=True)
  File "C:\Users\user\anaconda3\Lib\json\encoder.py", line 263, in iterencode
    return _iterencode(o, 0)
  File "C:\Users\user\anaconda3\Lib\json\encoder.py", line 182, in default
    raise TypeError(f'Object of type {o.__class__.__name__} '
                    f'is not JSON serializable')
TypeError: Object of type int32 is not JSON serializable
when serializing list item 0
when serializing dict item 'input_shape'

(base) C:\Users\user\Desktop\project_mlp_p1\python>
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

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

```bash
`(base) C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\python>python train.py
2026-12-15 18:27:37.207952: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2026-12-15 18:27:39.586099: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
train: (60000, 28, 28, 1), test: (10000, 28, 28, 1)
2026-12-15 18:27:50.875040: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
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
422/422 - 2s - 4ms/step - accuracy: 0.8764 - loss: 0.4388 - val_accuracy: 0.9518 - val_loss: 0.1730
Epoch 2/15
422/422 - 1s - 2ms/step - accuracy: 0.9460 - loss: 0.1855 - val_accuracy: 0.9630 - val_loss: 0.1303
Epoch 3/15
422/422 - 1s - 2ms/step - accuracy: 0.9599 - loss: 0.1388 - val_accuracy: 0.9675 - val_loss: 0.1144
Epoch 4/15
422/422 - 1s - 2ms/step - accuracy: 0.9673 - loss: 0.1115 - val_accuracy: 0.9702 - val_loss: 0.1069
Epoch 5/15
422/422 - 1s - 2ms/step - accuracy: 0.9727 - loss: 0.0930 - val_accuracy: 0.9700 - val_loss: 0.1024
Epoch 6/15
422/422 - 1s - 2ms/step - accuracy: 0.9766 - loss: 0.0794 - val_accuracy: 0.9710 - val_loss: 0.1003
Epoch 7/15
422/422 - 1s - 2ms/step - accuracy: 0.9802 - loss: 0.0680 - val_accuracy: 0.9725 - val_loss: 0.0999
Epoch 8/15
422/422 - 1s - 2ms/step - accuracy: 0.9831 - loss: 0.0587 - val_accuracy: 0.9717 - val_loss: 0.0990
Epoch 9/15
422/422 - 1s - 2ms/step - accuracy: 0.9854 - loss: 0.0514 - val_accuracy: 0.9715 - val_loss: 0.1013
Epoch 10/15
422/422 - 1s - 2ms/step - accuracy: 0.9874 - loss: 0.0449 - val_accuracy: 0.9712 - val_loss: 0.1042
[baseline] test_loss=0.108612 test_acc=0.967000
saved model: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\data\mlp_fp32.keras
saved meta: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\data\train_meta.json
```

```bash
(base) C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\python>python quantize_export.py
2026-12-15 18:28:08.225721: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2026-12-15 18:28:09.438104: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2026-12-15 18:28:13.632217: I tensorflow/core/platform/cpu_feature_guard.cc:210] This TensorFlow binary is optimized to use available CPU instructions in performance-critical operations.
To enable the following instructions: SSE3 SSE4.1 SSE4.2 AVX AVX2 FMA, in other operations, rebuild TensorFlow with the appropriate compiler flags.
Saved artifact at 'C:\Users\Public\Documents\ESTsoft\CreatorTemp\tmptan1_znn'. The following endpoints are available:

* Endpoint 'serve'
  args_0 (POSITIONAL_ONLY): TensorSpec(shape=(None, 28, 28, 1), dtype=tf.float32, name='input')
Output Type:
  TensorSpec(shape=(None, 10), dtype=tf.float32, name=None)
Captures:
  1849771208592: TensorSpec(shape=(), dtype=tf.resource, name=None)
  1849771210128: TensorSpec(shape=(), dtype=tf.resource, name=None)
  1849771209744: TensorSpec(shape=(), dtype=tf.resource, name=None)
  1849771209168: TensorSpec(shape=(), dtype=tf.resource, name=None)
  1849771210512: TensorSpec(shape=(), dtype=tf.resource, name=None)
  1849771211472: TensorSpec(shape=(), dtype=tf.resource, name=None)
C:\ProgramData\anaconda3\Lib\site-packages\tensorflow\lite\python\convert.py:854: UserWarning: Statistics for quantized inputs were expected, but not specified; continuing anyway.
  warnings.warn(
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
W0000 00:00:1797326894.032181   20360 tf_tfl_flatbuffer_helpers.cc:365] Ignored output_format.
W0000 00:00:1797326894.032339   20360 tf_tfl_flatbuffer_helpers.cc:368] Ignored drop_control_dependency.
2026-12-15 18:28:14.036312: I tensorflow/cc/saved_model/reader.cc:83] Reading SavedModel from: C:\Users\Public\Documents\ESTsoft\CreatorTemp\tmptan1_znn
2026-12-15 18:28:14.037882: I tensorflow/cc/saved_model/reader.cc:52] Reading meta graph with tags { serve }
2026-12-15 18:28:14.037953: I tensorflow/cc/saved_model/reader.cc:147] Reading SavedModel debug info (if present) from: C:\Users\Public\Documents\ESTsoft\CreatorTemp\tmptan1_znn
I0000 00:00:1797326894.042989   20360 mlir_graph_optimization_pass.cc:425] MLIR V1 optimization pass is not enabled
2026-12-15 18:28:14.043740: I tensorflow/cc/saved_model/loader.cc:236] Restoring SavedModel bundle.
2026-12-15 18:28:14.072825: I tensorflow/cc/saved_model/loader.cc:220] Running initialization op on SavedModel bundle at path: C:\Users\Public\Documents\ESTsoft\CreatorTemp\tmptan1_znn
2026-12-15 18:28:14.080240: I tensorflow/cc/saved_model/loader.cc:471] SavedModel load for tags { serve }; Status: success: OK. Took 44080 microseconds.
2026-12-15 18:28:14.097940: I tensorflow/compiler/mlir/tensorflow/utils/dump_mlir_util.cc:269] disabling MLIR crash reproducer, set env var `MLIR_CRASH_REPRODUCER_DIRECTORY` to enable.
fully_quantize: 0, inference_type: 6, input_inference_type: INT8, output_inference_type: INT8
saved tflite: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\data\mlp_int8.tflite (58280 bytes)
C:\ProgramData\anaconda3\Lib\site-packages\tensorflow\lite\python\interpreter.py:457: UserWarning:     Warning: tf.lite.Interpreter is deprecated and is scheduled for deletion in
    TF 2.20. Please use the LiteRT interpreter from the ai_edge_litert package.
    See the [migration guide](https://ai.google.dev/edge/litert/migration)
    for details.

  warnings.warn(_INTERPRETER_DELETION_WARNING)
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
[quantized] tflite_int8_acc=0.966000
saved meta: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\data\quant_meta.json
```

```bash
(base) C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\python>python golden_sim.py --num-samples 10
2026-12-15 18:37:10.690774: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
2026-12-15 18:37:11.723155: I tensorflow/core/util/port.cc:153] oneDNN custom operations are on. You may see slightly different numerical results due to floating-point round-off errors from different computation orders. To turn them off, set the environment variable `TF_ENABLE_ONEDNN_OPTS=0`.
C:\ProgramData\anaconda3\Lib\site-packages\tensorflow\lite\python\interpreter.py:457: UserWarning:     Warning: tf.lite.Interpreter is deprecated and is scheduled for deletion in
    TF 2.20. Please use the LiteRT interpreter from the ai_edge_litert package.
    See the [migration guide](https://ai.google.dev/edge/litert/migration)
    for details.

  warnings.warn(_INTERPRETER_DELETION_WARNING)
INFO: Created TensorFlow Lite XNNPACK delegate for CPU.
saved: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\data\input.mem
saved: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\data\expected_label.mem
saved: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\data\expected_score.mem
saved: C:\Users\Administrator\Desktop\MNIST_TFLite_Int8_FPGA_GUIDE\project_mlp_p1\data\golden_meta.json
slice acc (vs true labels): 9/10 = 0.9000
```
## ModelSim 실행
`project_mlp_p1/sim` 폴더에서:

```tcl
cd C:/Users/Administrator/Desktop/project_mlp_p1/sim
do run.do
```

```
cd C:/Users/Administrator/Desktop/project_mlp_p1/sim
# reading modelsim.ini
do run.do
# Modifying modelsim.ini
# Model Technology ModelSim ALTERA vlog 10.1d Compiler 2012.11 Nov  2 2012
# -- Compiling module top_mlp
# ** Note: (vlog-143) Recognized 1 FSM in module "top_mlp(verilog)".
# 
# -- Compiling module tb_top
# 
# Top level modules:
# 	tb_top
# vsim -voptargs=+acc work.tb_top 
# Loading work.tb_top
# Loading work.top_mlp
# ========================================
# P1 MLP TB RESULT
# samples   = 10
# pass_count= 10
# fail_count= 0
# ========================================
# TEST PASS
# ** Note: $finish    : C:/Users/Administrator/Desktop/project_mlp_p1/tb/tb_top.v(79)
#    Time: 545 ns  Iteration: 1  Instance: /tb_top
# 1
# Break in Module tb_top at C:/Users/Administrator/Desktop/project_mlp_p1/tb/tb_top.v line 79
# Simulation Breakpoint: 1
# Break in Module tb_top at C:/Users/Administrator/Desktop/project_mlp_p1/tb/tb_top.v line 79
# MACRO ./run.do PAUSED at line 41
```


```
# P1 MLP - ModelSim run script (?? ??)
# ???:
#   ModelSim?? ? ??(sim)? ?? ?: do run.do

# ??
quietly set SIM_DIR [file normalize [pwd]]
quietly set PROJ_DIR [file normalize [file join $SIM_DIR ".."]]
quietly set RTL_DIR [file join $PROJ_DIR "rtl"]
quietly set TB_DIR  [file join $PROJ_DIR "tb"]

if {[file exists work]} {
    vdel -lib work -all
}
vlib work
vmap work work

# ??? (?? ? ?? ?? ??)
vlog -work work +acc \
    [file join $RTL_DIR "top_mlp.v"] \
    [file join $TB_DIR "tb_top.v"]

# ????? ??
vsim -voptargs=+acc work.tb_top

# ?? ??
add wave -divider "TB"
add wave sim:/tb_top/clk
add wave sim:/tb_top/rst_n
add wave sim:/tb_top/start
add wave sim:/tb_top/busy
add wave sim:/tb_top/done
add wave sim:/tb_top/pred_label
add wave sim:/tb_top/sample_idx
add wave sim:/tb_top/pass_count
add wave sim:/tb_top/fail_count

add wave -divider "DUT"
add wave sim:/tb_top/dut/state
add wave sim:/tb_top/dut/pixel_idx
add wave sim:/tb_top/dut/current_pixel

# ??
run -all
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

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

```
"""
P1 ?? MLP - MNIST ?? (float32 baseline)
??: python train.py
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras


SEED = 42
INPUT_SHAPE = (28, 28, 1)
NUM_CLASSES = 10
# P1? ?? ?? (??? 128/64? ??)
HIDDEN_UNITS = [64, 32]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_mnist():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0)[..., None]
    x_test = (x_test.astype(np.float32) / 255.0)[..., None]
    return (x_train, y_train), (x_test, y_test)


def build_model() -> keras.Model:
    model = keras.Sequential([
        keras.layers.Input(shape=INPUT_SHAPE, name="input"),
        keras.layers.Flatten(name="flatten"),
        keras.layers.Dense(HIDDEN_UNITS[0], activation="relu", name="dense1"),
        keras.layers.Dense(HIDDEN_UNITS[1], activation="relu", name="dense2"),
        keras.layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    set_seed()
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist()
    print(f"train: {x_train.shape}, test: {x_test.shape}")

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        )
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=15,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[baseline] test_loss={test_loss:.6f} test_acc={test_acc:.6f}")

    model_path = out_dir / "mlp_fp32.keras"
    model.save(model_path)
    print(f"saved model: {model_path}")

    meta = {
        "seed": SEED,
        "input_shape": list(INPUT_SHAPE),
        "hidden_units": HIDDEN_UNITS,
        "num_classes": NUM_CLASSES,
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "epochs_ran": len(history.history.get("loss", [])),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved meta: {out_dir / 'train_meta.json'}")


if __name__ == "__main__":
    # GPU ??? ?? ??(?? ??)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()

```

```
"""
P1 작은 MLP - TFLite int8(PTQ) 변환 + 파라미터/메타 export
실행: python quantize_export.py

주의:
- TFLite int8 내부 연산 규칙(예: requantize 방식)은 런타임/버전에 따라 세부가 다를 수 있음.
- 본 스크립트는 "모델 변환 + 텐서/양자화 파라미터 export" 골격을 제공한다.
- RTL과 bit-exact 비교를 원하면 golden_sim.py에서 사용하는 기준(인터프리터/정수규칙)을 명확히 고정할 것.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PARAM_DIR = DATA_DIR / "params"
MODEL_PATH = DATA_DIR / "mlp_fp32.keras"
TFLITE_PATH = DATA_DIR / "mlp_int8.tflite"


def representative_dataset():
    (_, _), (x_test, _) = tf.keras.datasets.mnist.load_data()
    x_test = (x_test.astype(np.float32) / 255.0)[..., None]
    # 대표 데이터셋은 일부만 사용
    for i in range(200):
        yield [x_test[i : i + 1]]


def evaluate_tflite_int8(tflite_model: bytes, x_test: np.ndarray, y_test: np.ndarray) -> float:
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    # 입력 양자화 정보
    in_scale, in_zp = input_details.get("quantization", (1.0, 0))
    if in_scale == 0:
        in_scale = 1.0

    correct = 0
    for i in range(len(x_test)):
        x = x_test[i : i + 1]
        if input_details["dtype"] == np.int8:
            x_q = np.round(x / in_scale + in_zp).astype(np.int32)
            x_q = np.clip(x_q, -128, 127).astype(np.int8)
        else:
            x_q = x.astype(input_details["dtype"])

        interpreter.set_tensor(input_details["index"], x_q)
        interpreter.invoke()
        out = interpreter.get_tensor(output_details["index"])[0]
        pred = int(np.argmax(out))
        if pred == int(y_test[i]):
            correct += 1
    return correct / len(x_test)


def export_tensors(tflite_model: bytes) -> dict:
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    tensor_details = interpreter.get_tensor_details()

    manifest = []
    for t in tensor_details:
        name = t["name"]
        idx = t["index"]
        shape = t["shape"].tolist() if hasattr(t["shape"], "tolist") else list(t["shape"])
        dtype = str(np.dtype(t["dtype"]))
        scale, zp = t.get("quantization", (0.0, 0))
        qparams = t.get("quantization_parameters", {})

        entry = {
            "index": int(idx),
            "name": name,
            "shape": shape,
            "dtype": dtype,
            "quantization": {"scale": float(scale), "zero_point": int(zp)},
        }
        # per-axis 정보가 있으면 기록
        if isinstance(qparams, dict):
            scales = qparams.get("scales")
            zps = qparams.get("zero_points")
            axis = qparams.get("quantized_dimension")
            if scales is not None and len(scales) > 0:
                entry["quantization_parameters"] = {
                    "scales": [float(s) for s in scales],
                    "zero_points": [int(z) for z in zps] if zps is not None else [],
                    "quantized_dimension": int(axis) if axis is not None else None,
                }

        manifest.append(entry)

        # 텐서 데이터 export (작은 MLP라 전부 저장해도 부담 적음)
        try:
            arr = interpreter.get_tensor(idx)
            safe = name.replace("/", "_").replace(":", "_").strip("_") or f"tensor_{idx}"
            npy_path = PARAM_DIR / f"{idx:03d}_{safe}.npy"
            np.save(npy_path, arr)

            # 1D/2D 정수 텐서는 mem 텍스트도 함께 저장(디버그 편의)
            if arr.dtype in (np.int8, np.uint8, np.int32) and arr.ndim <= 2:
                flat = arr.flatten()
                mem_path = PARAM_DIR / f"{idx:03d}_{safe}.mem"
                # int8은 2자리 hex(2's complement)로 저장
                if arr.dtype == np.int8:
                    lines = [f"{(int(v) & 0xFF):02x}" for v in flat]
                elif arr.dtype == np.uint8:
                    lines = [f"{int(v):02x}" for v in flat]
                else:
                    lines = [f"{(int(v) & 0xFFFFFFFF):08x}" for v in flat]
                mem_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        except Exception as e:
            entry["export_error"] = str(e)

    manifest_path = DATA_DIR / "tflite_tensor_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"manifest_path": str(manifest_path), "tensor_count": len(manifest)}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PARAM_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"모델 파일이 없습니다: {MODEL_PATH} (먼저 train.py 실행)")

    model = tf.keras.models.load_model(MODEL_PATH)

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8

    tflite_model = converter.convert()
    TFLITE_PATH.write_bytes(tflite_model)
    print(f"saved tflite: {TFLITE_PATH} ({len(tflite_model)} bytes)")

    # int8 정확도 평가
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = (x_test.astype(np.float32) / 255.0)[..., None]
    acc = evaluate_tflite_int8(tflite_model, x_test, y_test)
    print(f"[quantized] tflite_int8_acc={acc:.6f}")

    export_info = export_tensors(tflite_model)
    meta = {
        "tflite_path": str(TFLITE_PATH),
        "quantized_acc": float(acc),
        "num_test_samples": int(len(x_test)),
        "note": "Tensor scales/zero_points는 tflite_tensor_manifest.json 참고. RTL bit-exact는 golden 기준을 별도 고정 필요.",
        **export_info,
    }
    (DATA_DIR / "quant_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved meta: {DATA_DIR / 'quant_meta.json'}")


if __name__ == "__main__":
    main()

```


```
"""
P1 작은 MLP - Golden 테스트벡터 생성 (TFLite int8 interpreter 기준)
실행:
  python golden_sim.py --num-samples 10
  python golden_sim.py --num-samples 100

생성 파일:
- ../data/input.mem            : 샘플별 flatten 입력 (int8 hex, 2자리) 연속 저장
- ../data/expected_label.mem   : 샘플별 예측 라벨 (decimal)
- ../data/expected_score.mem   : 샘플별 output logits/int8 score (hex, 공백 구분)
- ../data/golden_meta.json     : 생성 정보

참고:
- 이 golden은 "TFLite int8 interpreter 출력" 기준입니다.
- RTL이 동일 결과를 내려면 양자화/정수 연산 규칙을 이 기준에 맞추거나,
  별도 fixed-point golden을 정의해 RTL과 Python을 함께 맞춰야 합니다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TFLITE_PATH = DATA_DIR / "mlp_int8.tflite"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--out-prefix", type=str, default="")
    return p.parse_args()


def quantize_input(x_float: np.ndarray, input_details: dict) -> np.ndarray:
    dtype = input_details["dtype"]
    scale, zp = input_details.get("quantization", (1.0, 0))
    if scale == 0:
        scale = 1.0

    if dtype == np.int8:
        x_q = np.round(x_float / scale + zp).astype(np.int32)
        x_q = np.clip(x_q, -128, 127).astype(np.int8)
        return x_q
    if dtype == np.uint8:
        x_q = np.round(x_float / scale + zp).astype(np.int32)
        x_q = np.clip(x_q, 0, 255).astype(np.uint8)
        return x_q
    return x_float.astype(dtype)


def to_hex2(v: int) -> str:
    return f"{(int(v) & 0xFF):02x}"


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def main() -> None:
    args = parse_args()
    if not TFLITE_PATH.exists():
        raise FileNotFoundError(f"TFLite 파일이 없습니다: {TFLITE_PATH} (quantize_export.py 먼저 실행)")

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = (x_test.astype(np.float32) / 255.0)[..., None]

    n = args.num_samples
    s = args.start_index
    e = s + n
    if s < 0 or e > len(x_test):
        raise ValueError(f"샘플 범위 오류: start={s}, num={n}, test_size={len(x_test)}")

    interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    in_shape = [int(x) for x in in_det["shape"]]
    in_dtype = str(np.dtype(in_det["dtype"]))
    out_dtype = str(np.dtype(out_det["dtype"]))
    in_scale, in_zp = [float(x) for x in in_det.get("quantization", (1.0, 0))]
    out_scale, out_zp = [float(x) for x in out_det.get("quantization", (1.0, 0))]

    input_lines = []
    label_lines = []
    score_lines = []
    debug_rows = []

    correct_vs_true = 0
    for i in range(s, e):
        x = x_test[i : i + 1]
        x_q = quantize_input(x, in_det)

        interpreter.set_tensor(in_det["index"], x_q)
        interpreter.invoke()
        y_q = interpreter.get_tensor(out_det["index"])[0]
        pred = int(np.argmax(y_q))
        true_label = int(y_test[i])
        if pred == true_label:
            correct_vs_true += 1

        flat = x_q.flatten()
        for v in flat:
            input_lines.append(to_hex2(int(v)))

        label_lines.append(str(pred))

        if np.issubdtype(y_q.dtype, np.integer):
            score_lines.append(" ".join(to_hex2(int(v)) for v in y_q.flatten()))
        else:
            score_lines.append(" ".join(str(float(v)) for v in y_q.flatten()))

        debug_rows.append({
            "sample_index": int(i),
            "true_label": true_label,
            "pred_label_tflite_int8": pred,
            "output_raw": [int(v) for v in y_q.flatten()],
        })

    prefix = (args.out_prefix + "_") if args.out_prefix else ""
    (DATA_DIR / f"{prefix}input.mem").write_text("\n".join(input_lines) + "\n", encoding="utf-8")
    (DATA_DIR / f"{prefix}expected_label.mem").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    (DATA_DIR / f"{prefix}expected_score.mem").write_text("\n".join(score_lines) + "\n", encoding="utf-8")

    meta = {
        "tflite_path": str(TFLITE_PATH),
        "num_samples": n,
        "start_index": s,
        "input_shape": in_shape,
        "input_dtype": in_dtype,
        "output_dtype": out_dtype,
        "input_quantization": {"scale": in_scale, "zero_point": int(in_zp)},
        "output_quantization": {"scale": out_scale, "zero_point": int(out_zp)},
        "tflite_int8_accuracy_on_this_slice_vs_true_labels": correct_vs_true / n,
        "files": {
            "input_mem": str(DATA_DIR / f"{prefix}input.mem"),
            "expected_label_mem": str(DATA_DIR / f"{prefix}expected_label.mem"),
            "expected_score_mem": str(DATA_DIR / f"{prefix}expected_score.mem"),
        },
        "samples": debug_rows,
    }
    (DATA_DIR / f"{prefix}golden_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )

    print(f"saved: {DATA_DIR / f'{prefix}input.mem'}")
    print(f"saved: {DATA_DIR / f'{prefix}expected_label.mem'}")
    print(f"saved: {DATA_DIR / f'{prefix}expected_score.mem'}")
    print(f"saved: {DATA_DIR / f'{prefix}golden_meta.json'}")
    print(f"slice acc (vs true labels): {correct_vs_true}/{n} = {correct_vs_true/n:.4f}")


if __name__ == "__main__":
    main()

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


실제 정수 추론 RTL 구현 (rtl/top_mlp.v)
구조: 784 -> 64 -> 32 -> 10 (순차 MAC)
구현: layer1/layer2 MAC + bias + ReLU + shift + int8 saturate, layer3 MAC + argmax
파라미터로 weight/bias mem 파일 경로 지정 가능 (data/params/*.mem)
RTL 검증용 golden/파라미터 생성 (data/*.mem, data/params/*.mem, data/golden_meta.json)
10샘플용 deterministic 정수 입력/가중치/expected label 생성
목적: RTL MAC/흐름/argmax가 golden과 일치하는지 먼저 검증 (P1 bring-up 다음 단계)
참고: 이 golden은 현재 MNIST 학습 모델 기반이 아닌 synthetic demo 데이터입니다 (RTL 로직 검증용)
같은 수정본을 C:\Users\Administrator\Desktop\PC_MNIST_to_TFLite_실습\project_mlp_p1에도 동기화했습니다.
이제 ModelSim에서 바로 재실행
이미 시뮬레이션이 떠 있으니 아래 중 하나:

do run.do
또는

restart -f
run -all
(실행 위치는 C:\Users\Administrator\Desktop\project_mlp_p1\sim)

기대 결과
pass_count=10, fail_count=0, TEST PASS (10개 synthetic golden 샘플)
그 다음 단계 (실제 MNIST로 연결)
지금 RTL은 “단순 정수 규칙(shift/relu/saturate)” 기준입니다. 실제 MNIST int8(TFLite) 결과와 bit-level로 맞추려면 다음이 필요합니다.

(base conda에서) train.py → quantize_export.py → golden_sim.py로 실제 MNIST golden/파라미터 생성
quantize_export.py가 내보낸 scale/zp/weight/bias를 RTL 규칙에 맞게 매핑
TFLite requant 방식에 맞춰 RTL의 quant/requant 로직 조정 (또는 Python 쪽 fixed-point golden을 RTL 규칙에 맞춰 재정의)
원하면 다음 메시지에서, 실제 TFLite 산출물(tflite_tensor_manifest.json) 기준으로 RTL에 들어갈 weight/bias/scale 매핑 스크립트까지 이어서 만들어드릴게요.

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

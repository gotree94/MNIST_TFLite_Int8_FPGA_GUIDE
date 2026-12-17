"""
P2 작은 CNN/LeNet-5 - Keras(float32) -> fixed-point int8/int32 export (교육용)

생성:
- data/params/*.mem
- data/fixedpoint_meta.json

주의:
- P1과 같은 단순 symmetric per-tensor quantization 규칙 사용
- TFLite 내부 규칙과 bit-exact 동일을 목표로 하지 않음
- Conv2D weight layout은 RTL 설계에 맞춰 조정 가능하도록 메타에 shape를 명시
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PARAM_DIR = DATA_DIR / "params"
MODEL_PATH = DATA_DIR / "cnn_fp32.keras"


def sat_int8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), -128, 127).astype(np.int8)


def sat_int32(x: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(x), -2**31, 2**31 - 1).astype(np.int32)


def to_hex8(v: int) -> str:
    return f"{(int(v) & 0xFF):02x}"


def to_hex32(v: int) -> str:
    return f"{(int(v) & 0xFFFFFFFF):08x}"


def write_mem(path: Path, values: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n" if False else "", encoding="utf-8")  # guard
    path.write_text("\n".join(values) + "\n", encoding="utf-8")


def qweight(w: np.ndarray):
    max_abs = float(np.max(np.abs(w)))
    scale = max_abs / 127.0 if max_abs > 0 else 1.0
    q = sat_int8(w / scale)
    return q, scale


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}. Run train.py first.")

    model = tf.keras.models.load_model(MODEL_PATH)

    # 기대 레이어 순서 (train.py 기준)
    conv1 = model.get_layer("conv1")
    conv2 = model.get_layer("conv2")
    fc1 = model.get_layer("fc1")
    fc2 = model.get_layer("fc2")
    out = model.get_layer("output")

    (cw1, cb1f) = conv1.get_weights()  # (5,5,1,6)
    (cw2, cb2f) = conv2.get_weights()  # (5,5,6,16)
    (dw1, db1f) = fc1.get_weights()    # (400,120)
    (dw2, db2f) = fc2.get_weights()    # (120,84)
    (dw3, db3f) = out.get_weights()    # (84,10)

    in_scale = 1.0 / 127.0
    meta_layers = []

    # Conv1
    cw1q, sw1 = qweight(cw1)
    cb1q = sat_int32(cb1f / (in_scale * sw1))
    shift1 = 8
    act1_scale = (in_scale * sw1) * (2 ** shift1)
    # layout: [out_c][kh][kw][in_c]
    write_mem(PARAM_DIR / "conv1_w.mem", [to_hex8(int(v)) for v in np.transpose(cw1q, (3, 0, 1, 2)).flatten()])
    write_mem(PARAM_DIR / "conv1_b.mem", [to_hex32(int(v)) for v in cb1q.flatten()])
    meta_layers.append({"name": "conv1", "type": "conv2d", "w_shape": list(cw1.shape), "export_layout": "out_kh_kw_in", "w_scale": sw1, "b_scale": in_scale * sw1, "shift": shift1})

    # Conv2
    cw2q, sw2 = qweight(cw2)
    cb2q = sat_int32(cb2f / (act1_scale * sw2))  # pool1은 scale 보존 가정(average pooling)
    shift2 = 8
    act2_scale = (act1_scale * sw2) * (2 ** shift2)
    write_mem(PARAM_DIR / "conv2_w.mem", [to_hex8(int(v)) for v in np.transpose(cw2q, (3, 0, 1, 2)).flatten()])
    write_mem(PARAM_DIR / "conv2_b.mem", [to_hex32(int(v)) for v in cb2q.flatten()])
    meta_layers.append({"name": "conv2", "type": "conv2d", "w_shape": list(cw2.shape), "export_layout": "out_kh_kw_in", "w_scale": sw2, "b_scale": act1_scale * sw2, "shift": shift2})

    # Dense/FC (P1과 동일하게 out-major export)
    dw1q, sw3 = qweight(dw1)
    db1q = sat_int32(db1f / (act2_scale * sw3))
    shift3 = 8
    act3_scale = (act2_scale * sw3) * (2 ** shift3)
    write_mem(PARAM_DIR / "fc1_w.mem", [to_hex8(int(v)) for v in dw1q.T.flatten()])
    write_mem(PARAM_DIR / "fc1_b.mem", [to_hex32(int(v)) for v in db1q.flatten()])
    meta_layers.append({"name": "fc1", "type": "dense", "w_shape": list(dw1.shape), "export_layout": "out_in", "w_scale": sw3, "b_scale": act2_scale * sw3, "shift": shift3})

    dw2q, sw4 = qweight(dw2)
    db2q = sat_int32(db2f / (act3_scale * sw4))
    shift4 = 8
    act4_scale = (act3_scale * sw4) * (2 ** shift4)
    write_mem(PARAM_DIR / "fc2_w.mem", [to_hex8(int(v)) for v in dw2q.T.flatten()])
    write_mem(PARAM_DIR / "fc2_b.mem", [to_hex32(int(v)) for v in db2q.flatten()])
    meta_layers.append({"name": "fc2", "type": "dense", "w_shape": list(dw2.shape), "export_layout": "out_in", "w_scale": sw4, "b_scale": act3_scale * sw4, "shift": shift4})

    dw3q, sw5 = qweight(dw3)
    db3q = sat_int32(db3f / (act4_scale * sw5))
    write_mem(PARAM_DIR / "out_w.mem", [to_hex8(int(v)) for v in dw3q.T.flatten()])
    write_mem(PARAM_DIR / "out_b.mem", [to_hex32(int(v)) for v in db3q.flatten()])
    meta_layers.append({"name": "output", "type": "dense", "w_shape": list(dw3.shape), "export_layout": "out_in", "w_scale": sw5, "b_scale": act4_scale * sw5, "shift": None})

    meta = {
        "format": "simple_fixedpoint_int8_v1",
        "model": "lenet5_small_valid",
        "input_scale": in_scale,
        "input_zero_point": 0,
        "assumption": "average_pool keeps scale (no requant), ReLU+shift+sat for conv/fc hidden layers",
        "layers": meta_layers,
    }
    (DATA_DIR / "fixedpoint_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("saved params to", PARAM_DIR)
    print("saved", DATA_DIR / "fixedpoint_meta.json")


if __name__ == "__main__":
    main()

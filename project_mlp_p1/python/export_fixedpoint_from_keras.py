"""
P1 Small MLP - Keras(float32) -> fixed-point int8 export for RTL

Creates:
- data/params/l1_w.mem ... l3_b.mem
- data/fixedpoint_meta.json

Rule (symmetric per-tensor, simple):
- weight int8: q = round(w / scale_w), scale_w = max(abs(w))/127
- bias int32:  b_q = round(b / (in_scale * scale_w))
- hidden activation: int8 with fixed shift after ReLU (SHIFT1/SHIFT2)
This is a simple educational quantization path (not TFLite internal exactness).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PARAM_DIR = DATA_DIR / "params"
MODEL_PATH = DATA_DIR / "mlp_fp32.keras"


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
    dense_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense)]
    if len(dense_layers) != 3:
        raise ValueError(f"Expected 3 Dense layers, got {len(dense_layers)}")

    (w1, b1f), (w2, b2f), (w3, b3f) = [l.get_weights() for l in dense_layers]

    # Input assumed int8 from normalized float [0,1] with scale 1/127 (zp=0) in golden script.
    in_scale = 1.0 / 127.0

    w1q, sw1 = qweight(w1)  # (784,64)
    w2q, sw2 = qweight(w2)  # (64,32)
    w3q, sw3 = qweight(w3)  # (32,10)

    b1q = sat_int32(b1f / (in_scale * sw1))
    # For hidden activations we use fixed shift-based scale. Define act scales from shifts.
    shift1 = 8
    act1_scale = (in_scale * sw1) * (2 ** shift1)

    b2q = sat_int32(b2f / (act1_scale * sw2))
    shift2 = 8
    act2_scale = (act1_scale * sw2) * (2 ** shift2)

    b3q = sat_int32(b3f / (act2_scale * sw3))

    # Export in row-major by output neuron: for each out neuron, all input indices.
    write_mem(PARAM_DIR / "l1_w.mem", [to_hex8(int(v)) for v in w1q.T.flatten()])
    write_mem(PARAM_DIR / "l1_b.mem", [to_hex32(int(v)) for v in b1q.flatten()])
    write_mem(PARAM_DIR / "l2_w.mem", [to_hex8(int(v)) for v in w2q.T.flatten()])
    write_mem(PARAM_DIR / "l2_b.mem", [to_hex32(int(v)) for v in b2q.flatten()])
    write_mem(PARAM_DIR / "l3_w.mem", [to_hex8(int(v)) for v in w3q.T.flatten()])
    write_mem(PARAM_DIR / "l3_b.mem", [to_hex32(int(v)) for v in b3q.flatten()])

    meta = {
        "format": "simple_fixedpoint_int8_v1",
        "input_scale": in_scale,
        "input_zero_point": 0,
        "layers": [
            {"name": "dense1", "w_shape": list(w1.shape), "w_scale": sw1, "b_scale": in_scale * sw1, "shift": shift1},
            {"name": "dense2", "w_shape": list(w2.shape), "w_scale": sw2, "b_scale": act1_scale * sw2, "shift": shift2},
            {"name": "dense3", "w_shape": list(w3.shape), "w_scale": sw3, "b_scale": act2_scale * sw3, "shift": None},
        ],
        "act1_scale": act1_scale,
        "act2_scale": act2_scale,
        "note": "Simple symmetric quantization for RTL demo. Validate accuracy after export.",
    }
    (DATA_DIR / "fixedpoint_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("saved params to", PARAM_DIR)
    print("saved", DATA_DIR / "fixedpoint_meta.json")
    print("shifts:", shift1, shift2)


if __name__ == "__main__":
    main()

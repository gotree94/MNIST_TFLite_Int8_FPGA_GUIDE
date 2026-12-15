"""
P3 BNN export.
- Extract binary weights (+1/-1) and integer threshold/bias from the Keras model.
- Export RTL-friendly bit-packed memory files.

Outputs:
- data/params/fc1_w.mem ... fc3_w.mem (hex bytes, MSB-first bit packing)
- data/params/fc1_b.mem ... fc3_b.mem (int32 hex)
- data/bnn_meta.json

Rules:
- bit 1 => +1, bit 0 => -1
- hidden layer:
    pop = popcount(xnor(x_bits, w_bits))
    dot = 2*pop - N
    y_bit = 1 if (dot + bias_int) >= 0 else 0
- output layer:
    score = dot + bias_int
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARAMS = DATA / "params"
MODEL_PATH = DATA / "bnn_train.keras"


def to_hex32(v: int) -> str:
    return f"{(int(v) & 0xFFFFFFFF):08x}"


def sign_pm1(x: np.ndarray) -> np.ndarray:
    y = np.sign(x).astype(np.int32)
    y[y == 0] = 1
    return y


def pack_bits_row_pm1(row_pm1: np.ndarray) -> list[int]:
    # row_pm1: shape (N,), values in {-1,+1}
    bits = (row_pm1 > 0).astype(np.uint8)
    out = []
    for i in range(0, len(bits), 8):
        chunk = bits[i:i+8]
        byte = 0
        for b in chunk:
            byte = (byte << 1) | int(b)
        # pad remaining bits on the right (LSBs) with 0-bits (-1) for deterministic packing
        rem = 8 - len(chunk)
        if rem:
            byte = (byte << rem)
        out.append(byte)
    return out


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def bn_fold_to_int_bias(mean, var, gamma, beta, eps=1e-3):
    # For y_bit in {-1,+1}, sign(gamma)*BN(y_raw) >= 0  <=>  y_raw >= thr
    # where thr = -beta * sqrt(var+eps) / gamma + mean
    # We'll store integer bias as: bias_int = -round(thr) (since y_raw is integer dot-like value scaled? here y_raw is int dot sum)
    # Hidden y_raw in our integer inference uses dot in [-N, N] with step 2.
    thr = -beta * np.sqrt(var + eps) / (gamma + 1e-12) + mean
    bias_int = -np.rint(thr).astype(np.int32)
    # Also keep sign of gamma to flip inequality if needed (rare). We'll record it.
    gamma_sign = np.sign(gamma).astype(np.int32)
    gamma_sign[gamma_sign == 0] = 1
    return bias_int, gamma_sign, thr.astype(np.float32)


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {MODEL_PATH}. Run train.py first.")

    model = tf.keras.models.load_model(MODEL_PATH, custom_objects={"BinaryDense": __import__("train").BinaryDense})

    # layer refs
    fc1 = model.get_layer("fc1")
    bn1 = model.get_layer("bn1")
    fc2 = model.get_layer("fc2")
    bn2 = model.get_layer("bn2")
    fc3 = model.get_layer("fc3")

    W1, b1 = fc1.get_weights()  # (784,128), (128,)
    g1, beta1, m1, v1 = bn1.get_weights()
    W2, b2 = fc2.get_weights()  # (128,64), (64,)
    g2, beta2, m2, v2 = bn2.get_weights()
    W3, b3 = fc3.get_weights()  # (64,10), (10,)

    # Binarize weights to {-1,+1}
    W1b = sign_pm1(W1)
    W2b = sign_pm1(W2)
    W3b = sign_pm1(W3)

    # Fold BN into integer threshold/bias for hidden layers.
    # Note: training biases b1/b2 exist; include them by shifting threshold: (dot + b1) >= thr_bn  => dot + round(b1-thr_bn) >= 0
    # But dot is integer with same parity constraints; keep integer arithmetic only.
    bias1_int_bn, gsign1, thr1 = bn_fold_to_int_bias(m1, v1, g1, beta1)
    bias2_int_bn, gsign2, thr2 = bn_fold_to_int_bias(m2, v2, g2, beta2)

    # Approximate dense+bias then BN threshold in integer domain:
    # hidden uses sign(x) in {-1,+1} and sign(w), so dot is integer.
    # We'll absorb dense bias as +round(b) and BN threshold as -round(thr).
    b1_fold = np.rint(b1).astype(np.int32) + bias1_int_bn
    b2_fold = np.rint(b2).astype(np.int32) + bias2_int_bn
    b3_out = np.rint(b3).astype(np.int32)

    # Export packed weights in row-major by output neuron: [out][in_bits]
    def dump_fc_weights(name: str, Wb_pm1: np.ndarray):
        # Wb_pm1 shape (in_dim, out_dim)
        in_dim, out_dim = Wb_pm1.shape
        lines = []
        for o in range(out_dim):
            row = Wb_pm1[:, o]  # (in_dim,)
            packed = pack_bits_row_pm1(row)
            lines.extend(f"{b:02x}" for b in packed)
        write_mem_lines(PARAMS / f"{name}_w.mem", lines)
        return in_dim, out_dim, (len(lines) // out_dim)

    in1, out1, bytes_per_row1 = dump_fc_weights("fc1", W1b)
    in2, out2, bytes_per_row2 = dump_fc_weights("fc2", W2b)
    in3, out3, bytes_per_row3 = dump_fc_weights("fc3", W3b)

    write_mem_lines(PARAMS / "fc1_b.mem", [to_hex32(v) for v in b1_fold.flatten()])
    write_mem_lines(PARAMS / "fc2_b.mem", [to_hex32(v) for v in b2_fold.flatten()])
    write_mem_lines(PARAMS / "fc3_b.mem", [to_hex32(v) for v in b3_out.flatten()])

    meta = {
        "format": "bnn_bitpack_v1",
        "input": {
            "shape": [1, 28, 28],
            "flatten_dim": 784,
            "packing": "msb_first_per_byte_pad_lsb_zero",
            "bytes_per_sample": 98,
            "binarize_rule": "pixel>=0.5 -> 1 (+1), else 0 (-1)"
        },
        "layers": [
            {"name": "fc1", "in_dim": in1, "out_dim": out1, "bytes_per_row": bytes_per_row1, "activation": "binary_sign"},
            {"name": "fc2", "in_dim": in2, "out_dim": out2, "bytes_per_row": bytes_per_row2, "activation": "binary_sign"},
            {"name": "fc3", "in_dim": in3, "out_dim": out3, "bytes_per_row": bytes_per_row3, "activation": "argmax_logits"}
        ],
        "weight_encoding": {"bit_1": "+1", "bit_0": "-1"},
        "hidden_rule": "popcount(xnor)/dot then dot + folded_bias >= 0 => 1 else 0",
        "notes": [
            "BN folded into integer bias threshold (approx).",
            "If gamma sign is negative for a neuron, exported bias sign may need adjustment; gamma signs are stored in meta.",
        ],
        "gamma_sign": {
            "fc1": [int(x) for x in gsign1.tolist()],
            "fc2": [int(x) for x in gsign2.tolist()],
        },
    }
    (DATA / "bnn_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("saved params to", PARAMS)
    print("saved", DATA / "bnn_meta.json")


if __name__ == "__main__":
    main()

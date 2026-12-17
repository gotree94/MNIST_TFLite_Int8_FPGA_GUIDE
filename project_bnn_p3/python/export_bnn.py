"""
P3 BNN export - reads bnn_weights.npz produced by train.py.

No TensorFlow/Keras import is needed here, so custom-layer deserialization
cannot fail. The exported rules match rtl/top_bnn.v exactly:

- bit 1 => +1, bit 0 => -1
- dot = 2*popcount(xnor(x_bits, w_bits)) - N
- hidden: y_bit = 1 if (dot + int_bias) >= 0 else 0
- output: score = dot + int_bias, pred = argmax(score)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARAMS = DATA / "params"
WEIGHTS_PATH = DATA / "bnn_weights.npz"
TRAIN_META_PATH = DATA / "train_meta.json"
META_PATH = DATA / "bnn_meta.json"


def to_hex32(v: int) -> str:
    return f"{(int(v) & 0xFFFFFFFF):08x}"


def sign_pm1(x: np.ndarray) -> np.ndarray:
    y = np.where(x >= 0.0, 1, -1).astype(np.int8)
    return y


def pack_bits_row_pm1(row_pm1: np.ndarray) -> list[int]:
    bits = (row_pm1 > 0).astype(np.uint8)
    out: list[int] = []
    for i in range(0, len(bits), 8):
        chunk = bits[i:i + 8]
        byte = 0
        for b in chunk:
            byte = (byte << 1) | int(b)
        rem = 8 - len(chunk)
        if rem:
            byte <<= rem
        out.append(int(byte))
    return out


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def load_weights() -> dict[str, np.ndarray]:
    if not WEIGHTS_PATH.exists():
        raise FileNotFoundError(
            f"Missing {WEIGHTS_PATH}. Run train.py first so bnn_weights.npz is created."
        )
    with np.load(WEIGHTS_PATH, allow_pickle=False) as z:
        required = [
            "fc1_kernel", "fc1_bias",
            "fc2_kernel", "fc2_bias",
            "fc3_kernel", "fc3_bias",
        ]
        missing = [k for k in required if k not in z.files]
        if missing:
            raise KeyError(f"Missing arrays in {WEIGHTS_PATH.name}: {missing}")
        return {k: np.array(z[k]) for k in required}


def read_train_threshold() -> float:
    if not TRAIN_META_PATH.exists():
        return 0.5
    meta = json.loads(TRAIN_META_PATH.read_text(encoding="utf-8-sig"))
    return float(meta.get("input_threshold", 0.5))


def dump_fc_weights(name: str, w_pm1: np.ndarray) -> tuple[int, int, int]:
    in_dim, out_dim = w_pm1.shape
    lines: list[str] = []
    for o in range(out_dim):
        row = w_pm1[:, o]
        packed = pack_bits_row_pm1(row)
        lines.extend(f"{b:02x}" for b in packed)
    write_mem_lines(PARAMS / f"{name}_w.mem", lines)
    return in_dim, out_dim, len(lines) // out_dim


def main() -> None:
    w = load_weights()
    threshold = read_train_threshold()

    W1b = sign_pm1(w["fc1_kernel"])
    W2b = sign_pm1(w["fc2_kernel"])
    W3b = sign_pm1(w["fc3_kernel"])

    b1 = np.rint(w["fc1_bias"]).astype(np.int32)
    b2 = np.rint(w["fc2_bias"]).astype(np.int32)
    b3 = np.rint(w["fc3_bias"]).astype(np.int32)

    in1, out1, bpr1 = dump_fc_weights("fc1", W1b)
    in2, out2, bpr2 = dump_fc_weights("fc2", W2b)
    in3, out3, bpr3 = dump_fc_weights("fc3", W3b)

    write_mem_lines(PARAMS / "fc1_b.mem", [to_hex32(v) for v in b1])
    write_mem_lines(PARAMS / "fc2_b.mem", [to_hex32(v) for v in b2])
    write_mem_lines(PARAMS / "fc3_b.mem", [to_hex32(v) for v in b3])

    expected_shapes = [(784, 128), (128, 64), (64, 10)]
    actual_shapes = [(in1, out1), (in2, out2), (in3, out3)]
    if actual_shapes != expected_shapes:
        print(f"[WARN] unexpected layer shapes: {actual_shapes}")

    meta = {
        "format": "bnn_bitpack_v1",
        "input": {
            "shape": [1, 28, 28],
            "flatten_dim": 784,
            "packing": "msb_first_per_byte_pad_lsb_zero",
            "bytes_per_sample": 98,
            "binarize_rule": "pixel>=threshold -> 1 (+1), else 0 (-1)",
            "threshold": threshold,
        },
        "layers": [
            {
                "name": "fc1",
                "in_dim": in1,
                "out_dim": out1,
                "bytes_per_row": bpr1,
                "activation": "binary_sign",
            },
            {
                "name": "fc2",
                "in_dim": in2,
                "out_dim": out2,
                "bytes_per_row": bpr2,
                "activation": "binary_sign",
            },
            {
                "name": "fc3",
                "in_dim": in3,
                "out_dim": out3,
                "bytes_per_row": bpr3,
                "activation": "argmax_logits",
            },
        ],
        "weight_encoding": {"bit_1": "+1", "bit_0": "-1"},
        "hidden_rule": "popcount(xnor); dot=2*pop-N; dot+int_bias>=0 => 1 else 0",
        "output_rule": "score=dot+int_bias; pred=argmax(score)",
        "notes": [
            "No batch normalization and no BN folding.",
            "Biases are rounded from float trained biases to int32.",
            "Same rules are implemented in rtl/top_bnn.v.",
        ],
        "source_weights": WEIGHTS_PATH.name,
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("saved params to", PARAMS)
    print("saved", META_PATH)
    print(
        f"shapes: fc1={in1}x{out1} ({bpr1}B/row), "
        f"fc2={in2}x{out2} ({bpr2}B/row), "
        f"fc3={in3}x{out3} ({bpr3}B/row)"
    )


if __name__ == "__main__":
    main()

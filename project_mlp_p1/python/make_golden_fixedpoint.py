"""
P1 Small MLP - fixed-point golden generator (matches top_mlp.v rule)

Uses:
- data/fixedpoint_meta.json
- data/params/l1_w.mem..l3_b.mem
- MNIST test images

Creates:
- data/input.mem, data/expected_label.mem, data/expected_score.mem, data/golden_meta.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PARAM_DIR = DATA_DIR / "params"


def read_hex8_mem(path: Path) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    arr = np.array(vals, dtype=np.uint8).astype(np.int16)
    arr = (arr ^ 0x80) - 0x80
    return arr.astype(np.int8)


def read_hex32_mem(path: Path) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    arr = np.array(vals, dtype=np.uint64).astype(np.int64)
    arr = (arr ^ 0x80000000) - 0x80000000
    return arr.astype(np.int32)


def sat_int8(v: np.ndarray) -> np.ndarray:
    return np.clip(v, -128, 127).astype(np.int8)


def to_hex8(v: int) -> str:
    return f"{(int(v) & 0xFF):02x}"


def to_hex32(v: int) -> str:
    return f"{(int(v) & 0xFFFFFFFF):08x}"


def write_mem(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def infer_one(x_int8: np.ndarray, w1, b1, w2, b2, w3, b3, shift1: int, shift2: int):
    # x: (784,), w1: (64,784)
    acc1 = b1.astype(np.int32) + (w1.astype(np.int32) @ x_int8.astype(np.int32))
    a1 = np.where(acc1 < 0, 0, acc1) >> shift1
    a1 = sat_int8(a1)

    acc2 = b2.astype(np.int32) + (w2.astype(np.int32) @ a1.astype(np.int32))
    a2 = np.where(acc2 < 0, 0, acc2) >> shift2
    a2 = sat_int8(a2)

    acc3 = b3.astype(np.int32) + (w3.astype(np.int32) @ a2.astype(np.int32))
    pred = int(np.argmax(acc3))
    return pred, acc3.astype(np.int32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--start-index", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta = json.loads((DATA_DIR / "fixedpoint_meta.json").read_text(encoding="utf-8"))
    shift1 = int(meta["layers"][0]["shift"])
    shift2 = int(meta["layers"][1]["shift"])
    in_scale = float(meta["input_scale"])

    w1 = read_hex8_mem(PARAM_DIR / "l1_w.mem").reshape(64, 784)
    b1 = read_hex32_mem(PARAM_DIR / "l1_b.mem").reshape(64)
    w2 = read_hex8_mem(PARAM_DIR / "l2_w.mem").reshape(32, 64)
    b2 = read_hex32_mem(PARAM_DIR / "l2_b.mem").reshape(32)
    w3 = read_hex8_mem(PARAM_DIR / "l3_w.mem").reshape(10, 32)
    b3 = read_hex32_mem(PARAM_DIR / "l3_b.mem").reshape(10)

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = (x_test.astype(np.float32) / 255.0).reshape(-1, 784)

    n = args.num_samples
    s = args.start_index
    e = s + n
    if s < 0 or e > len(x_test):
        raise ValueError("invalid sample range")

    input_lines = []
    labels = []
    score_lines = []
    debug = []
    correct = 0

    for i in range(s, e):
        x_q = np.round(x_test[i] / in_scale).astype(np.int32)
        x_q = np.clip(x_q, -128, 127).astype(np.int8)
        pred, scores = infer_one(x_q, w1, b1, w2, b2, w3, b3, shift1, shift2)
        true_label = int(y_test[i])
        if pred == true_label:
            correct += 1
        input_lines.extend(to_hex8(int(v)) for v in x_q.flatten())
        labels.append(str(pred))
        score_lines.append(" ".join(to_hex32(int(v)) for v in scores.flatten()))
        debug.append({"sample_index": i, "true_label": true_label, "pred_label_fixedpoint": pred, "scores": [int(v) for v in scores]})

    write_mem(DATA_DIR / "input.mem", input_lines)
    write_mem(DATA_DIR / "expected_label.mem", labels)
    write_mem(DATA_DIR / "expected_score.mem", score_lines)

    out_meta = {
        "mode": "fixedpoint_from_keras",
        "num_samples": n,
        "start_index": s,
        "shift1": shift1,
        "shift2": shift2,
        "input_scale": in_scale,
        "accuracy_vs_true_labels": correct / n,
        "samples": debug,
    }
    (DATA_DIR / "golden_meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")

    print(f"saved fixedpoint golden for {n} samples")
    print(f"slice accuracy: {correct}/{n} = {correct/n:.4f}")


if __name__ == "__main__":
    main()

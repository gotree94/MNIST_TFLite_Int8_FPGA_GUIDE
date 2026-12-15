"""
P3 BNN golden generator (Python reference).
- Save MNIST test samples as bit-packed input.
- Run integer inference using exported BNN params.
- Save expected_label.mem / scores / metadata.

Note:
- This golden follows export_bnn.py integer inference rules (including approximate BN folding).
- It may not exactly match float/BN/tanh training forward.
- The goal is Python-export versus RTL bit-exact verification.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARAMS = DATA / "params"


def read_hex32_mem(path: Path) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    arr = np.array(vals, dtype=np.uint64).astype(np.int64)
    arr = (arr ^ 0x80000000) - 0x80000000
    return arr.astype(np.int32)


def read_hex8_mem(path: Path) -> np.ndarray:
    return np.array([int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()], dtype=np.uint8)


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_hex8(v: int) -> str:
    return f"{(int(v) & 0xFF):02x}"


def to_hex32(v: int) -> str:
    return f"{(int(v) & 0xFFFFFFFF):08x}"


def pack_bits_pm1(bits01: np.ndarray) -> np.ndarray:
    # bits01: (N,) values 0/1
    out = []
    for i in range(0, len(bits01), 8):
        chunk = bits01[i:i+8]
        byte = 0
        for b in chunk:
            byte = (byte << 1) | int(b)
        rem = 8 - len(chunk)
        if rem:
            byte <<= rem
        out.append(byte)
    return np.array(out, dtype=np.uint8)


def unpack_packed_rows(packed: np.ndarray, out_dim: int, bytes_per_row: int) -> np.ndarray:
    # returns shape (out_dim, in_dim_bits) bits 0/1, in_dim inferred by bytes_per_row*8 then trimmed by caller
    rows = []
    for o in range(out_dim):
        row_bytes = packed[o*bytes_per_row:(o+1)*bytes_per_row]
        bits = []
        for by in row_bytes:
            for k in range(7, -1, -1):
                bits.append((int(by) >> k) & 1)
        rows.append(bits)
    return np.array(rows, dtype=np.uint8)


def xnor_popcount_dot(x_bits01: np.ndarray, w_bits01: np.ndarray) -> int:
    # x_bits01/w_bits01 are 0/1 arrays, same length
    # xnor == 1 when equal
    eq = (x_bits01 == w_bits01).astype(np.int32)
    pop = int(np.sum(eq))
    n = int(len(x_bits01))
    return 2 * pop - n


def dense_bnn(x_bits01: np.ndarray, w_packed: np.ndarray, b: np.ndarray, in_dim: int, out_dim: int, bytes_per_row: int) -> np.ndarray:
    w_rows = unpack_packed_rows(w_packed, out_dim, bytes_per_row)
    w_rows = w_rows[:, :in_dim]
    out = np.zeros((out_dim,), dtype=np.int32)
    for o in range(out_dim):
        dot = xnor_popcount_dot(x_bits01, w_rows[o])
        bias = int(b[o])
        gsign = 1
        if 'gamma_sign_cache' in dense_bnn.__dict__:
            # optional hook (unused)
            gsign = 1
        out[o] = dot + bias
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.5, help="MNIST binarization threshold in [0,1]")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta = json.loads((DATA / "bnn_meta.json").read_text(encoding="utf-8"))
    layers = {l["name"]: l for l in meta["layers"]}

    # load params
    w1 = read_hex8_mem(PARAMS / "fc1_w.mem")
    b1 = read_hex32_mem(PARAMS / "fc1_b.mem")
    w2 = read_hex8_mem(PARAMS / "fc2_w.mem")
    b2 = read_hex32_mem(PARAMS / "fc2_b.mem")
    w3 = read_hex8_mem(PARAMS / "fc3_w.mem")
    b3 = read_hex32_mem(PARAMS / "fc3_b.mem")

    # gamma sign handling for hidden layers (if any negative, flip threshold comparison by negating folded bias logic is insufficient;
    # easier to invert output activation by negating pre-activation sign effect. For now we support sign==+1 and warn otherwise.)
    gsign = meta.get("gamma_sign", {})
    for lname in ["fc1", "fc2"]:
        arr = np.array(gsign.get(lname, [1]*layers[lname]["out_dim"]), dtype=np.int32)
        if np.any(arr < 0):
            print(f"[WARN] {lname} has negative gamma_sign entries; current golden assumes +1. Re-export logic may be needed.")

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = (x_test.astype(np.float32) / 255.0).reshape(-1, 784)

    n = args.num_samples
    st = args.start_index
    en = st + n
    if st < 0 or en > len(x_test):
        raise ValueError("invalid sample range")

    input_lines = []
    labels = []
    score_lines = []
    debug = []
    correct = 0

    for i in range(st, en):
        x_bits = (x_test[i] >= args.threshold).astype(np.uint8)
        x_packed = pack_bits_pm1(x_bits)
        input_lines.extend(to_hex8(int(v)) for v in x_packed.flatten())

        h1_pre = dense_bnn(x_bits, w1, b1, layers["fc1"]["in_dim"], layers["fc1"]["out_dim"], layers["fc1"]["bytes_per_row"])
        h1 = (h1_pre >= 0).astype(np.uint8)

        h2_pre = dense_bnn(h1, w2, b2, layers["fc2"]["in_dim"], layers["fc2"]["out_dim"], layers["fc2"]["bytes_per_row"])
        h2 = (h2_pre >= 0).astype(np.uint8)

        scores = dense_bnn(h2, w3, b3, layers["fc3"]["in_dim"], layers["fc3"]["out_dim"], layers["fc3"]["bytes_per_row"])
        pred = int(np.argmax(scores))
        true_label = int(y_test[i])
        if pred == true_label:
            correct += 1

        labels.append(str(pred))
        score_lines.append(" ".join(to_hex32(int(v)) for v in scores.tolist()))
        debug.append({
            "sample_index": i,
            "true_label": true_label,
            "pred_label_bnn": pred,
            "scores": [int(v) for v in scores.tolist()],
            "h1_sum": int(np.sum(h1)),
            "h2_sum": int(np.sum(h2)),
        })

    write_mem_lines(DATA / "input.mem", input_lines)
    write_mem_lines(DATA / "expected_label.mem", labels)
    write_mem_lines(DATA / "expected_score.mem", score_lines)

    out_meta = {
        "mode": "bnn_exported_integer_reference",
        "num_samples": n,
        "start_index": st,
        "threshold": args.threshold,
        "accuracy_vs_true_labels": correct / n,
        "samples": debug,
        "note": "Golden matches export_bnn.py integer inference rule (BN folded approx)."
    }
    (DATA / "golden_meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print(f"saved BNN golden for {n} samples")
    print(f"slice accuracy (vs true labels): {correct}/{n} = {correct/n:.4f}")


if __name__ == "__main__":
    main()

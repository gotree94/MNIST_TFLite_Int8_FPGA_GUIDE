"""
P3 BNN demo golden generator (no TensorFlow).
- Generate deterministic random binary weights/inputs/biases.
- Compute expected labels/scores using the BNN integer rule (XNOR-popcount).

Use:
- RTL/TB bring-up before real MNIST training.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARAMS = DATA / "params"


def to_hex8(v: int) -> str:
    return f"{int(v) & 0xFF:02x}"


def to_hex32(v: int) -> str:
    return f"{int(v) & 0xFFFFFFFF:08x}"


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pack_bits01(bits01: np.ndarray) -> np.ndarray:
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


def unpack_packed_rows(packed: np.ndarray, out_dim: int, bytes_per_row: int, in_dim: int) -> np.ndarray:
    rows = np.zeros((out_dim, in_dim), dtype=np.uint8)
    for o in range(out_dim):
        base = o * bytes_per_row
        for j in range(in_dim):
            byte = int(packed[base + (j // 8)])
            bit = (byte >> (7 - (j % 8))) & 1
            rows[o, j] = bit
    return rows


def xnor_popcount_dot(x_bits01: np.ndarray, w_row_bits01: np.ndarray) -> int:
    pop = int(np.sum(x_bits01 == w_row_bits01))
    n = int(len(x_bits01))
    return 2 * pop - n


def dense(x_bits01, w_bits_rows, b):
    out = np.zeros((w_bits_rows.shape[0],), dtype=np.int32)
    for o in range(w_bits_rows.shape[0]):
        out[o] = xnor_popcount_dot(x_bits01, w_bits_rows[o]) + int(b[o])
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--seed", type=int, default=123)
    return p.parse_args()


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    in_dim = 784
    h1 = 128
    h2 = 64
    out_dim = 10

    # random binary weights/biases
    w1 = rng.integers(0, 2, size=(h1, in_dim), dtype=np.uint8)
    w2 = rng.integers(0, 2, size=(h2, h1), dtype=np.uint8)
    w3 = rng.integers(0, 2, size=(out_dim, h2), dtype=np.uint8)
    b1 = rng.integers(-64, 65, size=(h1,), dtype=np.int32)
    b2 = rng.integers(-64, 65, size=(h2,), dtype=np.int32)
    b3 = rng.integers(-64, 65, size=(out_dim,), dtype=np.int32)

    # pack and save params
    w1_packed = np.concatenate([pack_bits01(w1[o]) for o in range(h1)])
    w2_packed = np.concatenate([pack_bits01(w2[o]) for o in range(h2)])
    w3_packed = np.concatenate([pack_bits01(w3[o]) for o in range(out_dim)])

    write_mem_lines(PARAMS / "fc1_w.mem", [to_hex8(int(v)) for v in w1_packed])
    write_mem_lines(PARAMS / "fc2_w.mem", [to_hex8(int(v)) for v in w2_packed])
    write_mem_lines(PARAMS / "fc3_w.mem", [to_hex8(int(v)) for v in w3_packed])
    write_mem_lines(PARAMS / "fc1_b.mem", [to_hex32(int(v)) for v in b1])
    write_mem_lines(PARAMS / "fc2_b.mem", [to_hex32(int(v)) for v in b2])
    write_mem_lines(PARAMS / "fc3_b.mem", [to_hex32(int(v)) for v in b3])

    # samples
    input_lines = []
    labels = []
    score_lines = []
    debug = []
    for i in range(args.num_samples):
        x = rng.integers(0, 2, size=(in_dim,), dtype=np.uint8)
        x_packed = pack_bits01(x)
        input_lines.extend(to_hex8(int(v)) for v in x_packed)

        h1_pre = dense(x, w1, b1)
        h1_bits = (h1_pre >= 0).astype(np.uint8)
        h2_pre = dense(h1_bits, w2, b2)
        h2_bits = (h2_pre >= 0).astype(np.uint8)
        scores = dense(h2_bits, w3, b3)
        pred = int(np.argmax(scores))

        labels.append(str(pred))
        score_lines.append(" ".join(to_hex32(int(v)) for v in scores.tolist()))
        debug.append({
            "sample_index": i,
            "pred_label": pred,
            "scores": [int(v) for v in scores.tolist()],
            "h1_sum": int(np.sum(h1_bits)),
            "h2_sum": int(np.sum(h2_bits)),
        })

    write_mem_lines(DATA / "input.mem", input_lines)
    write_mem_lines(DATA / "expected_label.mem", labels)
    write_mem_lines(DATA / "expected_score.mem", score_lines)

    meta = {
        "mode": "demo_bnn_golden",
        "num_samples": args.num_samples,
        "seed": args.seed,
        "input": {"flatten_dim": in_dim, "bytes_per_sample": 98, "packing": "msb_first_per_byte_pad_lsb_zero"},
        "layers": [
            {"name": "fc1", "in_dim": in_dim, "out_dim": h1, "bytes_per_row": 98},
            {"name": "fc2", "in_dim": h1, "out_dim": h2, "bytes_per_row": 16},
            {"name": "fc3", "in_dim": h2, "out_dim": out_dim, "bytes_per_row": 8},
        ],
        "rule": "bit1=+1 bit0=-1; dot=2*popcount(xnor)-N; hidden=(dot+b>=0); output argmax(dot+b)",
        "samples": debug,
    }
    (DATA / "bnn_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved demo BNN golden: {args.num_samples} samples")
    print(f"labels: {labels[:10]}")


if __name__ == "__main__":
    main()

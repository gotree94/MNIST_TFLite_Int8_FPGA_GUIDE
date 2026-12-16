from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARAMS = DATA / "params"

INPUT_DIM = 784
NUM_CLASSES = 10
NUM_SAMPLES = 10
SEED = 42
# Quantize input to int8-like centered values: x_q = (pixel>>1) - 64 in [-64..63]
SHIFT = 1
BIAS_OFFSET = 64


def to_hex8(v: int) -> str:
    return f"{int(v) & 0xFF:02x}"


def to_hex32(v: int) -> str:
    return f"{int(v) & 0xFFFFFFFF:08x}"


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def quantize(x_u8: np.ndarray) -> np.ndarray:
    return ((x_u8.astype(np.int32) >> SHIFT) - BIAS_OFFSET).astype(np.int16)  # -64..63


def predict_one(x_q: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[int, list[int]]:
    # W shape (NUM_CLASSES, INPUT_DIM) int8; x_q int16; scores int32
    scores = (W.astype(np.int32) @ x_q.astype(np.int32)) + b.astype(np.int32)
    pred = int(np.argmax(scores))
    return pred, [int(v) for v in scores.tolist()]


def main() -> None:
    rng = np.random.default_rng(SEED)
    W = rng.integers(-8, 9, size=(NUM_CLASSES, INPUT_DIM), dtype=np.int8)
    b = rng.integers(-1024, 1025, size=(NUM_CLASSES,), dtype=np.int32)
    inputs = rng.integers(0, 256, size=(NUM_SAMPLES, INPUT_DIM), dtype=np.uint8)

    input_lines = []
    labels = []
    score_lines = []
    preds = []
    for s in range(NUM_SAMPLES):
        x_q = quantize(inputs[s])
        pred, scores = predict_one(x_q, W, b)
        preds.append(pred)
        labels.append(format(pred & 0xF, "x"))
        # store quantized signed value as 8-bit hex
        input_lines.extend(to_hex8(int(v) & 0xFF) for v in x_q.flatten())
        score_lines.append(" ".join(to_hex32(v) for v in scores))

    # weights: class-major then input index, one int8 hex per line
    weight_lines = [to_hex8(int(v) & 0xFF) for v in W.flatten()]
    bias_lines = [to_hex32(int(v)) for v in b.flatten()]

    write_mem_lines(DATA / "input.mem", input_lines)
    write_mem_lines(DATA / "expected_label.mem", labels)
    write_mem_lines(DATA / "expected_score.mem", score_lines)
    write_mem_lines(PARAMS / "weights.mem", weight_lines)
    write_mem_lines(PARAMS / "bias.mem", bias_lines)

    meta = {
        "mode": "demo_svm_linear_quantized",
        "num_samples": NUM_SAMPLES,
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "quant_rule": "x_q = int8((pixel >> 1) - 64), range [-64..63]",
        "score_rule": "score[c] = dot(W[c], x_q) + bias[c]; pred=argmax",
        "seed": SEED,
        "predicted_labels": preds,
        "note": "Linear integer SVM-style classifier for bit-exact RTL bring-up; RBF approximation can be a follow-up."
    }
    (DATA / "golden_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"saved demo SVM-linear golden: samples={NUM_SAMPLES}")
    print(f"predicted labels: {preds}")


if __name__ == "__main__":
    main()

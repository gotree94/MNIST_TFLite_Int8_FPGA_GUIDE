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
# Quantize each pixel to 4-bit (0..15) by >>4 for LUT indexing.
LUT_LEVELS = 16


def to_hex8(v: int) -> str:
    return f"{int(v) & 0xFF:02x}"


def to_hex32(v: int) -> str:
    return f"{int(v) & 0xFFFFFFFF:08x}"


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def quantize_nibble(x: np.ndarray) -> np.ndarray:
    return (x.astype(np.uint8) >> 4).astype(np.uint8)  # 0..15


def predict_one(x_q: np.ndarray, lut: np.ndarray, bias: np.ndarray) -> tuple[int, list[int]]:
    # lut shape: (NUM_CLASSES, INPUT_DIM, LUT_LEVELS), int32
    scores = np.zeros((NUM_CLASSES,), dtype=np.int32)
    for i in range(INPUT_DIM):
        idx = int(x_q[i])
        scores += lut[:, i, idx]
    scores += bias
    pred = int(np.argmax(scores))
    return pred, [int(v) for v in scores.tolist()]


def main() -> None:
    rng = np.random.default_rng(SEED)

    # Small integer LUT values for deterministic demo.
    lut = rng.integers(-8, 9, size=(NUM_CLASSES, INPUT_DIM, LUT_LEVELS), dtype=np.int32)
    bias = rng.integers(-64, 65, size=(NUM_CLASSES,), dtype=np.int32)

    inputs = rng.integers(0, 256, size=(NUM_SAMPLES, INPUT_DIM), dtype=np.uint8)

    input_lines = []
    labels = []
    score_lines = []
    preds = []
    for s in range(NUM_SAMPLES):
        x_q = quantize_nibble(inputs[s])
        pred, scores = predict_one(x_q, lut, bias)
        preds.append(pred)
        labels.append(format(pred & 0xF, "x"))
        input_lines.extend(to_hex8(int(v)) for v in x_q.flatten())  # store quantized nibble per line
        score_lines.append(" ".join(to_hex32(v) for v in scores))

    # Export LUT as class-major, then pixel-major, then level: total C*D*L lines
    lut_lines = []
    for c in range(NUM_CLASSES):
        for i in range(INPUT_DIM):
            for l in range(LUT_LEVELS):
                lut_lines.append(to_hex32(int(lut[c, i, l])))
    bias_lines = [to_hex32(int(v)) for v in bias]

    write_mem_lines(DATA / "input.mem", input_lines)
    write_mem_lines(DATA / "expected_label.mem", labels)
    write_mem_lines(DATA / "expected_score.mem", score_lines)
    write_mem_lines(PARAMS / "lut.mem", lut_lines)
    write_mem_lines(PARAMS / "bias.mem", bias_lines)

    meta = {
        "mode": "demo_lut_linear_classifier",
        "num_samples": NUM_SAMPLES,
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "lut_levels": LUT_LEVELS,
        "input_rule": "quantized_nibble = pixel >> 4 (0..15), stored one per line",
        "score_rule": "score[c] = sum_i LUT[c,i,x_i] + bias[c]; pred=argmax",
        "seed": SEED,
        "predicted_labels": preds,
    }
    (DATA / "golden_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"saved demo LUT golden: samples={NUM_SAMPLES} classes={NUM_CLASSES} levels={LUT_LEVELS}")
    print(f"predicted labels: {preds}")


if __name__ == "__main__":
    main()

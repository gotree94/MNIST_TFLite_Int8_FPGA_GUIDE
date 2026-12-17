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
T_STEPS = 16
SEED = 42
# Integer LIF params
LEAK_SHIFT = 3      # membrane -= membrane >> LEAK_SHIFT (approx leak)
THRESHOLD = 64
RESET_MODE = "subtract"  # subtract threshold on spike


def to_hex8(v: int) -> str:
    return f"{int(v) & 0xFF:02x}"


def to_hex32(v: int) -> str:
    return f"{int(v) & 0xFFFFFFFF:08x}"


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def encode_spike(pixel: int, t: int) -> int:
    # Deterministic rate-like encoding: spike when pixel intensity exceeds timestep threshold.
    # t=0..15 => thresholds 0,16,...,240
    return 1 if int(pixel) > (t * 16) else 0


def predict_one(x_u8: np.ndarray, W: np.ndarray, b: np.ndarray) -> tuple[int, list[int], list[list[int]]]:
    # W: (NUM_CLASSES, INPUT_DIM) int8
    membrane = np.zeros((NUM_CLASSES,), dtype=np.int32)
    spike_counts = np.zeros((NUM_CLASSES,), dtype=np.int32)
    # optional trace for debug (final membrane snapshot per timestep not stored fully to keep small)
    for t in range(T_STEPS):
        # leak
        # arithmetic shift-like for negative not expected here but keep safe
        leak = (membrane // (2 ** LEAK_SHIFT))  # integer leak toward zero for non-negative
        membrane = membrane - leak
        # integrate
        spikes_in = np.array([encode_spike(int(x_u8[i]), t) for i in range(INPUT_DIM)], dtype=np.int32)
        # dot: sum W*c_i * spike_i
        contrib = (W.astype(np.int32) @ spikes_in).astype(np.int32)
        membrane = membrane + contrib + b.astype(np.int32)
        # fire
        fired = membrane >= THRESHOLD
        spike_counts = spike_counts + fired.astype(np.int32)
        # soft reset
        membrane = np.where(fired, membrane - THRESHOLD, membrane)
    pred = int(np.argmax(spike_counts))
    return pred, [int(v) for v in spike_counts.tolist()], []


def main() -> None:
    rng = np.random.default_rng(SEED)
    W = rng.integers(-4, 5, size=(NUM_CLASSES, INPUT_DIM), dtype=np.int8)
    b = (np.arange(NUM_CLASSES, dtype=np.int32) - 5)  # small deterministic tie-break bias
    inputs = rng.integers(0, 256, size=(NUM_SAMPLES, INPUT_DIM), dtype=np.uint8)

    input_lines = []
    labels = []
    count_lines = []
    preds = []
    for s in range(NUM_SAMPLES):
        pred, counts, _ = predict_one(inputs[s], W, b)
        preds.append(pred)
        labels.append(format(pred & 0xF, "x"))
        input_lines.extend(to_hex8(int(v)) for v in inputs[s].flatten())
        count_lines.append(" ".join(to_hex32(v) for v in counts))

    weight_lines = [to_hex8(int(v) & 0xFF) for v in W.flatten()]
    bias_lines = [to_hex32(int(v)) for v in b.flatten()]
    param_lines = [to_hex32(T_STEPS), to_hex32(LEAK_SHIFT), to_hex32(THRESHOLD)]

    write_mem_lines(DATA / "input.mem", input_lines)
    write_mem_lines(DATA / "expected_label.mem", labels)
    write_mem_lines(DATA / "expected_spike_count.mem", count_lines)
    write_mem_lines(PARAMS / "weights.mem", weight_lines)
    write_mem_lines(PARAMS / "bias.mem", bias_lines)
    write_mem_lines(PARAMS / "lif_params.mem", param_lines)

    meta = {
        "mode": "demo_snn_lif_rate",
        "num_samples": NUM_SAMPLES,
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "timesteps": T_STEPS,
        "leak_shift": LEAK_SHIFT,
        "threshold": THRESHOLD,
        "reset": RESET_MODE,
        "encoding": "spike_t(i)=1 if pixel_i > t*16 else 0, t=0..T-1",
        "neuron_rule": "mem = mem - (mem>>leak_shift) + dot(W,spikes_t)+bias; if mem>=thr: count++; mem-=thr",
        "seed": SEED,
        "predicted_labels": preds,
    }
    (DATA / "golden_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"saved demo SNN golden: samples={NUM_SAMPLES} T={T_STEPS}")
    print(f"predicted labels: {preds}")


if __name__ == "__main__":
    main()

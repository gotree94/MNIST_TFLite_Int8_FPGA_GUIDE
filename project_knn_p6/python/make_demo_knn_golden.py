from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from golden_sim import l1_predict, to_hex32, to_hex8, write_mem_lines

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
NUM_PROTOS = 50
INPUT_DIM = 784
NUM_SAMPLES = 10
SEED = 42


def main() -> None:
    rng = np.random.default_rng(SEED)

    prototypes = rng.integers(0, 256, size=(NUM_PROTOS, INPUT_DIM), dtype=np.uint8)
    proto_labels = rng.integers(0, 10, size=NUM_PROTOS, dtype=np.uint8)
    inputs = rng.integers(0, 256, size=(NUM_SAMPLES, INPUT_DIM), dtype=np.uint8)
    true_labels = rng.integers(0, 10, size=NUM_SAMPLES, dtype=np.uint8)

    write_mem_lines(DATA / "prototypes.mem", [to_hex8(v) for v in prototypes.flatten()])
    write_mem_lines(DATA / "prototype_labels.mem", [format(int(v) & 0xF, "x") for v in proto_labels])
    write_mem_lines(DATA / "input.mem", [to_hex8(v) for v in inputs.flatten()])

    preds = []
    dists = []
    min_indices = []
    for i in range(NUM_SAMPLES):
        pred, dist, min_idx = l1_predict(inputs[i], prototypes, proto_labels)
        preds.append(pred)
        dists.append(dist)
        min_indices.append(min_idx)

    # RTL/TB compares pred_label against expected_label.mem.
    # expected_dist.mem is also compared to make the golden fully bit-exact.
    write_mem_lines(DATA / "expected_label.mem", [format(int(v) & 0xF, "x") for v in preds])
    write_mem_lines(DATA / "expected_dist.mem", [to_hex32(int(v)) for v in dists])

    meta = {
        "mode": "demo_knn_l1_k1",
        "num_samples": NUM_SAMPLES,
        "num_protos": NUM_PROTOS,
        "input_dim": INPUT_DIM,
        "distance": "L1 over raw uint8 pixels",
        "tie_rule": "strict minimum; smaller prototype index wins ties",
        "seed": SEED,
        "true_labels": [int(v) for v in true_labels],
        "predicted_labels": preds,
        "distances": dists,
        "min_indices": min_indices,
    }
    (DATA / "golden_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"saved demo k-NN golden: {NUM_SAMPLES} samples, {NUM_PROTOS} prototypes")
    print(f"predicted labels: {preds}")
    print(f"distances: {dists}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from pathlib import Path

from golden_sim import to_hex8, write_mem_lines

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INPUT_DIM = 784
PER_CLASS = 5
NUM_CLASSES = 10


def main() -> None:
    import tensorflow as tf

    (x_train, y_train), _ = tf.keras.datasets.mnist.load_data()
    x_train = x_train.reshape(-1, INPUT_DIM).astype("uint8")
    y_train = y_train.astype("int64")

    selected_pixels = []
    selected_labels = []
    counts = {c: 0 for c in range(NUM_CLASSES)}

    for img, label in zip(x_train, y_train):
        c = int(label)
        if counts[c] < PER_CLASS:
            selected_pixels.extend(int(v) for v in img.flatten())
            selected_labels.append(c)
            counts[c] += 1
        if all(counts[c] >= PER_CLASS for c in range(NUM_CLASSES)):
            break

    if any(counts[c] != PER_CLASS for c in range(NUM_CLASSES)):
        raise RuntimeError(f"not enough prototypes per class: {counts}")

    write_mem_lines(DATA / "prototypes.mem", [to_hex8(v) for v in selected_pixels])
    # Single hex digit per line to match RTL 4-bit expected/prototype label memories.
    write_mem_lines(DATA / "prototype_labels.mem", [format(v, "x") for v in selected_labels])

    meta = {
        "mode": "mnist_knn_prototypes",
        "num_protos": len(selected_labels),
        "per_class": PER_CLASS,
        "input_dim": INPUT_DIM,
        "distance": "L1 over raw uint8 pixels",
        "selection": "first N training images per class in MNIST train order",
        "labels": selected_labels,
    }
    (DATA / "knn_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"saved prototypes: {len(selected_labels)} ({PER_CLASS} per class)")
    print(f"labels: {selected_labels}")


if __name__ == "__main__":
    main()

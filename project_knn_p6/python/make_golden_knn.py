from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from golden_sim import l1_predict, read_hex8_mem, to_hex32, to_hex8, write_mem_lines

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
INPUT_DIM = 784


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--start-index", type=int, default=0)
    return p.parse_args()


def load_mnist_test():
    import tensorflow as tf

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test.reshape(-1, INPUT_DIM).astype(np.uint8)
    y_test = y_test.astype(np.int64)
    return x_test, y_test


def main() -> None:
    args = parse_args()

    proto_flat = read_hex8_mem(DATA / "prototypes.mem")
    proto_labels = read_hex8_mem(DATA / "prototype_labels.mem").astype(np.int64)
    if proto_flat.size % INPUT_DIM != 0:
        raise ValueError(f"prototypes.mem size {proto_flat.size} is not divisible by {INPUT_DIM}")
    prototypes = proto_flat.reshape(-1, INPUT_DIM)
    if len(prototypes) != len(proto_labels):
        raise ValueError("prototype count and label count mismatch")

    x_test, y_test = load_mnist_test()
    st = args.start_index
    en = st + args.num_samples
    if st < 0 or en > len(x_test):
        raise ValueError("invalid sample range")

    input_lines = []
    pred_labels = []
    dist_lines = []
    samples = []
    correct = 0

    for i in range(st, en):
        x = x_test[i]
        true_label = int(y_test[i])
        pred, dist, min_idx = l1_predict(x, prototypes, proto_labels)
        correct += int(pred == true_label)

        input_lines.extend(to_hex8(int(v)) for v in x.flatten())
        pred_labels.append(format(int(pred) & 0xF, "x"))
        dist_lines.append(to_hex32(int(dist)))
        samples.append({
            "sample_index": i,
            "true_label": true_label,
            "pred_label": int(pred),
            "distance": int(dist),
            "min_index": int(min_idx),
        })

    write_mem_lines(DATA / "input.mem", input_lines)
    write_mem_lines(DATA / "expected_label.mem", pred_labels)
    write_mem_lines(DATA / "expected_dist.mem", dist_lines)

    meta = {
        "mode": "mnist_knn_l1_k1",
        "num_samples": args.num_samples,
        "start_index": args.start_index,
        "num_protos": int(len(prototypes)),
        "input_dim": INPUT_DIM,
        "distance": "L1 over raw uint8 pixels",
        "tie_rule": "strict minimum; smaller prototype index wins ties",
        "accuracy_vs_true_labels": correct / args.num_samples,
        "samples": samples,
    }
    (DATA / "golden_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"saved k-NN golden for {args.num_samples} samples")
    print(f"slice accuracy (vs true labels): {correct}/{args.num_samples} = {correct / args.num_samples:.4f}")


if __name__ == "__main__":
    main()

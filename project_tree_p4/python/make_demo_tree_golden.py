from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PARAMS = DATA / "params"

INPUT_DIM = 784
NUM_SAMPLES = 10
SEED = 42
MAX_DEPTH = 4  # small deterministic demo tree


def to_hex32(v: int) -> str:
    return f"{int(v) & 0xFFFFFFFF:08x}"


def to_hex8(v: int) -> str:
    return f"{int(v) & 0xFF:02x}"


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


class Node:
    def __init__(self, is_leaf: bool, label: int = 0, feature: int = 0, threshold: int = 0,
                 left: int = 0, right: int = 0):
        self.is_leaf = is_leaf
        self.label = label
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right


def build_demo_tree(rng: np.random.Generator) -> list[Node]:
    # Build a complete-ish small binary tree by hand-crafted deterministic rules.
    # Internal nodes use random-but-fixed feature/threshold.
    nodes: list[Node] = []

    def add_node(depth: int) -> int:
        idx = len(nodes)
        nodes.append(Node(is_leaf=False))  # placeholder
        if depth >= MAX_DEPTH:
            label = int(rng.integers(0, 10))
            nodes[idx] = Node(is_leaf=True, label=label)
            return idx
        # internal
        feature = int(rng.integers(0, INPUT_DIM))
        threshold = int(rng.integers(32, 224))  # keep away from extremes
        # reserve current index, then build children
        left = add_node(depth + 1)
        right = add_node(depth + 1)
        nodes[idx] = Node(is_leaf=False, feature=feature, threshold=threshold, left=left, right=right)
        return idx

    add_node(0)
    return nodes


def predict_one(nodes: list[Node], x: np.ndarray) -> tuple[int, int, int]:
    idx = 0
    steps = 0
    while True:
        n = nodes[idx]
        steps += 1
        if n.is_leaf:
            return int(n.label), idx, steps
        if int(x[n.feature]) <= int(n.threshold):
            idx = n.left
        else:
            idx = n.right
        if steps > 1000:
            raise RuntimeError("tree walk did not terminate")


def pack_nodes(nodes: list[Node]) -> list[str]:
    lines: list[str] = []
    for n in nodes:
        if n.is_leaf:
            word0 = (1 << 31) | (1 << 30) | (int(n.label) & 0xFF)
            word1 = 0
            word2 = 0
            word3 = 0
        else:
            word0 = (1 << 31)  # valid internal
            word1 = int(n.feature) & 0xFFFFFFFF
            word2 = int(n.threshold) & 0xFFFFFFFF
            word3 = ((int(n.right) & 0xFFFF) << 16) | (int(n.left) & 0xFFFF)
        lines.extend([to_hex32(word0), to_hex32(word1), to_hex32(word2), to_hex32(word3)])
    # pad remaining to MAX_NODES for stable mem size (optional but convenient)
    return lines


def main() -> None:
    rng = np.random.default_rng(SEED)
    nodes = build_demo_tree(rng)
    if len(nodes) > 256:
        raise RuntimeError(f"demo tree too large: {len(nodes)}")

    inputs = rng.integers(0, 256, size=(NUM_SAMPLES, INPUT_DIM), dtype=np.uint8)

    input_lines = []
    labels = []
    leaf_ids = []
    steps_list = []
    for i in range(NUM_SAMPLES):
        pred, leaf_id, steps = predict_one(nodes, inputs[i])
        labels.append(format(pred & 0xF, "x"))
        leaf_ids.append(to_hex32(leaf_id))
        steps_list.append(steps)
        input_lines.extend(to_hex8(int(v)) for v in inputs[i].flatten())

    write_mem_lines(DATA / "input.mem", input_lines)
    write_mem_lines(DATA / "expected_label.mem", labels)
    write_mem_lines(DATA / "expected_leaf.mem", leaf_ids)
    write_mem_lines(PARAMS / "nodes.mem", pack_nodes(nodes))

    meta = {
        "mode": "demo_decision_tree",
        "num_samples": NUM_SAMPLES,
        "input_dim": INPUT_DIM,
        "num_nodes": len(nodes),
        "max_depth": MAX_DEPTH,
        "node_format": {
            "words_per_node": 4,
            "word0": "bit31 valid, bit30 is_leaf, bits7:0 class",
            "word1": "feature index",
            "word2": "threshold uint8 in low bits",
            "word3": "right<<16 | left"
        },
        "rule": "if pixel[feature] <= threshold: left else right",
        "seed": SEED,
        "predicted_labels": [int(x, 16) for x in labels],
        "leaf_ids": [int(x, 16) for x in leaf_ids],
        "steps": steps_list,
    }
    (DATA / "golden_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"saved demo decision tree: nodes={len(nodes)} samples={NUM_SAMPLES}")
    print(f"predicted labels: {[int(x,16) for x in labels]}")


if __name__ == "__main__":
    main()

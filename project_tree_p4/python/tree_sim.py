from __future__ import annotations

from pathlib import Path

import numpy as np


def to_hex32(v: int) -> str:
    return f"{int(v) & 0xFFFFFFFF:08x}"


def to_hex8(v: int) -> str:
    return f"{int(v) & 0xFF:02x}"


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def read_hex32_mem(path: Path) -> np.ndarray:
    vals = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            vals.append(int(s, 16) & 0xFFFFFFFF)
    return np.array(vals, dtype=np.uint32)


def read_hex8_mem(path: Path) -> np.ndarray:
    vals = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            vals.append(int(s, 16) & 0xFF)
    return np.array(vals, dtype=np.uint8)


def pack_nodes(nodes: list[dict]) -> list[str]:
    """Pack node dicts into 4x32-bit words per node.

    Node dict keys:
      is_leaf: bool
      label: int (leaf)
      feature: int
      threshold: int
      left: int
      right: int
    """
    lines: list[str] = []
    for n in nodes:
        if n["is_leaf"]:
            word0 = (1 << 31) | (1 << 30) | (int(n["label"]) & 0xFF)
            word1 = 0
            word2 = 0
            word3 = 0
        else:
            word0 = (1 << 31)
            word1 = int(n["feature"]) & 0xFFFFFFFF
            word2 = int(n["threshold"]) & 0xFFFFFFFF
            word3 = ((int(n["right"]) & 0xFFFF) << 16) | (int(n["left"]) & 0xFFFF)
        lines.extend([to_hex32(word0), to_hex32(word1), to_hex32(word2), to_hex32(word3)])
    return lines


def unpack_nodes(words: np.ndarray) -> list[dict]:
    if len(words) % 4 != 0:
        raise ValueError("nodes.mem length must be multiple of 4 words")
    nodes = []
    for i in range(0, len(words), 4):
        w0, w1, w2, w3 = [int(x) for x in words[i:i + 4]]
        valid = ((w0 >> 31) & 1) == 1
        is_leaf = ((w0 >> 30) & 1) == 1
        label = w0 & 0xFF
        feature = w1
        threshold = w2
        left = w3 & 0xFFFF
        right = (w3 >> 16) & 0xFFFF
        nodes.append({
            "valid": valid,
            "is_leaf": is_leaf,
            "label": label,
            "feature": feature,
            "threshold": threshold,
            "left": left,
            "right": right,
        })
    return nodes


def predict_one(nodes: list[dict], x: np.ndarray) -> tuple[int, int, int]:
    idx = 0
    steps = 0
    while True:
        if idx < 0 or idx >= len(nodes):
            raise IndexError(f"node index out of range: {idx}")
        n = nodes[idx]
        if not n.get("valid", True):
            raise RuntimeError(f"invalid node at index {idx}")
        steps += 1
        if n["is_leaf"]:
            return int(n["label"]), idx, steps
        feat = int(n["feature"])
        thr = int(n["threshold"])
        if int(x[feat]) <= thr:
            idx = int(n["left"])
        else:
            idx = int(n["right"])
        if steps > 100000:
            raise RuntimeError("tree walk exceeded step limit")

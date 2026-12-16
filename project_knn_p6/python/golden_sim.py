from __future__ import annotations

from pathlib import Path

import numpy as np


def read_hex8_mem(path) -> np.ndarray:
    vals = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            vals.append(int(s, 16) & 0xFF)
    return np.array(vals, dtype=np.uint8)


def read_hex32_mem(path) -> np.ndarray:
    vals = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            vals.append(int(s, 16) & 0xFFFFFFFF)
    return np.array(vals, dtype=np.int64).astype(np.int64)


def write_mem_lines(path, lines) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(str(x) for x in lines) + "\n", encoding="utf-8", newline="\n")


def to_hex8(v: int) -> str:
    return f"{int(v) & 0xFF:02x}"


def to_hex32(v: int) -> str:
    return f"{int(v) & 0xFFFFFFFF:08x}"


def l1_predict(x: np.ndarray, prototypes: np.ndarray, labels: np.ndarray):
    """Return (pred_label, min_dist, min_idx) for k=1 L1 nearest neighbor.

    Tie rule: strict '<' keeps the smaller prototype index.
    """
    x_i = x.astype(np.int32)
    best_dist = None
    best_idx = 0
    for idx, (p, lab) in enumerate(zip(prototypes, labels)):
        dist = int(np.sum(np.abs(x_i - p.astype(np.int32))))
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best_idx = idx
            best_label = int(lab)
    return best_label, int(best_dist), int(best_idx)

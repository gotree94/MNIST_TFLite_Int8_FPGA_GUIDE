"""
P1 Small MLP - ?? ??? demo golden ??? (RTL bring-up?)
?? top_mlp.v? ?? ?? ??? ??? ???? input/params/expected? ????.

?? ??:
- hidden: acc = bias + sum(x*w); relu(acc); (acc >> SHIFT); saturate to int8
- output: argmax(acc)

??: MNIST ?? ??? ?? synthetic ???/??????.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PARAM_DIR = DATA_DIR / "params"


def write_mem_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def to_hex8(v: int) -> str:
    return f"{(int(v) & 0xFF):02x}"


def to_hex32(v: int) -> str:
    return f"{(int(v) & 0xFFFFFFFF):08x}"


def sat_int8(v: int) -> int:
    if v > 127:
        return 127
    if v < -128:
        return -128
    return int(v)


def main(num_samples: int = 10, seed: int = 42) -> None:
    random.seed(seed)
    IMG, L1, L2, L3 = 784, 64, 32, 10
    SHIFT1, SHIFT2 = 8, 8

    def rand_w(n: int) -> list[int]:
        return [random.randint(-3, 3) for _ in range(n)]

    def rand_b(n: int) -> list[int]:
        return [random.randint(-20, 20) for _ in range(n)]

    w1, b1 = rand_w(L1 * IMG), rand_b(L1)
    w2, b2 = rand_w(L2 * L1), rand_b(L2)
    w3, b3 = rand_w(L3 * L2), rand_b(L3)

    inputs: list[list[int]] = []
    for s in range(num_samples):
        sample = [((s * 13 + i * 7) % 19 - 9) for i in range(IMG)]  # -9..9
        inputs.append(sample)

    def infer(sample: list[int]) -> tuple[int, list[int]]:
        l1: list[int] = []
        for n in range(L1):
            acc = b1[n]
            base = n * IMG
            for k in range(IMG):
                acc += sample[k] * w1[base + k]
            shifted = 0 if acc < 0 else (acc >> SHIFT1)
            l1.append(sat_int8(shifted))

        l2: list[int] = []
        for n in range(L2):
            acc = b2[n]
            base = n * L1
            for k in range(L1):
                acc += l1[k] * w2[base + k]
            shifted = 0 if acc < 0 else (acc >> SHIFT2)
            l2.append(sat_int8(shifted))

        scores: list[int] = []
        for n in range(L3):
            acc = b3[n]
            base = n * L2
            for k in range(L2):
                acc += l2[k] * w3[base + k]
            scores.append(int(acc))

        pred = max(range(L3), key=lambda idx: scores[idx])
        return pred, scores

    labels: list[str] = []
    score_lines: list[str] = []
    debug = []
    for s in range(num_samples):
        pred, scores = infer(inputs[s])
        labels.append(str(pred))
        score_lines.append(" ".join(to_hex32(v) for v in scores))
        debug.append({"sample": s, "pred": pred, "scores": scores})

    input_lines: list[str] = []
    for s in range(num_samples):
        input_lines.extend(to_hex8(v) for v in inputs[s])

    write_mem_lines(DATA_DIR / "input.mem", input_lines)
    write_mem_lines(DATA_DIR / "expected_label.mem", labels)
    write_mem_lines(DATA_DIR / "expected_score.mem", score_lines)

    write_mem_lines(PARAM_DIR / "l1_w.mem", [to_hex8(v) for v in w1])
    write_mem_lines(PARAM_DIR / "l1_b.mem", [to_hex32(v) for v in b1])
    write_mem_lines(PARAM_DIR / "l2_w.mem", [to_hex8(v) for v in w2])
    write_mem_lines(PARAM_DIR / "l2_b.mem", [to_hex32(v) for v in b2])
    write_mem_lines(PARAM_DIR / "l3_w.mem", [to_hex8(v) for v in w3])
    write_mem_lines(PARAM_DIR / "l3_b.mem", [to_hex32(v) for v in b3])

    meta = {
        "mode": "simple_integer_demo_golden",
        "note": "Deterministic random weights/inputs for RTL bring-up. Not MNIST-trained accuracy.",
        "num_samples": num_samples,
        "arch": {"input": IMG, "l1": L1, "l2": L2, "l3": L3},
        "shift1": SHIFT1,
        "shift2": SHIFT2,
        "samples": debug,
    }
    (DATA_DIR / "golden_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"wrote demo golden: {DATA_DIR}")
    print(f"labels: {labels}")


if __name__ == "__main__":
    main(num_samples=10, seed=42)

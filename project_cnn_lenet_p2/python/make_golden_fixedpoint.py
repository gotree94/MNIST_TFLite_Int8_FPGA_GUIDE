"""
P2 작은 CNN/LeNet-5 - fixed-point golden generator (Python reference)

현재 P2 RTL이 아직 없더라도, RTL 구현 시 동일 규칙으로 맞출 수 있도록
Python에서 정수 연산 기준 golden(input/expected/scores)을 만든다.

규칙(교육용 단순 버전):
- input: float[0,1] -> int8 (scale=1/127, zp=0)
- conv/fc hidden: acc(int32)=bias + sum(x*w), ReLU, >>shift, saturate int8
- average pool: 평균(정수 나눗셈) 후 int8 유지 (scale 동일 가정)
- output: argmax(int32 score)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
PARAM_DIR = DATA_DIR / "params"


def read_hex8_mem(path: Path) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    arr = np.array(vals, dtype=np.uint8).astype(np.int16)
    arr = (arr ^ 0x80) - 0x80
    return arr.astype(np.int8)


def read_hex32_mem(path: Path) -> np.ndarray:
    vals = [int(line.strip(), 16) for line in path.read_text().splitlines() if line.strip()]
    arr = np.array(vals, dtype=np.uint64).astype(np.int64)
    arr = (arr ^ 0x80000000) - 0x80000000
    return arr.astype(np.int32)


def sat_int8(v: np.ndarray) -> np.ndarray:
    return np.clip(v, -128, 127).astype(np.int8)


def to_hex8(v: int) -> str:
    return f"{(int(v) & 0xFF):02x}"


def to_hex32(v: int) -> str:
    return f"{(int(v) & 0xFFFFFFFF):08x}"


def write_mem(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def relu_shift_sat(x: np.ndarray, shift: int) -> np.ndarray:
    x = np.where(x < 0, 0, x).astype(np.int32)
    x = np.right_shift(x, shift)
    return sat_int8(x)


def conv2d_valid_nhwc(x: np.ndarray, w: np.ndarray, b: np.ndarray, stride: int = 1) -> np.ndarray:
    # x: (H,W,Cin), w: (Cout,Kh,Kw,Cin), b: (Cout,)
    h, w_in, cin = x.shape
    cout, kh, kw, cin_w = w.shape
    assert cin == cin_w
    oh = (h - kh) // stride + 1
    ow = (w_in - kw) // stride + 1
    out = np.zeros((oh, ow, cout), dtype=np.int32)
    for oc in range(cout):
        for oy in range(oh):
            iy0 = oy * stride
            for ox in range(ow):
                ix0 = ox * stride
                acc = int(b[oc])
                patch = x[iy0:iy0+kh, ix0:ix0+kw, :]
                acc += int(np.sum(patch.astype(np.int32) * w[oc].astype(np.int32)))
                out[oy, ox, oc] = acc
    return out


def avg_pool_2x2(x: np.ndarray) -> np.ndarray:
    h, w, c = x.shape
    oh, ow = h // 2, w // 2
    out = np.zeros((oh, ow, c), dtype=np.int32)
    for oy in range(oh):
        for ox in range(ow):
            patch = x[oy*2:oy*2+2, ox*2:ox*2+2, :].astype(np.int32)
            out[oy, ox, :] = (np.sum(patch, axis=(0, 1)) // 4).astype(np.int32)
    return out


def dense(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # x: (N,), w:(out,in)
    return b.astype(np.int32) + (w.astype(np.int32) @ x.astype(np.int32))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--dump-intermediate", action="store_true", help="conv/pool 출력 일부를 json에 포함")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta = json.loads((DATA_DIR / "fixedpoint_meta.json").read_text(encoding="utf-8"))
    in_scale = float(meta["input_scale"])

    # layer meta by name
    lm = {l["name"]: l for l in meta["layers"]}

    cw1 = read_hex8_mem(PARAM_DIR / "conv1_w.mem").reshape(6, 5, 5, 1)
    cb1 = read_hex32_mem(PARAM_DIR / "conv1_b.mem").reshape(6)
    cw2 = read_hex8_mem(PARAM_DIR / "conv2_w.mem").reshape(16, 5, 5, 6)
    cb2 = read_hex32_mem(PARAM_DIR / "conv2_b.mem").reshape(16)
    fw1 = read_hex8_mem(PARAM_DIR / "fc1_w.mem").reshape(120, 400)
    fb1 = read_hex32_mem(PARAM_DIR / "fc1_b.mem").reshape(120)
    fw2 = read_hex8_mem(PARAM_DIR / "fc2_w.mem").reshape(84, 120)
    fb2 = read_hex32_mem(PARAM_DIR / "fc2_b.mem").reshape(84)
    ow = read_hex8_mem(PARAM_DIR / "out_w.mem").reshape(10, 84)
    ob = read_hex32_mem(PARAM_DIR / "out_b.mem").reshape(10)

    s1 = int(lm["conv1"]["shift"])
    s2 = int(lm["conv2"]["shift"])
    s3 = int(lm["fc1"]["shift"])
    s4 = int(lm["fc2"]["shift"])

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = (x_test.astype(np.float32) / 255.0)  # (N,28,28)

    n = args.num_samples
    st = args.start_index
    en = st + n
    if st < 0 or en > len(x_test):
        raise ValueError("invalid sample range")

    input_lines = []
    labels = []
    score_lines = []
    debug = []
    correct = 0

    for i in range(st, en):
        x_q = np.round(x_test[i] / in_scale).astype(np.int32)
        x_q = np.clip(x_q, -128, 127).astype(np.int8)  # (28,28)
        x0 = x_q[..., None]  # (28,28,1)

        c1 = conv2d_valid_nhwc(x0, cw1, cb1)
        a1 = relu_shift_sat(c1, s1)
        p1 = avg_pool_2x2(a1.astype(np.int32)).astype(np.int8)

        c2 = conv2d_valid_nhwc(p1, cw2, cb2)
        a2 = relu_shift_sat(c2, s2)
        p2 = avg_pool_2x2(a2.astype(np.int32)).astype(np.int8)

        flat = p2.reshape(-1)
        f1 = relu_shift_sat(dense(flat, fw1, fb1), s3)
        f2 = relu_shift_sat(dense(f1, fw2, fb2), s4)
        scores = dense(f2, ow, ob)
        pred = int(np.argmax(scores))
        true_label = int(y_test[i])
        if pred == true_label:
            correct += 1

        input_lines.extend(to_hex8(int(v)) for v in x_q.flatten())
        labels.append(str(pred))
        score_lines.append(" ".join(to_hex32(int(v)) for v in scores.flatten()))

        row = {
            "sample_index": i,
            "true_label": true_label,
            "pred_label_fixedpoint": pred,
            "scores": [int(v) for v in scores.flatten()],
        }
        if args.dump_intermediate:
            row["debug_shapes"] = {
                "conv1": list(c1.shape), "pool1": list(p1.shape),
                "conv2": list(c2.shape), "pool2": list(p2.shape),
            }
            row["pool2_first16"] = [int(v) for v in p2.flatten()[:16]]
        debug.append(row)

    write_mem(DATA_DIR / "input.mem", input_lines)
    write_mem(DATA_DIR / "expected_label.mem", labels)
    write_mem(DATA_DIR / "expected_score.mem", score_lines)

    out_meta = {
        "mode": "fixedpoint_from_keras_cnn",
        "num_samples": n,
        "start_index": st,
        "input_scale": in_scale,
        "shifts": {"conv1": s1, "conv2": s2, "fc1": s3, "fc2": s4},
        "accuracy_vs_true_labels": correct / n,
        "samples": debug,
    }
    (DATA_DIR / "golden_meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")

    print(f"saved fixedpoint CNN golden for {n} samples")
    print(f"slice accuracy: {correct}/{n} = {correct/n:.4f}")


if __name__ == "__main__":
    main()

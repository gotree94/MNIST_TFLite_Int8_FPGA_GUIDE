"""
P2 ?? CNN/LeNet-5 - fixed-point golden generator (Python reference)

?? P2 RTL? ?? ????, RTL ?? ? ?? ???? ?? ? ???
Python?? ?? ?? ?? golden(input/expected/scores)? ???.

??(??? ?? ??):
- input: float[0,1] -> int8 (scale=1/127, zp=0)
- conv/fc hidden: acc(int32)=bias + sum(x*w), ReLU, >>shift, saturate int8
- average pool: ??(?? ???) ? int8 ?? (scale ?? ??)
- output: argmax(int32 score)

??:
- fixedpoint_meta.json? layer shape? ??? ????? reshape ??.
- ??? 28x28?? conv1? 32x32 ??(?: 1x5x5x6, out 28x28)?? export? ??
  ???? 28x28? ?? zero-pad ?? golden? ????.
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
                patch = x[iy0:iy0 + kh, ix0:ix0 + kw, :]
                acc += int(np.sum(patch.astype(np.int32) * w[oc].astype(np.int32)))
                out[oy, ox, oc] = acc
    return out


def avg_pool_2x2(x: np.ndarray) -> np.ndarray:
    h, w, c = x.shape
    oh, ow = h // 2, w // 2
    out = np.zeros((oh, ow, c), dtype=np.int32)
    for oy in range(oh):
        for ox in range(ow):
            patch = x[oy * 2:oy * 2 + 2, ox * 2:ox * 2 + 2, :].astype(np.int32)
            out[oy, ox, :] = (np.sum(patch, axis=(0, 1)) // 4).astype(np.int32)
    return out


def dense(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    # x: (N,), w:(out,in)
    return b.astype(np.int32) + (w.astype(np.int32) @ x.astype(np.int32))


def infer_cnn(x0: np.ndarray, p, shifts):
    c1 = conv2d_valid_nhwc(x0, p["cw1"], p["cb1"])
    a1 = relu_shift_sat(c1, shifts["conv1"])
    p1 = avg_pool_2x2(a1.astype(np.int32)).astype(np.int8)

    c2 = conv2d_valid_nhwc(p1, p["cw2"], p["cb2"])
    a2 = relu_shift_sat(c2, shifts["conv2"])
    p2 = avg_pool_2x2(a2.astype(np.int32)).astype(np.int8)

    flat = p2.reshape(-1)
    if flat.shape[0] != p["fw1"].shape[1]:
        raise ValueError(
            f"FC input size mismatch: got {flat.shape[0]} from conv/pool, but fc1 expects {p['fw1'].shape[1]}. "
            f"Check export/layout/input size."
        )

    f1 = relu_shift_sat(dense(flat, p["fw1"], p["fb1"]), shifts["fc1"])
    f2 = relu_shift_sat(dense(f1, p["fw2"], p["fb2"]), shifts["fc2"])
    scores = dense(f2, p["ow"], p["ob"])
    pred = int(np.argmax(scores))
    dbg = {
        "conv1": list(c1.shape), "pool1": list(p1.shape),
        "conv2": list(c2.shape), "pool2": list(p2.shape),
        "fc_in": int(flat.shape[0]),
    }
    return pred, scores, dbg


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--dump-intermediate", action="store_true", help="conv/pool ?? ??? json? ??")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    meta = json.loads((DATA_DIR / "fixedpoint_meta.json").read_text(encoding="utf-8"))
    in_scale = float(meta.get("input_scale", 1.0 / 127.0))

    # layer meta by name
    lm = {l["name"]: l for l in meta["layers"]}

    cw1_shape = tuple(lm["conv1"]["w_shape"])  # (kh,kw,in_c,out_c)
    cw2_shape = tuple(lm["conv2"]["w_shape"])
    fw1_shape = tuple(lm["fc1"]["w_shape"])   # (in,out)
    fw2_shape = tuple(lm["fc2"]["w_shape"])
    ow_shape = tuple(lm["output"]["w_shape"])

    cw1 = read_hex8_mem(PARAM_DIR / "conv1_w.mem").reshape(cw1_shape[3], cw1_shape[0], cw1_shape[1], cw1_shape[2])
    cb1 = read_hex32_mem(PARAM_DIR / "conv1_b.mem").reshape(cw1_shape[3])
    cw2 = read_hex8_mem(PARAM_DIR / "conv2_w.mem").reshape(cw2_shape[3], cw2_shape[0], cw2_shape[1], cw2_shape[2])
    cb2 = read_hex32_mem(PARAM_DIR / "conv2_b.mem").reshape(cw2_shape[3])

    fw1 = read_hex8_mem(PARAM_DIR / "fc1_w.mem").reshape(fw1_shape[1], fw1_shape[0])  # (out,in)
    fb1 = read_hex32_mem(PARAM_DIR / "fc1_b.mem").reshape(fw1_shape[1])
    fw2 = read_hex8_mem(PARAM_DIR / "fc2_w.mem").reshape(fw2_shape[1], fw2_shape[0])
    fb2 = read_hex32_mem(PARAM_DIR / "fc2_b.mem").reshape(fw2_shape[1])
    ow = read_hex8_mem(PARAM_DIR / "out_w.mem").reshape(ow_shape[1], ow_shape[0])
    ob = read_hex32_mem(PARAM_DIR / "out_b.mem").reshape(ow_shape[1])

    shifts = {
        "conv1": int(lm["conv1"]["shift"]),
        "conv2": int(lm["conv2"]["shift"]),
        "fc1": int(lm["fc1"]["shift"]),
        "fc2": int(lm["fc2"]["shift"]),
    }

    params = {"cw1": cw1, "cb1": cb1, "cw2": cw2, "cb2": cb2, "fw1": fw1, "fb1": fb1, "fw2": fw2, "fb2": fb2, "ow": ow, "ob": ob}

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = (x_test.astype(np.float32) / 255.0)  # (N,28,28)

    n = args.num_samples
    st = args.start_index
    en = st + n
    if st < 0 or en > len(x_test):
        raise ValueError("invalid sample range")

    # Determine input size expected by exported conv/fc chain by probing with 28x28 and 32x32.
    input_hw = (28, 28)
    try:
        test_x = np.zeros((28, 28, 1), dtype=np.int8)
        _ = infer_cnn(test_x, params, shifts)
        input_hw = (28, 28)
    except Exception:
        test_x = np.zeros((32, 32, 1), dtype=np.int8)
        pred_probe_ok = True
        try:
            _ = infer_cnn(test_x, params, shifts)
        except Exception:
            pred_probe_ok = False
        if pred_probe_ok:
            input_hw = (32, 32)
        else:
            # Re-raise original shape problem with context
            _ = infer_cnn(np.zeros((28, 28, 1), dtype=np.int8), params, shifts)

    input_lines = []
    labels = []
    score_lines = []
    debug = []
    correct = 0

    for i in range(st, en):
        x_q = np.round(x_test[i] / in_scale).astype(np.int32)
        x_q = np.clip(x_q, -128, 127).astype(np.int8)  # (28,28)

        if input_hw == (28, 28):
            x0 = x_q[..., None]
        else:
            # zero-pad 28x28 -> 32x32 (common LeNet input)
            padded = np.zeros((32, 32), dtype=np.int8)
            padded[2:30, 2:30] = x_q
            x0 = padded[..., None]
            x_q = padded  # save padded input to match golden/input size actually used

        pred, scores, dbg = infer_cnn(x0, params, shifts)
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
            "input_hw_used": list(input_hw),
        }
        if args.dump_intermediate:
            row["debug_shapes"] = dbg
        debug.append(row)

    write_mem(DATA_DIR / "input.mem", input_lines)
    write_mem(DATA_DIR / "expected_label.mem", labels)
    write_mem(DATA_DIR / "expected_score.mem", score_lines)

    out_meta = {
        "mode": "fixedpoint_from_keras_cnn",
        "num_samples": n,
        "start_index": st,
        "input_scale": in_scale,
        "input_hw_used": list(input_hw),
        "shifts": shifts,
        "accuracy_vs_true_labels": correct / n,
        "samples": debug,
        "note": "If exported model expects 32x32 LeNet input, MNIST 28x28 is zero-padded to 32x32 for this golden.",
    }
    (DATA_DIR / "golden_meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")

    print(f"saved fixedpoint CNN golden for {n} samples")
    print(f"input_hw_used: {input_hw[0]}x{input_hw[1]}")
    print(f"slice accuracy: {correct}/{n} = {correct/n:.4f}")


if __name__ == "__main__":
    main()

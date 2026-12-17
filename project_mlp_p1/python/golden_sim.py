"""
P1 작은 MLP - Golden 테스트벡터 생성 (TFLite int8 interpreter 기준)
실행:
  python golden_sim.py --num-samples 10
  python golden_sim.py --num-samples 100

생성 파일:
- ../data/input.mem            : 샘플별 flatten 입력 (int8 hex, 2자리) 연속 저장
- ../data/expected_label.mem   : 샘플별 예측 라벨 (decimal)
- ../data/expected_score.mem   : 샘플별 output logits/int8 score (hex, 공백 구분)
- ../data/golden_meta.json     : 생성 정보

참고:
- 이 golden은 "TFLite int8 interpreter 출력" 기준입니다.
- RTL이 동일 결과를 내려면 양자화/정수 연산 규칙을 이 기준에 맞추거나,
  별도 fixed-point golden을 정의해 RTL과 Python을 함께 맞춰야 합니다.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TFLITE_PATH = DATA_DIR / "mlp_int8.tflite"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--num-samples", type=int, default=10)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--out-prefix", type=str, default="")
    return p.parse_args()


def quantize_input(x_float: np.ndarray, input_details: dict) -> np.ndarray:
    dtype = input_details["dtype"]
    scale, zp = input_details.get("quantization", (1.0, 0))
    if scale == 0:
        scale = 1.0

    if dtype == np.int8:
        x_q = np.round(x_float / scale + zp).astype(np.int32)
        x_q = np.clip(x_q, -128, 127).astype(np.int8)
        return x_q
    if dtype == np.uint8:
        x_q = np.round(x_float / scale + zp).astype(np.int32)
        x_q = np.clip(x_q, 0, 255).astype(np.uint8)
        return x_q
    return x_float.astype(dtype)


def to_hex2(v: int) -> str:
    return f"{(int(v) & 0xFF):02x}"


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def main() -> None:
    args = parse_args()
    if not TFLITE_PATH.exists():
        raise FileNotFoundError(f"TFLite 파일이 없습니다: {TFLITE_PATH} (quantize_export.py 먼저 실행)")

    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = (x_test.astype(np.float32) / 255.0)[..., None]

    n = args.num_samples
    s = args.start_index
    e = s + n
    if s < 0 or e > len(x_test):
        raise ValueError(f"샘플 범위 오류: start={s}, num={n}, test_size={len(x_test)}")

    interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    in_shape = [int(x) for x in in_det["shape"]]
    in_dtype = str(np.dtype(in_det["dtype"]))
    out_dtype = str(np.dtype(out_det["dtype"]))
    in_scale, in_zp = [float(x) for x in in_det.get("quantization", (1.0, 0))]
    out_scale, out_zp = [float(x) for x in out_det.get("quantization", (1.0, 0))]

    input_lines = []
    label_lines = []
    score_lines = []
    debug_rows = []

    correct_vs_true = 0
    for i in range(s, e):
        x = x_test[i : i + 1]
        x_q = quantize_input(x, in_det)

        interpreter.set_tensor(in_det["index"], x_q)
        interpreter.invoke()
        y_q = interpreter.get_tensor(out_det["index"])[0]
        pred = int(np.argmax(y_q))
        true_label = int(y_test[i])
        if pred == true_label:
            correct_vs_true += 1

        flat = x_q.flatten()
        for v in flat:
            input_lines.append(to_hex2(int(v)))

        label_lines.append(str(pred))

        if np.issubdtype(y_q.dtype, np.integer):
            score_lines.append(" ".join(to_hex2(int(v)) for v in y_q.flatten()))
        else:
            score_lines.append(" ".join(str(float(v)) for v in y_q.flatten()))

        debug_rows.append({
            "sample_index": int(i),
            "true_label": true_label,
            "pred_label_tflite_int8": pred,
            "output_raw": [int(v) for v in y_q.flatten()],
        })

    prefix = (args.out_prefix + "_") if args.out_prefix else ""
    (DATA_DIR / f"{prefix}input.mem").write_text("\n".join(input_lines) + "\n", encoding="utf-8")
    (DATA_DIR / f"{prefix}expected_label.mem").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    (DATA_DIR / f"{prefix}expected_score.mem").write_text("\n".join(score_lines) + "\n", encoding="utf-8")

    meta = {
        "tflite_path": str(TFLITE_PATH),
        "num_samples": n,
        "start_index": s,
        "input_shape": in_shape,
        "input_dtype": in_dtype,
        "output_dtype": out_dtype,
        "input_quantization": {"scale": in_scale, "zero_point": int(in_zp)},
        "output_quantization": {"scale": out_scale, "zero_point": int(out_zp)},
        "tflite_int8_accuracy_on_this_slice_vs_true_labels": correct_vs_true / n,
        "files": {
            "input_mem": str(DATA_DIR / f"{prefix}input.mem"),
            "expected_label_mem": str(DATA_DIR / f"{prefix}expected_label.mem"),
            "expected_score_mem": str(DATA_DIR / f"{prefix}expected_score.mem"),
        },
        "samples": debug_rows,
    }
    (DATA_DIR / f"{prefix}golden_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False, default=_json_default),
        encoding="utf-8",
    )

    print(f"saved: {DATA_DIR / f'{prefix}input.mem'}")
    print(f"saved: {DATA_DIR / f'{prefix}expected_label.mem'}")
    print(f"saved: {DATA_DIR / f'{prefix}expected_score.mem'}")
    print(f"saved: {DATA_DIR / f'{prefix}golden_meta.json'}")
    print(f"slice acc (vs true labels): {correct_vs_true}/{n} = {correct_vs_true/n:.4f}")


if __name__ == "__main__":
    main()

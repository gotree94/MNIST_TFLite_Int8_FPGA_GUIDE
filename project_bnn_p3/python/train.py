"""
P3 BNN - MNIST training with true binary input and STE activations.

Run: python train.py --epochs 40

Design:
- Input pixels are thresholded to {-1,+1} before FC1 (not all +1).
- BinaryDense binarizes weights with sign() and uses straight-through gradient.
- Hidden activations are hard sign() with straight-through gradient.
- Weights are saved as bnn_weights.npz; export_bnn.py reads this file and
  does not need to deserialize custom Keras layers.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
from tensorflow import keras


SEED = 42
INPUT_DIM = 784
NUM_CLASSES = 10
INPUT_THRESHOLD = 0.5


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def _deserialize_dtype_config(config: dict) -> dict:
    """Make Keras 3 dtype dict configs safe for custom-layer from_config()."""
    config = dict(config)
    dtype = config.get("dtype")
    if isinstance(dtype, dict):
        try:
            from keras import dtype_policies

            config["dtype"] = dtype_policies.deserialize(dtype)
        except Exception:
            from keras.saving import deserialize_keras_object

            config["dtype"] = deserialize_keras_object(dtype)
    return config


class BinarizeInput(keras.layers.Layer):
    """Forward: x >= threshold -> +1 else -1. Backward: identity (STE)."""

    def __init__(self, threshold: float = INPUT_THRESHOLD, name: str | None = None, **kwargs):
        super().__init__(name=name, **kwargs)
        self.threshold = float(threshold)

    def call(self, inputs):
        ones = tf.ones_like(inputs)
        bits = tf.where(inputs >= self.threshold, ones, -ones)
        return inputs + tf.stop_gradient(bits - inputs)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"threshold": self.threshold})
        return cfg

    @classmethod
    def from_config(cls, config):
        return cls(**_deserialize_dtype_config(config))


class BinarySign(keras.layers.Layer):
    """Forward: x >= 0 -> +1 else -1. Backward: identity (STE)."""

    def __init__(self, name: str | None = None, **kwargs):
        super().__init__(name=name, **kwargs)

    def call(self, inputs):
        ones = tf.ones_like(inputs)
        bits = tf.where(inputs >= 0.0, ones, -ones)
        return inputs + tf.stop_gradient(bits - inputs)

    @classmethod
    def from_config(cls, config):
        return cls(**_deserialize_dtype_config(config))


class BinaryDense(keras.layers.Layer):
    """Dense layer with sign-binarized weights and STE gradient."""

    def __init__(
        self,
        units: int,
        use_bias: bool = True,
        name: str | None = None,
        **kwargs,
    ):
        super().__init__(name=name, **kwargs)
        self.units = int(units)
        self.use_bias = bool(use_bias)

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.kernel = self.add_weight(
            name="kernel",
            shape=(in_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        if self.use_bias:
            self.bias = self.add_weight(
                name="bias",
                shape=(self.units,),
                initializer="zeros",
                trainable=True,
            )
        else:
            self.bias = None
        super().build(input_shape)

    @staticmethod
    def _binarize_ste(x):
        ones = tf.ones_like(x)
        bits = tf.where(x >= 0.0, ones, -ones)
        return x + tf.stop_gradient(bits - x)

    def call(self, inputs):
        x = self._binarize_ste(inputs)
        w = self._binarize_ste(self.kernel)
        y = tf.matmul(x, w)
        if self.bias is not None:
            y = y + self.bias
        return y

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units, "use_bias": self.use_bias})
        return cfg

    @classmethod
    def from_config(cls, config):
        return cls(**_deserialize_dtype_config(config))


def load_mnist_flat():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0).reshape(-1, INPUT_DIM)
    x_test = (x_test.astype(np.float32) / 255.0).reshape(-1, INPUT_DIM)
    return (x_train, y_train), (x_test, y_test)


def build_model(threshold: float = INPUT_THRESHOLD) -> keras.Model:
    inp = keras.Input(shape=(INPUT_DIM,), name="input_bits_float")
    x = BinarizeInput(threshold=threshold, name="input_bin")(inp)
    x = BinaryDense(128, use_bias=True, name="fc1")(x)
    x = BinarySign(name="sign1")(x)
    x = BinaryDense(64, use_bias=True, name="fc2")(x)
    x = BinarySign(name="sign2")(x)
    logits = BinaryDense(NUM_CLASSES, use_bias=True, name="fc3")(x)
    model = keras.Model(inp, logits, name="bnn_mlp_small")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--threshold", type=float, default=INPUT_THRESHOLD)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed()

    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist_flat()
    print(f"train: {x_train.shape}, test: {x_test.shape}")

    model = build_model(threshold=args.threshold)
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[bnn-train] test_loss={test_loss:.6f} test_acc={test_acc:.6f}")

    weights_path = data_dir / "bnn_weights.npz"
    np.savez(
        weights_path,
        fc1_kernel=model.get_layer("fc1").get_weights()[0],
        fc1_bias=model.get_layer("fc1").get_weights()[1],
        fc2_kernel=model.get_layer("fc2").get_weights()[0],
        fc2_bias=model.get_layer("fc2").get_weights()[1],
        fc3_kernel=model.get_layer("fc3").get_weights()[0],
        fc3_bias=model.get_layer("fc3").get_weights()[1],
    )
    print(f"saved weights: {weights_path}")

    model_path = data_dir / "bnn_train.keras"
    try:
        model.save(model_path)
        print(f"saved model: {model_path}")
    except Exception as exc:
        print(f"[warn] Keras model save skipped: {exc}")

    meta = {
        "seed": SEED,
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "input_threshold": float(args.threshold),
        "architecture": [
            "BinarizeInput",
            "BinaryDense(128)",
            "BinarySign",
            "BinaryDense(64)",
            "BinarySign",
            "BinaryDense(10)",
        ],
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "epochs_ran": len(history.history.get("loss", [])),
        "note": "No BN. Export uses rounded integer biases and hard sign inference.",
    }
    meta_path = data_dir / "train_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved meta: {meta_path}")


if __name__ == "__main__":
    main()

"""
P3 BNN - MNIST training (binary-style) + float baseline save.
Run: python train.py

Implementation:
- Input: 28x28 -> 784, scaled to 0..1
- Training: sign(STE) based BinaryDense layers
- Output: 10 logits with sparse categorical crossentropy
- Save: trained Keras model + metadata

Note:
- Educational single BNN implementation using STE.
- Not identical to high-performance BNN frameworks.
"""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras


SEED = 42
INPUT_DIM = 784
NUM_CLASSES = 10


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


class BinaryDense(keras.layers.Layer):
    def __init__(self, units: int, use_bias: bool = True, name: str | None = None):
        super().__init__(name=name)
        self.units = units
        self.use_bias = use_bias

    def build(self, input_shape):
        in_dim = int(input_shape[-1])
        self.w = self.add_weight(
            name="kernel",
            shape=(in_dim, self.units),
            initializer="glorot_uniform",
            trainable=True,
        )
        if self.use_bias:
            self.b = self.add_weight(
                name="bias",
                shape=(self.units,),
                initializer="zeros",
                trainable=True,
            )
        else:
            self.b = None
        super().build(input_shape)

    @staticmethod
    def _binarize_ste(x):
        # forward: sign(x), backward: identity (STE)
        sign = tf.sign(x)
        sign = tf.where(tf.equal(sign, 0.0), tf.ones_like(sign), sign)
        return x + tf.stop_gradient(sign - x)

    def call(self, inputs):
        x = self._binarize_ste(inputs)
        w = self._binarize_ste(self.w)
        y = tf.matmul(x, w)
        if self.b is not None:
            y = y + self.b
        return y

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units, "use_bias": self.use_bias})
        return cfg


def load_mnist_flat():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0).reshape(-1, INPUT_DIM)
    x_test = (x_test.astype(np.float32) / 255.0).reshape(-1, INPUT_DIM)
    return (x_train, y_train), (x_test, y_test)


def build_model() -> keras.Model:
    inp = keras.Input(shape=(INPUT_DIM,), name="input_bits_float")
    x = BinaryDense(128, use_bias=True, name="fc1")(inp)
    x = keras.layers.BatchNormalization(name="bn1")(x)
    x = keras.layers.Activation("tanh", name="act1")(x)  # smooth approx for training
    x = BinaryDense(64, use_bias=True, name="fc2")(x)
    x = keras.layers.BatchNormalization(name="bn2")(x)
    x = keras.layers.Activation("tanh", name="act2")(x)
    logits = BinaryDense(NUM_CLASSES, use_bias=True, name="fc3")(x)
    model = keras.Model(inp, logits, name="bnn_mlp_small")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    set_seed()
    root = Path(__file__).resolve().parents[1]
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist_flat()
    print(f"train: {x_train.shape}, test: {x_test.shape}")

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    ]
    history = model.fit(
        x_train, y_train,
        validation_split=0.1,
        epochs=15,
        batch_size=256,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[baseline-bnn-train] test_loss={test_loss:.6f} test_acc={test_acc:.6f}")

    model_path = data_dir / "bnn_train.keras"
    model.save(model_path)
    print(f"saved model: {model_path}")

    meta = {
        "seed": SEED,
        "input_dim": INPUT_DIM,
        "num_classes": NUM_CLASSES,
        "architecture": ["BinaryDense(128)", "BN+tanh", "BinaryDense(64)", "BN+tanh", "BinaryDense(10)"],
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "epochs_ran": len(history.history.get("loss", [])),
        "note": "Training uses STE+tanh; export uses hard sign/binary inference rules.",
    }
    (data_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved meta: {data_dir / 'train_meta.json'}")


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()

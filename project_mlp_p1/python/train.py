"""
P1 ?? MLP - MNIST ?? (float32 baseline)
??: python train.py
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
INPUT_SHAPE = (28, 28, 1)
NUM_CLASSES = 10
# P1? ?? ?? (??? 128/64? ??)
HIDDEN_UNITS = [64, 32]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_mnist():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = (x_train.astype(np.float32) / 255.0)[..., None]
    x_test = (x_test.astype(np.float32) / 255.0)[..., None]
    return (x_train, y_train), (x_test, y_test)


def build_model() -> keras.Model:
    model = keras.Sequential([
        keras.layers.Input(shape=INPUT_SHAPE, name="input"),
        keras.layers.Flatten(name="flatten"),
        keras.layers.Dense(HIDDEN_UNITS[0], activation="relu", name="dense1"),
        keras.layers.Dense(HIDDEN_UNITS[1], activation="relu", name="dense2"),
        keras.layers.Dense(NUM_CLASSES, activation="softmax", name="output"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    set_seed()
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    (x_train, y_train), (x_test, y_test) = load_mnist()
    print(f"train: {x_train.shape}, test: {x_test.shape}")

    model = build_model()
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True
        )
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=15,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[baseline] test_loss={test_loss:.6f} test_acc={test_acc:.6f}")

    model_path = out_dir / "mlp_fp32.keras"
    model.save(model_path)
    print(f"saved model: {model_path}")

    meta = {
        "seed": SEED,
        "input_shape": list(INPUT_SHAPE),
        "hidden_units": HIDDEN_UNITS,
        "num_classes": NUM_CLASSES,
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "epochs_ran": len(history.history.get("loss", [])),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved meta: {out_dir / 'train_meta.json'}")


if __name__ == "__main__":
    # GPU ??? ?? ??(?? ??)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()

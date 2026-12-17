"""
P2 작은 CNN/LeNet-5 - MNIST 학습 (float32 baseline)
실행: python train.py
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
    """LeNet-5 스타일(소형 CNN). padding='valid' 기준."""
    model = keras.Sequential([
        keras.layers.Input(shape=INPUT_SHAPE, name="input"),
        keras.layers.Conv2D(6, (5, 5), activation="relu", padding="valid", name="conv1"),
        keras.layers.AveragePooling2D((2, 2), name="pool1"),
        keras.layers.Conv2D(16, (5, 5), activation="relu", padding="valid", name="conv2"),
        keras.layers.AveragePooling2D((2, 2), name="pool2"),
        keras.layers.Flatten(name="flatten"),
        keras.layers.Dense(120, activation="relu", name="fc1"),
        keras.layers.Dense(84, activation="relu", name="fc2"),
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
        epochs=10,
        batch_size=128,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"[baseline] test_loss={test_loss:.6f} test_acc={test_acc:.6f}")

    model_path = out_dir / "cnn_fp32.keras"
    model.save(model_path)
    print(f"saved model: {model_path}")

    meta = {
        "seed": SEED,
        "input_shape": list(INPUT_SHAPE),
        "num_classes": NUM_CLASSES,
        "architecture": "lenet5_small_valid",
        "test_loss": float(test_loss),
        "test_acc": float(test_acc),
        "epochs_ran": len(history.history.get("loss", [])),
    }
    (out_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"saved meta: {out_dir / 'train_meta.json'}")


if __name__ == "__main__":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    main()

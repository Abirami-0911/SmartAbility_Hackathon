"""
Multi-Task Transfer Learning for Audiogram Interpretation
============================================================
From a single audiogram image, predicts:
    1. Hearing loss TYPE      -> classification head (4 classes)
    2. The 24 raw dB thresholds (AC/BC x L/R x 6 freqs) -> regression head

Degree of hearing loss and disability % are NOT predicted directly -
they are calculated afterward from the regressed thresholds using
clinical_calculations.py (see predict_and_report.py).

Usage:
    python train_transfer_learning.py --data_dir dataset --epochs_head 15 --epochs_finetune 15
"""

import os
import json
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input

IMG_SIZE = (224, 224)
CLASS_NAMES = ["conductive", "mixed", "normal", "sensorineural"]  # alphabetical, matches folder order
NUM_CLASSES = len(CLASS_NAMES)
N_THRESHOLDS = 24  # ac_r(6) + bc_r(6) + ac_l(6) + bc_l(6)


# ---------------------------------------------------------------------------
# Data loading: pairs each image with its class label AND its 24 regression
# targets, read from the sibling .json file written by the dataset generator.
# ---------------------------------------------------------------------------

def _load_sample_paths(data_dir, subset):
    samples = []
    for cls in CLASS_NAMES:
        folder = os.path.join(data_dir, subset, cls)
        for fname in sorted(os.listdir(folder)):
            if fname.endswith(".png"):
                img_path = os.path.join(folder, fname)
                json_path = os.path.join(folder, fname.replace(".png", ".json"))
                samples.append((img_path, json_path, cls))
    return samples


def _targets_from_json(json_path):
    with open(json_path, "r") as f:
        d = json.load(f)
    vec = d["ac_r"] + d["bc_r"] + d["ac_l"] + d["bc_l"]  # length 24, dB HL
    return np.array(vec, dtype=np.float32)


def _make_generator(data_dir, subset):
    samples = _load_sample_paths(data_dir, subset)

    def gen():
        for img_path, json_path, cls in samples:
            img = tf.keras.utils.load_img(img_path, target_size=IMG_SIZE)
            img = tf.keras.utils.img_to_array(img)
            label_idx = CLASS_NAMES.index(cls)
            one_hot = tf.one_hot(label_idx, NUM_CLASSES).numpy()
            targets = _targets_from_json(json_path)
            yield img, {"type_output": one_hot, "threshold_output": targets}

    output_signature = (
        tf.TensorSpec(shape=(*IMG_SIZE, 3), dtype=tf.float32),
        {
            "type_output": tf.TensorSpec(shape=(NUM_CLASSES,), dtype=tf.float32),
            "threshold_output": tf.TensorSpec(shape=(N_THRESHOLDS,), dtype=tf.float32),
        },
    )
    return tf.data.Dataset.from_generator(gen, output_signature=output_signature), len(samples)


def build_datasets(data_dir, batch_size=32):
    # Normalize regression targets to roughly [-1, 1] range for stable training
    # (dB thresholds run -10 to 120, so we scale by (x-55)/65)
    def scale_targets(img, targets):
        img = preprocess_input(img)
        scaled = (targets["threshold_output"] - 55.0) / 65.0
        return img, {"type_output": targets["type_output"], "threshold_output": scaled}

    train_ds, n_train = _make_generator(data_dir, "train")
    val_ds, n_val = _make_generator(data_dir, "val")
    test_ds, n_test = _make_generator(data_dir, "test")

    train_ds = train_ds.map(scale_targets, num_parallel_calls=tf.data.AUTOTUNE).shuffle(200).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.map(scale_targets, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)
    test_ds = test_ds.map(scale_targets, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    print(f"Samples -> train: {n_train}, val: {n_val}, test: {n_test}")
    return train_ds, val_ds, test_ds


# ---------------------------------------------------------------------------
# Model: shared EfficientNetB0 backbone, two heads
# ---------------------------------------------------------------------------

def build_model():
    base = EfficientNetB0(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3))
    base.trainable = False  # phase 1: frozen

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = base(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    shared = layers.Dense(256, activation="relu")(x)

    # Classification head
    c = layers.Dense(64, activation="relu")(shared)
    type_output = layers.Dense(NUM_CLASSES, activation="softmax", name="type_output")(c)

    # Regression head (predicts scaled thresholds; unscale at inference time)
    r = layers.Dense(128, activation="relu")(shared)
    r = layers.Dropout(0.2)(r)
    threshold_output = layers.Dense(N_THRESHOLDS, activation="linear", name="threshold_output")(r)

    model = models.Model(inputs, [type_output, threshold_output])
    return model, base


def main(args):
    train_ds, val_ds, test_ds = build_datasets(args.data_dir, args.batch_size)
    model, base = build_model()

    losses = {
        "type_output": "categorical_crossentropy",
        "threshold_output": "mse",
    }
    loss_weights = {"type_output": 1.0, "threshold_output": 0.5}
    metrics = {"type_output": "accuracy", "threshold_output": "mae"}

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=6, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint("best_model.keras", save_best_only=True),
    ]

    # --- Phase 1: train heads only ---
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=losses, loss_weights=loss_weights, metrics=metrics)
    print("\n=== Phase 1: training heads (backbone frozen) ===")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_head, callbacks=callbacks)

    # --- Phase 2: fine-tune top of backbone ---
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False

    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss=losses, loss_weights=loss_weights, metrics=metrics)
    print("\n=== Phase 2: fine-tuning ===")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs_finetune, callbacks=callbacks)

    print("\n=== Test evaluation ===")
    results = model.evaluate(test_ds)
    print(dict(zip(model.metrics_names, results)))

    model.save("audiogram_multitask_model.keras")
    print("Saved model to audiogram_multitask_model.keras")
    print("NOTE: threshold_output predictions are scaled; unscale with (pred * 65.0) + 55.0 to get dB HL.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="dataset")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs_head", type=int, default=15)
    parser.add_argument("--epochs_finetune", type=int, default=15)
    args = parser.parse_args()
    main(args)
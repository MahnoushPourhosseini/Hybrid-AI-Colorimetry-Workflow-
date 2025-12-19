# 01_train_SCNN_L2_Lab.py
# Shallow CNN for Lab colorization (SCNN-L2-Lab)

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Input
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import ModelCheckpoint

# Enable GPU memory growth
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

IMAGE_SIZE = 256


def build_colorization_model():
    inputs = Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 1))

    x = Conv2D(64, (3, 3), activation="relu", padding="same")(inputs)
    x = Conv2D(128, (3, 3), activation="relu", padding="same")(x)

    x = Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = Conv2D(64, (3, 3), activation="relu", padding="same")(x)

    outputs = Conv2D(2, (3, 3), activation="tanh", padding="same")(x)

    return Model(inputs, outputs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True, help="Directory containing X_train.npy and Y_train.npy")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for model checkpoints")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=2)
    args = ap.parse_args()

    data_dir = args.data_dir
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    X_train_path = os.path.join(data_dir, "X_train.npy")
    Y_train_path = os.path.join(data_dir, "Y_train.npy")

    if not os.path.exists(X_train_path) or not os.path.exists(Y_train_path):
        raise FileNotFoundError("Training data not found. Expected X_train.npy and Y_train.npy.")

    X_train = np.load(X_train_path)
    Y_train = np.load(Y_train_path)

    model = build_colorization_model()
    model.compile(optimizer="adam", loss="mse")

    checkpoint_cb = ModelCheckpoint(
        filepath=os.path.join(out_dir, "scnn_l2_lab_best.h5"),
        monitor="loss",
        save_best_only=True,
        save_weights_only=False,
    )

    model.fit(
        X_train,
        Y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[checkpoint_cb],
        shuffle=True,
    )

    model.save(os.path.join(out_dir, "scnn_l2_lab_final.h5"))


if __name__ == "__main__":
    main()

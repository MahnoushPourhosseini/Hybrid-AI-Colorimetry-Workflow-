# 02_train_UNet_PMSE_Lab.py
# Lightweight U-Net with combined MSE + feature-space (VGG-based) regularization
# NOTE: Feature loss operates on a Lab-derived pseudo-RGB representation,
# consistent with the experiments reported in the paper.

import os
import argparse
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, UpSampling2D, Input, Concatenate, MaxPooling2D
from tensorflow.keras.models import Model
from tensorflow.keras.applications import VGG19
from tensorflow.keras.callbacks import ModelCheckpoint

# Enable GPU memory growth
gpus = tf.config.experimental.list_physical_devices("GPU")
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

IMAGE_SIZE = 256


# --- U-Net Architecture ---
def build_unet(input_shape):
    inputs = Input(shape=input_shape)

    # Encoder
    c1 = Conv2D(64, (3, 3), activation="relu", padding="same")(inputs)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(128, (3, 3), activation="relu", padding="same")(p1)
    p2 = MaxPooling2D((2, 2))(c2)

    c3 = Conv2D(256, (3, 3), activation="relu", padding="same")(p2)
    p3 = MaxPooling2D((2, 2))(c3)

    # Bottleneck
    b = Conv2D(512, (3, 3), activation="relu", padding="same")(p3)

    # Decoder
    u3 = UpSampling2D((2, 2))(b)
    concat3 = Concatenate()([u3, c3])
    c4 = Conv2D(256, (3, 3), activation="relu", padding="same")(concat3)

    u2 = UpSampling2D((2, 2))(c4)
    concat2 = Concatenate()([u2, c2])
    c5 = Conv2D(128, (3, 3), activation="relu", padding="same")(concat2)

    u1 = UpSampling2D((2, 2))(c5)
    concat1 = Concatenate()([u1, c1])
    c6 = Conv2D(64, (3, 3), activation="relu", padding="same")(concat1)

    outputs = Conv2D(2, (3, 3), activation="tanh", padding="same")(c6)
    return Model(inputs, outputs)


# --- Feature-space + MSE Loss ---
def perceptual_mse_loss(vgg_model):
    def loss(y_true, y_pred):
        # Construct pseudo-RGB tensors from Lab (fixed mid-gray L + ab)
        dummy_l = tf.ones_like(y_true[..., :1]) * 0.5
        true_rgb = tf.concat([dummy_l, y_true], axis=-1)
        pred_rgb = tf.concat([dummy_l, y_pred], axis=-1)

        # Resize for VGG
        true_rgb = tf.image.resize(true_rgb, (IMAGE_SIZE, IMAGE_SIZE))
        pred_rgb = tf.image.resize(pred_rgb, (IMAGE_SIZE, IMAGE_SIZE))

        f_true = vgg_model(true_rgb)
        f_pred = vgg_model(pred_rgb)

        p_loss = tf.reduce_mean(tf.square(f_true - f_pred))
        mse_loss = tf.reduce_mean(tf.square(y_true - y_pred))

        return mse_loss + 0.1 * p_loss

    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True, help="Directory containing X_train.npy and Y_train.npy")
    ap.add_argument("--out_dir", type=str, required=True, help="Output directory for models")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    X_train = np.load(os.path.join(args.data_dir, "X_train.npy"))
    Y_train = np.load(os.path.join(args.data_dir, "Y_train.npy"))

    # VGG feature extractor (fixed)
    vgg = VGG19(include_top=False, weights="imagenet", input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    vgg.trainable = False
    vgg_feat = Model(inputs=vgg.input, outputs=vgg.get_layer("block3_conv3").output)

    model = build_unet((IMAGE_SIZE, IMAGE_SIZE, 1))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(args.lr),
        loss=perceptual_mse_loss(vgg_feat),
    )

    ckpt = ModelCheckpoint(
        filepath=os.path.join(args.out_dir, "unet_pmse_lab_best.h5"),
        monitor="loss",
        save_best_only=True,
        save_weights_only=False,
    )

    model.fit(
        X_train,
        Y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[ckpt],
        shuffle=True,
    )

    model.save(os.path.join(args.out_dir, "unet_pmse_lab_final.h5"))


if __name__ == "__main__":
    main()

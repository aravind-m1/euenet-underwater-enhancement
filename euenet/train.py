"""Train EUENET on the UIEB dataset."""

import argparse
import os

import tensorflow as tf
from tensorflow.keras import mixed_precision
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import AdamW

from euenet.data import make_dataset
from euenet.model import build_model, ssim_l1_loss

tf.config.optimizer.set_jit(False)
mixed_precision.set_global_policy("float32")


def main():
    parser = argparse.ArgumentParser(description="Train EUENET on UIEB")
    parser.add_argument("--data-dir", required=True, help="Root folder containing trainA/trainB/valA/valB")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory for saved weights")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    args = parser.parse_args()

    train_a = os.path.join(args.data_dir, "trainA")
    train_b = os.path.join(args.data_dir, "trainB")
    val_a = os.path.join(args.data_dir, "valA")
    val_b = os.path.join(args.data_dir, "valB")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    train_ds = make_dataset(train_a, train_b, batch_size=args.batch_size, training=True)
    val_ds = make_dataset(val_a, val_b, batch_size=args.batch_size, training=False)

    model = build_model()
    model.compile(optimizer=AdamW(learning_rate=args.lr, weight_decay=args.weight_decay),
                  loss=ssim_l1_loss, metrics=["mae"])
    model.summary()

    ckpt_path = os.path.join(args.checkpoint_dir, "unet_best.keras")
    callbacks = [
        ModelCheckpoint(ckpt_path, monitor="val_loss", save_best_only=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True, verbose=1),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)
    print(f"Best weights saved to {ckpt_path}")


if __name__ == "__main__":
    main()

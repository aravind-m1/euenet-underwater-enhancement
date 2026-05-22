"""Run inference and compute validation metrics."""

import argparse
import os

import numpy as np
import tensorflow as tf
from tqdm import tqdm

from euenet.model import build_model

AUTOTUNE = tf.data.AUTOTUNE


def main():
    parser = argparse.ArgumentParser(description="Evaluate EUENET on UIEB validation set")
    parser.add_argument("--data-dir", required=True, help="Root folder containing valA/valB")
    parser.add_argument("--checkpoint", default="checkpoints/unet_best.keras", help="Path to .keras weights")
    parser.add_argument("--output-dir", default="results", help="Directory for enhanced images and metrics")
    args = parser.parse_args()

    val_a = os.path.join(args.data_dir, "valA")
    val_b = os.path.join(args.data_dir, "valB")
    enhanced_dir = os.path.join(args.output_dir, "enhanced_results")
    os.makedirs(enhanced_dir, exist_ok=True)

    model = build_model()
    model.load_weights(args.checkpoint)

    psnr_list, ssim_list, mse_list, mae_list = [], [], [], []
    metrics_table = [f"{'Image':<25} {'PSNR':>8} {'SSIM':>8} {'MSE':>12} {'MAE':>12}"]

    for fname in tqdm(sorted(os.listdir(val_a)), desc="Evaluating"):
        inp_path = os.path.join(val_a, fname)
        gt_path = os.path.join(val_b, fname)
        if not os.path.exists(gt_path):
            continue

        inp = tf.image.decode_jpeg(tf.io.read_file(inp_path), channels=3)
        gt = tf.image.decode_jpeg(tf.io.read_file(gt_path), channels=3)
        inp = tf.image.resize(inp, [256, 256])
        gt = tf.image.resize(gt, [256, 256])
        inp = tf.cast(inp, tf.float32) / 255.0
        gt = tf.cast(gt, tf.float32) / 255.0

        pred = model.predict(tf.expand_dims(inp, 0), verbose=0)[0]
        pred = tf.clip_by_value(pred, 0.0, 1.0)
        pred_uint8 = tf.image.convert_image_dtype(pred, dtype=tf.uint8)
        base, _ = os.path.splitext(fname)
        save_path = os.path.join(enhanced_dir, f"pred_{base}.png")
        tf.io.write_file(save_path, tf.image.encode_png(pred_uint8))

        psnr = float(tf.image.psnr(pred, gt, max_val=1.0).numpy())
        ssim = float(tf.image.ssim(pred, gt, max_val=1.0).numpy())
        mse = float(np.mean((pred.numpy() - gt.numpy()) ** 2))
        mae = float(np.mean(np.abs(pred.numpy() - gt.numpy())))

        psnr_list.append(psnr)
        ssim_list.append(ssim)
        mse_list.append(mse)
        mae_list.append(mae)
        metrics_table.append(f"{fname:<25} {psnr:8.2f} {ssim:8.4f} {mse:12.5f} {mae:12.5f}")

    metrics_table.append("-" * 65)
    metrics_table.append(
        f"{'Average':<25} {np.mean(psnr_list):8.2f} {np.mean(ssim_list):8.4f} "
        f"{np.mean(mse_list):12.5f} {np.mean(mae_list):12.5f}"
    )

    metrics_path = os.path.join(args.output_dir, "metrics_eval.txt")
    with open(metrics_path, "w", encoding="utf-8") as f:
        f.write("\n".join(metrics_table))

    print(f"Enhanced images: {enhanced_dir}")
    print(f"Metrics saved: {metrics_path}")


if __name__ == "__main__":
    main()
